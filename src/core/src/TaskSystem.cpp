#include "air/core/TaskSystem.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <exception>
#include <format>
#include <memory>

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <immintrin.h>
#define AIR_CPU_PAUSE() _mm_pause()
#elif defined(_M_ARM64)
#include <intrin.h>
#define AIR_CPU_PAUSE() __yield()
#elif defined(__aarch64__)
#define AIR_CPU_PAUSE() __asm__ __volatile__("yield")
#else
#define AIR_CPU_PAUSE() std::this_thread::yield()
#endif

#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#endif

#if defined(_MSC_VER)
#pragma warning(disable : 4324) // structures padded to cache lines on purpose
#endif

namespace air
{

// ===================================================================================================
// Task state
// ===================================================================================================

namespace detail
{

namespace
{
constexpr u32 kStateWaiting = 0;   // prerequisites (or the launch guard) outstanding
constexpr u32 kStateQueued = 1;    // ready: in a queue, claimable by a worker or a waiting thread
constexpr u32 kStateRunning = 2;   // claimed: exactly one thread runs it
constexpr u32 kStateCompleted = 3; // done; its subsequents and waiters were released

constexpr u32 kInlineLinks = 4;
constexpr size_t kNameBytes = 64;
} // namespace

// One per prerequisite of a task, owned by the dependent task, linked into the prerequisite's list of
// subsequents until the prerequisite completes.
struct TaskLink
{
    TaskState* dependent = nullptr;
    TaskLink* next = nullptr;
};

// A thread sleeping until a task completes, registered in the task's list of waiters. Lives on the
// waiting thread's stack: the completer sets `released` as its very last access.
struct WaitNode
{
    std::atomic<u32>* wake = nullptr; // the word the waiter sleeps on
    WaitNode* next = nullptr;
    std::atomic<u32> released{0};
    std::atomic<u32> ownWake{0}; // the wake word of a waiter that is not a worker of the system
};

namespace
{
// Sentinels marking a closed list (the task completed).
TaskLink gClosedLinks;
WaitNode gClosedWaiters;
TaskLink* ClosedLinks()
{
    return &gClosedLinks;
}
WaitNode* ClosedWaiters()
{
    return &gClosedWaiters;
}
} // namespace

struct alignas(64) TaskState
{
    // One reference per TaskHandle, one while the task is in flight (until it completed) and one per
    // queue entry (a waiting thread may run a queued task, leaving a stale entry behind).
    std::atomic<u32> refs{2};
    std::atomic<u32> state{kStateWaiting};
    // The launch guard (1) plus one per prerequisite that has not completed; 0: ready.
    std::atomic<i32> pending{1};
    TaskPriority priority = TaskPriority::Normal;
    bool hasBody = false;
    bool callableOnHeap = false;
    TaskSystem* system = nullptr;
    std::atomic<TaskLink*> subsequents{nullptr}; // closed (ClosedLinks) once completed
    std::atomic<WaitNode*> waiters{nullptr};     // closed (ClosedWaiters) once completed
    TaskState* queueNext = nullptr;              // while in an inbox (TaskSystem::Impl::Inbox)
    TaskInvokeFn invoke = nullptr;
    TaskDestroyFn destroy = nullptr;
    void* callable = nullptr;
    size_t callableAlign = 0;
    TaskLink* links = nullptr; // inlineLinks or a heap array
    u32 linkCount = 0;
    TaskLink inlineLinks[kInlineLinks];
    char name[kNameBytes] = {};
    alignas(16) std::byte storage[TaskSystem::kInlineCallableBytes];
};

namespace
{
void DestroyTaskCallable(TaskState* task)
{
    if (task->destroy)
    {
        task->destroy(task->callable);
        task->destroy = nullptr;
    }
    if (task->callableOnHeap && task->callable)
    {
        ::operator delete(task->callable, std::align_val_t(task->callableAlign));
    }
    task->callable = nullptr;
    task->callableOnHeap = false;
}

void FreeTask(TaskState* task)
{
    DestroyTaskCallable(task); // a task abandoned before it ran
    if (task->links != task->inlineLinks)
    {
        delete[] task->links;
    }
    delete task;
}
} // namespace

void RetainTask(TaskState* task)
{
    task->refs.fetch_add(1, std::memory_order_relaxed);
}

void ReleaseTask(TaskState* task)
{
    if (task->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
    {
        FreeTask(task);
    }
}

} // namespace detail

using detail::TaskLink;
using detail::TaskState;
using detail::WaitNode;

// ===================================================================================================
// Scheduler internals
// ===================================================================================================

namespace
{

constexpr u32 kPriorityCount = u32(TaskPriority::Count);
constexpr u32 kMaxWorkers = 256;
constexpr u32 kMaskWords = kMaxWorkers / 64;
constexpr u32 kIdleSpinRounds = 64;  // searches before a worker sleeps
constexpr u32 kWaitSpinRounds = 128; // searches before a waiting thread sleeps
constexpr u32 kMaxHelpDepth = 32;    // nested waits that still help (bounds the stack)
constexpr u32 kMaxInlineDepth = 16;  // nested completions of bodiless tasks run in place
constexpr u32 kMaxSpinners = 4;      // workers spinning for work at once (the others sleep at once)

std::atomic<u32> gNextSystemId{1};

void SpinPause(u32 round)
{
    if (round < 32)
    {
        for (u32 i = 0; i < 8; ++i)
        {
            AIR_CPU_PAUSE();
        }
    }
    else
    {
        std::this_thread::yield();
    }
}

// Chase-Lev work-stealing deque of fixed capacity (Le, Pop, Cohen, Zappa Nardelli 2013). The owner
// pushes and pops at the bottom (newest first), thieves take from the top (oldest first). Every access
// to top and bottom is sequentially consistent: the standalone fences of the paper are not understood
// by ThreadSanitizer, and the bottom store doubles as the "work published" side of the sleep protocol.
class WorkStealingDeque
{
public:
    static constexpr i64 kCapacity = 1024;

    bool Push(TaskState* task) // owner thread
    {
        const i64 b = mBottom.load(std::memory_order_relaxed);
        const i64 t = mTop.load(std::memory_order_acquire);
        if (b - t >= kCapacity)
        {
            return false;
        }
        mSlots[b & (kCapacity - 1)].store(task, std::memory_order_relaxed);
        mBottom.store(b + 1, std::memory_order_seq_cst);
        return true;
    }

    TaskState* Pop() // owner thread
    {
        const i64 b = mBottom.load(std::memory_order_relaxed) - 1;
        mBottom.store(b, std::memory_order_seq_cst);
        i64 t = mTop.load(std::memory_order_seq_cst);
        if (t > b)
        {
            mBottom.store(b + 1, std::memory_order_relaxed);
            return nullptr;
        }
        TaskState* task = mSlots[b & (kCapacity - 1)].load(std::memory_order_relaxed);
        if (t == b)
        {
            // The last task: a thief may be taking it at the same time.
            if (!mTop.compare_exchange_strong(t, t + 1, std::memory_order_seq_cst, std::memory_order_relaxed))
            {
                task = nullptr;
            }
            mBottom.store(b + 1, std::memory_order_relaxed);
        }
        return task;
    }

    TaskState* Steal() // any thread
    {
        i64 t = mTop.load(std::memory_order_seq_cst);
        const i64 b = mBottom.load(std::memory_order_seq_cst);
        if (t >= b)
        {
            return nullptr;
        }
        TaskState* task = mSlots[t & (kCapacity - 1)].load(std::memory_order_relaxed);
        if (!mTop.compare_exchange_strong(t, t + 1, std::memory_order_seq_cst, std::memory_order_relaxed))
        {
            return nullptr; // another thief or the owner took it
        }
        return task;
    }

    bool IsEmpty() const { return mBottom.load(std::memory_order_seq_cst) <= mTop.load(std::memory_order_seq_cst); }

private:
    alignas(64) std::atomic<i64> mTop{0};
    alignas(64) std::atomic<i64> mBottom{0};
    alignas(64) std::atomic<TaskState*> mSlots[kCapacity] = {};
};

// Tasks launched by threads that are not workers (and deque overflow): an intrusive lock-free stack
// the workers take whole (no ABA: nodes are only ever popped all at once).
class Inbox
{
public:
    void Push(TaskState* task)
    {
        TaskState* head = mHead.load(std::memory_order_relaxed);
        do
        {
            task->queueNext = head;
        } while (!mHead.compare_exchange_weak(head, task, std::memory_order_seq_cst, std::memory_order_relaxed));
    }
    TaskState* TakeAll() { return mHead.exchange(nullptr, std::memory_order_seq_cst); } // newest first
    bool IsEmpty() const { return mHead.load(std::memory_order_seq_cst) == nullptr; }

private:
    alignas(64) std::atomic<TaskState*> mHead{nullptr};
};

struct alignas(64) Worker
{
    WorkStealingDeque deques[kPriorityCount];
    alignas(64) std::atomic<u32> wake{0}; // 1: woken (the thread sleeps while it is 0)
    u32 index = 0;
    bool foreground = true;
    bool canRunBackground = false;
    bool loweredPriority = false; // owner thread only
    std::thread thread;
    // Counters, relaxed.
    alignas(64) std::atomic<u64> executed{0};
    std::atomic<u64> stolen{0};
    std::atomic<u64> sleeps{0};
    std::atomic<u64> helped{0};
};

struct ThreadContext
{
    TaskSystem::Impl* impl = nullptr; // the system this thread is a worker of
    Worker* worker = nullptr;
    // Priority of what this thread runs now: ParallelFor helpers inherit it (Background stays
    // Background; anything else asks for High). Threads that are not workers count as High.
    TaskPriority priority = TaskPriority::High;
    u32 waitDepth = 0;
    u32 inlineDepth = 0;
    u32 random = 0x9e3779b9u;
    u64 helpedNs = 0; // TaskSystem::GetHelpedNs
};

thread_local ThreadContext tlsContext;

// Adds the time that a waiting thread spends on other tasks to ThreadContext::helpedNs. The clock is read before the
// first of a row of them and after the last, not around each: they may be tiny.
class HelpedTime
{
public:
    explicit HelpedTime(ThreadContext& context) : mContext(context) {}
    HelpedTime(const HelpedTime&) = delete;
    HelpedTime& operator=(const HelpedTime&) = delete;
    ~HelpedTime() { Stop(); }

    void Start()
    {
        if (!mRuns)
        {
            mRuns = true;
            mBefore = mContext.helpedNs;
            mSince = std::chrono::steady_clock::now();
        }
    }
    void Stop()
    {
        if (mRuns)
        {
            mRuns = false;
            // What those tasks have helped with themselves lies within their own time.
            const std::chrono::nanoseconds spent = std::chrono::steady_clock::now() - mSince;
            mContext.helpedNs = mBefore + u64(spent.count());
        }
    }

private:
    ThreadContext& mContext;
    std::chrono::steady_clock::time_point mSince;
    u64 mBefore = 0;
    bool mRuns = false;
};

thread_local const Pipe::Scope* tlsPipeScope = nullptr; // innermost pipe whose task this thread runs

void NameThread(const std::string& name)
{
    Profiler::Get().SetThreadName(name);
#if defined(_WIN32)
    std::wstring wide(name.begin(), name.end());
    SetThreadDescription(GetCurrentThread(), wide.c_str());
#elif defined(__linux__)
    pthread_setname_np(pthread_self(), name.substr(0, 15).c_str());
#endif
}

void SetLowThreadPriority(bool low)
{
#if defined(_WIN32)
    SetThreadPriority(GetCurrentThread(), low ? THREAD_PRIORITY_BELOW_NORMAL : THREAD_PRIORITY_NORMAL);
#else
    (void)low; // raising a thread's priority again needs privileges on Linux: background work keeps it
#endif
}

} // namespace

// ===================================================================================================
// TaskSystem::Impl
// ===================================================================================================

struct TaskSystem::Impl
{
    TaskSystem* owner = nullptr;
    u32 id = 0;
    std::vector<std::unique_ptr<Worker>> workers;
    u32 foregroundCount = 0;
    Inbox inboxes[kPriorityCount];
    // Sleeping workers, one bit each (bit = worker index), claimed by whoever wakes them.
    std::atomic<u64> sleeping[kMaskWords] = {};
    // Which workers may run a priority: every worker runs High and Normal, background workers (or
    // every worker when there are none) run Background.
    u64 capable[kPriorityCount][kMaskWords] = {};
    std::atomic<u32> spinners{0};
    std::atomic<bool> stop{false};
    // Tasks queued or running; the destructor drains them.
    std::atomic<i64> live{0};
    // Counters (relaxed); executed and helped of threads that are not workers.
    std::atomic<u64> launched{0};
    std::atomic<u64> completed{0};
    std::atomic<u64> retracted{0};
    std::atomic<u64> wakes{0};
    std::atomic<u64> overflowed{0};
    std::atomic<u64> externalExecuted{0};
    std::atomic<u64> externalHelped{0};

    bool CanRun(const Worker& worker, TaskPriority priority) const
    {
        return priority != TaskPriority::Background || worker.canRunBackground;
    }

    // --- Waking --------------------------------------------------------------------------------

    void Wake(Worker& worker)
    {
        worker.wake.store(1, std::memory_order_release);
        worker.wake.notify_one();
        wakes.fetch_add(1, std::memory_order_relaxed);
    }

    // Wakes one sleeping worker that can run `priority` (foreground workers first); false if none sleeps.
    bool WakeOne(TaskPriority priority)
    {
        for (u32 w = 0; w < kMaskWords; ++w)
        {
            u64 candidates = sleeping[w].load(std::memory_order_seq_cst) & capable[u32(priority)][w];
            while (candidates != 0)
            {
                const u64 bit = candidates & (~candidates + 1);
                if ((sleeping[w].fetch_and(~bit, std::memory_order_seq_cst) & bit) != 0)
                {
                    Wake(*workers[w * 64 + u32(std::countr_zero(bit))]);
                    return true;
                }
                candidates = sleeping[w].load(std::memory_order_seq_cst) & capable[u32(priority)][w];
            }
        }
        return false;
    }

    void WakeAll()
    {
        for (u32 w = 0; w < kMaskWords; ++w)
        {
            sleeping[w].store(0, std::memory_order_seq_cst);
        }
        for (auto& worker : workers)
        {
            Wake(*worker);
        }
    }

    void SetSleeping(const Worker& worker)
    {
        sleeping[worker.index / 64].fetch_or(1ull << (worker.index % 64), std::memory_order_seq_cst);
    }
    // Clears the worker's sleeping bit; false when someone claimed it first (a wake is on its way).
    bool ClearSleeping(const Worker& worker)
    {
        const u64 bit = 1ull << (worker.index % 64);
        return (sleeping[worker.index / 64].fetch_and(~bit, std::memory_order_seq_cst) & bit) != 0;
    }

    // --- Queues --------------------------------------------------------------------------------

    // A task whose prerequisites completed. `wake`: whether to wake a worker for it (a worker
    // continuing with a task it unlocked pushes it to its own deque without waking anyone).
    void Ready(TaskState* task, bool wake)
    {
        if (!task->hasBody && tlsContext.inlineDepth < kMaxInlineDepth)
        {
            // A join or an event: complete it in place, it would only occupy a worker.
            task->state.store(detail::kStateRunning, std::memory_order_relaxed);
            live.fetch_add(1, std::memory_order_relaxed);
            ++tlsContext.inlineDepth;
            Complete(task);
            --tlsContext.inlineDepth;
            return;
        }
        live.fetch_add(1, std::memory_order_relaxed);
        task->state.store(detail::kStateQueued, std::memory_order_release);
        detail::RetainTask(task); // the queue entry's reference
        const TaskPriority priority = task->priority;
        Worker* self = tlsContext.impl == this ? tlsContext.worker : nullptr;
        if (self)
        {
            if (!self->deques[u32(priority)].Push(task))
            {
                inboxes[u32(priority)].Push(task);
                overflowed.fetch_add(1, std::memory_order_relaxed);
            }
            // A worker in its loop that can run the task picks it up next: no need to wake anyone.
            if (wake || !CanRun(*self, priority) || tlsContext.waitDepth > 0)
            {
                WakeOne(priority);
            }
            return;
        }
        inboxes[u32(priority)].Push(task);
        WakeOne(priority);
    }

    // Claims a task taken from a queue: false if a waiting thread already ran it (its stale entry).
    // Either way the queue entry's reference is dropped by the caller after use.
    static bool Claim(TaskState* task)
    {
        u32 expected = detail::kStateQueued;
        return task->state.compare_exchange_strong(expected, detail::kStateRunning, std::memory_order_acq_rel,
                                                   std::memory_order_relaxed);
    }

    // Takes an inbox whole: claims its oldest task for the caller and hands the rest to the worker's
    // deque (others steal from there), or back to the inbox when the caller is not a worker. Whatever
    // was handed on wakes a worker: the inbox looked empty to everyone while it was taken.
    TaskState* TakeInbox(u32 priority, Worker* self)
    {
        TaskState* list = inboxes[priority].TakeAll(); // newest first
        TaskState* result = nullptr;
        u32 handedOn = 0;
        while (list)
        {
            TaskState* task = list;
            list = list->queueNext;
            task->queueNext = nullptr;
            if (task->state.load(std::memory_order_acquire) != detail::kStateQueued)
            {
                detail::ReleaseTask(task); // a waiting thread ran it: drop the stale entry
                continue;
            }
            if (!list && !result)
            {
                if (Claim(task))
                {
                    result = task; // the oldest runs now; its queue reference goes with it
                }
                else
                {
                    detail::ReleaseTask(task);
                }
                continue;
            }
            if (!self || !self->deques[priority].Push(task))
            {
                inboxes[priority].Push(task);
            }
            ++handedOn;
        }
        if (handedOn > 0)
        {
            WakeOne(TaskPriority(priority));
        }
        return result;
    }

    TaskState* StealFrom(u32 priority, Worker* self)
    {
        const u32 count = u32(workers.size());
        u32 start = 0;
        if (count > 1)
        {
            u32& r = tlsContext.random; // xorshift: thieves start at different victims
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            start = r % count;
        }
        for (u32 i = 0; i < count; ++i)
        {
            Worker& victim = *workers[(start + i) % count];
            if (&victim == self)
            {
                continue;
            }
            WorkStealingDeque& deque = victim.deques[priority];
            u32 lostRaces = 0;
            while (!deque.IsEmpty())
            {
                TaskState* task = deque.Steal();
                if (!task)
                {
                    if (++lostRaces > 2)
                    {
                        break; // contended: try the next victim
                    }
                    continue;
                }
                if (!Claim(task))
                {
                    detail::ReleaseTask(task); // a waiting thread ran it: drop the stale entry
                    continue;
                }
                if (self)
                {
                    self->stolen.fetch_add(1, std::memory_order_relaxed);
                }
                if (!deque.IsEmpty())
                {
                    WakeOne(TaskPriority(priority)); // the victim has more: get another worker going
                }
                return task;
            }
        }
        return nullptr;
    }

    // The next task for this thread, highest priority first: own deque, inbox, steal. `maxPriority`:
    // the lowest priority (largest value) the thread takes.
    TaskState* FindWork(Worker* self, TaskPriority maxPriority)
    {
        for (u32 p = 0; p <= u32(maxPriority); ++p)
        {
            if (self && !CanRun(*self, TaskPriority(p)))
            {
                continue;
            }
            if (self)
            {
                while (TaskState* task = self->deques[p].Pop())
                {
                    if (Claim(task))
                    {
                        return task;
                    }
                    detail::ReleaseTask(task);
                }
            }
            if (!inboxes[p].IsEmpty())
            {
                if (TaskState* task = TakeInbox(p, self))
                {
                    return task;
                }
            }
            if (TaskState* task = StealFrom(p, self))
            {
                return task;
            }
        }
        return nullptr;
    }

    TaskPriority MaxPriority(const Worker& worker) const
    {
        return worker.canRunBackground ? TaskPriority::Background : TaskPriority::Normal;
    }

    // --- Running -------------------------------------------------------------------------------

    // Runs a claimed task on this thread and completes it; drops the queue reference `queued` holds.
    void Execute(TaskState* task, bool queued)
    {
        ThreadContext& ctx = tlsContext;
        const TaskPriority outerPriority = ctx.priority;
        ctx.priority = task->priority;
        Worker* self = ctx.impl == this ? ctx.worker : nullptr;
        if (self && !self->foreground && self->loweredPriority != (task->priority == TaskPriority::Background))
        {
            self->loweredPriority = task->priority == TaskPriority::Background;
            SetLowThreadPriority(self->loweredPriority);
        }
        if (task->hasBody)
        {
            {
                AIR_PROFILE_SCOPE(std::string_view(task->name));
                try
                {
                    task->invoke(task->callable);
                }
                catch (const std::exception& e)
                {
                    AIR_LOG(Error, "Task", "task '{}' threw: {}", task->name, e.what());
                }
                catch (...)
                {
                    AIR_LOG(Error, "Task", "task '{}' threw an unknown exception", task->name);
                }
            }
            detail::DestroyTaskCallable(task); // release the captures as soon as possible
            (self ? self->executed : externalExecuted).fetch_add(1, std::memory_order_relaxed);
        }
        ctx.priority = outerPriority;
        if (queued)
        {
            detail::ReleaseTask(task); // still referenced in flight until Complete
        }
        Complete(task);
    }

    void Complete(TaskState* task)
    {
        task->state.store(detail::kStateCompleted, std::memory_order_release);
        // Subsequents: the first goes to this worker's deque without waking anyone (it runs next here).
        TaskLink* link = task->subsequents.exchange(detail::ClosedLinks(), std::memory_order_acq_rel);
        bool first = true;
        while (link)
        {
            TaskLink* next = link->next; // the dependent may be freed once it is released
            TaskState* dependent = link->dependent;
            if (dependent->pending.fetch_sub(1, std::memory_order_acq_rel) == 1)
            {
                Ready(dependent, !first);
                first = false;
            }
            link = next;
        }
        WaitNode* waiter = task->waiters.exchange(detail::ClosedWaiters(), std::memory_order_acq_rel);
        while (waiter)
        {
            WaitNode* next = waiter->next;
            std::atomic<u32>* wake = waiter->wake;
            wake->store(1, std::memory_order_release);
            wake->notify_one();
            waiter->released.store(1, std::memory_order_release); // last access: the node may go now
            waiter = next;
        }
        completed.fetch_add(1, std::memory_order_relaxed);
        live.fetch_sub(1, std::memory_order_acq_rel);
        detail::ReleaseTask(task); // the in-flight reference
    }

    // Runs the task here if it is queued and nobody started it. True once it completed.
    bool TryRetract(TaskState* task, HelpedTime& helpedTime)
    {
        if (task->state.load(std::memory_order_acquire) == detail::kStateQueued && Claim(task))
        {
            helpedTime.Stop();
            retracted.fetch_add(1, std::memory_order_relaxed);
            Execute(task, false); // its queue entry stays behind, stale
            return true;
        }
        return task->state.load(std::memory_order_acquire) == detail::kStateCompleted;
    }

    static bool AddWaiter(TaskState* task, WaitNode* node)
    {
        WaitNode* head = task->waiters.load(std::memory_order_acquire);
        do
        {
            if (head == detail::ClosedWaiters())
            {
                return false;
            }
            node->next = head;
        } while (
            !task->waiters.compare_exchange_weak(head, node, std::memory_order_release, std::memory_order_acquire));
        return true;
    }

    void Wait(TaskState* task)
    {
        ThreadContext& ctx = tlsContext;
        Worker* self = ctx.impl == this ? ctx.worker : nullptr;
        ++ctx.waitDepth;
        // A worker helps with anything it can run (a worker that only took some priorities could wait
        // for work nobody else runs); another thread only with work at least as urgent as the task.
        const TaskPriority helpPriority = self ? MaxPriority(*self) : task->priority;
        const bool help = ctx.waitDepth <= kMaxHelpDepth;
        WaitNode node;
        node.wake = self ? &self->wake : &node.ownWake;
        bool registered = false;
        u32 idle = 0;
        HelpedTime helpedTime(ctx);
        while (!TryRetract(task, helpedTime))
        {
            if (TaskState* work = help ? FindWork(self, helpPriority) : nullptr)
            {
                (self ? self->helped : externalHelped).fetch_add(1, std::memory_order_relaxed);
                helpedTime.Start();
                Execute(work, true);
                idle = 0;
                continue;
            }
            helpedTime.Stop();
            if (++idle < kWaitSpinRounds)
            {
                SpinPause(idle);
                continue;
            }
            idle = 0;
            if (!registered)
            {
                if (!AddWaiter(task, &node))
                {
                    break; // completed meanwhile
                }
                registered = true;
            }
            if (self)
            {
                // Sleep until the task completes or work arrives (a waiting worker must stay wakeable,
                // or waits nested on every worker would leave queued work nobody runs).
                self->wake.store(0, std::memory_order_seq_cst);
                SetSleeping(*self);
                if (task->state.load(std::memory_order_seq_cst) != detail::kStateCompleted &&
                    !HasWork(self, helpPriority))
                {
                    self->sleeps.fetch_add(1, std::memory_order_relaxed);
                    while (self->wake.load(std::memory_order_acquire) == 0)
                    {
                        self->wake.wait(0, std::memory_order_acquire);
                    }
                }
                ClearSleeping(*self);
            }
            else
            {
                while (node.ownWake.load(std::memory_order_acquire) == 0)
                {
                    node.ownWake.wait(0, std::memory_order_acquire);
                }
            }
        }
        if (registered)
        {
            for (u32 round = 0; node.released.load(std::memory_order_acquire) == 0; ++round)
            {
                SpinPause(round); // the completer is between waking us and letting go of the node
            }
        }
        --ctx.waitDepth;
    }

    bool HasWork(Worker* self, TaskPriority maxPriority) const
    {
        for (u32 p = 0; p <= u32(maxPriority); ++p)
        {
            if (self && !CanRun(*self, TaskPriority(p)))
            {
                continue;
            }
            if (!inboxes[p].IsEmpty())
            {
                return true;
            }
            for (const auto& worker : workers)
            {
                if (!worker->deques[p].IsEmpty())
                {
                    return true;
                }
            }
        }
        return false;
    }

    void WorkerMain(Worker& self)
    {
        tlsContext.impl = this;
        tlsContext.worker = &self;
        tlsContext.priority = TaskPriority::Normal;
        tlsContext.random = 0x9e3779b9u * (self.index + 1);
        NameThread(std::format("{} {}", self.foreground ? "Worker" : "Background", self.index));
        const TaskPriority maxPriority = MaxPriority(self);
        for (;;)
        {
            if (TaskState* task = FindWork(&self, maxPriority))
            {
                Execute(task, true);
                continue;
            }
            // Spin a little (only a few workers at once), then sleep.
            if (spinners.fetch_add(1, std::memory_order_relaxed) < kMaxSpinners)
            {
                TaskState* found = nullptr;
                for (u32 round = 0; round < kIdleSpinRounds && !found && !stop.load(std::memory_order_relaxed); ++round)
                {
                    SpinPause(round);
                    found = FindWork(&self, maxPriority);
                }
                spinners.fetch_sub(1, std::memory_order_relaxed);
                if (found)
                {
                    Execute(found, true);
                    continue;
                }
            }
            else
            {
                spinners.fetch_sub(1, std::memory_order_relaxed);
            }
            self.wake.store(0, std::memory_order_seq_cst);
            SetSleeping(self);
            if (TaskState* task = FindWork(&self, maxPriority))
            {
                ClearSleeping(self); // if someone claimed the bit meanwhile, its wake is spurious
                Execute(task, true);
                continue;
            }
            if (stop.load(std::memory_order_seq_cst))
            {
                ClearSleeping(self);
                break; // the queues were drained before stop was set
            }
            self.sleeps.fetch_add(1, std::memory_order_relaxed);
            while (self.wake.load(std::memory_order_acquire) == 0)
            {
                self.wake.wait(0, std::memory_order_acquire);
            }
            ClearSleeping(self);
        }
        if (self.loweredPriority)
        {
            SetLowThreadPriority(false);
        }
        tlsContext = {};
    }
};

// ===================================================================================================
// TaskHandle
// ===================================================================================================

bool TaskHandle::IsCompleted() const
{
    return !mState || mState->state.load(std::memory_order_acquire) == detail::kStateCompleted;
}

void TaskHandle::Wait() const
{
    if (IsCompleted())
    {
        return;
    }
    mState->system->mImpl->Wait(mState);
}

void TaskHandle::WaitAll(std::span<const TaskHandle> tasks)
{
    for (const TaskHandle& task : tasks)
    {
        task.Wait();
    }
}

std::string_view TaskHandle::GetName() const
{
    return mState ? std::string_view(mState->name) : std::string_view();
}

// ===================================================================================================
// TaskEvent
// ===================================================================================================

TaskEvent::TaskEvent(TaskSystem& system, std::string_view name)
{
    void* storage = nullptr;
    TaskState* task = system.NewTask({}, name, TaskPriority::High, 0, 1, &storage);
    task->pending.store(2, std::memory_order_relaxed); // the launch guard and the trigger
    mHandle = system.LaunchTask(task, {});
}

TaskEvent::~TaskEvent()
{
    Trigger();
}

void TaskEvent::Trigger()
{
    if (mTriggered.exchange(true, std::memory_order_acq_rel))
    {
        return;
    }
    TaskState* task = mHandle.mState;
    if (task->pending.fetch_sub(1, std::memory_order_acq_rel) == 1)
    {
        task->system->mImpl->Ready(task, true);
    }
}

// ===================================================================================================
// TaskSystem
// ===================================================================================================

TaskSystem::TaskSystem(u32 workerCount) : TaskSystem(TaskSystemDesc{.workers = workerCount}) {}

TaskSystem::TaskSystem(const TaskSystemDesc& desc) : mImpl(new Impl)
{
    Profiler::Get(); // constructed first, destroyed after the workers are gone
    mImpl->owner = this;
    mImpl->id = gNextSystemId.fetch_add(1, std::memory_order_relaxed);
    u32 count = desc.workers;
    if (count == 0)
    {
        count = std::max(1u, std::thread::hardware_concurrency()) - 1;
        count = std::max(count, 1u);
    }
    count = std::min(count, kMaxWorkers);
    const u32 foreground =
        desc.foregroundWorkers == ~0u ? std::max(1u, count / 4) : std::min(desc.foregroundWorkers, count);
    mWorkerCount = count;
    mForegroundCount = foreground;
    mImpl->foregroundCount = foreground;
    const bool anyBackground = foreground < count;
    for (u32 i = 0; i < count; ++i)
    {
        auto worker = std::make_unique<Worker>();
        worker->index = i;
        worker->foreground = i < foreground;
        worker->canRunBackground = !worker->foreground || !anyBackground;
        for (u32 p = 0; p < kPriorityCount; ++p)
        {
            if (mImpl->CanRun(*worker, TaskPriority(p)))
            {
                mImpl->capable[p][i / 64] |= 1ull << (i % 64);
            }
        }
        mImpl->workers.push_back(std::move(worker));
    }
    for (auto& worker : mImpl->workers)
    {
        Worker* w = worker.get();
        w->thread = std::thread([impl = mImpl, w] { impl->WorkerMain(*w); });
    }
}

TaskSystem::~TaskSystem()
{
    // Drain: run what is queued (here too) until nothing is queued or running.
    for (u32 round = 0; mImpl->live.load(std::memory_order_acquire) > 0; ++round)
    {
        if (TaskState* task = mImpl->FindWork(nullptr, TaskPriority::Background))
        {
            mImpl->Execute(task, true);
            round = 0;
            continue;
        }
        if (round < 64)
        {
            SpinPause(round);
        }
        else
        {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    mImpl->stop.store(true, std::memory_order_seq_cst);
    mImpl->WakeAll();
    for (auto& worker : mImpl->workers)
    {
        worker->thread.join();
    }
    const u64 launched = mImpl->launched.load(std::memory_order_relaxed);
    const u64 completed = mImpl->completed.load(std::memory_order_relaxed);
    if (launched > completed)
    {
        AIR_LOG(Warning, "Task", "{} task(s) never ran: they wait for prerequisites that never completed",
                launched - completed);
    }
    delete mImpl;
}

TaskSystem& TaskSystem::Global()
{
    static TaskSystem system{TaskSystemDesc{}};
    return system;
}

TaskSystem& TaskSystem::Current()
{
    return tlsContext.impl ? *tlsContext.impl->owner : Global();
}

bool TaskSystem::IsWorkerThread() const
{
    return tlsContext.impl == mImpl;
}

u32 TaskSystem::GetCurrentWorker() const
{
    return tlsContext.impl == mImpl ? tlsContext.worker->index : ~0u;
}

u64 TaskSystem::GetHelpedNs()
{
    return tlsContext.helpedNs;
}

u32 TaskSystem::GetMaxParallelism() const
{
    const bool background = tlsContext.priority == TaskPriority::Background;
    const u32 runners = background && mForegroundCount < mWorkerCount ? mWorkerCount - mForegroundCount : mWorkerCount;
    return runners + (IsWorkerThread() ? 0 : 1);
}

TaskSystem::Stats TaskSystem::GetStats() const
{
    Stats stats;
    stats.launched = mImpl->launched.load(std::memory_order_relaxed);
    stats.retracted = mImpl->retracted.load(std::memory_order_relaxed);
    stats.wakes = mImpl->wakes.load(std::memory_order_relaxed);
    stats.overflowed = mImpl->overflowed.load(std::memory_order_relaxed);
    stats.executed = mImpl->externalExecuted.load(std::memory_order_relaxed);
    stats.helped = mImpl->externalHelped.load(std::memory_order_relaxed);
    for (const auto& worker : mImpl->workers)
    {
        stats.executed += worker->executed.load(std::memory_order_relaxed);
        stats.stolen += worker->stolen.load(std::memory_order_relaxed);
        stats.sleeps += worker->sleeps.load(std::memory_order_relaxed);
        stats.helped += worker->helped.load(std::memory_order_relaxed);
    }
    return stats;
}

TaskState* TaskSystem::NewTask(std::string_view prefix, std::string_view name, TaskPriority priority,
                               size_t callableSize, size_t callableAlign, void** callableStorage)
{
    auto* task = new TaskState;
    task->system = this;
    task->priority = priority;
    // "prefix/name", truncated.
    size_t at = 0;
    auto append = [&](std::string_view text)
    {
        const size_t n = std::min(text.size(), detail::kNameBytes - 1 - at);
        std::memcpy(task->name + at, text.data(), n);
        at += n;
    };
    if (!prefix.empty())
    {
        append(prefix);
        append("/");
    }
    append(name);
    task->name[at] = '\0';
    *callableStorage = nullptr;
    if (callableSize > 0)
    {
        if (callableSize <= kInlineCallableBytes && callableAlign <= 16)
        {
            *callableStorage = task->storage;
        }
        else
        {
            task->callableAlign = std::max<size_t>(callableAlign, 16);
            *callableStorage = ::operator new(callableSize, std::align_val_t(task->callableAlign));
            task->callableOnHeap = true;
        }
        task->callable = *callableStorage;
    }
    return task;
}

void TaskSystem::SetCallable(TaskState* task, detail::TaskInvokeFn invoke, detail::TaskDestroyFn destroy)
{
    task->invoke = invoke;
    task->destroy = destroy;
    task->hasBody = true;
}

TaskHandle TaskSystem::LaunchTask(TaskState* task, std::span<const TaskHandle> prerequisites,
                                  TaskState* extraPrerequisite)
{
    u32 count = extraPrerequisite ? 1 : 0;
    for (const TaskHandle& prerequisite : prerequisites)
    {
        count += prerequisite.mState ? 1 : 0;
    }
    task->links = count <= detail::kInlineLinks ? task->inlineLinks : new TaskLink[count];
    task->linkCount = count;
    // The guard (plus a held trigger for events) and one per prerequisite; prerequisites that already
    // completed give theirs back at once.
    task->pending.fetch_add(i32(count), std::memory_order_relaxed);
    u32 index = 0;
    auto link = [&](TaskState* prerequisite)
    {
        AIR_CHECK(prerequisite->system == this, "task '{}': prerequisite '{}' belongs to another TaskSystem",
                  task->name, prerequisite->name);
        TaskLink* l = &task->links[index++];
        l->dependent = task;
        TaskLink* head = prerequisite->subsequents.load(std::memory_order_acquire);
        do
        {
            if (head == detail::ClosedLinks())
            {
                task->pending.fetch_sub(1, std::memory_order_acq_rel); // completed already
                return;
            }
            l->next = head;
        } while (!prerequisite->subsequents.compare_exchange_weak(head, l, std::memory_order_release,
                                                                  std::memory_order_acquire));
    };
    for (const TaskHandle& prerequisite : prerequisites)
    {
        if (prerequisite.mState)
        {
            link(prerequisite.mState);
        }
    }
    if (extraPrerequisite)
    {
        link(extraPrerequisite);
    }
    mImpl->launched.fetch_add(1, std::memory_order_relaxed);
    if (task->pending.fetch_sub(1, std::memory_order_acq_rel) == 1)
    {
        mImpl->Ready(task, true);
    }
    return TaskHandle(task);
}

TaskHandle TaskSystem::WhenAll(std::span<const TaskHandle> prerequisites)
{
    void* storage = nullptr;
    return LaunchTask(NewTask({}, "WhenAll", TaskPriority::High, 0, 1, &storage), prerequisites);
}

void TaskSystem::ParallelForImpl(u32 count, u32 batch, void* body, RangeFn range, void* prepare,
                                 void (*prepareFn)(void*, u32))
{
    if (count == 0)
    {
        if (prepareFn)
        {
            prepareFn(prepare, 0);
        }
        return;
    }
    const u32 maxParticipants = std::max(1u, GetMaxParallelism());
    if (batch == 0)
    {
        batch = std::max(1u, count / (maxParticipants * 4));
    }
    const u64 batches = (u64(count) + batch - 1) / batch;
    const u32 participants = u32(std::min<u64>(batches, maxParticipants));
    if (prepareFn)
    {
        prepareFn(prepare, participants);
    }
    if (participants <= 1)
    {
        range(body, 0, 0, count);
        return;
    }

    struct Shared
    {
        std::atomic<u64> next{0};
        std::atomic<u32> joined{1}; // the caller is participant 0
        u64 count;
        u32 batch;
        void* body;
        RangeFn range;
        void Run(u32 participant)
        {
            for (;;)
            {
                const u64 begin = next.fetch_add(batch, std::memory_order_relaxed);
                if (begin >= count)
                {
                    return;
                }
                range(body, participant, u32(begin), u32(std::min<u64>(count, begin + batch)));
            }
        }
    } shared;
    shared.count = count;
    shared.batch = batch;
    shared.body = body;
    shared.range = range;

    const TaskPriority helperPriority =
        tlsContext.priority == TaskPriority::Background ? TaskPriority::Background : TaskPriority::High;
    // Every helper is launched at once; the ones no worker started by the time the caller ran out of
    // work are run (finding nothing left) by the caller's Wait, which costs it nothing.
    std::vector<TaskHandle> helpers;
    helpers.reserve(participants - 1);
    struct WaitHelpers
    {
        std::vector<TaskHandle>& helpers;
        ~WaitHelpers() { TaskHandle::WaitAll(helpers); } // also when the caller's own batch throws
    } waitHelpers{helpers};
    for (u32 i = 1; i < participants; ++i)
    {
        helpers.push_back(Launch(
            "ParallelFor", [s = &shared] { s->Run(s->joined.fetch_add(1, std::memory_order_relaxed)); }, {},
            helperPriority));
    }
    shared.Run(0);
}

// ===================================================================================================
// Pipe
// ===================================================================================================

Pipe::Pipe(TaskSystem& system, std::string name) : mSystem(system), mName(std::move(name)) {}

Pipe::~Pipe()
{
    WaitIdle();
    if (TaskState* last = mLast.exchange(nullptr, std::memory_order_acq_rel))
    {
        detail::ReleaseTask(last);
    }
}

TaskHandle Pipe::LaunchPiped(TaskState* task, std::span<const TaskHandle> prerequisites)
{
    // The exchange orders concurrent launches: each task waits for the one exchanged out before it.
    detail::RetainTask(task); // the pipe's reference to its last task
    TaskState* previous = mLast.exchange(task, std::memory_order_acq_rel);
    TaskHandle handle = mSystem.LaunchTask(task, prerequisites, previous);
    if (previous)
    {
        detail::ReleaseTask(previous);
    }
    return handle;
}

void Pipe::WaitIdle()
{
    Launch("WaitIdle", [] {}).Wait();
}

bool Pipe::IsInContext() const
{
    for (const Scope* scope = tlsPipeScope; scope; scope = scope->mOuter)
    {
        if (scope->mPipe == this)
        {
            return true;
        }
    }
    return false;
}

Pipe::Scope::Scope(const Pipe* pipe) : mPipe(pipe), mOuter(tlsPipeScope)
{
    tlsPipeScope = this;
}

Pipe::Scope::~Scope()
{
    tlsPipeScope = mOuter;
}

// ===================================================================================================
// TaskInbox
// ===================================================================================================

TaskInbox::~TaskInbox()
{
    Node* node = mHead.exchange(nullptr, std::memory_order_acquire);
    while (node)
    {
        Node* next = node->next;
        delete node;
        node = next;
    }
}

void TaskInbox::PostNode(Node* node)
{
    Node* head = mHead.load(std::memory_order_relaxed);
    do
    {
        node->next = head;
    } while (!mHead.compare_exchange_weak(head, node, std::memory_order_release, std::memory_order_relaxed));
}

u32 TaskInbox::Pump()
{
    Node* list = mHead.exchange(nullptr, std::memory_order_acquire);
    Node* ordered = nullptr; // oldest first
    while (list)
    {
        Node* next = list->next;
        list->next = ordered;
        ordered = list;
        list = next;
    }
    u32 count = 0;
    while (ordered)
    {
        Node* next = ordered->next;
        try
        {
            ordered->Run();
        }
        catch (const std::exception& e)
        {
            AIR_LOG(Error, "Task", "a function posted to a TaskInbox threw: {}", e.what());
        }
        catch (...)
        {
            AIR_LOG(Error, "Task", "a function posted to a TaskInbox threw an unknown exception");
        }
        delete ordered;
        ordered = next;
        ++count;
    }
    return count;
}

} // namespace air
