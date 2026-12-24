#pragma once

// Task system: a lock-free work-stealing scheduler for everything that runs on more than one thread.
//
//   TaskSystem& tasks = TaskSystem::Global();
//   TaskHandle a = tasks.Launch("Load", [] { ... });
//   TaskHandle b = tasks.Launch("Build", [] { ... }, {&a, 1});       // runs once `a` completed
//   tasks.ParallelFor(rows, [&](u32 row) { ... });                   // the caller takes part
//   b.Wait();                                                        // runs `b` itself if no worker took it yet
//
//   Pipe pipe(tasks, "Uploads");       // tasks launched through a pipe run one at a time, in launch order:
//   pipe.Launch("Write", [] { ... });  // state only pipe tasks touch needs no lock
//
//   TaskInbox inbox;                   // functions posted from any thread, run by the thread that pumps it
//   inbox.Post([] { ... });            // (a worker hands its result to the frame thread)
//   inbox.Pump();
//
// Scheduling (docs/architecture.md §2):
//   * Workers: foreground workers run High and Normal tasks only, so a long Background task can never
//     hold one up; background workers run every priority, Background last, at a lower OS priority while
//     they run Background work. Every worker owns one lock-free deque per priority (Chase-Lev): it
//     pushes and pops at one end (newest first, warm caches), idle workers steal from the other.
//     Threads that are not workers launch into lock-free per-priority inboxes the workers drain.
//   * Idle workers spin briefly, then sleep on their own wake word (std::atomic::wait). A launch wakes
//     at most one sleeper, and a worker that takes a task while more are queued wakes another, so a
//     burst spreads over the workers without waking all of them for every task.
//   * Tasks are intrusively reference counted. Prerequisites register in lock-free lists that close
//     when the task completes; nothing on the launch / complete path takes a lock or allocates more
//     than the task itself (callables up to kInlineCallableBytes and names are stored in it).
//   * Wait() first runs the awaited task itself when no worker has started it yet ("retraction", also
//     of its unstarted prerequisites), then helps with other queued tasks of at least the awaited
//     task's priority (the frame thread waiting for High work never picks up a long Normal or
//     Background task), spins, and finally sleeps until the task completes. A waiting worker stays
//     wakeable for new work, so waits nested on every worker cannot deadlock the pool.
//
// Thread-safety: every public function of TaskSystem, TaskHandle, TaskEvent, Pipe and TaskInbox may be
// called from any thread, except TaskInbox::Pump (its owner thread only).

#include "air/core/Types.h"

#include <atomic>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace air
{

enum class TaskPriority : u8
{
    High = 0,       // frame work the caller waits for (recording, ParallelFor helpers)
    Normal = 1,     // default
    Background = 2, // long work nobody waits for this frame (loading, baking, shader compiles)
    Count = 3
};

class TaskSystem;
class Pipe;

namespace detail
{
struct TaskState;
void RetainTask(TaskState* task);
void ReleaseTask(TaskState* task);
using TaskInvokeFn = void (*)(void* callable);
using TaskDestroyFn = void (*)(void* callable);
} // namespace detail

class TaskHandle
{
public:
    TaskHandle() = default;
    TaskHandle(const TaskHandle& other) : mState(other.mState)
    {
        if (mState)
        {
            detail::RetainTask(mState);
        }
    }
    TaskHandle(TaskHandle&& other) noexcept : mState(std::exchange(other.mState, nullptr)) {}
    TaskHandle& operator=(const TaskHandle& other)
    {
        TaskHandle copy(other);
        std::swap(mState, copy.mState);
        return *this;
    }
    TaskHandle& operator=(TaskHandle&& other) noexcept
    {
        TaskHandle moved(std::move(other));
        std::swap(mState, moved.mState);
        return *this;
    }
    ~TaskHandle()
    {
        if (mState)
        {
            detail::ReleaseTask(mState);
        }
    }

    bool IsValid() const { return mState != nullptr; }
    bool IsCompleted() const;
    // Returns once the task completed: runs it on this thread if no worker started it yet, else helps
    // with other queued tasks of at least its priority, then sleeps.
    void Wait() const;
    // Returns once every task completed (empty handles count as completed).
    static void WaitAll(std::span<const TaskHandle> tasks);
    std::string_view GetName() const;

private:
    friend class TaskSystem;
    friend class TaskEvent;
    friend class Pipe;
    explicit TaskHandle(detail::TaskState* adopted) : mState(adopted) {} // takes over one reference
    detail::TaskState* mState = nullptr;
};

// A task without a body that completes when Trigger() is called (once): a gate other tasks can wait
// for, e.g. "the frame's GPU work is submitted".
class TaskEvent
{
public:
    TaskEvent(TaskSystem& system, std::string_view name);
    TaskEvent(const TaskEvent&) = delete;
    TaskEvent& operator=(const TaskEvent&) = delete;
    ~TaskEvent(); // an event that was never triggered is triggered here, so its subsequents run

    void Trigger();
    bool IsTriggered() const { return mTriggered.load(std::memory_order_acquire); }
    const TaskHandle& GetHandle() const { return mHandle; }
    operator const TaskHandle&() const { return mHandle; }

private:
    TaskHandle mHandle;
    std::atomic<bool> mTriggered{false};
};

struct TaskSystemDesc
{
    // Worker threads; 0: one per hardware thread but the caller's (at least 1).
    u32 workers = 0;
    // How many of the workers are foreground workers (High and Normal tasks only); the others run
    // every priority. ~0u: a quarter of the workers (at least 1). With no background worker, foreground
    // workers run Background tasks too.
    u32 foregroundWorkers = ~0u;
};

class TaskSystem
{
public:
    static constexpr size_t kInlineCallableBytes = 64; // larger callables are allocated next to the task

    explicit TaskSystem(u32 workerCount = 0);
    explicit TaskSystem(const TaskSystemDesc& desc);
    // Runs every queued task to completion, then joins the workers. Tasks still waiting for an
    // untriggered event are abandoned (and reported).
    ~TaskSystem();

    TaskSystem(const TaskSystem&) = delete;
    TaskSystem& operator=(const TaskSystem&) = delete;

    // The process-wide scheduler, started on first use with the default desc.
    static TaskSystem& Global();
    // The scheduler whose worker runs the calling thread, else Global(): for code that is handed no
    // TaskSystem (CPU precomputation in the renderer).
    static TaskSystem& Current();

    template <typename F>
    TaskHandle Launch(std::string_view name, F&& fn, std::span<const TaskHandle> prerequisites = {},
                      TaskPriority priority = TaskPriority::Normal);
    // A task that completes when every prerequisite completed (a join); it never occupies a worker.
    TaskHandle WhenAll(std::span<const TaskHandle> prerequisites);

    // Runs fn(index) for index in [0, count) in batches of `batch` indices (0: about four batches per
    // participating thread). The calling thread takes part; returns once every index was processed.
    // Helpers run at High priority (Background when called from Background work).
    template <typename F> void ParallelFor(u32 count, F&& fn, u32 batch = 1);
    // The same with one context per participating thread: fn(contexts[participant], index). `contexts`
    // is refilled with one default-constructed element per participant before the loop; a context is
    // only ever used by one thread at a time, so it needs no synchronisation: merge them afterwards.
    template <typename Context, typename F>
    void ParallelForWithContext(u32 count, std::vector<Context>& contexts, F&& fn, u32 batch = 1);
    // How many threads a ParallelFor started from this thread can use (workers that run its priority
    // and the caller).
    u32 GetMaxParallelism() const;

    u32 GetWorkerCount() const { return mWorkerCount; } // all workers
    u32 GetForegroundWorkerCount() const { return mForegroundCount; }
    // True when called from one of this system's worker threads.
    bool IsWorkerThread() const;
    // The calling worker's index: [0, GetForegroundWorkerCount()) foreground, the rest background;
    // ~0u when the calling thread is not one of this system's workers.
    u32 GetCurrentWorker() const;
    // How long (ns) the calling thread has run other tasks while it waited for one, in all: a limit on the time of a
    // piece of work leaves out what this grew by meanwhile.
    static u64 GetHelpedNs();

    // Counters since the system started (relaxed: approximate while tasks run).
    struct Stats
    {
        u64 launched = 0;   // tasks launched (WhenAll joins and events included)
        u64 executed = 0;   // task bodies run (by workers or by waiting threads)
        u64 retracted = 0;  // bodies a waiting thread ran itself before any worker started them
        u64 stolen = 0;     // tasks a worker took from another worker's deque
        u64 sleeps = 0;     // times a thread went to sleep for lack of work
        u64 wakes = 0;      // wake-ups sent to sleeping threads
        u64 overflowed = 0; // launches that found the worker's deque full
        u64 helped = 0;     // tasks run by a thread while it waited for another task
    };
    Stats GetStats() const;

    // Implementation (used by the templates below).
    struct Impl;
    detail::TaskState* NewTask(std::string_view prefix, std::string_view name, TaskPriority priority,
                               size_t callableSize, size_t callableAlign, void** callableStorage);
    TaskHandle LaunchTask(detail::TaskState* task, std::span<const TaskHandle> prerequisites,
                          detail::TaskState* extraPrerequisite = nullptr);
    static void SetCallable(detail::TaskState* task, detail::TaskInvokeFn invoke, detail::TaskDestroyFn destroy);
    using RangeFn = void (*)(void* body, u32 participant, u32 begin, u32 end);
    // Returns the number of participants (contexts used); `prepare(participants)` runs before the loop.
    void ParallelForImpl(u32 count, u32 batch, void* body, RangeFn range, void* prepare,
                         void (*prepareFn)(void* prepare, u32 participants));

private:
    friend class TaskHandle;
    friend class TaskEvent;
    friend class Pipe;

    Impl* mImpl = nullptr;
    u32 mWorkerCount = 0;
    u32 mForegroundCount = 0;
};

// Executes the tasks launched through it one at a time, in launch order (a task with prerequisites
// also waits for them; the next one waits for it). Lock-free: launching exchanges the pipe's last task.
// Use a pipe to own state that is not thread-safe instead of guarding it with a mutex: everything
// that touches the state runs as a task of the pipe, and IsInContext() checks that it does.
class Pipe
{
public:
    Pipe(TaskSystem& system, std::string name);
    ~Pipe(); // waits for every task launched through it
    Pipe(const Pipe&) = delete;
    Pipe& operator=(const Pipe&) = delete;

    template <typename F>
    TaskHandle Launch(std::string_view name, F&& fn, std::span<const TaskHandle> prerequisites = {},
                      TaskPriority priority = TaskPriority::Normal);
    // Waits for every task launched so far.
    void WaitIdle();
    // True while the calling thread runs one of this pipe's tasks (also from a task it waits in).
    bool IsInContext() const;
    const std::string& GetName() const { return mName; }
    TaskSystem& GetSystem() const { return mSystem; }

    // Marks the calling thread as running a task of `pipe` for its lifetime (used by Launch).
    class Scope
    {
    public:
        explicit Scope(const Pipe* pipe);
        ~Scope();
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        friend class Pipe;
        const Pipe* mPipe;
        const Scope* mOuter;
    };

private:
    TaskHandle LaunchPiped(detail::TaskState* task, std::span<const TaskHandle> prerequisites);

    TaskSystem& mSystem;
    std::string mName;
    std::atomic<detail::TaskState*> mLast{nullptr}; // holds a reference
};

// Functions posted from any thread and run by the one thread that pumps the inbox, in posting order:
// how a worker hands results to the frame thread without sharing state under a lock. Lock-free
// (an intrusive stack the pump takes whole and reverses).
class TaskInbox
{
public:
    TaskInbox() = default;
    ~TaskInbox(); // runs nothing: what is still posted is dropped (and destroyed)
    TaskInbox(const TaskInbox&) = delete;
    TaskInbox& operator=(const TaskInbox&) = delete;

    template <typename F> void Post(F&& fn)
    {
        using Fn = std::decay_t<F>;
        struct Item final : Node
        {
            explicit Item(F&& f) : fn(std::forward<F>(f)) {}
            void Run() override { fn(); }
            Fn fn;
        };
        PostNode(new Item(std::forward<F>(fn)));
    }
    // Runs everything posted so far, oldest first; returns how many functions ran. Functions posted
    // while it runs wait for the next Pump().
    u32 Pump();
    bool IsEmpty() const { return mHead.load(std::memory_order_acquire) == nullptr; }

private:
    struct Node
    {
        virtual ~Node() = default;
        virtual void Run() = 0;
        Node* next = nullptr;
    };
    void PostNode(Node* node);
    std::atomic<Node*> mHead{nullptr};
};

// ---------------------------------------------------------------------------------------------------
// Templates
// ---------------------------------------------------------------------------------------------------

namespace detail
{
template <typename Fn> void InvokeCallable(void* callable)
{
    (*static_cast<Fn*>(callable))();
}
template <typename Fn> void DestroyCallable(void* callable)
{
    static_cast<Fn*>(callable)->~Fn();
}
} // namespace detail

template <typename F>
TaskHandle TaskSystem::Launch(std::string_view name, F&& fn, std::span<const TaskHandle> prerequisites,
                              TaskPriority priority)
{
    using Fn = std::decay_t<F>;
    void* storage = nullptr;
    detail::TaskState* task = NewTask({}, name, priority, sizeof(Fn), alignof(Fn), &storage);
    ::new (storage) Fn(std::forward<F>(fn));
    SetCallable(task, &detail::InvokeCallable<Fn>, &detail::DestroyCallable<Fn>);
    return LaunchTask(task, prerequisites);
}

template <typename F>
TaskHandle Pipe::Launch(std::string_view name, F&& fn, std::span<const TaskHandle> prerequisites, TaskPriority priority)
{
    // The body runs with the pipe marked as the thread's context (IsInContext).
    struct Piped
    {
        const Pipe* pipe;
        std::decay_t<F> fn;
        void operator()()
        {
            const Scope scope(pipe);
            fn();
        }
    };
    void* storage = nullptr;
    detail::TaskState* task = mSystem.NewTask(mName, name, priority, sizeof(Piped), alignof(Piped), &storage);
    ::new (storage) Piped{this, std::forward<F>(fn)};
    TaskSystem::SetCallable(task, &detail::InvokeCallable<Piped>, &detail::DestroyCallable<Piped>);
    return LaunchPiped(task, prerequisites);
}

template <typename F> void TaskSystem::ParallelFor(u32 count, F&& fn, u32 batch)
{
    using Fn = std::remove_reference_t<F>;
    ParallelForImpl(
        count, batch, const_cast<void*>(static_cast<const void*>(std::addressof(fn))),
        [](void* body, u32, u32 begin, u32 end)
        {
            Fn& f = *static_cast<Fn*>(body);
            for (u32 i = begin; i < end; ++i)
            {
                f(i);
            }
        },
        nullptr, nullptr);
}

template <typename Context, typename F>
void TaskSystem::ParallelForWithContext(u32 count, std::vector<Context>& contexts, F&& fn, u32 batch)
{
    using Fn = std::remove_reference_t<F>;
    struct Body
    {
        Fn* fn;
        std::vector<Context>* contexts;
    } body{&fn, &contexts};
    ParallelForImpl(
        count, batch, &body,
        [](void* b, u32 participant, u32 begin, u32 end)
        {
            Body& self = *static_cast<Body*>(b);
            Context& context = (*self.contexts)[participant];
            for (u32 i = begin; i < end; ++i)
            {
                (*self.fn)(context, i);
            }
        },
        &contexts,
        [](void* c, u32 participants)
        {
            auto& list = *static_cast<std::vector<Context>*>(c);
            list.clear();
            list.resize(participants);
        });
}

} // namespace air
