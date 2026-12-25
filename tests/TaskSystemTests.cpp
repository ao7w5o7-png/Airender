#include "TestFramework.h"

#include "air/core/TaskSystem.h"

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace air;

TEST(TaskSystem_ChainRunsInDependencyOrder)
{
    TaskSystem tasks(4);
    std::mutex mutex;
    std::vector<int> order;
    auto push = [&](int v)
    {
        std::lock_guard lock(mutex);
        order.push_back(v);
    };
    TaskHandle a = tasks.Launch("A", [&] { push(1); });
    TaskHandle b = tasks.Launch("B", [&] { push(2); }, {&a, 1});
    TaskHandle c = tasks.Launch("C", [&] { push(3); }, {&b, 1});
    c.Wait();
    EXPECT((order == std::vector<int>{1, 2, 3}));
}

TEST(TaskSystem_DiamondWaitsForAllPrerequisites)
{
    TaskSystem tasks(4);
    std::atomic<int> done{0};
    std::atomic<bool> sawBoth{false};
    TaskHandle root = tasks.Launch("root", [] {});
    TaskHandle left = tasks.Launch("left", [&] { ++done; }, {&root, 1});
    TaskHandle right = tasks.Launch("right", [&] { ++done; }, {&root, 1});
    TaskHandle deps[] = {left, right};
    TaskHandle join = tasks.Launch("join", [&] { sawBoth = done.load() == 2; }, deps);
    join.Wait();
    EXPECT(sawBoth.load());
}

TEST(TaskSystem_ManyTasksAndWhenAll)
{
    TaskSystem tasks(0);
    std::atomic<int> counter{0};
    std::vector<TaskHandle> handles;
    for (int i = 0; i < 5000; ++i)
    {
        handles.push_back(tasks.Launch("inc", [&] { counter.fetch_add(1, std::memory_order_relaxed); }));
    }
    tasks.WhenAll(handles).Wait();
    EXPECT(counter.load() == 5000);
}

TEST(TaskSystem_ParallelForCoversEveryIndexOnce)
{
    TaskSystem tasks(4);
    std::vector<std::atomic<int>> hits(10007);
    tasks.ParallelFor(u32(hits.size()), [&](u32 i) { hits[i].fetch_add(1); }, 64);
    bool allOnce = true;
    for (auto& h : hits)
    {
        allOnce = allOnce && h.load() == 1;
    }
    EXPECT(allOnce);
}

TEST(TaskSystem_PipeSerialisesWithoutLocks)
{
    TaskSystem tasks(4);
    Pipe pipe(tasks, "Ordered");
    std::vector<int> values; // deliberately unsynchronised: the pipe is the synchronisation
    for (int i = 0; i < 2000; ++i)
    {
        pipe.Launch("push", [&values, i] { values.push_back(i); });
    }
    pipe.WaitIdle();
    std::vector<int> expected(2000);
    std::iota(expected.begin(), expected.end(), 0);
    EXPECT(values == expected);
}

TEST(TaskSystem_NestedWaitOnSingleWorkerDoesNotDeadlock)
{
    TaskSystem tasks(1);
    std::atomic<int> result{0};
    TaskHandle outer =
        tasks.Launch("outer",
                     [&]
                     {
                         TaskHandle inner = tasks.Launch("inner", [&] { result = 42; });
                         inner.Wait(); // the only worker is busy here; Wait() must execute 'inner' itself
                     });
    outer.Wait();
    EXPECT(result.load() == 42);
}

TEST(TaskSystem_ExceptionDoesNotBreakDependents)
{
    TaskSystem tasks(2);
    std::atomic<bool> ran{false};
    TaskHandle bad = tasks.Launch("throws", [] { throw std::runtime_error("boom"); });
    TaskHandle after = tasks.Launch("after", [&] { ran = true; }, {&bad, 1});
    after.Wait();
    EXPECT(ran.load());
}

namespace
{

// Blocks a worker until released (deterministic: no sleeps decide the outcome).
struct Gate
{
    std::atomic<bool> open{false};
    std::atomic<int> waiting{0};
    void Block()
    {
        waiting.fetch_add(1);
        while (!open.load())
        {
            std::this_thread::yield();
        }
    }
    void WaitForBlocked(int count) const
    {
        while (waiting.load() < count)
        {
            std::this_thread::yield();
        }
    }
};

} // namespace

TEST(TaskSystem_WaitRunsAQueuedTaskItself)
{
    // The only worker is busy: Wait() must run the awaited task on the waiting thread (retraction).
    TaskSystem tasks(1);
    Gate gate;
    TaskHandle busy = tasks.Launch("busy", [&] { gate.Block(); });
    gate.WaitForBlocked(1);
    std::thread::id ranOn;
    TaskHandle task = tasks.Launch("retracted", [&] { ranOn = std::this_thread::get_id(); });
    task.Wait();
    EXPECT(ranOn == std::this_thread::get_id());
    EXPECT(tasks.GetStats().retracted >= 1);
    gate.open = true;
    busy.Wait();
}

TEST(TaskSystem_WaitsNestedOnEveryWorkerStayLive)
{
    // Both workers wait inside a task for work that is only launched afterwards from outside: a waiting
    // worker must stay wakeable, or nobody would run the inner tasks.
    TaskSystem tasks(TaskSystemDesc{.workers = 2, .foregroundWorkers = 2});
    TaskEvent gate(tasks, "gate");
    std::atomic<int> innerRan{0};
    std::atomic<int> started{0};
    std::vector<TaskHandle> outers;
    for (int i = 0; i < 2; ++i)
    {
        outers.push_back(tasks.Launch("outer",
                                      [&]
                                      {
                                          started.fetch_add(1);
                                          const TaskHandle& g = gate;
                                          TaskHandle inner =
                                              tasks.Launch("inner", [&] { innerRan.fetch_add(1); }, {&g, 1});
                                          inner.Wait();
                                      }));
    }
    while (started.load() < 2)
    {
        std::this_thread::yield();
    }
    // Work for the waiting workers that nobody waits for: it must still run.
    std::atomic<bool> extraRan{false};
    TaskHandle extra = tasks.Launch("extra", [&] { extraRan = true; });
    while (!extra.IsCompleted())
    {
        std::this_thread::yield(); // not Wait(): only the (waiting) workers may run it
    }
    EXPECT(extraRan.load());
    gate.Trigger();
    TaskHandle::WaitAll(outers);
    EXPECT(innerRan.load() == 2);
}

TEST(TaskSystem_BackgroundTasksNeverRunOnForegroundWorkers)
{
    TaskSystem tasks(TaskSystemDesc{.workers = 4, .foregroundWorkers = 2});
    EXPECT(tasks.GetForegroundWorkerCount() == 2);
    std::atomic<int> onForeground{0};
    std::atomic<int> onCaller{0};
    std::vector<TaskHandle> handles;
    for (int i = 0; i < 400; ++i)
    {
        handles.push_back(tasks.Launch(
            "background",
            [&]
            {
                const u32 worker = tasks.GetCurrentWorker();
                if (worker == ~0u)
                {
                    onCaller.fetch_add(1);
                }
                else if (worker < tasks.GetForegroundWorkerCount())
                {
                    onForeground.fetch_add(1);
                }
            },
            {}, TaskPriority::Background));
    }
    // Waiting from outside on Background work may run the awaited task here (retraction), never on
    // a foreground worker.
    TaskHandle::WaitAll(handles);
    EXPECT(onForeground.load() == 0);
    (void)onCaller;
}

TEST(TaskSystem_FrameThreadWaitingForHighWorkSkipsBackgroundWork)
{
    // The thread that is not a worker helps only with work at least as urgent as what it waits for.
    TaskSystem tasks(TaskSystemDesc{.workers = 2, .foregroundWorkers = 1});
    Gate gate;
    const std::thread::id self = std::this_thread::get_id();
    std::atomic<int> backgroundHere{0};
    TaskHandle blocker = tasks.Launch("blocker", [&] { gate.Block(); }, {}, TaskPriority::Background);
    gate.WaitForBlocked(1); // the background worker is now busy
    std::vector<TaskHandle> background;
    for (int i = 0; i < 64; ++i)
    {
        background.push_back(tasks.Launch(
            "background", [&] { backgroundHere.fetch_add(std::this_thread::get_id() == self ? 1 : 0); }, {},
            TaskPriority::Background));
    }
    std::atomic<int> high{0};
    std::vector<TaskHandle> urgent;
    for (int i = 0; i < 64; ++i)
    {
        urgent.push_back(tasks.Launch("high", [&] { high.fetch_add(1); }, {}, TaskPriority::High));
    }
    TaskHandle::WaitAll(urgent);
    EXPECT(high.load() == 64);
    EXPECT(backgroundHere.load() == 0);
    gate.open = true;
    // Polled, not waited for: waiting for Background work would rightly help with Background work.
    for (const TaskHandle& h : background)
    {
        while (!h.IsCompleted())
        {
            std::this_thread::yield();
        }
    }
    EXPECT(backgroundHere.load() == 0);
    blocker.Wait();
}

// What a thread does for others while it waits is told apart from the wait itself, and once where waits nest.
TEST(TaskSystem_TellsHowLongAThreadHelped)
{
    using Clock = std::chrono::steady_clock;
    const auto rest = [] { std::this_thread::sleep_for(std::chrono::milliseconds(60)); };
    TaskSystem tasks(1);
    // Runs on the worker, sends `errand` and ends once the thread that waits for it has taken that up.
    const auto sendAndWait = [&](auto errand)
    {
        std::atomic<bool> sent{false}, taken{false};
        const auto send = [&]
        {
            tasks.Launch("Errand", [&] { taken = true, errand(); });
            sent = true;
            while (!taken)
            {
                std::this_thread::yield();
            }
        };
        const TaskHandle awaited = tasks.Launch("Awaited", send);
        // Not before the errand is there: a thread that finds nothing to help with sleeps until what it waits for is
        // done, and that waits here for the errand to be taken.
        while (!sent)
        {
            std::this_thread::yield();
        }
        awaited.Wait();
    };
    const auto helped = [&](auto work)
    {
        const u64 before = TaskSystem::GetHelpedNs();
        const auto begin = Clock::now();
        work();
        const double all = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        return std::pair(double(TaskSystem::GetHelpedNs() - before) * 1e-6, all);
    };
    const auto [once, onceAll] = helped([&] { sendAndWait(rest); });
    EXPECT(once >= 55.0 && once <= onceAll);
    const auto [nested, nestedAll] = helped([&] { sendAndWait([&] { sendAndWait(rest); }); });
    EXPECT(nested >= 55.0 && nested <= nestedAll);
    const auto [own, ownAll] = helped([&] { tasks.ParallelFor(2, [&](u32) { rest(); }); });
    EXPECT(own < 30.0 && ownAll >= 55.0);
    // A prerequisite is another task, the one that is waited for is not, though it follows at once on this thread.
    std::atomic<bool> blocked{false}, done{false};
    const TaskHandle block = tasks.Launch("Block",
                                          [&]
                                          {
                                              blocked = true;
                                              while (!done)
                                              {
                                                  std::this_thread::yield();
                                              }
                                          });
    while (!blocked)
    {
        std::this_thread::yield();
    }
    const auto [chained, chainedAll] = helped(
        [&]
        {
            const TaskHandle first = tasks.Launch("First", rest);
            tasks.Launch("Second", rest, {&first, 1}).Wait();
        });
    done = true;
    block.Wait();
    EXPECT(chained >= 55.0 && chained + 55.0 <= chainedAll);
}

TEST(TaskSystem_ParallelForWithContextGivesEachThreadItsOwn)
{
    TaskSystem tasks(4);
    struct Context
    {
        u64 sum = 0;
        u32 items = 0;
        std::atomic<int> users{0};
        bool overlapped = false;
        Context() = default;
        Context(Context&&) noexcept {}
    };
    std::vector<Context> contexts;
    const u32 count = 100000;
    tasks.ParallelForWithContext(
        count, contexts,
        [](Context& c, u32 i)
        {
            if (c.users.fetch_add(1) != 0)
            {
                c.overlapped = true;
            }
            c.sum += i;
            ++c.items;
            c.users.fetch_sub(1);
        },
        0);
    EXPECT(!contexts.empty() && contexts.size() <= tasks.GetMaxParallelism());
    u64 sum = 0;
    u32 items = 0;
    bool overlapped = false;
    for (const Context& c : contexts)
    {
        sum += c.sum;
        items += c.items;
        overlapped = overlapped || c.overlapped;
    }
    EXPECT(items == count);
    EXPECT(sum == u64(count) * (count - 1) / 2);
    EXPECT(!overlapped);
}

TEST(TaskSystem_ParallelForNestedInTasks)
{
    TaskSystem tasks(3);
    std::atomic<u64> total{0};
    std::vector<TaskHandle> outer;
    for (u32 t = 0; t < 8; ++t)
    {
        outer.push_back(tasks.Launch("outer", [&] { tasks.ParallelFor(1000, [&](u32 i) { total.fetch_add(i); }, 7); }));
    }
    TaskHandle::WaitAll(outer);
    EXPECT(total.load() == 8ull * 999 * 1000 / 2);
}

TEST(TaskSystem_PipeSerialisesConcurrentProducers)
{
    TaskSystem tasks(4);
    Pipe pipe(tasks, "Shared");
    std::atomic<int> inside{0};
    std::atomic<bool> overlapped{false};
    std::atomic<bool> outsideContext{false};
    std::vector<std::vector<int>> seen(4); // per producer, in execution order (pipe tasks only)
    std::vector<std::thread> producers;
    for (int p = 0; p < 4; ++p)
    {
        producers.emplace_back(
            [&, p]
            {
                for (int i = 0; i < 500; ++i)
                {
                    pipe.Launch("item",
                                [&, p, i]
                                {
                                    if (inside.fetch_add(1) != 0)
                                    {
                                        overlapped = true;
                                    }
                                    outsideContext = outsideContext || !pipe.IsInContext();
                                    seen[size_t(p)].push_back(i);
                                    inside.fetch_sub(1);
                                });
                }
            });
    }
    for (std::thread& t : producers)
    {
        t.join();
    }
    pipe.WaitIdle();
    EXPECT(!overlapped.load());
    EXPECT(!outsideContext.load());
    EXPECT(!pipe.IsInContext());
    bool ordered = true;
    for (const std::vector<int>& values : seen)
    {
        ordered = ordered && values.size() == 500;
        for (size_t i = 0; ordered && i < values.size(); ++i)
        {
            ordered = values[i] == int(i); // each producer's tasks run in its launch order
        }
    }
    EXPECT(ordered);
}

TEST(TaskSystem_PipeTaskWaitsForItsPrerequisites)
{
    TaskSystem tasks(2);
    Pipe pipe(tasks, "Ordered");
    TaskEvent gate(tasks, "gate");
    std::vector<int> order;
    const TaskHandle& g = gate;
    pipe.Launch("first", [&] { order.push_back(1); }, {&g, 1});
    TaskHandle second = pipe.Launch("second", [&] { order.push_back(2); });
    EXPECT(!second.IsCompleted() || order.size() == 2);
    gate.Trigger();
    second.Wait();
    EXPECT((order == std::vector<int>{1, 2}));
}

TEST(TaskSystem_EventGatesItsSubsequents)
{
    TaskSystem tasks(2);
    TaskEvent event(tasks, "event");
    std::atomic<bool> ran{false};
    const TaskHandle& e = event;
    TaskHandle after = tasks.Launch("after", [&] { ran = true; }, {&e, 1});
    for (int i = 0; i < 1000; ++i)
    {
        std::this_thread::yield();
    }
    EXPECT(!ran.load() && !after.IsCompleted());
    event.Trigger();
    after.Wait();
    EXPECT(ran.load() && event.GetHandle().IsCompleted());
}

TEST(TaskSystem_WhenAllOfNothingAndOfCompletedTasks)
{
    TaskSystem tasks(2);
    EXPECT(tasks.WhenAll({}).IsCompleted());
    TaskHandle a = tasks.Launch("a", [] {});
    a.Wait();
    TaskHandle join = tasks.WhenAll({&a, 1});
    EXPECT(join.IsCompleted()); // a join never occupies a worker: completes in place
}

TEST(TaskSystem_LargeCallablesAndCapturesAreReleased)
{
    TaskSystem tasks(2);
    auto token = std::make_shared<int>(7);
    std::array<u64, 32> payload{}; // larger than the inline storage
    payload[31] = 5;
    std::atomic<u64> seen{0};
    TaskHandle task = tasks.Launch("large", [token, payload, &seen] { seen = payload[31] + u64(*token); });
    task.Wait();
    EXPECT(seen.load() == 12);
    EXPECT(token.use_count() == 1); // the callable was destroyed when the task finished, not with the handle
}

TEST(TaskSystem_StressRandomGraphsFromManyThreads)
{
    TaskSystem tasks(TaskSystemDesc{.workers = 4, .foregroundWorkers = 1});
    constexpr int kProducers = 4;
    constexpr int kTasks = 600;
    std::atomic<bool> orderViolated{false};
    std::vector<std::thread> producers;
    std::atomic<int> totalRuns{0};
    for (int p = 0; p < kProducers; ++p)
    {
        producers.emplace_back(
            [&, p]
            {
                std::vector<TaskHandle> handles;
                std::vector<std::unique_ptr<std::atomic<int>>> runs;
                u32 random = 12345u + u32(p) * 7919u;
                auto next = [&]
                {
                    random = random * 1664525u + 1013904223u;
                    return random >> 8;
                };
                for (int i = 0; i < kTasks; ++i)
                {
                    runs.push_back(std::make_unique<std::atomic<int>>(0));
                    std::vector<TaskHandle> prerequisites;
                    std::vector<std::atomic<int>*> prerequisiteRuns;
                    const u32 count = i == 0 ? 0 : next() % 4;
                    for (u32 k = 0; k < count; ++k)
                    {
                        const u32 j = next() % u32(i);
                        prerequisites.push_back(handles[j]);
                        prerequisiteRuns.push_back(runs[j].get());
                    }
                    std::atomic<int>* self = runs.back().get();
                    const TaskPriority priority = TaskPriority(next() % 3);
                    handles.push_back(tasks.Launch(
                        "node",
                        [self, prerequisiteRuns, &orderViolated, &totalRuns]
                        {
                            for (std::atomic<int>* r : prerequisiteRuns)
                            {
                                if (r->load() != 1)
                                {
                                    orderViolated = true;
                                }
                            }
                            self->fetch_add(1);
                            totalRuns.fetch_add(1);
                        },
                        prerequisites, priority));
                    if (next() % 16 == 0)
                    {
                        handles[next() % handles.size()].Wait();
                    }
                }
                TaskHandle::WaitAll(handles);
                for (const auto& r : runs)
                {
                    if (r->load() != 1)
                    {
                        orderViolated = true; // ran twice or never
                    }
                }
            });
    }
    for (std::thread& t : producers)
    {
        t.join();
    }
    EXPECT(!orderViolated.load());
    EXPECT(totalRuns.load() == kProducers * kTasks);
}

TEST(TaskSystem_DestructorRunsEverythingQueued)
{
    std::atomic<int> ran{0};
    {
        TaskSystem tasks(2);
        for (int i = 0; i < 1000; ++i)
        {
            tasks.Launch("fire-and-forget", [&] { ran.fetch_add(1); }, {}, TaskPriority(i % 3));
        }
    }
    EXPECT(ran.load() == 1000);
}

TEST(TaskSystem_InboxRunsPostsOnThePumpingThreadInOrder)
{
    TaskInbox inbox;
    const std::thread::id self = std::this_thread::get_id();
    std::vector<std::vector<int>> seen(3);
    std::atomic<bool> elsewhere{false};
    std::vector<std::thread> producers;
    for (int p = 0; p < 3; ++p)
    {
        producers.emplace_back(
            [&, p]
            {
                for (int i = 0; i < 200; ++i)
                {
                    inbox.Post(
                        [&, p, i]
                        {
                            elsewhere = elsewhere || std::this_thread::get_id() != self;
                            seen[size_t(p)].push_back(i);
                        });
                }
            });
    }
    u32 ran = 0;
    for (std::thread& t : producers)
    {
        t.join();
    }
    ran += inbox.Pump();
    EXPECT(ran == 600 && inbox.IsEmpty());
    EXPECT(!elsewhere.load());
    bool ordered = true;
    for (const std::vector<int>& values : seen)
    {
        for (size_t i = 0; i < values.size(); ++i)
        {
            ordered = ordered && values[i] == int(i);
        }
        ordered = ordered && values.size() == 200;
    }
    EXPECT(ordered);
}

TEST(TaskSystem_CurrentIsTheWorkersSystem)
{
    TaskSystem tasks(2);
    TaskSystem* seen = nullptr;
    tasks.Launch("current", [&] { seen = &TaskSystem::Current(); }).Wait();
    // Run by a worker or retracted by this thread (then Current() is the global system).
    EXPECT(seen == &tasks || seen == &TaskSystem::Global());
    EXPECT(&TaskSystem::Current() == &TaskSystem::Global());
}
