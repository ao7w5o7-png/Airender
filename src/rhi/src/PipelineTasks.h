#pragma once

// Pipelines that tasks create (ComputePipelineDesc::async), for every backend. The driver compiles a large kernel for
// the better part of a minute, so a frame's pipelines are created side by side, and whoever needs one takes part:
// where nobody has begun it creates the pipeline itself, else it sleeps until the thread that has is done.
//
// Nobody waits for a thread that waits: a creation waits for the driver alone, and while it sleeps, who needs a
// pipeline runs no other task (as TaskHandle::Wait does): that could wait for the command list half recorded beneath
// it.

#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/core/TaskSystem.h"
#include "air/core/Types.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace air::rhi
{

// One creation, run once by whoever comes first. Every member function may be called from any thread.
class PipelineWork
{
public:
    explicit PipelineWork(std::string_view name) : mName(name) {}
    virtual ~PipelineWork() = default;
    PipelineWork(const PipelineWork&) = delete;
    PipelineWork& operator=(const PipelineWork&) = delete;

    // Creates the pipeline here, unless somebody has begun.
    void Run()
    {
        if (!Claim())
        {
            return;
        }
        bool created = false;
        try
        {
            AIR_PROFILE_SCOPE(mName);
            created = Create();
        }
        catch (const std::exception& e)
        {
            AIR_LOG(Error, "RHI", "pipeline '{}': {}", mName, e.what());
        }
        Finish(created ? kCreated : kRefused);
    }
    void Wait()
    {
        Run();
        if (mState.load(std::memory_order_acquire) == kRunning)
        {
            AIR_PROFILE_SCOPE("RHI.WaitForPipeline");
            do
            {
                mState.wait(kRunning, std::memory_order_acquire);
            } while (mState.load(std::memory_order_acquire) == kRunning);
        }
    }
    // Not to be created any more, where nobody has begun: the device goes, or its handle has.
    void Drop()
    {
        if (Claim())
        {
            Finish(kRefused);
        }
    }
    bool IsDone() const { return mState.load(std::memory_order_acquire) >= kCreated; }
    // False while it is being created.
    bool IsRefused() const { return mState.load(std::memory_order_acquire) == kRefused; }

protected:
    // Whether the driver took it (and says in the log why not).
    virtual bool Create() = 0;
    virtual void Release() = 0; // what only Create() used

private:
    static constexpr u32 kQueued = 0, kRunning = 1, kCreated = 2, kRefused = 3;

    bool Claim()
    {
        u32 queued = kQueued;
        return mState.compare_exchange_strong(queued, kRunning, std::memory_order_acq_rel);
    }
    void Finish(u32 state)
    {
        Release();
        mState.store(state, std::memory_order_release);
        mState.notify_all();
    }

    std::string mName;
    std::atomic<u32> mState{kQueued};
};

// `State`: the backend's pipeline.
template <typename State> class PipelineCreation final : public PipelineWork
{
public:
    // `create` returns a state that is false where the driver refused it.
    PipelineCreation(std::string_view name, std::function<State()> create)
        : PipelineWork(name), mCreate(std::move(create))
    {
    }
    // The pipeline, created or waited for; one load where it is there (every command list that binds it asks).
    const State& Get()
    {
        if (!IsDone())
        {
            Wait();
        }
        return mValue;
    }

private:
    bool Create() override
    {
        mValue = mCreate();
        return bool(mValue);
    }
    void Release() override { mCreate = nullptr; }

    std::function<State()> mCreate;
    State mValue{};
};

// A device's creations. Every member function may be called from any thread.
class PipelineTasks
{
public:
    // Has a task create it, or whoever needs it before. What `create` uses of the device lasts until Drop() returns.
    template <typename State> void Launch(std::string_view name, const std::shared_ptr<PipelineCreation<State>>& work)
    {
        {
            std::lock_guard lock(mMutex);
            std::erase_if(mWork, [](const auto& other) { return other.expired(); });
            mWork.push_back(work);
        }
        TaskSystem::Current().Launch(std::format("Pipeline {}", name), [work] { work->Run(); });
    }
    // Waits for every creation launched before, and takes part in them.
    void Wait()
    {
        const std::vector<std::shared_ptr<PipelineWork>> work = List();
        std::ranges::for_each(work, [](const auto& creation) { creation->Run(); });
        std::ranges::for_each(work, [](const auto& creation) { creation->Wait(); });
    }
    // The device goes: drops what nobody has begun, and waits for the rest.
    void Drop()
    {
        const std::vector<std::shared_ptr<PipelineWork>> work = List();
        std::ranges::for_each(work, [](const auto& creation) { creation->Drop(); });
        std::ranges::for_each(work, [](const auto& creation) { creation->Wait(); });
    }
    u32 GetPending() const
    {
        std::lock_guard lock(mMutex);
        return u32(std::ranges::count_if(mWork,
                                         [](const auto& other)
                                         {
                                             const std::shared_ptr<PipelineWork> creation = other.lock();
                                             return creation && !creation->IsDone();
                                         }));
    }

private:
    std::vector<std::shared_ptr<PipelineWork>> List() const
    {
        std::vector<std::shared_ptr<PipelineWork>> work;
        std::lock_guard lock(mMutex);
        for (const std::weak_ptr<PipelineWork>& other : mWork)
        {
            if (std::shared_ptr<PipelineWork> creation = other.lock())
            {
                work.push_back(std::move(creation));
            }
        }
        return work;
    }

    mutable std::mutex mMutex; // guards mWork
    // Not its owner: a pipeline goes with its handle (a creation nobody has begun lives in its task until then).
    std::vector<std::weak_ptr<PipelineWork>> mWork;
};

} // namespace air::rhi
