#pragma once

#include "Library.h"

#include "air/core/TaskSystem.h"

#include <Jolt/Core/JobSystemWithBarrier.h>
#include <Jolt/Physics/PhysicsSettings.h>

#include <algorithm>
#include <array>
#include <atomic>

namespace air::physics::detail
{
// A physics update owns one barrier. The caller helps Jolt run jobs on that
// barrier. The engine's workers can steal the same jobs, which Execute claims
// atomically. Each queued wrapper owns a reference even if the caller wins.
class TaskJobs final : public JPH::JobSystemWithBarrier
{
public:
    explicit TaskJobs(TaskSystem& tasks) : JobSystemWithBarrier(JPH::cMaxPhysicsBarriers), mTasks(tasks) {}

    int GetMaxConcurrency() const override { return int(std::min(mTasks.GetWorkerCount() + 1, 8u)); }

    JobHandle CreateJob(const char* name, JPH::ColorArg color, const JobFunction& fn, u32 dependencies) override
    {
        Job* job = new Job(name, color, this, fn, dependencies);
        JobHandle handle(job);
        if (dependencies == 0)
            QueueJob(job);
        return handle;
    }

    void CreateJobs(const char* name, JPH::ColorArg color, const JobFunction& fn, JobHandle* handles, u32 count,
                    u32 dependencies) override
    {
        for (u32 i = 0; i < count; ++i)
            handles[i] = CreateJob(name, color, fn, dependencies);
    }

    void WaitForJobs(Barrier* barrier) override
    {
        JobSystemWithBarrier::WaitForJobs(barrier);
        // Even a job executed by the caller may have a pending engine wrapper.
        // Join all wrappers before the next substep can reuse the job slots.
        const auto count = std::min(size_t(mCount.exchange(0)), mPending.size());
        TaskHandle::WaitAll({mPending.data(), count});
    }

private:
    void FreeJob(Job* job) override { delete job; }

    void QueueJob(Job* job) override
    {
        const u32 index = mCount.fetch_add(1);
        if (index >= mPending.size())
        {
            job->Execute();
            return;
        }
        job->AddRef();
        mPending[index] = mTasks.Launch(
            "Physics",
            [this, job]
            {
                // Helpers outside this scheduler have no contact collection slot.
                // Leave their work for the stepping thread's barrier.
                if (mTasks.GetCurrentWorker() != ~0u)
                    job->Execute();
                job->Release();
            },
            {}, TaskPriority::High);
    }

    void QueueJobs(Job** jobs, JPH::uint count) override
    {
        for (JPH::uint i = 0; i < count; ++i)
            QueueJob(jobs[i]);
    }

    TaskSystem& mTasks;
    std::atomic<u32> mCount{0};
    std::array<TaskHandle, JPH::cMaxPhysicsJobs> mPending;
};
} // namespace air::physics::detail
