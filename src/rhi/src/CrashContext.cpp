#include "CrashContext.h"

#include <algorithm>
#include <format>
#include <utility>

namespace air::rhi
{

void CrashContext::Set(const std::string& key, json::Value value)
{
    std::lock_guard lock(mMutex);
    mValues[key] = std::move(value);
}

void CrashContext::RecordWait(QueueType waiter, QueueType signaler, u64 value)
{
    std::lock_guard lock(mMutex);
    mPendingWaits[size_t(waiter)].push_back({signaler, value});
}

const std::string* CrashContext::Intern(std::string_view name)
{
    auto it = mNames.find(name);
    if (it == mNames.end())
    {
        it = mNames.emplace(name).first; // node based: the string never moves
    }
    return &*it;
}

void CrashContext::RecordSubmission(QueueType queue, u64 fence, u64 frame, std::span<const std::string_view> passes)
{
    std::lock_guard lock(mMutex);
    // The ring's next slot, or its oldest submission when full: its lists keep their memory.
    size_t slot = 0;
    if (mCount < kMaxSubmissions)
    {
        slot = (mFirst + mCount++) % kMaxSubmissions;
    }
    else
    {
        slot = mFirst;
        mFirst = (mFirst + 1) % kMaxSubmissions;
    }
    Submission& submission = mRing[slot];
    submission.queue = queue;
    submission.fence = fence;
    submission.frame = frame;
    submission.passes.clear();
    for (const std::string_view pass : passes)
    {
        submission.passes.push_back(Intern(pass));
    }
    std::swap(submission.waits, mPendingWaits[size_t(queue)]);
    mPendingWaits[size_t(queue)].clear();
    mSubmitted[size_t(queue)] = std::max(mSubmitted[size_t(queue)], fence);
}

void CrashContext::RecordCompleted(QueueType queue, u64 value)
{
    std::lock_guard lock(mMutex);
    // A removed D3D12 device reports every fence as complete (UINT64_MAX): that says nothing about the GPU.
    if (value != ~0ull)
    {
        mCompleted[size_t(queue)] = std::max(mCompleted[size_t(queue)], value);
    }
}

json::Value CrashContext::DescribeLocked(size_t firstSubmission) const
{
    json::Value out = json::Value::MakeObject();
    out["format"] = "airender-crash-context-1";
    out["context"] = mValues;
    json::Value& queues = out["queues"];
    queues = json::Value::MakeObject();
    for (size_t q = 0; q < size_t(QueueType::Count); ++q)
    {
        json::Value& queue = queues[ToString(QueueType(q))];
        queue["submitted"] = mSubmitted[q];
        queue["completed"] = mCompleted[q];
    }
    json::Value& submissions = out["submissions"];
    submissions = json::Value::MakeArray();
    for (size_t i = firstSubmission; i < mCount; ++i)
    {
        const Submission& s = At(i);
        json::Value item = json::Value::MakeObject();
        item["queue"] = ToString(s.queue);
        item["fence"] = s.fence;
        item["frame"] = s.frame;
        item["completed"] = s.fence <= mCompleted[size_t(s.queue)];
        json::Value& waits = item["waits"];
        waits = json::Value::MakeArray();
        for (const Wait& wait : s.waits)
        {
            json::Value w = json::Value::MakeObject();
            w["queue"] = ToString(wait.queue);
            w["fence"] = wait.value;
            waits.Push(std::move(w));
        }
        json::Value& passes = item["passes"];
        passes = json::Value::MakeArray();
        for (const std::string* pass : s.passes)
        {
            passes.Push(*pass);
        }
        submissions.Push(std::move(item));
    }
    return out;
}

json::Value CrashContext::Describe() const
{
    std::lock_guard lock(mMutex);
    return DescribeLocked(0);
}

std::string CrashContext::Serialize() const
{
    std::lock_guard lock(mMutex);
    std::string text;
    for (size_t first = 0; first <= mCount; first += std::max<size_t>(1, mCount / 8))
    {
        text = DescribeLocked(first).Dump(0);
        if (text.size() <= kMaxBytes)
        {
            return text;
        }
    }
    // Even without submissions the application's values are too large: keep the queues only.
    json::Value out = DescribeLocked(mCount);
    out["context"] = "(omitted: larger than the crash dump allows)";
    return out.Dump(0);
}

std::vector<std::string> CrashContext::DescribeInFlight() const
{
    std::lock_guard lock(mMutex);
    std::vector<std::string> lines;
    for (size_t q = 0; q < size_t(QueueType::Count); ++q)
    {
        std::string passes;
        u64 first = 0;
        u64 last = 0;
        size_t count = 0;
        for (size_t i = 0; i < mCount; ++i)
        {
            const Submission& s = At(i);
            if (size_t(s.queue) != q || s.fence <= mCompleted[q])
            {
                continue;
            }
            first = first == 0 ? s.fence : first;
            last = s.fence;
            for (const std::string* pass : s.passes)
            {
                if (count++ < 24)
                {
                    passes += passes.empty() ? *pass : ", " + *pass;
                }
            }
        }
        if (first == 0)
        {
            continue;
        }
        if (count > 24)
        {
            passes += std::format(", ... ({} passes)", count);
        }
        lines.push_back(std::format("{} queue: fences {}..{} not seen completed (completed {}): {}",
                                    ToString(QueueType(q)), first, last, mCompleted[q],
                                    passes.empty() ? "no passes" : passes));
    }
    return lines;
}

} // namespace air::rhi
