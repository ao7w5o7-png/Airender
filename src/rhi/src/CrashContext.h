#pragma once

// The account of its recent work a device keeps for GPU crash diagnostics (Device::SetCrashContext,
// Device::DescribeCrashContext, docs/architecture.md §9.3): per queue the last fence value it signalled
// and the last one it saw completed, per submission the passes in it (its command lists' outermost
// events) and the waits queued before it, and the application's own values. A crash dump carries it as
// JSON; after a device loss the log names the passes still in flight. Shared by the backends.
// Thread-safe; it never calls into a graphics API, so a crash dump callback may read it at any time.
//
// Memory: submissions live in a fixed ring whose lists keep their memory from submission to
// submission, and every pass name is stored once (frames repeat their passes): a steady frame records
// its submissions without allocating.

#include "air/core/Json.h"
#include "air/rhi/RHITypes.h"

#include <array>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace air::rhi
{

class CrashContext
{
public:
    // Submissions kept, the oldest dropped first: a few frames of work on every queue.
    static constexpr size_t kMaxSubmissions = 64;
    // A crash dump takes at most 2 MiB of application data; Serialize() stays below this.
    static constexpr size_t kMaxBytes = 1u << 20;

    // Replaces the application's value of `key` ("context" in the JSON).
    void Set(const std::string& key, json::Value value);
    // A GPU wait queued on `waiter` for `signaler`'s fence: it belongs to waiter's next submission.
    void RecordWait(QueueType waiter, QueueType signaler, u64 value);
    // A submission that signals `fence` on `queue`, made during device frame `frame`, with the passes in it
    // (copied: the views need not outlive the call).
    void RecordSubmission(QueueType queue, u64 fence, u64 frame, std::span<const std::string_view> passes);
    // The GPU has completed `queue`'s fence up to `value` (the last value the device read).
    void RecordCompleted(QueueType queue, u64 value);

    // {"format", "context", "queues": {name: {submitted, completed}}, "submissions": [oldest first:
    // {queue, fence, frame, completed, waits: [{queue, fence}], passes: [...]}]}. A submission is
    // "completed" when the device saw its fence reached; at a crash the first one that is not is the
    // earliest work the GPU may have been running.
    json::Value Describe() const;
    // Describe() as compact text, below kMaxBytes (without the oldest submissions if need be).
    std::string Serialize() const;
    // One line per queue with unfinished submissions: their fences and passes, for the log.
    std::vector<std::string> DescribeInFlight() const;

private:
    struct Wait
    {
        QueueType queue = QueueType::Graphics;
        u64 value = 0;
    };
    struct Submission
    {
        QueueType queue = QueueType::Graphics;
        u64 fence = 0;
        u64 frame = 0;
        std::vector<const std::string*> passes; // in mNames
        std::vector<Wait> waits;
    };
    struct NameHash
    {
        using is_transparent = void;
        size_t operator()(std::string_view name) const { return std::hash<std::string_view>{}(name); }
    };

    json::Value DescribeLocked(size_t firstSubmission) const;
    // The i-th kept submission, oldest first.
    const Submission& At(size_t i) const { return mRing[(mFirst + i) % kMaxSubmissions]; }
    const std::string* Intern(std::string_view name);

    mutable std::mutex mMutex;
    json::Value mValues = json::Value::MakeObject();
    std::array<Submission, kMaxSubmissions> mRing; // kept submissions: mCount from mFirst on
    size_t mFirst = 0;
    size_t mCount = 0;
    std::unordered_set<std::string, NameHash, std::equal_to<>> mNames; // every pass name seen, once
    std::vector<Wait> mPendingWaits[size_t(QueueType::Count)];
    u64 mSubmitted[size_t(QueueType::Count)] = {};
    u64 mCompleted[size_t(QueueType::Count)] = {};
};

} // namespace air::rhi
