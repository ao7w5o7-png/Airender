#pragma once

#include "air/core/Types.h"

namespace air::cli
{

// Streaming can look idle while a traversal's requests are still in the GPU feedback ring.
// Require an unchanged resident geometry version through a complete feedback window.
class CaptureWarmup
{
public:
    explicit CaptureWarmup(u32 framesInFlight, u32 minimumFrames = 4)
        : mRequiredStableFrames(framesInFlight + 2), mMinimumFrames(minimumFrames)
    {
    }

    void Observe(bool streaming, u64 geometryVersion)
    {
        ++mFrames;
        if (streaming || (mFrames > 1 && geometryVersion != mGeometryVersion))
        {
            mStableFrames = 0;
        }
        else
        {
            ++mStableFrames;
        }
        mGeometryVersion = geometryVersion;
    }

    bool IsSettled() const { return mFrames >= mMinimumFrames && mStableFrames >= mRequiredStableFrames; }
    u32 GetStableFrames() const { return mStableFrames; }
    u32 GetRequiredStableFrames() const { return mRequiredStableFrames; }

private:
    u32 mRequiredStableFrames;
    u32 mMinimumFrames;
    u32 mFrames = 0;
    u32 mStableFrames = 0;
    u64 mGeometryVersion = 0;
};

} // namespace air::cli
