#include "TestFramework.h"

#include "../apps/aircli/CaptureWarmup.h"

TEST(CaptureWarmup_WaitsForDelayedFeedback)
{
    air::cli::CaptureWarmup warmup(2);
    // The transient idle gap from the coast reproduction is shorter than the feedback window.
    warmup.Observe(true, 1);
    warmup.Observe(false, 1);
    warmup.Observe(false, 1);
    EXPECT(!warmup.IsSettled());
    warmup.Observe(true, 1); // a delayed request starts a second load
    warmup.Observe(false, 2);
    EXPECT(warmup.GetStableFrames() == 0);
    for (int frame = 0; frame < 4; ++frame)
    {
        EXPECT(!warmup.IsSettled());
        warmup.Observe(false, 2);
    }
    EXPECT(warmup.IsSettled());
    EXPECT(warmup.GetRequiredStableFrames() == 4);
}

TEST(CaptureWarmup_GeometryChangeRestartsWindow)
{
    air::cli::CaptureWarmup warmup(3);
    for (int frame = 0; frame < 4; ++frame)
    {
        warmup.Observe(false, 7);
    }
    EXPECT(!warmup.IsSettled());
    warmup.Observe(false, 8); // residency changes even without a pending load
    EXPECT(warmup.GetStableFrames() == 0);
    for (int frame = 0; frame < 5; ++frame)
    {
        EXPECT(!warmup.IsSettled());
        warmup.Observe(false, 8);
    }
    EXPECT(warmup.IsSettled());
    warmup.Observe(true, 8);
    EXPECT(!warmup.IsSettled());
}

TEST(CaptureWarmup_RespectsMinimumAndUnsettledLimit)
{
    air::cli::CaptureWarmup warmup(1, 12);
    for (int frame = 0; frame < 11; ++frame)
    {
        warmup.Observe(false, 1);
        EXPECT(!warmup.IsSettled());
    }
    warmup.Observe(false, 1);
    EXPECT(warmup.IsSettled());
    // A caller that stops at its maximum must not report a truncated warm-up as settled.
    air::cli::CaptureWarmup truncated(2);
    truncated.Observe(false, 1);
    EXPECT(!truncated.IsSettled());
}
