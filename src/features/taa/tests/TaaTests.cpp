#include "TestHelpers.h"

#include "../shaders/TaaShared.h"

#include <cmath>

using namespace airtest;

// Behind the path tracer in real time TAA writes the output (from its history, which it copies), on
// accumulated frames it stands aside and FrameRunner's own passes fill the output. It first updates
// its fast history (TAA.Fast), whose neighbourhood the result's history is clipped to.
TEST(Taa_FiltersRealTimeFramesOnly)
{
    Headless h({"pathtracer", "taa", "tonemap"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    for (int frame = 0; frame < 3; ++frame)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(CountLines(result.commands, "BeginEvent 'TAA.Fast'") == 1);
        EXPECT(CountLines(result.commands, "BeginEvent 'TAA'") == 1);
        EXPECT(CountLines(result.commands, "BeginEvent 'TAA.Output'") == 1);
        // From the second frame on it reads its last result and fast history.
        const std::string slot = std::to_string((frame + 1) % 2);
        EXPECT((result.graphText.find("read  TAA.History[" + slot + "] as SRVCompute") != std::string::npos) ==
               (frame > 0));
        EXPECT((result.graphText.find("read  TAA.FastHistory[" + slot + "] as SRVCompute") != std::string::npos) ==
               (frame > 0));
        // The result reads this frame's fast history.
        const size_t taa = result.graphText.find("TAA (Compute)");
        EXPECT(taa != std::string::npos &&
               result.graphText.find("read  TAA.FastHistory[" + std::to_string(frame % 2) + "] as SRVCompute", taa) !=
                   std::string::npos);
        // Fast tests the old depth and stores its decision with this frame's depth. The second pass reads it.
        const std::string current = "TAA.Depth[" + std::to_string(frame % 2) + "]";
        EXPECT(result.graphText.find("read  PathTracer.ViewDepth as SRVCompute", result.graphText.find("TAA.Fast (")) <
               taa);
        EXPECT((result.graphText.find("read  TAA.Depth[" + slot + "] as SRVCompute") < taa) == (frame > 0));
        EXPECT(result.graphText.find("write " + current + " as UAVCompute") < taa);
        EXPECT(result.graphText.find("read  " + current + " as SRVCompute", taa) != std::string::npos);
    }
    EXPECT(h.runner->DescribeFeatures().Dump(0).find("\"filtered\":true") != std::string::npos);
    EXPECT(h.runner->DescribeFeatures().Dump(0).find("\"motionDepth\":true") != std::string::npos);
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "1"));
    const auto accumulated = h.Frame();
    EXPECT(accumulated.validationErrors.empty());
    EXPECT(CountLines(accumulated.commands, "BeginEvent 'TAA'") == 0);
}

// A still camera lets the history keep the mean of noisy frames (a wide box around the fast history);
// a moving one clips it to the frame's own samples, also where the motion vectors do not move (the sky
// behind smoke).
TEST(Taa_KnowsWhenTheCameraMoves)
{
    Headless h({"pathtracer", "taa", "tonemap"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    auto moved = [&] { return h.runner->DescribeFeatures().Dump(0).find("\"cameraMoved\":true") != std::string::npos; };
    EXPECT(h.Frame().validationErrors.empty());
    EXPECT(!moved()); // no history yet
    EXPECT(h.Frame().validationErrors.empty());
    EXPECT(!moved());
    h.camera.position.x += 0.01f;
    EXPECT(h.Frame().validationErrors.empty());
    EXPECT(moved());
    EXPECT(h.Frame().validationErrors.empty());
    EXPECT(!moved());
}

TEST(Taa_DepthHistoryRestartsAfterColourOnlyFrames)
{
    Headless h({"pathtracer", "taa", "tonemap"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.Frame().validationErrors.empty());
    EXPECT(h.runner->SetParameter("taa.depthReject", "false"));
    const auto fallback = h.Frame();
    EXPECT(fallback.validationErrors.empty());
    EXPECT(fallback.graphText.find("TAA.Depth[") == std::string::npos);
    EXPECT(CountLines(fallback.commands, "BeginEvent 'TAA'") == 1);

    EXPECT(h.runner->SetParameter("taa.depthReject", "true"));
    const auto restart = h.Frame();
    EXPECT(restart.validationErrors.empty());
    // TAA.Output still copies the freshly written result. Neither shader should sample the old slot.
    EXPECT(restart.graphText.find("write TAA.History[0] as UAVCompute") != std::string::npos);
    EXPECT(restart.graphText.find("read  TAA.History[0] as CopySrc") != std::string::npos);
    EXPECT(restart.graphText.find("read  TAA.History[1]") == std::string::npos);
    EXPECT(restart.graphText.find("read  TAA.FastHistory[1]") == std::string::npos);
    EXPECT(restart.graphText.find("read  TAA.Depth[1]") == std::string::npos);
    EXPECT(restart.graphText.find("write TAA.Depth[0]") != std::string::npos);
    const auto next = h.Frame();
    EXPECT(next.validationErrors.empty());
    EXPECT(next.graphText.find("read  TAA.Depth[0] as SRVCompute") != std::string::npos);
    EXPECT(next.graphText.find("read  TAA.FastHistory[0] as SRVCompute") != std::string::npos);
    EXPECT(next.graphText.find("read  TAA.History[0] as SRVCompute") != std::string::npos);
}

// A rail at 10 m has uncovered water at 18 m. The colour history can still pass a variance clip on noisy
// water. Check the shader's decision on the four actual depth taps, including partial rail coverage.
TEST(Taa_DropsOccludedColourAndKeepsUnobstructedWater)
{
    using namespace air::taa::gpu;
    const float4 axis(0.0f, 0.0f, 1.0f, 0.6f);
    const float2 water = HistoryDepthRange(18.0f, float2(0.0f), axis);
    EXPECT(!HistoryVisible(float4(10.0f), float2(0.5f), water));
    EXPECT(!HistoryVisible(float4(10.0f, 18.0f, 18.0f, 18.0f), float2(0.5f), water));
    EXPECT(HistoryVisible(float4(10.0f, 18.0f, 18.0f, 18.0f), float2(0.0f), water));
    EXPECT(HistoryVisible(float4(18.5f, 19.1f, 18.3f, 17.7f), float2(0.5f), water));
    EXPECT(HistoryVisible(float4(-18.0f), float2(0.5f), water)); // last frame was the first after disocclusion
    EXPECT(!HistoryVisible(float4(0.0f), float2(0.5f), water));
    EXPECT(!HistoryVisible(float4(kSkyDepth), float2(0.5f), water));
    const float2 sky = HistoryDepthRange(kSkyDepth, float2(0.0f), axis);
    EXPECT(HistoryVisible(float4(-kSkyDepth), float2(0.5f), sky));
    EXPECT(!HistoryVisible(float4(20.0f), float2(0.5f), sky));
}

TEST(Taa_RetreatingWaterRejectsHistoryEvenAtIdenticalDepth)
{
    using namespace air::taa::gpu;
    const float water = CoastalDepth(8.0f, true);
    const float sand = CoastalDepth(8.0f, false);
    const float2 range = MotionDepthRange(8.0f, 0.0f);
    const float2 center(0.5f);
    EXPECT(HistoryVisible(float4(water), center, range)); // depth alone leaks the wave onto the beach
    EXPECT(!HistoryVisible(HistoryOnSurface(float4(water), false), center, range));
    EXPECT(!HistoryVisible(HistoryOnSurface(float4(sand), true), center, range));
    EXPECT(HistoryVisible(HistoryOnSurface(float4(-sand), false), center, range));
    EXPECT(HistoryVisible(HistoryOnSurface(float4(-water), true), center, range));
    EXPECT(!HistoryVisible(HistoryOnSurface(float4(sand, water, water, water), true), center, range));
    EXPECT(!HistoryVisible(HistoryOnSurface(float4(kSkyDepth), true), center, float2(1.0f, 100000.0f)));
    EXPECT(SameCoverage(-kSkyDepth, false) == kSkyDepth);
    EXPECT(CoastalDepth(0.0f, true) == 0.0f);

    // The depth texture stores signed half floats. Exercise every normal binary16 depth below the sky.
    for (unsigned code = 0x400u; code < 0x7bffu; ++code)
    {
        const float depth = f16tof32(code);
        for (bool sea : {false, true})
        {
            const float packed = CoastalDepth(depth, sea);
            const float previous = f16tof32(DepthBits(-packed));
            EXPECT(packed < kSkyDepth && std::abs(packed - depth) < 0.002f * depth);
            EXPECT(SameCoverage(previous, sea) == packed);
            EXPECT(SameCoverage(previous, !sea) == 0.0f);
        }
    }
}

TEST(Taa_TracksDepthAlongTheViewAxisWithoutRetainingOccluders)
{
    using namespace air::taa::gpu;
    const float2 center(0.5f);
    const float2 approaching = MotionDepthRange(9.0f, 3.0f);
    EXPECT(HistoryVisible(float4(12.0f), center, approaching));
    EXPECT(!HistoryVisible(float4(9.0f), center, approaching));
    EXPECT(!HistoryVisible(float4(9.0f, 12.0f, 12.0f, 12.0f), center, approaching));
    EXPECT(HistoryVisible(float4(9.0f), center, MotionDepthRange(12.0f, -3.0f)));
    EXPECT(!HistoryVisible(float4(9.0f), center, MotionDepthRange(9.0f, -10.0f)));
    EXPECT(HistoryVisible(float4(kSkyDepth), center, MotionDepthRange(kSkyDepth, 0.0f)));
    EXPECT(!HistoryVisible(float4(kSkyDepth), center, approaching));

    // A camera tracking an object at nine metres sees stationary geometry move from twelve.
    const float2 tracked = MotionDepthRange(9.0f, 0.0f);
    EXPECT(HistoryVisible(float4(9.0f), center, tracked));
    EXPECT(!HistoryVisible(float4(12.0f), center, tracked));
    EXPECT(HistoryMotion(0.0f, 1.0f, true) == 0.0f);
    EXPECT(HistoryMotion(0.0f, 1.0f, false) == 1.0f); // sky behind smoke
    EXPECT(HistoryMotion(0.5f, 1.0f, true) == 0.5f);
    EXPECT(HistoryMotion(1.0f, 0.0f, true) == 1.0f);
}

TEST(Taa_GuidesUseTheNearestJitteredSample)
{
    using namespace air::taa::gpu;
    // An upscaled pixel just across a render texel edge. The Halton sample to the left is closer.
    EXPECT(GuideIndex(1.0046875f, 0.46875f, 1286u) == 0u);
    EXPECT(GuideIndex(0.9953125f, -0.46875f, 1286u) == 1u);
    EXPECT(GuideIndex(0.1f, 0.4f, 1u) == 0u);
    EXPECT(GuideIndex(0.1f, 0.4f, 1286u) == 0u);
    EXPECT(GuideIndex(1285.9f, -0.4f, 1286u) == 1285u);
    EXPECT(GuideIndex(1.1f, 0.0f, 1286u) == 1u);
    for (int j = -8; j <= 8; ++j)
    {
        const float jitter = float(j) / 16.0f;
        for (int i = 0; i < 1920; ++i)
        {
            const float at = (float(i) + 0.5f) * 1286.0f / 1920.0f;
            const auto q = GuideIndex(at, jitter, 1286u);
            const auto error = [&](int tap) { return std::abs(at - (float(tap) + 0.5f + jitter)); };
            EXPECT(q < 1286u);
            EXPECT(q == 0u || error(int(q)) <= error(int(q) - 1));
            EXPECT(q == 1285u || error(int(q)) <= error(int(q) + 1));
        }
    }
}

TEST(Taa_SeaHistoryRespectsMaterialAndCameraMotion)
{
    using namespace air::taa::gpu;
    EXPECT(SeaHistoryMotion(1.0f, 18.0f, 0.0f) == 1.0f);
    EXPECT(SeaHistoryMotion(0.3f, 0.3f, 0.0f) == 0.3f);
    EXPECT(SeaHistoryMotion(1.0f, 60.0f, 1.0f) == 1.0f);
    const float far = SeaHistoryMotion(1.0f, 18.0f, 1.0f);
    EXPECT(far > 0.0f && far < SeaHistoryMotion(1.0f, 18.0f, 0.5f));
    EXPECT(far < SeaHistoryMotion(1.0f, 36.0f, 1.0f));
    const float2 ordinary = HistoryBlend(0.1f, 0.25f, 0.0f, false, 0.0f);
    const float2 waves = HistoryBlend(0.1f, 0.25f, 1.0f, false, 0.0f);
    const float2 quick = HistoryBlend(0.7f, 0.8f, 1.0f, false, 0.0f);
    EXPECT(ordinary.x == 0.1f && ordinary.y == 0.25f);
    EXPECT(waves.x > ordinary.x && waves.y > ordinary.y && waves.x < waves.y);
    EXPECT(quick.x == 0.7f && quick.y == 0.8f);

    const float2 hull = HistoryBlend(0.1f, 0.25f, 0.0f, true, 0.0f);
    const float2 turn = HistoryBlend(0.1f, 0.25f, 0.0f, true, 1.0f);
    const float2 reset = HistoryBlend(1.0f, 1.0f, 0.0f, true, 0.0f);
    EXPECT(hull.x > 0.0f && hull.x < ordinary.x && hull.y < ordinary.y);
    EXPECT(turn.x == ordinary.x && turn.y == ordinary.y);
    EXPECT(reset.x == 1.0f && reset.y == 1.0f);
}

TEST(Taa_PreviousDepthFollowsTheCameraAndRenderOrigin)
{
    using namespace air::taa::gpu;
    air::renderer::Camera camera;
    air::renderer::Camera previous = camera;
    previous.position.z += 3.0f;
    constexpr float aspect = 1.8f;
    const float2 ndc(0.7f, -0.4f);
    const auto range = HistoryDepthRange(9.0f, ndc, PreviousViewAxis(camera, previous, aspect));
    EXPECT(HistoryVisible(float4(12.0f), float2(0.5f), range)); // stationary geometry
    EXPECT(HistoryVisible(float4(9.0f), float2(0.5f), range));  // tracked object
    EXPECT(!HistoryVisible(float4(7.0f), float2(0.5f), range));

    camera.yaw = 0.3f;
    camera.pitch = -0.2f;
    previous.yaw = -0.1f;
    previous.pitch = 0.05f;
    const float slope = std::tan(camera.verticalFov * 0.5f);
    const float3 p =
        camera.position +
        (camera.Forward() + camera.Right() * (ndc.x * slope * aspect) + camera.Up() * (ndc.y * slope)) * 9.0f;
    const float expected = dot(p - previous.position, previous.Forward());
    air::renderer::WorldPosition origin;
    const air::renderer::WorldPosition shift{2048.0, 0.0, -4096.0};
    air::renderer::FollowOrigin(previous, origin, shift);
    camera.position -= shift.ToFloat();
    const float4 axis = PreviousViewAxis(camera, previous, aspect);
    const float projected = 9.0f * (ndc.x * axis.x + ndc.y * axis.y + axis.z) + axis.w;
    EXPECT(std::abs(projected - expected) < 1e-4f);
    EXPECT(!HistoryVisible(float4(9.0f), float2(0.5f), HistoryDepthRange(9.0f, ndc, -axis)));
}
