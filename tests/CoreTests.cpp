#include "TestFramework.h"

#include "air/core/HandlePool.h"
#include "air/core/Image.h"
#include "air/core/Json.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <thread>
#include <vector>

using namespace air;

namespace
{
struct TestTag
{
};
struct Payload
{
    u64 value = 0;
    std::vector<u32> data; // not trivially destructible: the pool must construct and destroy it
};
} // namespace

TEST(HandlePool_StaleHandlesAreDetected)
{
    HandlePool<TestTag, Payload> pool;
    const auto a = pool.Allocate(Payload{7, {1, 2, 3}});
    EXPECT(pool.Get(a) && pool.Get(a)->value == 7 && pool.LiveCount() == 1);
    pool.Free(a);
    EXPECT(pool.Get(a) == nullptr && pool.LiveCount() == 0);
    const auto b = pool.Allocate(Payload{9, {}});
    EXPECT(b.index == a.index && b.generation != a.generation); // the slot is reused, the handle is new
    EXPECT(pool.Get(a) == nullptr && pool.Get(b)->value == 9);
    EXPECT(pool.Get({}) == nullptr && pool.Get({123456, 1}) == nullptr);
}

TEST(HandlePool_ConcurrentAllocateLookupFreeAndIterate)
{
    HandlePool<TestTag, Payload> pool;
    constexpr u32 kThreads = 8;
    constexpr u32 kPerThread = 4000;
    std::atomic<bool> wrong{false};
    std::atomic<bool> done{false};
    // Iterates while the others allocate and free: every value it sees must be whole.
    std::thread iterator(
        [&]
        {
            while (!done.load())
            {
                pool.ForEach(
                    [&](Handle<TestTag> handle, const Payload& p)
                    {
                        if (p.data.size() != 1 || p.data[0] != u32(p.value) || !handle.IsValid())
                        {
                            wrong = true;
                        }
                    });
            }
        });
    std::vector<std::thread> threads;
    std::vector<std::vector<Handle<TestTag>>> kept(kThreads);
    for (u32 t = 0; t < kThreads; ++t)
    {
        threads.emplace_back(
            [&, t]
            {
                std::vector<Handle<TestTag>> mine;
                for (u32 i = 0; i < kPerThread; ++i)
                {
                    const u64 value = (u64(t) << 32) | i;
                    mine.push_back(pool.Allocate(Payload{value, {u32(value)}}));
                    const Payload* p = pool.Get(mine.back());
                    if (!p || p->value != value)
                    {
                        wrong = true;
                    }
                    if (i % 3 == 0) // free some at once, so their slots are reused by the others
                    {
                        pool.Free(mine.back());
                        if (pool.Get(mine.back()) != nullptr)
                        {
                            wrong = true;
                        }
                        mine.pop_back();
                    }
                }
                kept[t] = std::move(mine);
            });
    }
    for (std::thread& thread : threads)
    {
        thread.join();
    }
    done = true;
    iterator.join();
    u32 expected = 0;
    for (u32 t = 0; t < kThreads; ++t)
    {
        for (const Handle<TestTag>& h : kept[t])
        {
            const Payload* p = pool.Get(h);
            if (!p || (p->value >> 32) != t)
            {
                wrong = true;
            }
        }
        expected += u32(kept[t].size());
    }
    EXPECT(!wrong.load());
    EXPECT(pool.LiveCount() == expected);
}

TEST(Json_DumpIsDeterministicAndEscaped)
{
    json::Value v;
    v["b"] = 2;
    v["a"] = "quote\" newline\n";
    v["list"].Push(true);
    v["list"].Push(1.5);
    v["list"].Push(nullptr);
    // Kept out of EXPECT: MSVC mis-stringizes raw string literals containing \" in macro arguments.
    constexpr const char* kExpected = R"({"a":"quote\" newline\n","b":2,"list":[true,1.5,null]})";
    EXPECT(v.Dump(0) == kExpected);
}

TEST(Image_PfmAndPpmRoundTrip)
{
    Image image(5, 3);
    for (u32 y = 0; y < 3; ++y)
    {
        for (u32 x = 0; x < 5; ++x)
        {
            float* p = image.At(x, y);
            p[0] = float(x) / 4.0f;
            p[1] = float(y) / 2.0f;
            p[2] = 0.25f;
            p[3] = 1.0f;
        }
    }
    const auto dir = std::filesystem::temp_directory_path();
    EXPECT(WritePfm(dir / "air_test.pfm", image));
    auto pfm = ReadPfm(dir / "air_test.pfm");
    EXPECT(pfm && CompareImages(image, *pfm, {.pixelThreshold = 0.0f, .maxRmse = 0.0f}).passed);

    EXPECT(WritePpm(dir / "air_test.ppm", image));
    auto ppm = ReadImage(dir / "air_test.ppm");
    // 8-bit sRGB quantisation: within a couple of codes.
    EXPECT(ppm && CompareImages(image, *ppm, {.pixelThreshold = 0.02f, .maxRmse = 0.01f}).passed);
}

TEST(Image_CompareReportsDifferences)
{
    Image a(4, 4), b(4, 4);
    b.At(1, 1)[0] = 1.0f;
    const auto result = CompareImages(a, b, {.pixelThreshold = 0.1f, .maxRmse = 1.0f, .maxDifferingFraction = 0.0f});
    EXPECT(!result.passed);
    EXPECT(result.differingPixels == 1);
    EXPECT(result.maxAbsDiff == 1.0);
    EXPECT(result.diff.At(1, 1)[0] == 1.0f);
    EXPECT(CompareImages(a, Image(2, 2)).sizeMismatch);
}

// A triangles debug view (a hash colour per triangle times its shading): two triangles side by side, shaded
// across their width (one region each still), a pixel of a third inside the right one, the background left out.
TEST(Image_ChromaticityRegionsCountTriangles)
{
    Image image(8, 4);
    for (u32 y = 0; y < 4; ++y)
    {
        for (u32 x = 0; x < 8; ++x)
        {
            const float shade = 0.4f + 0.075f * float(x);
            const bool left = x < 4;
            float* p = image.At(x, y);
            p[0] = (left ? 0.9f : 0.3f) * shade;
            p[1] = (left ? 0.5f : 0.8f) * shade;
            p[2] = (left ? 0.2f : 0.6f) * shade;
            p[3] = 1.0f;
        }
    }
    float* third = image.At(6, 1);
    third[0] = 0.1f;
    third[1] = 0.1f;
    third[2] = 0.9f;
    float* background = image.At(0, 3);
    background[0] = background[1] = background[2] = 0.0f;
    std::vector<u32> regions = ChromaticityRegions(image);
    std::sort(regions.begin(), regions.end());
    EXPECT(regions == std::vector<u32>({1, 15, 15}));
}

// A sequence of frames: a block that goes between two levels every frame (it flickers), a block that is dark in the
// first half and bright in the second (it swings), a block that goes between two levels every 8 frames (too slow
// for the frames next to each other, too fast for the eighths' means: frames 8 apart tell), a pixel that brightens
// steadily (none of them: no change from frame to frame beyond its slope) and a background that stays; a frame of
// another size is refused.
TEST(Image_FlickerMeterFindsTheSpots)
{
    constexpr u32 kFrames = 32;
    FlickerMeter meter(kFrames);
    auto level = [](float display) // the linear value whose display level (of 255) is `display`
    {
        const float v = display / 255.0f;
        return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
    };
    for (u32 frame = 0; frame < kFrames; ++frame)
    {
        Image image(16, 8);
        for (u32 y = 0; y < 8; ++y)
        {
            for (u32 x = 0; x < 16; ++x)
            {
                float display = 100.0f;
                if (x >= 2 && x < 5 && y >= 2 && y < 5)
                {
                    display = (frame & 1u) != 0 ? 120.0f : 100.0f; // 3 x 3: flickers by 20 levels
                }
                else if (x >= 10 && x < 14 && y >= 1 && y < 3)
                {
                    display = frame < kFrames / 2 ? 80.0f : 110.0f; // 4 x 2: steps once
                }
                else if (x >= 6 && x < 9 && y >= 5 && y < 7)
                {
                    display = ((frame + 4) / 8) % 2 != 0 ? 104.0f : 100.0f; // 3 x 2: 8 frames each, by 4 levels
                }
                else if (x == 0 && y == 7)
                {
                    display = 100.0f + 0.05f * float(frame); // 1.55 levels over the sequence
                }
                float* p = image.At(x, y);
                p[0] = p[1] = p[2] = level(display);
                p[3] = 1.0f;
            }
        }
        EXPECT(meter.Add(image));
    }
    EXPECT(!meter.Add(Image(8, 8)));
    const FlickerResult result = meter.Finish();
    EXPECT(result.frames == kFrames);
    EXPECT(result.flickeringPixels == 9 + 8 + 6);
    EXPECT(result.spots.size() == 3);
    EXPECT(result.spotPixels == 23);
    // The flickering block: |x(t) - mean of its neighbours| = 20 on every frame; the stepping one swings by 15, and
    // frames 8 apart on either side of its step differ by 15 as well.
    EXPECT(std::abs(result.flickMax - 20.0) < 0.1);
    EXPECT(std::abs(result.swingMax - 15.0) < 0.1);
    EXPECT(std::abs(result.wideMax - 15.0) < 0.1);
    // The strongest first: the step (it swings and is wide), the flicker, the 8 frame wave.
    EXPECT(result.spots[0].x0 == 10 && result.spots[0].x1 == 14 && result.spots[0].pixels == 8);
    const FlickerSpot& flicker = result.spots[1];
    EXPECT(flicker.x0 == 2 && flicker.y0 == 2 && flicker.x1 == 5 && flicker.y1 == 5 && flicker.pixels == 9);
    const FlickerSpot& wave = result.spots[2];
    EXPECT(wave.x0 == 6 && wave.y0 == 5 && wave.x1 == 9 && wave.y1 == 7 && wave.pixels == 6);
    // The steady slope cancels in the second differences.
    EXPECT(result.flickP50 < 0.01);
    // A higher threshold leaves the two stronger spots; rows left out at the bottom are not counted.
    EXPECT(meter.Finish({.threshold = 12.0f}).spots.size() == 2);
    EXPECT(meter.Finish({.ignoreBottomRows = 5}).spots.size() == 1);
}
