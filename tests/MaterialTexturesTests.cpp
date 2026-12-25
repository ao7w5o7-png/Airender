// Material textures (Scene.h MaterialTextures): the CPU's emulation of the GPU's sampling, the
// procedural sets, and what Validate asks of them.

#include "TestFramework.h"
#include "TestHelpers.h"

#include "air/renderer/SceneDesc.h"
#include "air/renderer/TextureSampling.h"
#include "air/scenes/Scenes.h"

#include <cmath>
#include <utility>

using namespace air;

namespace
{

u32 Rgba(u32 r, u32 g, u32 b, u32 a)
{
    return r | g << 8 | b << 16 | a << 24;
}

bool Close(float a, float b, float tolerance = 2e-3f)
{
    return std::abs(a - b) <= tolerance;
}

} // namespace

// Texel centres return their texels, halfway between two the mean, past the edge the opposite texel
// (repeating), and sRGB texels decode before they are filtered.
TEST(MaterialTextures_SamplingWrapsAndDecodesBeforeFiltering)
{
    const u32 texels[2] = {Rgba(0, 0, 0, 255), Rgba(255, 128, 0, 255)};
    const hlsl::float4 first = renderer::SampleTexture2DWrapRGBA8(texels, 2, 1, false, 0.25f, 0.5f);
    EXPECT(Close(first.x, 0.0f) && Close(first.w, 1.0f));
    const hlsl::float4 middle = renderer::SampleTexture2DWrapRGBA8(texels, 2, 1, false, 0.5f, 0.5f);
    EXPECT(Close(middle.x, 0.5f) && Close(middle.y, 128.0f / 255.0f * 0.5f));
    const hlsl::float4 wrapped = renderer::SampleTexture2DWrapRGBA8(texels, 2, 1, false, 1.0f, 0.5f);
    EXPECT(Close(wrapped.x, 0.5f)); // between the last texel and the first
    const hlsl::float4 srgb = renderer::SampleTexture2DWrapRGBA8(texels, 2, 1, true, 0.5f, 0.5f);
    // (0 + decode(128/255)) / 2, not decode(the mean).
    EXPECT(Close(srgb.y, 0.5f * 0.2158605f) && Close(srgb.x, 0.5f));
}

// A set's levels of detail (filtered texturing in real time, docs/architecture.md §8.15): halved down to 1 x 1, the
// colour averaged in linear values, the normals' mean direction and how far they spread (none in a flat region,
// sqrt(1 - |mean|^2) where they tilt apart), roughness and metallic averaged.
TEST(MaterialTextures_MipsAverageAndMeasureTheNormalsSpread)
{
    renderer::MaterialTextures set;
    set.width = 4;
    set.height = 2;
    // Left half: black and white texels, normals tilted +-x by 45 degrees; right half: grey, flat normals.
    const u32 tiltLeft = u32(std::lround((-0.7071068f * 0.5f + 0.5f) * 255.0f));
    const u32 tiltRight = u32(std::lround((0.7071068f * 0.5f + 0.5f) * 255.0f));
    for (u32 y = 0; y < 2; ++y)
    {
        set.color.push_back(Rgba(0, 0, 0, 255));
        set.color.push_back(Rgba(255, 255, 255, 255));
        set.color.push_back(Rgba(128, 128, 128, 255));
        set.color.push_back(Rgba(128, 128, 128, 255));
        set.surface.push_back(Rgba(tiltLeft, 128, 100, 0));
        set.surface.push_back(Rgba(tiltRight, 128, 200, 255));
        set.surface.push_back(Rgba(128, 128, 50, 0));
        set.surface.push_back(Rgba(128, 128, 50, 0));
    }
    const renderer::MaterialTextureMips mips = renderer::BuildMaterialTextureMips(set);
    EXPECT(mips.sizes.size() == 3 && mips.sizes[1] == std::make_pair(2u, 1u) &&
           mips.sizes[2] == std::make_pair(1u, 1u));
    EXPECT(mips.color.size() == 2 && mips.surface.size() == 2 && mips.spread.size() == 3);
    EXPECT(mips.spread[0].size() == 8 && mips.spread[0][0] == 0);
    // Black and white average to linear 0.5: sRGB 188, not 128.
    EXPECT(std::abs(int(mips.color[0][0] & 0xFFu) - 188) <= 1);
    // The tilted pair's mean points straight up (x 0.5), shortened to cos 45: spread sqrt(1 - 0.5) = 0.707.
    EXPECT(std::abs(int(mips.surface[0][0] & 0xFFu) - 128) <= 1);
    EXPECT(std::abs(int(mips.spread[1][0]) - 180) <= 2);
    EXPECT(mips.spread[1][1] == 0);                                       // flat normals do not spread
    EXPECT(std::abs(int((mips.surface[0][0] >> 16) & 0xFFu) - 150) <= 1); // roughness averaged
    EXPECT(std::abs(int(mips.surface[0][0] >> 24) - 128) <= 1);           // metallic averaged
}

// The procedural sets are deterministic, of the size asked for, with encoded unit normals that tilt
// somewhere, glazed tiles and metallic plates.
TEST(MaterialTextures_ProceduralSets)
{
    const renderer::MaterialTextures bricks = renderer::MakeBrickTextures(64);
    EXPECT(bricks.width == 64 && bricks.height == 64 && bricks.color.size() == 64 * 64 &&
           bricks.surface.size() == 64 * 64);
    EXPECT(bricks == renderer::MakeBrickTextures(64));
    u32 tilted = 0;
    for (u32 s : bricks.surface)
    {
        const float x = float(s & 0xFFu) / 255.0f * 2.0f - 1.0f;
        const float y = float((s >> 8) & 0xFFu) / 255.0f * 2.0f - 1.0f;
        EXPECT(x * x + y * y <= 1.0f + 1e-2f);
        tilted += std::abs(x) > 0.1f || std::abs(y) > 0.1f;
    }
    EXPECT(tilted > 0);
    const renderer::MaterialTextures tiles = renderer::MakeTileTextures(64);
    const u32 tileCentre = tiles.surface[32 * 64 + 40];
    EXPECT(float((tileCentre >> 16) & 0xFFu) / 255.0f < 0.3f); // glazed
    const renderer::MaterialTextures plates = renderer::MakeMetalPlateTextures(64);
    EXPECT((plates.surface[20 * 64 + 20] >> 24) == 255u); // metallic
}

// What lies in a stream's bed reflects what stone does, some of it dark and some light: its gravel, and a stone worn
// smooth, whose tone wanders over it.
TEST(MaterialTextures_StreamStonesAreAsLightAsStone)
{
    constexpr u32 kSize = 128;
    for (const renderer::MaterialTextures& set :
         {renderer::MakeGravelTextures(kSize), renderer::MakeStoneTextures(kSize)})
    {
        float sum = 0.0f;
        u32 dark = 0;
        u32 light = 0;
        for (u32 i = 0; i < kSize * kSize; ++i)
        {
            const u32 row = i / kSize;
            const float u = (float(i % kSize) + 0.5f) / float(kSize);
            const float v = (float(row) + 0.5f) / float(kSize);
            const float green = renderer::SampleTexture2DWrapRGBA8(set.color.data(), kSize, kSize, true, u, v).y;
            sum += green;
            dark += green < 0.15f;
            light += green > 0.3f;
        }
        const float mean = sum / float(kSize * kSize);
        EXPECT(mean > 0.15f && mean < 0.35f);
        EXPECT(dark > kSize * kSize / 50 && light > kSize * kSize / 50);
    }
}

// Damp earth is darker than the stones that lie in it, yellower than grey and nowhere even; a few of its crumbs and
// stones stand out, as light as those of a stream's bed are on the mean.
TEST(MaterialTextures_DampEarthIsDarkerThanItsStones)
{
    constexpr u32 kSize = 128;
    const auto measure = [](const renderer::MaterialTextures& set, float& light)
    {
        hlsl::float3 mean = {0.0f, 0.0f, 0.0f};
        u32 over = 0;
        for (u32 i = 0; i < kSize * kSize; ++i)
        {
            const u32 row = i / kSize;
            const float u = (float(i % kSize) + 0.5f) / float(kSize);
            const float v = (float(row) + 0.5f) / float(kSize);
            const hlsl::float4 c = renderer::SampleTexture2DWrapRGBA8(set.color.data(), kSize, kSize, true, u, v);
            mean = mean + hlsl::float3(c.x, c.y, c.z) * (1.0f / float(kSize * kSize));
            over += c.y > 0.15f;
        }
        light = float(over) / float(kSize * kSize);
        return mean;
    };
    float lightEarth = 0.0f;
    float lightStones = 0.0f;
    const hlsl::float3 earth = measure(renderer::MakeSoilTextures(kSize), lightEarth);
    const hlsl::float3 stones = measure(renderer::MakeGravelTextures(kSize), lightStones);
    EXPECT(earth.y > 0.03f && earth.y < 0.5f * stones.y);
    EXPECT(earth.x > 1.15f * earth.y && earth.y > 1.15f * earth.z);
    EXPECT(lightEarth > 0.002f && lightEarth < 0.15f);
    EXPECT(lightStones > 0.5f);
}

// A texture that is the same everywhere takes one texel of video memory, not a level of detail pyramid: a set of a
// base colour alone spends nothing on its flat normals.
TEST(MaterialTextures_ConstantOnesTakeOneTexel)
{
    renderer::SceneDesc scene = scenes::MakeCornellBox();
    renderer::MaterialTextures plain = renderer::MakeTileTextures(256);
    plain.name = "Plain";
    plain.surface.assign(plain.surface.size(), Rgba(128, 128, 153, 0));
    renderer::MaterialTextures tiles = renderer::MakeTileTextures(256);
    tiles.name = "Tiles";
    scene.textureSets = {plain, tiles};
    scene.materials[0].textures = 0;
    scene.materials[1].textures = 1;
    EXPECT(renderer::Validate(scene).empty());
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        const renderer::Scene uploaded(*device, std::move(scene));
        const std::vector<rhi::ResourceInfo> resources = device->GetResourceList();
        const auto bytes = [&](std::string_view name)
        {
            const auto it = std::ranges::find(resources, name, &rhi::ResourceInfo::name);
            return it != resources.end() ? it->sizeBytes : ~0ull;
        };
        constexpr u64 kFull = 256ull * 256ull * 4ull;
        EXPECT(bytes("Plain.Color") >= kFull && bytes("Tiles.Color") >= kFull && bytes("Tiles.Surface") >= kFull);
        EXPECT(bytes("Plain.Surface") < kFull / 2 && bytes("Plain.Spread") < bytes("Tiles.Spread"));
        EXPECT(bytes("Plain.Surface") < bytes("Tiles.Surface"));
    }
    device->WaitIdle();
}

TEST(MaterialTextures_ValidateChecksSetsAndReferences)
{
    renderer::SceneDesc scene = scenes::MakeCornellBox();
    scene.materials[0].textures = 0;
    EXPECT(!renderer::Validate(scene).empty()); // no such set
    scene.textureSets.push_back(renderer::MakeTileTextures(16));
    EXPECT(renderer::Validate(scene).empty());
    scene.textureSets[0].surface.pop_back();
    EXPECT(!renderer::Validate(scene).empty()); // texels missing
}
