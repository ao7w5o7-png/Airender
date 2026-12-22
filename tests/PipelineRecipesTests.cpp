#include "TestFramework.h"

#include "air/core/TaskSystem.h"
#include "air/rhi/PipelineRecipes.h"

#include <atomic>
#include <chrono>
#include <fstream>
#include <iterator>

using namespace air;
using namespace air::rhi;
namespace fs = std::filesystem;

namespace
{

struct RecipeFile
{
    fs::path path =
        fs::temp_directory_path() /
        ("air-recipes-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".airrecipes");
    ~RecipeFile()
    {
        std::error_code error;
        fs::remove(path, error);
        fs::remove(fs::path(path) += ".lock", error);
        fs::remove(fs::path(path) += ".tmp", error);
    }
};

std::string Read(const fs::path& path)
{
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

} // namespace

TEST(PipelineRecipes_MergeAndDeduplicate)
{
    RecipeFile file;
    EXPECT(!PipelineRecipes::Load(file.path));
    ComputePipelineDesc compute;
    compute.shader = {{1, 2, 3}, "Main", "water/Ocean.cs.dxil"};
    compute.pushConstantBytes = 32;
    compute.debugName = "Water.Ocean";
    {
        PipelineRecipes capture(file.path);
        EXPECT(!capture.HasPending());
        PipelineRecipes::Record(compute);
        EXPECT(capture.HasPending());
        EXPECT(capture.Save());
        compute.shader.bytecode.assign(100000, 42);
        compute.debugName = "Water.NewLabel";
        PipelineRecipes::Record(compute);
        EXPECT(!capture.HasPending());
    }
    const auto initial = Read(file.path);
    EXPECT(!initial.empty() && initial.size() < 256);
    {
        PipelineRecipes capture(file.path);
        PipelineRecipes::Record(compute);
        EXPECT(capture.Save());
        EXPECT(Read(file.path) == initial);
        compute.shader.assetKey = "water/Foam.cs.dxil";
        PipelineRecipes::Record(compute);
    }
    const auto list = PipelineRecipes::Load(file.path);
    EXPECT(list && list->compute.size() == 2);
    if (list)
    {
        for (const auto& desc : list->compute)
        {
            EXPECT(desc.shader.bytecode.empty());
            EXPECT(desc.shader.entryPoint == "Main" && desc.pushConstantBytes == 32);
            EXPECT(desc.shader.assetKey == "water/Ocean.cs.dxil" ? desc.debugName == "Water.Ocean"
                                                                 : desc.shader.assetKey == "water/Foam.cs.dxil");
        }
    }
}

TEST(PipelineRecipes_RasterAndTraceRoundTrip)
{
    RecipeFile file;
    GraphicsPipelineDesc raster;
    raster.vertex = {{1}, "Vertex", "sky/Sky.vs.dxil"};
    raster.pixel = {{2}, "Pixel", "sky/Sky.ps.dxil"};
    raster.colorFormats = {Format::RG32_FLOAT, Format::RGBA8_UNORM};
    raster.depthFormat = Format::D32_FLOAT;
    raster.depthCompare = CompareOp::LessEqual;
    raster.depthWrite = false;
    raster.cull = CullMode::Front;
    raster.frontCounterClockwise = false;
    raster.depthClip = false;
    raster.depthBias = -31;
    raster.depthBiasSlope = 0.25f;
    raster.depthBiasClamp = -0.125f;
    raster.pushConstantBytes = 64;
    raster.debugName = "Sky.Clouds";
    RayTracingPipelineDesc trace;
    trace.library = {{3}, "", "sky/Trace.lib.dxil"};
    trace.rayGen = "Generate";
    trace.missShaders = {"MissLight", "MissSky"};
    trace.hitGroups = {{"Opaque", "Closest", ""}, {"Alpha", "Closest", "AnyHit"}};
    trace.maxPayloadBytes = 48;
    trace.maxAttributeBytes = 12;
    trace.maxRecursionDepth = 2;
    trace.pushConstantBytes = 96;
    trace.debugName = "Sky.Trace";
    {
        PipelineRecipes capture(file.path);
        PipelineRecipes::Record(raster);
        PipelineRecipes::Record(raster);
        auto mesh = raster;
        mesh.vertex = {};
        mesh.amplification = {{4}, "Amplify", "sky/Sky.as.dxil"};
        mesh.mesh = {{5}, "Mesh", "sky/Sky.ms.dxil"};
        PipelineRecipes::Record(mesh);
        mesh.depthWrite = true;
        PipelineRecipes::Record(mesh);
        PipelineRecipes::Record(trace);
        PipelineRecipes::Record(trace);
    }
    const auto list = PipelineRecipes::Load(file.path);
    EXPECT(list && list->graphics.size() == 3 && list->rayTracing.size() == 1);
    if (!list || list->rayTracing.empty())
    {
        return;
    }
    bool vertex = false, meshRead = false, meshWrite = false;
    for (const auto& d : list->graphics)
    {
        EXPECT(d.pixel.assetKey == raster.pixel.assetKey && d.pixel.entryPoint == "Pixel" && d.pixel.bytecode.empty());
        EXPECT(d.debugName == raster.debugName && d.pushConstantBytes == 64);
        EXPECT(d.colorFormats == raster.colorFormats && d.depthFormat == raster.depthFormat);
        EXPECT(d.depthCompare == raster.depthCompare && d.cull == raster.cull);
        EXPECT(!d.frontCounterClockwise && !d.depthClip && d.depthBias == -31);
        EXPECT(d.depthBiasSlope == raster.depthBiasSlope && d.depthBiasClamp == raster.depthBiasClamp);
        if (d.mesh.assetKey.empty())
        {
            vertex = d.vertex.assetKey == raster.vertex.assetKey && d.vertex.entryPoint == "Vertex" && !d.depthWrite;
        }
        else
        {
            EXPECT(d.amplification.entryPoint == "Amplify" && d.mesh.entryPoint == "Mesh");
            EXPECT(d.vertex.assetKey.empty() && d.mesh.bytecode.empty());
            meshRead |= !d.depthWrite;
            meshWrite |= d.depthWrite;
        }
    }
    EXPECT(vertex && meshRead && meshWrite);
    const auto& d = list->rayTracing.front();
    EXPECT(d.library.assetKey == trace.library.assetKey && d.library.bytecode.empty());
    EXPECT(d.rayGen == trace.rayGen && d.missShaders == trace.missShaders);
    EXPECT(d.hitGroups.size() == 2 && d.hitGroups[0].name == "Opaque" && d.hitGroups[0].anyHit.empty() &&
           d.hitGroups[1].closestHit == "Closest" && d.hitGroups[1].anyHit == "AnyHit");
    EXPECT(d.maxPayloadBytes == 48 && d.maxAttributeBytes == 12 && d.maxRecursionDepth == 2);
    EXPECT(d.pushConstantBytes == 96 && d.debugName == trace.debugName);
    trace.debugName = "OtherLabel";
    EXPECT(PipelineRecipes::SameLayout(d, trace));
    trace.hitGroups.back().anyHit = "Alternate";
    EXPECT(!PipelineRecipes::SameLayout(d, trace));
}

TEST(PipelineRecipes_RejectInvalidInputsAndRecoverDamage)
{
    RecipeFile file;
    ComputePipelineDesc d;
    d.shader = {{1}, "Main", ""};
    {
        PipelineRecipes capture(file.path);
        for (const char* bad : {"", "../Other.cs.dxil", "sky/../Other.cs.dxil", "C:/Other.cs.dxil", "sky/A.ps.dxil"})
        {
            d.shader.assetKey = bad;
            PipelineRecipes::Record(d);
        }
        EXPECT(!capture.HasPending());
        d.shader.assetKey = "sky/Clouds.cs.dxil";
        PipelineRecipes::Record(d);
    }
    const auto good = Read(file.path);
    EXPECT(good.size() > 16);
    if (good.size() <= 16)
    {
        return;
    }
    std::string damaged = good;
    damaged[6] = '9';
    std::ofstream(file.path, std::ios::binary) << damaged;
    EXPECT(!PipelineRecipes::Load(file.path));
    damaged = good;
    damaged.back() ^= 1;
    std::ofstream(file.path, std::ios::binary) << damaged;
    EXPECT(!PipelineRecipes::Load(file.path));
    std::ofstream(file.path, std::ios::binary) << good.substr(0, good.size() / 2);
    EXPECT(!PipelineRecipes::Load(file.path));
    {
        PipelineRecipes capture(file.path);
        PipelineRecipes::Record(d);
        EXPECT(capture.Save());
    }
    EXPECT(Read(file.path) == good);
}

TEST(PipelineRecipes_ParallelRecordingAndSave)
{
    RecipeFile file;
    PipelineRecipes capture(file.path);
    TaskSystem tasks(4);
    std::atomic<bool> saved{true};
    tasks.ParallelFor(
        64,
        [&](u32 i)
        {
            ComputePipelineDesc d;
            d.shader = {{1}, "Main", "sky/Clouds" + std::to_string(i % 16) + ".cs.dxil"};
            PipelineRecipes::Record(d);
            if (i % 8 == 0 && !capture.Save())
            {
                saved = false;
            }
        },
        1);
    EXPECT(saved && capture.Save());
    const auto list = PipelineRecipes::Load(file.path);
    EXPECT(list && list->compute.size() == 16);
}
