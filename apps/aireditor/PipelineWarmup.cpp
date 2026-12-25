#include "PipelineWarmup.h"

#include "air/core/Json.h"
#include "air/core/Log.h"
#if AIR_WARMUP_RAYTRACING
#include "air/features/raytracing/Raytracer.h"
#endif
#include "air/renderer/RenderFeature.h"
#include "air/renderer/ShaderLoader.h"
#include "air/rhi/PipelineRecipes.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <iterator>
#include <set>

namespace air::editor
{

namespace fs = std::filesystem;

namespace
{

// Do not enumerate the build tree. It can still contain shaders from a previous configuration.
std::vector<std::string> Inventory(const fs::path& root)
{
    std::ifstream file(root / "manifest.json", std::ios::binary);
    if (!file)
    {
        return renderer::ListPackedShaders(root);
    }
    const std::string text(std::istreambuf_iterator<char>(file), {});
    const auto manifest = json::Parse(text);
    const auto* entries = manifest ? manifest->Find("shaders") : nullptr;
    std::vector<std::string> names;
    if (entries)
    {
        for (const auto& entry : entries->AsArray())
        {
            if (!entry.Find("name") || !entry.Find("output"))
            {
                return {};
            }
            names.push_back(entry.Find("name")->AsString() + "/" +
                            fs::path(entry.Find("output")->AsString()).filename().string());
        }
    }
    return names;
}

bool GameLibrary(std::string_view stem)
{
    // Startup, optional reordering, and the two interactive water paths. The reference
    // renderer, volume and layered material libraries are included in the full batch.
    return stem == "PathTracer.lib" || stem == "PathTracerGi.lib" || stem == "PathTracerSer.lib" ||
           stem == "PathTracerWaterDefer.lib" || stem == "PathTracerGiWaterDefer.lib";
}

bool ReferenceLibrary(std::string_view stem)
{
    return stem == "PathTracerGiLayered.lib" || stem == "PathTracerGiWater.lib" || stem == "PathTracerLayered.lib" ||
           stem == "PathTracerParticles.lib" || stem == "PathTracerVolume.lib" ||
           stem == "PathTracerVolumeShadows.lib" || stem == "PathTracerWater.lib";
}

bool Supported(const rhi::DeviceCaps& caps, std::string_view stem)
{
    if (stem.ends_with(".lib"))
    {
        return caps.rayTracing && (stem != "PathTracerSer.lib" || caps.shaderExecutionReordering);
    }
    return true;
}

// Recorded descriptors carry names and render state only. Resolve blobs at the point of use,
// so the replay sees hot edits and never keeps an entire second set of bytecode in memory.
bool Resolve(rhi::Device& device, const fs::path& root, rhi::ShaderBlob& stage)
{
    if (stage.assetKey.empty())
    {
        return true;
    }
    const fs::path key(stage.assetKey);
    stage = renderer::LoadShader(device, root / key.parent_path(), key.stem().string(), stage.entryPoint);
    return !stage.bytecode.empty();
}

rhi::PipelineHandle Create(rhi::Device& device, const fs::path& root, rhi::ComputePipelineDesc& desc)
{
    return Resolve(device, root, desc.shader) ? device.CreateComputePipeline(desc) : rhi::PipelineHandle{};
}

rhi::PipelineHandle Create(rhi::Device& device, const fs::path& root, rhi::GraphicsPipelineDesc& desc)
{
    if (!Resolve(device, root, desc.vertex) || !Resolve(device, root, desc.amplification) ||
        !Resolve(device, root, desc.mesh) || !Resolve(device, root, desc.pixel))
    {
        return {};
    }
    return device.CreateGraphicsPipeline(desc);
}

rhi::PipelineHandle Create(rhi::Device& device, const fs::path& root, rhi::RayTracingPipelineDesc& desc)
{
    return Resolve(device, root, desc.library) ? device.CreateRayTracingPipeline(desc) : rhi::PipelineHandle{};
}

// A shader's key by the name its feature has today: recipes recorded before a feature was renamed hold the former one.
std::string CurrentShaderKey(std::string_view key)
{
    const size_t slash = std::min(key.find('/'), key.size());
    return std::string(renderer::CurrentFeatureName(key.substr(0, slash))).append(key.substr(slash));
}

template <typename Desc> bool PrepareOne(rhi::Device& device, const fs::path& root, Desc desc)
{
    const auto begin = std::chrono::steady_clock::now();
    AIR_LOG(Info, "Warmup", "preparing {}", desc.debugName);
    const auto pipeline = Create(device, root, desc);
    if (!pipeline.IsValid())
    {
        AIR_LOG(Error, "Warmup", "could not prepare {}", desc.debugName);
        return false;
    }
    device.DestroyPipeline(pipeline);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    if (seconds > 1.0)
    {
        AIR_LOG(Info, "Warmup", "{} ready in {:.3f} s", desc.debugName, seconds);
    }
    return true;
}

} // namespace

bool PrewarmPipelines(rhi::Device& device, const fs::path& root, std::string_view givenBatch, u32 part, u32 parts,
                      const fs::path& recipes, bool requireRecipes)
{
    const std::string batch = CurrentShaderKey(givenBatch);
    if (!part || part > parts)
    {
        return false;
    }
    const auto start = std::chrono::steady_clock::now();
    auto names = Inventory(root);
    std::sort(names.begin(), names.end());
    if (names.empty() || std::adjacent_find(names.begin(), names.end()) != names.end())
    {
        AIR_LOG(Error, "Warmup", "invalid or missing shader inventory in {}", root.string());
        return false;
    }
    const auto present = [&](const std::string& name) { return std::binary_search(names.begin(), names.end(), name); };
    const bool combined = batch == "game" || batch == "all";
    const bool collected = batch == "collected";
    u32 compute = 0, graphics = 0, rayTracing = 0, skipped = 0, failed = 0;
    u32 selected = 0, replayed = 0, stale = 0;
    std::vector<rhi::ComputePipelineDesc> kernels;
    std::vector<rhi::RayTracingPipelineDesc> libraries;
    std::vector<rhi::GraphicsPipelineDesc> raster;
    std::set<std::string> captured;
    std::error_code ec;
    if (requireRecipes || collected || (!recipes.empty() && fs::exists(recipes, ec)))
    {
        auto recorded = rhi::PipelineRecipes::Load(recipes);
        if (!recorded)
        {
            AIR_LOG(Warning, "Warmup", "missing or invalid pipeline recipes in {}", recipes.string());
            if (requireRecipes || collected)
            {
                return false;
            }
        }
        else
        {
            const auto rename = [](std::initializer_list<rhi::ShaderBlob*> stages)
            {
                for (rhi::ShaderBlob* stage : stages)
                {
                    stage->assetKey = CurrentShaderKey(stage->assetKey);
                }
            };
            for (auto& desc : recorded->compute)
            {
                rename({&desc.shader});
            }
            for (auto& desc : recorded->graphics)
            {
                rename({&desc.vertex, &desc.amplification, &desc.mesh, &desc.pixel});
            }
            for (auto& desc : recorded->rayTracing)
            {
                rename({&desc.library});
            }
            // Filter out retired shaders before allocating GPU resources. A recipe for the same
            // key on another backend must not be interpreted as a D3D12 pipeline.
            const auto use = [&](std::string_view type, std::initializer_list<const rhi::ShaderBlob*> stages,
                                 bool coversDefault = false)
            {
                if (!collected && !combined && batch != type &&
                    std::none_of(stages.begin(), stages.end(), [&](const auto* s) { return batch == s->assetKey; }))
                {
                    return false;
                }
                for (const auto* stage : stages)
                {
                    const auto& key = stage->assetKey;
                    if (key.empty())
                    {
                        continue;
                    }
                    if (!key.ends_with(".dxil") || !present(key))
                    {
                        ++stale;
                        AIR_LOG(Info, "Warmup", "skipping retired or incompatible shader {}", key);
                        return false;
                    }
                    if ((!device.GetCapabilities().meshShaders && key.ends_with(".ms.dxil")) ||
                        !Supported(device.GetCapabilities(), fs::path(key).stem().string()))
                    {
                        ++skipped;
                        return false;
                    }
                }
                if (coversDefault)
                {
                    captured.insert((*stages.begin())->assetKey);
                }
                if (selected++ % parts != part - 1)
                {
                    return false;
                }
                ++replayed;
                return true;
            };
            for (auto& desc : recorded->compute)
            {
                if (use("compute", {&desc.shader}, desc.shader.entryPoint == "Main"))
                    kernels.push_back(std::move(desc));
            }
            for (auto& desc : recorded->graphics)
            {
                if (use("graphics", {&desc.vertex, &desc.amplification, &desc.mesh, &desc.pixel}))
                    raster.push_back(std::move(desc));
            }
            for (auto& desc : recorded->rayTracing)
            {
                const fs::path key(desc.library.assetKey);
                const auto stem = key.stem().string();
                if (batch == "game" && key.parent_path() == "raytracing" && ReferenceLibrary(stem))
                {
                    continue;
                }
                bool coversDefault = true;
#if AIR_WARMUP_RAYTRACING
                if (key.parent_path() == "raytracing" && (GameLibrary(stem) || ReferenceLibrary(stem)))
                {
                    auto fallback = pt::TracePipelineDesc();
                    fallback.library.assetKey = desc.library.assetKey;
                    coversDefault = rhi::PipelineRecipes::SameLayout(desc, fallback);
                }
#endif
                if (use("raytracing", {&desc.library}, coversDefault))
                {
                    libraries.push_back(std::move(desc));
                }
            }
            AIR_LOG(Info, "Warmup", "collected recipes: selected={}, retired={}, file={}", replayed, stale,
                    recipes.string());
        }
    }

    // Add the unobserved compute kernels and known library layouts. A new graphics pass or a
    // library with its own exports is described by its actual first successful creation.
#if AIR_WARMUP_RAYTRACING
    const bool haveGraphics = present("renderer/RasterInstance.vs.dxil");
#else
    const bool haveGraphics = false; // the rasterizer's shaders are there, but nothing draws with them
#endif
    for (const auto& name : names)
    {
        if (collected || !name.ends_with(".dxil") || captured.contains(name))
        {
            continue;
        }
        const fs::path key(name);
        const auto stem = key.stem().string();
        const bool library = stem.ends_with(".lib");
        if (!library && !stem.ends_with(".cs"))
        {
            continue;
        }
        if ((!combined && batch != name && batch != (library ? "raytracing" : "compute")) ||
            (batch == "game" && library && !GameLibrary(stem)))
        {
            continue;
        }
        if (selected++ % parts != part - 1)
        {
            continue;
        }
        if (!Supported(device.GetCapabilities(), stem))
        {
            AIR_LOG(Info, "Warmup", "unsupported on this adapter: {}", name);
            ++skipped;
            continue;
        }
        if (library)
        {
#if AIR_WARMUP_RAYTRACING
            if (key.parent_path() == "raytracing" && (GameLibrary(stem) || ReferenceLibrary(stem)))
            {
                auto desc = pt::TracePipelineDesc();
                desc.library.assetKey = name;
                desc.debugName = name;
                libraries.push_back(std::move(desc));
                continue;
            }
#endif
            AIR_LOG(Warning, "Warmup", "no captured ray tracing exports for {}", name);
            ++skipped;
        }
        else
        {
            rhi::ComputePipelineDesc desc;
            desc.shader.assetKey = name;
            desc.shader.entryPoint = "Main";
            desc.debugName = name;
            kernels.push_back(std::move(desc));
        }
    }

    // Bound simultaneous driver work. A single large ray tracing library can already consume
    // significant memory. Keep those serial and only parallelize independent compute jobs.
    std::atomic<size_t> next{0};
    std::vector<u8> ready(kernels.size());
    TaskSystem::Global().ParallelFor(u32(std::min<size_t>(kernels.size(), 4)),
                                     [&](u32)
                                     {
                                         for (size_t i = next++; i < kernels.size(); i = next++)
                                         {
                                             ready[i] = PrepareOne(device, root, std::move(kernels[i]));
                                         }
                                     });
    compute = u32(std::count(ready.begin(), ready.end(), u8(1)));
    failed += u32(kernels.size()) - compute;
    for (auto& desc : libraries)
    {
        if (PrepareOne(device, root, std::move(desc)))
        {
            ++rayTracing;
        }
        else
        {
            ++failed;
        }
    }
    if (part == 1 && haveGraphics && (combined || batch == "graphics"))
    {
#if AIR_WARMUP_RAYTRACING
        graphics = pt::PrewarmGraphicsPipelines(device, root / "raytracing");
#endif
        if (!graphics)
        {
            AIR_LOG(Error, "Warmup", "incomplete graphics pipeline set");
            ++failed;
        }
    }
    for (auto& desc : raster)
    {
        if (PrepareOne(device, root, std::move(desc)))
            ++graphics;
        else
            ++failed;
    }
    u32 denoisers = 0;
    if (part == 1 && (combined || batch == "nrd") &&
        std::binary_search(names.begin(), names.end(), "nrd/Prepare.cs.dxil"))
    {
        // These compute shaders ship inside the feature. Initialize both real configurations
        // with small scratch textures. The PSOs and custom root signatures are resolution independent.
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        const renderer::FeatureInitContext context{device, TaskSystem::Global(), root / "nrd", 64, 64, 64, 64};
        for (const auto* mode : {"0", "1"})
        {
            auto feature = registry.Create("nrd");
            if (!feature || !feature->Parameters().Set("denoiser", mode) || !feature->Initialize(context))
            {
                ++failed;
                AIR_LOG(Error, "Warmup", "could not prepare nrd mode {}", mode);
                continue;
            }
            ++denoisers;
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    AIR_LOG(Info, "Warmup",
            "{}: compute={}, graphics={}, raytracing={}, denoisers={}, unsupported={}, failed={}, {:.3f} s", batch,
            compute, graphics, rayTracing, denoisers, skipped, failed, seconds);
    if (compute + graphics + rayTracing + denoisers == 0 && !(parts > 1 && (selected || (haveGraphics && combined))))
    {
        AIR_LOG(Error, "Warmup", "no supported pipelines matched '{}'", batch);
        return false;
    }
    return failed == 0;
}

} // namespace air::editor
