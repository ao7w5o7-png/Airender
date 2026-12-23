// renderer::CheckOcean (Ocean.h): the GPU's sea against its CPU twin, field by field and vertex by vertex.

#include "air/core/Log.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/Ocean.h"
#include "air/renderer/OceanSurface.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/Transfer.h"
#include "air/renderer/shader/DynamicsShared.h"

#include "OceanScene.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>

namespace air::renderer
{

using hlsl::float3;
using hlsl::float4;
using rhi::Access;

OceanCheckResult CheckOcean(rhi::Device& device, TaskSystem& tasks, const std::filesystem::path& shaderRoot,
                            SceneDesc desc, u32 frames, bool shelter)
{
    OceanCheckResult result;
    if (device.GetBackend() == rhi::Backend::Null)
    {
        result.why = "the Null device runs no shaders";
        return result;
    }
    if (!device.GetCapabilities().clusteredGeometry)
    {
        result.why = "the sea's surface needs DeviceCaps::clusteredGeometry";
        return result;
    }
    AIR_CHECK(desc.sea.enabled, "CheckOcean: '{}' has no sea", desc.name);
    // A rotated basin crosses part of the 8 x 8 sample grid, including its edge
    // and open water. The sea and the camera retain separate render origins.
    if (shelter)
        desc.sea.basin = {desc.camera.position.x + 7.0f, desc.camera.position.z - 8.0f, 0.015f, 0.020f};
    u64 geometryVersion = 0;
    u64 motionVersion = 0;
    OceanScene ocean(device, desc, {}, {}, 0, &geometryVersion, &motionVersion);
    ocean.SetTimeStep(1.0f / 60.0f);
    // The render origin away from the surface's anchor (which stays at the scene's zero, a grid step from it): the
    // sea's instance lies at the anchor less the origin, and what samples it in the GPU's coordinates takes that off.
    // The move writes the sea's InstanceData into the scene's: a buffer of one here.
    const rhi::BufferHandle instances = device.CreateBuffer(
        {.size = sizeof(gpu::InstanceData),
         .stride = sizeof(gpu::InstanceData),
         .usage = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::CopyDst,
         .debugName = "OceanCheck.Instances"});
    ocean.SetSceneInstances(instances);
    const WorldPosition origin{1024.0, 0.0, -2048.0};
    ocean.MoveOrigin(origin);

    LazyComputePipeline read;
    read.Load(device, shaderRoot / "renderer", "OceanCheck.cs", "OceanCheck.Read", sizeof(gpu::OceanCheckConstants));
    LazyComputePipeline water;
    water.Load(device, shaderRoot / "renderer", "OceanCheckWater.cs", "OceanCheck.Water",
               sizeof(gpu::DynamicsConstants));
    if (!read.IsAvailable() || !water.IsAvailable())
    {
        result.why = "OceanCheck.cs or OceanCheckWater.cs is missing (build the renderer's shaders)";
        device.DestroyBuffer(instances);
        return result;
    }
    const rhi::PipelineHandle pipeline = read.Get(device);
    const rhi::PipelineHandle waterPipeline = water.Get(device);

    Ocean twin(ocean.Waves(), desc.sea.cascades);
    const u32 n = twin.Resolution();
    const u32 cascades = twin.CascadeCount();
    const u32 mips = twin.Mips();
    std::vector<u32> mipOffsets(mips + 1, 0);
    for (u32 m = 0; m < mips; ++m)
    {
        mipOffsets[m + 1] = mipOffsets[m] + (n >> m) * (n >> m);
    }
    const u32 cascadeTexels = mipOffsets[mips];
    const u64 fieldBytes = u64(cascadeTexels) * cascades * sizeof(float4);
    const rhi::BufferUsage usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource;
    const rhi::BufferHandle outputs[3] = {
        device.CreateBuffer({.size = fieldBytes, .usage = usage, .debugName = "OceanCheck.Displacement"}),
        device.CreateBuffer({.size = fieldBytes, .usage = usage, .debugName = "OceanCheck.Derivatives"}),
        device.CreateBuffer({.size = fieldBytes, .usage = usage, .debugName = "OceanCheck.Shading"})};
    // The twin steps the foam as the sea does: from nothing at the first frame, then a frame's time at a time.
    const OceanSettings settings;
    const float frameStep = 1.0f / 60.0f;

    Camera camera = desc.camera;
    camera.position = camera.position - origin.ToFloat(); // in the GPU's coordinates
    // The points the bodies' surface is read at: 8 x 8 within 40 m of the camera, in the GPU's coordinates.
    constexpr u32 kWaterPoints = 64;
    float4 points[kWaterPoints];
    for (u32 i = 0; i < kWaterPoints; ++i)
    {
        const u32 column = i % 8, row = i / 8;
        points[i] = float4(camera.position.x + (float(column) - 3.5f) * 11.3f, 0.0f,
                           camera.position.z + (float(row) - 3.5f) * 9.7f, 0.0f);
    }
    const rhi::BufferHandle waterOutput = CreateBufferWithData(
        device,
        {.size = sizeof(points), .stride = sizeof(float4), .usage = usage, .debugName = "OceanCheck.WaterPoints"},
        points, sizeof(points));
    for (u32 frame = 0; frame < std::max(frames, 1u); ++frame)
    {
        rdg::RenderGraph graph(device);
        Blackboard blackboard;
        // The sea reads the scene's wake settings even in this standalone pass.
        // Use the same description as OceanScene so the foam matches the CPU twin.
        const GpuScene scene{.desc = &desc};
        FrameContext context{.device = device,
                             .tasks = tasks,
                             .graph = graph,
                             .scene = scene,
                             .camera = camera,
                             .blackboard = blackboard,
                             .width = 1280,
                             .height = 720,
                             .frameIndex = frame,
                             .renderWidth = 1280,
                             .renderHeight = 720};
        OceanScene::Handover handover;
        ocean.AddOceanPasses(context, shaderRoot, handover);
        const float dt = frame == 0 ? 0.0f : frameStep;
        twin.Evaluate(ocean.Time());
        twin.StepFoam(dt, Ocean::FoamDecay(dt, settings.foamLifetime), settings.foamRate);
        if (frame + 1 >= frames)
        {
            // The fields as this frame made them, every mip of every cascade.
            const OceanScene::Fields& fields = ocean.LastFields();
            const rdg::TextureRef sources[3] = {fields.displacement[ocean.Parity()], fields.derivatives,
                                                fields.shading};
            for (u32 f = 0; f < 3; ++f)
            {
                const rdg::BufferRef out = graph.ImportBuffer(outputs[f], Access::None, Access::SRVCompute);
                const rdg::TextureRef source = sources[f];
                graph.AddPass(
                    "OceanCheck.Read", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
                    [&](rdg::PassBuilder& b)
                    {
                        b.Read(source, Access::SRVCompute);
                        b.Write(out, Access::UAVCompute);
                    },
                    [=](rdg::PassContext& ctx)
                    {
                        for (u32 m = 0; m < mips; ++m)
                        {
                            const gpu::OceanCheckConstants c{.field = ctx.SRV(source),
                                                             .output = ctx.UAV(out),
                                                             .resolution = n,
                                                             .mip = m,
                                                             .cascadeTexels = cascadeTexels,
                                                             .mipOffset = mipOffsets[m]};
                            ctx.cmd.SetPipeline(pipeline);
                            ctx.cmd.PushConstants(&c, sizeof(c));
                            const u32 size = n >> m;
                            ctx.cmd.Dispatch((size + 7) / 8, (size + 7) / 8, cascades);
                        }
                    });
            }
        }
        if (frame + 1 >= frames)
        {
            // The bodies' surface at the points, as the dynamics read the sea (seaStep 0: no motion ahead).
            gpu::DynamicsFrame f{};
            f.sea = device.GetBindlessSRV(ocean.Info());
            f.seaTranslation = ocean.LastTranslation();
            f.leaves = device.GetBindlessUAV(waterOutput);
            f.leafCount = kWaterPoints;
            const rdg::UploadAllocator::Allocation data = graph.AllocateUpload(sizeof(f), 16);
            std::memcpy(data.cpu, &f, sizeof(f));
            const gpu::DynamicsConstants constants{.frameData = data.srv, .frameOffset = u32(data.offset)};
            const OceanScene::Fields& fields = ocean.LastFields();
            const rdg::BufferRef out = graph.ImportBuffer(waterOutput, Access::SRVCompute, Access::SRVCompute);
            graph.AddPass(
                "OceanCheck.Water", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
                [&](rdg::PassBuilder& b)
                {
                    OceanScene::DeclareFieldReads(b, fields);
                    b.Write(out, Access::UAVCompute);
                },
                [=](rdg::PassContext& ctx)
                {
                    ctx.cmd.SetPipeline(waterPipeline);
                    ctx.cmd.PushConstants(&constants, sizeof(constants));
                    ctx.cmd.Dispatch(1, 1, 1);
                });
        }
        device.WaitForFence(rhi::QueueType::Graphics, graph.Execute());
    }
    result.time = ocean.Time();

    // The bodies' surface against the twin's at the same places of the sea: a point's GPU coordinates less the sea's
    // translation, from the anchor (DynamicsWater samples the waves over 5 cm, the twin at full resolution).
    {
        const std::vector<u8> samples = ReadbackBuffer(device, waterOutput, Access::SRVCompute);
        AIR_CHECK(samples.size() >= sizeof(points), "the sea's check read {} bytes", samples.size());
        const float4* gpu = reinterpret_cast<const float4*>(samples.data());
        const float3 t = ocean.LastTranslation();
        const OceanSurface& surface = ocean.Surface();
        for (u32 i = 0; i < kWaterPoints; ++i)
        {
            if (gpu[i].w != 1.0f)
            {
                continue;
            }
            const double x = surface.AnchorX() + double(points[i].x - t.x);
            const double z = surface.AnchorZ() + double(points[i].z - t.z);
            // Resolve the reference in scene space without borrowing the GPU header or its anchor.
            ::air::gpu::OceanShallowConstants waterColumn{};
            waterColumn.shelter = desc.sea.basin.Relative(x, z);
            float4 gain, horizontal;
            float surf;
            ::air::gpu::OceanLocalFactors(waterColumn, cascades, 0, 0, 0, 0, gain, horizontal, surf);
            const float expected = surface.SeaLevel() + t.y + twin.HeightAt(x, z, gain);
            result.waterError =
                std::max(result.waterError, std::isfinite(gpu[i].x) ? std::abs(gpu[i].x - expected) : 1e30f);
            ++result.waterPoints;
        }
    }
    device.DestroyBuffer(waterOutput);
    device.DestroyBuffer(instances);
    water.Destroy(device);

    // The fields: the largest difference against the field's largest value, per field and component.
    const std::vector<u8> gpuFields[3] = {ReadbackBuffer(device, outputs[0], Access::SRVCompute),
                                          ReadbackBuffer(device, outputs[1], Access::SRVCompute),
                                          ReadbackBuffer(device, outputs[2], Access::SRVCompute)};
    for (u32 f = 0; f < 3; ++f)
    {
        AIR_CHECK(gpuFields[f].size() >= fieldBytes, "the sea's check read {} bytes", gpuFields[f].size());
        const float4* gpu = reinterpret_cast<const float4*>(gpuFields[f].data());
        float largest[4] = {};
        float error[4] = {};
        for (u32 c = 0; c < cascades; ++c)
        {
            const float4* cpu =
                f == 0 ? twin.Displacement(c, 0) : (f == 1 ? twin.Derivatives(c, 0) : twin.Shading(c, 0));
            for (u32 i = 0; i < cascadeTexels; ++i)
            {
                const float4 a = gpu[size_t(c) * cascadeTexels + i];
                const float4 b = cpu[i];
                const float va[4] = {a.x, a.y, a.z, a.w};
                const float vb[4] = {b.x, b.y, b.z, b.w};
                for (u32 k = 0; k < 4; ++k)
                {
                    largest[k] = std::max(largest[k], std::abs(vb[k]));
                    error[k] = std::max(error[k], std::isfinite(va[k]) ? std::abs(va[k] - vb[k]) : 1e30f);
                }
            }
        }
        for (u32 k = 0; k < 4; ++k)
        {
            float& worst = f < 2 ? result.fieldError : result.shadingError;
            worst = std::max(worst, error[k] / std::max(largest[k], 1e-6f));
        }
    }

    // The vertices of the cut's nodes with waves against the twin's (the flat ones were made in earlier frames).
    const TemplateSurface& clusters = ocean.Clusters();
    const std::vector<u8> pool = ReadbackBuffer(device, clusters.VertexPool(), Access::SRVCompute);
    const OceanSurface& surface = ocean.Surface();
    float3 positions[gpu::kTerrainNodeVertices];
    float3 normals[gpu::kTerrainNodeVertices];
    for (u32 slot : clusters.CutSlots())
    {
        const QuadtreeNode& node = clusters.Node(slot);
        if (node.level >= surface.FlatLevel())
        {
            continue;
        }
        surface.MakeVertices(twin, surface.Job(node, slot, ocean.SlotCorners(slot)), positions, normals,
                             &ocean.LastMorph());
        const auto* vertices =
            reinterpret_cast<const gpu::TerrainVertex*>(pool.data() + u64(slot) * TemplateSurface::kVertexBytes);
        for (u32 v = 0; v < gpu::kTerrainNodeVertices; ++v)
        {
            const gpu::TerrainVertex& g = vertices[v];
            result.vertexError = std::max(result.vertexError, hlsl::length(g.position - positions[v]));
            const float cosine = std::clamp(hlsl::dot(gpu::TerrainDecodeNormal(g.normal), normals[v]), -1.0f, 1.0f);
            result.normalError = std::max(result.normalError, std::acos(cosine));
            result.vertexScale = std::max(result.vertexScale, double(std::abs(positions[v].y - surface.SeaLevel())));
        }
        ++result.nodes;
    }
    for (rhi::BufferHandle b : outputs)
    {
        device.DestroyBuffer(b);
    }
    read.Destroy(device);
    result.ran = true;
    // Float error: the FFTs' sums of 256 x 256 terms rounded in another order (a few ulps of the largest value), the
    // shading's half floats (a rounding the other way: 1e-3 of a value) and the foam, which grows from the Jacobian's
    // small differences, the normals packed into 32 bits (TerrainEncodeNormal: about 1e-3 radians).
    // The bodies' surface: 1 cm (what the 5 cm filter takes off the finest waves; sampled a kilometre away it was off
    // by tenths of a metre).
    result.passed = result.nodes > 0 && result.fieldError < 1e-4f && result.shadingError < 1e-2f &&
                    result.vertexError < 2e-3f && result.normalError < 0.01f && result.waterPoints == kWaterPoints &&
                    result.waterError < 0.01f;
    return result;
}

} // namespace air::renderer
