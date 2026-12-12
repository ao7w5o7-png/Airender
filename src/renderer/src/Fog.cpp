#include "air/renderer/Fog.h"

#include "air/renderer/shader/SceneShared.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace air::renderer
{

void FluidCells(const Fluid& fluid, u32& x, u32& y, u32& z, float& cellSize)
{
    const float longest = std::max({fluid.size.x, fluid.size.y, fluid.size.z, 0.01f});
    const u32 resolution = std::clamp(fluid.resolution, 8u, 256u);
    cellSize = longest / float(resolution);
    const auto cells = [&](float extent) { return std::clamp(u32(std::ceil(extent / cellSize - 1e-3f)), 4u, 256u); };
    x = cells(fluid.size.x);
    y = cells(fluid.size.y);
    z = cells(fluid.size.z);
}

namespace
{

hlsl::float3 Relative(hlsl::float3 p, double ox, double oy, double oz)
{
    return {float(double(p.x) - ox), float(double(p.y) - oy), float(double(p.z) - oz)};
}

bool Counts(const Fluid& f)
{
    return f.enabled && f.density > 0.0f;
}

} // namespace

std::vector<gpu::FogMedium> MakeFogMedia(const Fog& fog, double originX, double originY, double originZ, bool fluids)
{
    std::vector<gpu::FogMedium> media;
    if (fog.layer.enabled && fog.layer.density > 0.0f)
    {
        const FogLayer& l = fog.layer;
        gpu::FogMedium m{};
        m.type = gpu::kFogLayer;
        m.center = Relative({0.0f, l.height, 0.0f}, originX, originY, originZ);
        m.axisX = {1.0f, 0.0f, 0.0f};
        m.density = l.density;
        m.edge = std::max(l.falloff, 0.1f);
        m.albedo = std::clamp(l.albedo, 0.0f, 1.0f);
        m.anisotropy = std::clamp(l.anisotropy, -0.95f, 0.95f);
        m.noise = std::clamp(l.noise, 0.0f, 1.0f);
        m.noiseFrequency = 1.0f / std::max(l.noiseScale, 0.01f);
        m.texture = gpu::kInvalidIndex;
        m.majorant = m.density * (1.0f + m.noise);
        media.push_back(m);
    }
    for (const FogVolume& v : fog.volumes)
    {
        if (!v.enabled || v.density <= 0.0f || media.size() >= gpu::kMaxFogMedia)
        {
            continue;
        }
        const float yaw = v.yaw * std::numbers::pi_v<float> / 180.0f;
        gpu::FogMedium m{};
        m.type = v.shape == FogShape::Ellipsoid ? gpu::kFogEllipsoid : gpu::kFogBox;
        m.center = Relative(v.position, originX, originY, originZ);
        m.halfExtent = {0.5f * std::max(v.size.x, 0.01f), 0.5f * std::max(v.size.y, 0.01f),
                        0.5f * std::max(v.size.z, 0.01f)};
        m.axisX = {std::cos(yaw), 0.0f, std::sin(yaw)};
        m.density = v.density;
        m.edge = std::max(v.edge, 0.0f);
        m.albedo = std::clamp(v.albedo, 0.0f, 1.0f);
        m.anisotropy = std::clamp(v.anisotropy, -0.95f, 0.95f);
        m.noise = std::clamp(v.noise, 0.0f, 1.0f);
        m.noiseFrequency = 1.0f / std::max(v.noiseScale, 0.01f);
        m.texture = gpu::kInvalidIndex;
        m.majorant = m.density * (1.0f + m.noise);
        media.push_back(m);
    }
    for (const Fluid& f : fog.fluids)
    {
        if (!fluids || !Counts(f) || media.size() >= gpu::kMaxFogMedia)
        {
            continue;
        }
        u32 nx;
        u32 ny;
        u32 nz;
        float cell;
        FluidCells(f, nx, ny, nz, cell);
        gpu::FogMedium m{};
        m.type = gpu::kFogGrid;
        m.halfExtent = {0.5f * float(nx) * cell, 0.5f * float(ny) * cell, 0.5f * float(nz) * cell};
        m.center = Relative({f.position.x, f.position.y + m.halfExtent.y, f.position.z}, originX, originY, originZ);
        m.axisX = {1.0f, 0.0f, 0.0f};
        m.density = f.density;
        m.albedo = std::clamp(f.albedo, 0.0f, 1.0f);
        m.anisotropy = std::clamp(f.anisotropy, -0.95f, 0.95f);
        m.noiseFrequency = 1.0f;
        m.texture = gpu::kInvalidIndex;
        m.gridX = nx;
        m.gridY = ny;
        m.gridZ = nz;
        m.majorant = f.density;
        media.push_back(m);
    }
    return media;
}

std::vector<u32> FogMediaFluids(const Fog& fog)
{
    std::vector<u32> fluids;
    size_t count = (fog.layer.enabled && fog.layer.density > 0.0f) ? 1 : 0;
    for (const FogVolume& v : fog.volumes)
    {
        count += v.enabled && v.density > 0.0f ? 1 : 0;
    }
    for (size_t i = 0; i < fog.fluids.size(); ++i)
    {
        if (Counts(fog.fluids[i]) && count < gpu::kMaxFogMedia)
        {
            fluids.push_back(u32(i));
            ++count;
        }
    }
    return fluids;
}

} // namespace air::renderer
