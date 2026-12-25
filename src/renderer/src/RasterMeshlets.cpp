#include "air/renderer/RasterMeshlets.h"

#include "air/renderer/shader/RasterShared.h"

#include "air/core/Assert.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace air::pt
{

static_assert(sizeof(RasterMeshlet) == sizeof(gpu::RasterMeshlet));
static_assert(offsetof(RasterMeshlet, firstTriangle) == offsetof(gpu::RasterMeshlet, firstTriangle));
static_assert(offsetof(RasterMeshlet, triangleOffset) == offsetof(gpu::RasterMeshlet, triangleOffset));
static_assert(kRasterMeshletMaxTriangles == air::gpu::kClusterMaxTriangles);
static_assert(kRasterMeshletMaxVertices == air::gpu::kClusterMaxVertices);

u32 AppendRasterMeshlets(std::span<const u32> indices, std::span<const air::gpu::Vertex> vertices, RasterMeshlets& out)
{
    const u32 triangles = u32(indices.size() / 3);
    // Per vertex of the mesh: its index in the open meshlet + 1, valid while its stamp is the meshlet's.
    std::vector<u32> local(vertices.size(), 0);
    std::vector<u32> stamp(vertices.size(), ~0u);
    const u32 first = u32(out.meshlets.size());
    RasterMeshlet m;
    const auto close = [&]
    {
        const u32 count = m.counts & 0xFFFFu;
        hlsl::float3 lo(1e30f);
        hlsl::float3 hi(-1e30f);
        for (u32 v = 0; v < count; ++v)
        {
            const hlsl::float3 p = vertices[out.vertices[m.vertexOffset + v]].position;
            lo = hlsl::min(lo, p);
            hi = hlsl::max(hi, p);
        }
        m.center = (lo + hi) * 0.5f;
        float radius = 0.0f;
        for (u32 v = 0; v < count; ++v)
        {
            radius = std::max(radius, hlsl::length(vertices[out.vertices[m.vertexOffset + v]].position - m.center));
        }
        m.radius = radius * 1.0001f + 1e-6f; // every vertex inside, whatever the rounding
        out.meshlets.push_back(m);
    };
    for (u32 t = 0; t < triangles; ++t)
    {
        const u32 meshlet = u32(out.meshlets.size());
        const u32 corners[3] = {indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]};
        AIR_CHECK(corners[0] < vertices.size() && corners[1] < vertices.size() && corners[2] < vertices.size(),
                  "triangle {} of a mesh of {} vertices names a vertex past them", t, vertices.size());
        u32 added = 0;
        for (u32 c = 0; c < 3; ++c)
        {
            const bool repeated = (c > 0 && corners[c] == corners[0]) || (c > 1 && corners[c] == corners[1]);
            added += stamp[corners[c]] != meshlet && !repeated ? 1 : 0;
        }
        const u32 vertexCount = m.counts & 0xFFFFu;
        const u32 triangleCount = m.counts >> 16;
        if (triangleCount > 0 &&
            (triangleCount == kRasterMeshletMaxTriangles || vertexCount + added > kRasterMeshletMaxVertices))
        {
            close();
            m = {};
            t -= 1; // this triangle opens the next meshlet
            continue;
        }
        if (triangleCount == 0)
        {
            m.firstTriangle = t;
            m.vertexOffset = u32(out.vertices.size());
            m.triangleOffset = u32(out.triangles.size());
        }
        u32 packed = 0;
        for (u32 c = 0; c < 3; ++c)
        {
            if (stamp[corners[c]] != meshlet)
            {
                stamp[corners[c]] = meshlet;
                local[corners[c]] = m.counts & 0xFFFFu;
                out.vertices.push_back(corners[c]);
                m.counts += 1;
            }
            packed |= local[corners[c]] << (8 * c);
        }
        out.triangles.push_back(packed);
        m.counts += 1u << 16;
    }
    if ((m.counts >> 16) > 0)
    {
        close();
    }
    return u32(out.meshlets.size()) - first;
}

} // namespace air::pt
