// The mesh instances' meshlets of the rasterized first surface (RasterMeshlets.h, docs/architecture.md §8.23): every
// triangle once, in its mesh's order (the visibility buffer's ids are the mesh's triangles), within the mesh shader's
// limits, and inside its meshlet's sphere.

#include "TestHelpers.h"

#include "air/features/pathtracer/RasterMeshlets.h"

#include <algorithm>
#include <utility>
#include <vector>

using namespace air;
using namespace airtest;
using hlsl::float3;

namespace
{

// A grid of quads in the xz plane, its triangles in rows (neighbours share vertices).
void MakeGrid(u32 quads, std::vector<gpu::Vertex>& vertices, std::vector<u32>& indices)
{
    for (u32 z = 0; z <= quads; ++z)
    {
        for (u32 x = 0; x <= quads; ++x)
        {
            gpu::Vertex v{};
            v.position = float3(float(x), 0.1f * float((x * 7 + z * 3) % 5), float(z));
            vertices.push_back(v);
        }
    }
    for (u32 z = 0; z < quads; ++z)
    {
        for (u32 x = 0; x < quads; ++x)
        {
            const u32 a = z * (quads + 1) + x;
            indices.insert(indices.end(), {a, a + quads + 1, a + 1, a + 1, a + quads + 1, a + quads + 2});
        }
    }
}

void ExpectMeshletsCover(const std::vector<gpu::Vertex>& vertices, const std::vector<u32>& indices, u32 count,
                         u32 first, const pt::RasterMeshlets& m)
{
    u32 next = 0;
    for (u32 k = first; k < first + count; ++k)
    {
        const pt::RasterMeshlet& meshlet = m.meshlets[k];
        const u32 vertexCount = meshlet.counts & 0xFFFFu;
        const u32 triangleCount = meshlet.counts >> 16;
        EXPECT(meshlet.firstTriangle == next); // in order, none left out
        EXPECT(triangleCount > 0 && triangleCount <= pt::kRasterMeshletMaxTriangles);
        EXPECT(vertexCount > 0 && vertexCount <= pt::kRasterMeshletMaxVertices);
        for (u32 t = 0; t < triangleCount; ++t)
        {
            const u32 corners = m.triangles[meshlet.triangleOffset + t];
            for (u32 c = 0; c < 3; ++c)
            {
                const u32 local = (corners >> (8 * c)) & 0xFFu;
                EXPECT(local < vertexCount);
                const u32 vertex = m.vertices[meshlet.vertexOffset + local];
                EXPECT(vertex == indices[(meshlet.firstTriangle + t) * 3 + c]); // the mesh's own triangle
                EXPECT(hlsl::length(vertices[vertex].position - meshlet.center) <= meshlet.radius);
            }
        }
        next += triangleCount;
    }
    EXPECT(next == indices.size() / 3);
}

} // namespace

TEST(RasterMeshlet_CutEveryTriangleOnceInItsMeshsOrder)
{
    pt::RasterMeshlets m;
    std::vector<gpu::Vertex> grid;
    std::vector<u32> gridIndices;
    MakeGrid(40, grid, gridIndices);
    const u32 gridCount = pt::AppendRasterMeshlets(gridIndices, grid, m);
    // Neighbouring triangles share vertices: a meshlet takes the most triangles it may.
    EXPECT(gridCount ==
           (u32(gridIndices.size() / 3) + pt::kRasterMeshletMaxTriangles - 1) / pt::kRasterMeshletMaxTriangles);
    ExpectMeshletsCover(grid, gridIndices, gridCount, 0, m);

    // A soup whose triangles share nothing: the vertex limit cuts the meshlets; a degenerate triangle repeats a corner.
    std::vector<gpu::Vertex> soup;
    std::vector<u32> soupIndices;
    for (u32 t = 0; t < 300; ++t)
    {
        for (u32 c = 0; c < 3; ++c)
        {
            gpu::Vertex v{};
            v.position = float3(float(t), float(c), float((t * 13) % 7));
            soup.push_back(v);
        }
        soupIndices.insert(soupIndices.end(), {t * 3 + 2, t * 3, t == 17 ? t * 3 : t * 3 + 1});
    }
    const u32 first = u32(m.meshlets.size());
    const u32 soupCount = pt::AppendRasterMeshlets(soupIndices, soup, m);
    EXPECT(soupCount == 4); // 85, 85, 85 (255 vertices of 256), 45
    ExpectMeshletsCover(soup, soupIndices, soupCount, first, m);
    EXPECT((m.meshlets[first + 3].counts >> 16) == 300 - 3 * 85);
}
