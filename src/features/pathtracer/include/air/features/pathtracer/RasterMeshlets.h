#pragma once

// Mesh instances drawn by a mesh shader (RasterMeshlets.hlsl; PrimaryRaster, docs/architecture.md §8.23): each
// mesh's triangles cut, in their order, into meshlets of at most kRasterMeshletMaxTriangles triangles that use at most
// kRasterMeshletMaxVertices vertices. A meshlet's triangle t is its mesh's triangle firstTriangle + t, so the
// visibility buffer keeps the ids the rays' hits use; its vertices are loaded once for all its triangles (a vertex
// shader walking the index buffer loads every corner), and its sphere lets the raster cull (RasterCull.hlsl) skip it
// like a cluster: outside the view, or behind the depth pyramid.

#include "air/core/Types.h"
#include "air/renderer/shader/SceneShared.h"

#include <span>
#include <vector>

namespace air::pt
{

inline constexpr u32 kRasterMeshletMaxTriangles = 128; // gpu::kClusterMaxTriangles: the mesh shader's output
inline constexpr u32 kRasterMeshletMaxVertices = 256;  // gpu::kClusterMaxVertices

// gpu::RasterMeshlet (RasterShared.h), as the GPU reads it.
struct RasterMeshlet
{
    hlsl::float3 center; // object space: a sphere around its vertices
    float radius = 0.0f;
    u32 firstTriangle = 0;
    u32 counts = 0;       // vertices | triangles << 16
    u32 vertexOffset = 0; // into RasterMeshlets::vertices
    u32 triangleOffset = 0;
};

struct RasterMeshlets
{
    std::vector<RasterMeshlet> meshlets;
    std::vector<u32> vertices;  // per meshlet its vertices' indices in the mesh's vertex buffer
    std::vector<u32> triangles; // per triangle its corners' indices into its meshlet's vertices, 8 bits each
};

// Appends a mesh's meshlets to `out`; returns how many.
u32 AppendRasterMeshlets(std::span<const u32> indices, std::span<const air::gpu::Vertex> vertices, RasterMeshlets& out);

} // namespace air::pt
