// Skinned meshes (renderer::Figure, Animation.h; docs/architecture.md §8.40): what Skinning.hlsl reads to pose a
// figure's part, and the matrices its CPU twin and the animation runtime share. Shared by C++ and HLSL.
#ifndef AIR_RENDERER_SKINNING_SHARED_H
#define AIR_RENDERER_SKINNING_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

// A row-major 3 x 4 transform (rotation, scale, shear and translation): a joint's place in its figure, or an entry
// of a skin's palette (what moves the vertices bound to a joint from the pose they were bound in to this one).
struct JointMatrix
{
    float4 row0;
    float4 row1;
    float4 row2;
};

// A vertex's four influences: entries of its skin's palette (renderer::Skin::joints) in 16 bits each, the first in
// the low half, and their weights in 16-bit fixed point, which sum to kSkinWeightOne (an entry of weight 0 is 0).
struct SkinVertex
{
    uint joints01;
    uint joints23;
    uint weights01;
    uint weights23;
};
// InstanceData flag. On these parts normalToWorld0.w holds the previous position SRV
// index as an exact float, or -1 when only the rigid transform changed.
AIR_CONST uint kInstanceSkinned = 32u;
AIR_CONST uint kSkinWeightOne = 65535u;
AIR_CONST uint kMaxSkinJoints = 65536u; // palette entries a SkinVertex can name

// Skinning.hlsl's constants: one part of a figure, posed by two palettes in the frame's upload memory.
struct SkinningConstants
{
    uint restVertices;      // StructuredBuffer<Vertex>: the mesh as it was bound
    uint influences;        // StructuredBuffer<SkinVertex>
    uint skinnedVertices;   // RWStructuredBuffer<Vertex>: the mesh in this frame's pose (InstanceData::vertexBuffer)
    uint previousPositions; // RWStructuredBuffer<float3>: where the pose shown before had them
    uint palettes;          // ByteAddressBuffer: JointMatrix per palette entry...
    uint paletteOffset;     // ...this frame's from this byte on...
    uint previousOffset;    // ...and those of the pose shown before from this one
    uint vertexCount;
};

#ifdef __cplusplus
static_assert(sizeof(JointMatrix) == 48);
static_assert(sizeof(SkinVertex) == 16);
static_assert(sizeof(SkinningConstants) == 32);
} // namespace air::gpu
#endif

#endif // AIR_RENDERER_SKINNING_SHARED_H
