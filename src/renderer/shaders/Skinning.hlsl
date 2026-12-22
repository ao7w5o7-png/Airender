// One thread per vertex. Sample the two palettes against the same rest vertex to keep
// motion correct on the first frame, after a skipped update and on a change of clip.
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/Skinning.hlsli"

[[vk::push_constant]] ConstantBuffer<SkinningConstants> g : register(b0);

JointMatrix ReadJoint(uint base, uint joint)
{
    ByteAddressBuffer palettes = ResourceDescriptorHeap[g.palettes];
    uint at = base + joint * 48u;
    JointMatrix m;
    m.row0 = asfloat(palettes.Load4(at));
    m.row1 = asfloat(palettes.Load4(at + 16u));
    m.row2 = asfloat(palettes.Load4(at + 32u));
    return m;
}

JointMatrix Deform(uint offset, SkinVertex skin)
{
    return SkinBlend(ReadJoint(offset, SkinJoint(skin, 0u)), ReadJoint(offset, SkinJoint(skin, 1u)),
                     ReadJoint(offset, SkinJoint(skin, 2u)), ReadJoint(offset, SkinJoint(skin, 3u)), SkinWeights(skin));
}

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= g.vertexCount)
        return;
    StructuredBuffer<Vertex> rest = ResourceDescriptorHeap[g.restVertices];
    StructuredBuffer<SkinVertex> influences = ResourceDescriptorHeap[g.influences];
    RWStructuredBuffer<Vertex> outputVertices = ResourceDescriptorHeap[g.skinnedVertices];
    RWStructuredBuffer<float3> previousPositions = ResourceDescriptorHeap[g.previousPositions];
    SkinVertex skin = influences[i];
    Vertex v = rest[i];
    JointMatrix current = Deform(g.paletteOffset, skin);
    previousPositions[i] = SkinPoint(Deform(g.previousOffset, skin), v.position);
    v.position = SkinPoint(current, v.position);
    v.normal = SkinNormal(current, v.normal);
    outputVertices[i] = v;
}
