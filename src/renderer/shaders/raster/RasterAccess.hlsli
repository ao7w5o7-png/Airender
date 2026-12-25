// The scene hooks of the raster pixel shaders' cutout test (Cutout.hlsli), over their RasterDrawConstants
// `g`: a rasterized first surface has the holes the rays see (PrimaryRaster, docs/architecture.md §8.23).
#ifndef AIR_PT_RASTER_ACCESS_HLSLI
#define AIR_PT_RASTER_ACCESS_HLSLI

#include "air/renderer/shader/ClusterAccess.hlsli"
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RasterShared.h"

[[vk::push_constant]] ConstantBuffer<RasterDrawConstants> g : register(b0);

SamplerState gLinearWrap : register(s2);
SamplerState gAnisotropicWrap : register(s3);

InstanceData LoadInstance(uint instance)
{
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
    return instances[instance];
}

uint LoadIndex(InstanceData instance, uint index)
{
    StructuredBuffer<uint> indices = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
    return indices[index];
}

Vertex LoadVertex(InstanceData instance, uint index)
{
    StructuredBuffer<Vertex> vertices = ResourceDescriptorHeap[NonUniformResourceIndex(instance.vertexBuffer)];
    return vertices[index];
}

// A mesh's triangle and its material, from its buffers (Cutout.hlsli's hook). Clustered instances' cutout tests take
// their texture coordinates and material from the mesh shader (RasterClusters.hlsl, MaterialCutsOut): no pixel shader
// reads cluster data, whose geometry pool stays in the state of non-pixel shaders while DirectStorage writes into it.
void LoadTriangle(InstanceData instance, uint primitive, out Vertex v0, out Vertex v1, out Vertex v2, out uint material)
{
    v0 = LoadVertex(instance, LoadIndex(instance, primitive * 3u));
    v1 = LoadVertex(instance, LoadIndex(instance, primitive * 3u + 1u));
    v2 = LoadVertex(instance, LoadIndex(instance, primitive * 3u + 2u));
    material = instance.materialIndex;
}

MaterialData LoadMaterial(uint material)
{
    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[g.materials];
    return materials[material];
}

TextureSetData LoadTextureSet(uint table, uint set)
{
    StructuredBuffer<TextureSetData> sets = ResourceDescriptorHeap[table];
    return sets[set];
}

float4 MaterialTextureSample(uint texture, float2 uv)
{
    Texture2D<float4> t = ResourceDescriptorHeap[NonUniformResourceIndex(texture)];
    return t.SampleLevel(gLinearWrap, uv, 0.0f);
}

// The camera's first surface, filtered over the pixel's footprint (Integrator.hlsli LoadSurface): its
// texture-coordinate derivatives along the footprint's axes, the anisotropic filter's samples along the longer.
float4 MaterialTextureSampleGrad(uint texture, float2 uv, float2 dx, float2 dy)
{
    Texture2D<float4> t = ResourceDescriptorHeap[NonUniformResourceIndex(texture)];
    return t.SampleGrad(gAnisotropicWrap, uv, dx, dy);
}

// TextureSetData::spread over the whole footprint: isotropic at its longer axis, so that it covers the normals the
// anisotropic filter averages along that axis.
float MaterialNormalSpread(uint texture, float2 uv, float2 dx, float2 dy)
{
    Texture2D<float> t = ResourceDescriptorHeap[NonUniformResourceIndex(texture)];
    float axis = max(length(dx), length(dy));
    return t.SampleGrad(gLinearWrap, uv, float2(axis, 0.0f), float2(0.0f, axis));
}

#include "air/renderer/shader/Cutout.hlsli"

// A view's world -> clip transform (RasterDrawConstants::clip).
float4 RasterClip(float3 world)
{
    float4 p = float4(world, 1.0f);
    return float4(dot(g.clip[0], p), dot(g.clip[1], p), dot(g.clip[2], p), dot(g.clip[3], p));
}

float3 RasterToWorld(InstanceData instance, float3 p)
{
    float4 q = float4(p, 1.0f);
    return float3(dot(instance.objectToWorld0, q), dot(instance.objectToWorld1, q), dot(instance.objectToWorld2, q));
}

#endif
