// air-shader-target: ps_6_6
// The virtual shadow maps' cutout test (VirtualShadowDrawCutout.hlsl): holes where a cutout material's texture
// opens them (Cutout.hlsli MaterialCutsOut), as the shadow rays see them, at the texture coordinates and with the
// material the mesh shader hands over (VirtualShadowDraw.hlsli): no cluster data is read here.

#include "VirtualShadowCommon.hlsli"

SamplerState gLinearWrap : register(s2);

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

// A mesh's triangle `primitive` (Cutout.hlsli's hook; the test here takes what the mesh shader hands over).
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

#include "air/renderer/shader/Cutout.hlsli"

// VirtualShadowDraw.hlsli's outputs (AIR_VSM_CUTOUT), in their order.
struct VirtualShadowCutoutInput
{
    float4 position : SV_Position;
    float4 clip : SV_ClipDistance0;
    float2 uv : TEXCOORD0;
    nointerpolation uint instance : INSTANCE;
    nointerpolation uint primitive : PRIMITIVE;
    nointerpolation uint material : MATERIAL;
    float3 barycentrics : SV_Barycentrics; // a plant card's micromap's (the mesh's corner order)
};

void Main(VirtualShadowCutoutInput input)
{
    if (MaterialCutsOut(g.textureSets, input.material, input.uv, input.barycentrics.yz))
    {
        discard;
    }
}
