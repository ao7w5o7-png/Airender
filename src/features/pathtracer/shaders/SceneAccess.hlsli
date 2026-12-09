// The integrator's scene hooks (Integrator.hlsli) over the bindless scene buffers, and inline shadow
// rays: shared by the trace kernel and the ReSTIR passes. The including shader declares `g`, its push
// constants, with the fields tlas, instances, materials, lights, instanceLights, lightTree, bsdfLut and
// skyTable, and supplies TraceClosest itself (closest-hit shaders or an inline query). The clouds'
// and the aerial perspective's resources come with their CloudData and SkyData, the volumes' with
// their table (IntegratorParams::volumeTable).
#ifndef AIR_PT_SCENE_ACCESS_HLSLI
#define AIR_PT_SCENE_ACCESS_HLSLI

#include "air/renderer/shader/ClusterAccess.hlsli"
#include "air/renderer/shader/TerrainAccess.hlsli"
#include "air/renderer/shader/TerrainSample.hlsli"

// Static samplers of the bindless root signature.
SamplerState gLinearClamp : register(s0);
SamplerState gLinearWrap : register(s2);
SamplerState gAnisotropicWrap : register(s3);

float BsdfLutLoad(uint index)
{
    StructuredBuffer<float> lut = ResourceDescriptorHeap[g.bsdfLut];
    return lut[index];
}

InstanceData LoadInstance(uint instance)
{
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
    return instances[instance];
}

uint LoadInstanceLight(uint instance)
{
    StructuredBuffer<uint> instanceLights = ResourceDescriptorHeap[g.instanceLights];
    return instanceLights[instance];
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

Vertex LoadClusterVertex(ByteAddressBuffer pool, uint vertex)
{
    uint4 w = pool.Load4(vertex * 16u); // ClusterVertex
    Vertex v;
    v.position = asfloat(w.xyz);
    v.normal = ClusterDecodeNormal(w.w);
    v.u = 0.0f;
    v.v = 0.0f;
    return v;
}

// A vertex of the terrain (TerrainAccess.hlsli), its texture coordinates the world's x and z.
Vertex LoadTerrainVertex(ByteAddressBuffer pool, uint index)
{
    TerrainVertex t = TerrainLoadVertex(pool, index);
    Vertex v;
    v.position = t.position;
    v.normal = TerrainDecodeNormal(t.normal);
    v.u = t.position.x;
    v.v = t.position.z;
    return v;
}

// The terrain's material from its virtual texture (TerrainSample.hlsli), for LoadSurface: false where it has none.
bool TerrainMaterialSample(InstanceData instance, float3 position, float footprint, bool coarse,
                           inout float3 baseColor, inout float roughness, inout float3 normal)
{
    ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
    float3 albedo;
    float r;
    float3 n;
    float3 local = TerrainLocal(instance.objectToWorld0, instance.objectToWorld1, instance.objectToWorld2, position);
    if (!TerrainVirtualTexture(info, gLinearWrap, local, footprint, coarse, albedo, r, n))
    {
        return false;
    }
    baseColor = albedo;
    roughness = r;
    normal = n;
    return true;
}

// A hit's triangle and material: a mesh's from its buffers, a clustered mesh's from the hit cluster's
// slot (ClusterShared.h): its three uint8 vertex indices in the geometry pool, then its vertices and their
// texture coordinates (ClusterAccess.hlsli); the corners its flags byte names (across a crease from their
// vertex's normal) take the face's normal. The terrain's from its slot's template and vertices
// (TerrainAccess.hlsli).
void LoadTriangle(InstanceData instance, uint primitive, out Vertex v0, out Vertex v1, out Vertex v2, out uint material)
{
    if ((instance.flags & kInstanceTerrain) != 0u)
    {
        ByteAddressBuffer pool = ResourceDescriptorHeap[NonUniformResourceIndex(instance.vertexBuffer)];
        ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
        uint3 index = TerrainTriangleVertices(info, primitive);
        v0 = LoadTerrainVertex(pool, index.x);
        v1 = LoadTerrainVertex(pool, index.y);
        v2 = LoadTerrainVertex(pool, index.z);
        material = instance.materialIndex;
        return;
    }
    if ((instance.flags & kInstanceClustered) != 0u)
    {
        StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[NonUniformResourceIndex(instance.vertexBuffer)];
        ByteAddressBuffer pool = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
        ClusterSlotData s = slots[primitive >> kClusterTriangleBits];
        uint tri = primitive & 0xFFu;
        uint3 corners = ClusterTriangleVertices(pool, s, tri);
        v0 = LoadClusterVertex(pool, s.vertexOffset + corners.x);
        v1 = LoadClusterVertex(pool, s.vertexOffset + corners.y);
        v2 = LoadClusterVertex(pool, s.vertexOffset + corners.z);
        uint flagsAt = s.indexOffset + ClusterTriangleCount(s.counts) * 3u + tri;
        uint flags = (pool.Load(flagsAt & ~3u) >> ((flagsAt & 3u) * 8u)) & 7u;
        float3 face = cross(v1.position - v0.position, v2.position - v0.position);
        if (flags != 0u && dot(face, face) > 0.0f)
        {
            face = normalize(face);
            v0.normal = (flags & 1u) != 0u ? face : v0.normal;
            v1.normal = (flags & 2u) != 0u ? face : v1.normal;
            v2.normal = (flags & 4u) != 0u ? face : v2.normal;
        }
        float2 uv[3];
        ClusterTriangleUvs(pool, s, corners, uv);
        v0.u = uv[0].x;
        v0.v = uv[0].y;
        v1.u = uv[1].x;
        v1.v = uv[1].y;
        v2.u = uv[2].x;
        v2.v = uv[2].y;
        material = s.material;
        return;
    }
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

// The kernels with the neural parts (AIR_PT_NEURAL: PathTracerNeural.hlsl, PathTracerGiNeural.hlsl,
// ReSTIR*Neural.hlsl) evaluate the clear coats (Bsdf.hlsli AIR_BSDF_COATS: their network, random walk
// or approximation), carry light beneath subsurface materials (Subsurface.hlsli) and decode neural
// texture sets on sample; the others see coated materials as their bases, subsurface materials as
// plain dielectrics, and read the sets' coarse copies.
#ifndef AIR_PT_NEURAL
#define AIR_PT_NEURAL 0
#endif
#define AIR_BSDF_COATS AIR_PT_NEURAL
#define AIR_PT_SUBSURFACE AIR_PT_NEURAL

// The neural coat's parameters (FrameData::neuralCoat, a constant buffer: every thread reads the
// same weights), set by the kernel.
static uint gNeuralCoat;

struct NeuralCoatWeightTable
{
    float4 w[kNeuralCoatParameterVectors];
};

float4 NeuralCoatWeights4(uint index)
{
    ConstantBuffer<NeuralCoatWeightTable> table = ResourceDescriptorHeap[gNeuralCoat];
    return table.w[index / 4u];
}

// Neural texture sets decoded on sample (TextureSetData::latents, NeuralTextures.h) with LibNTC's int8
// inference, where configuring found its shaders (AIR_WITH_NTC).
#if AIR_PT_NEURAL && __has_include("libntc/shaders/Inference.hlsli")
#define AIR_PT_NTC 1
#include "libntc/shaders/Inference.hlsli"

// A neural set's colour (linear) and surface at uv: the texel that stochastic texture filtering picks
// with u (uniform in [0, 1)^2), whose expectation is the bilinear filter's result (Pharr et al. 2024),
// decoded by the set's MLP.
void NeuralTextureSample(TextureSetData t, float2 uv, float2 u, out float4 color, out float4 surface)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[NonUniformResourceIndex(t.neural)];
    Texture2DArray<float4> latents = ResourceDescriptorHeap[NonUniformResourceIndex(t.latents)];
    NtcTextureSetConstants c = data.Load<NtcTextureSetConstants>(0);
    int2 size = int2(c.imageWidth, c.imageHeight);
    int2 texel = int2(floor(uv * float2(size) - 0.5f + u));
    texel = ((texel % size) + size) % size;
    float outputs[NTC_MLP_OUTPUT_CHANNELS];
    [unroll]
    for (int i = 0; i < NTC_MLP_OUTPUT_CHANNELS; ++i)
    {
        outputs[i] = 0.0f;
    }
    NtcSampleTextureSet(c, latents, gLinearWrap, data, kNeuralTextureConstantBytes, texel, 0, true, outputs);
    color = saturate(float4(outputs[0], outputs[1], outputs[2], 1.0f));
    surface = saturate(float4(outputs[3], outputs[4], outputs[5], outputs[6]));
}
#endif

LightTriangle LoadLight(uint light)
{
    StructuredBuffer<LightTriangle> lights = ResourceDescriptorHeap[g.lights];
    return lights[light];
}

float3 SkyTableLoad(uint texel)
{
    StructuredBuffer<float> table = ResourceDescriptorHeap[g.skyTable];
    return float3(table[texel * 3u], table[texel * 3u + 1u], table[texel * 3u + 2u]);
}

float4 AerialInscatterSample(SkyData sky, float3 uvw)
{
    Texture3D<float4> table = ResourceDescriptorHeap[sky.aerialInscatter];
    return table.SampleLevel(gLinearClamp, uvw, 0.0f);
}

float4 AerialTransmittanceSample(SkyData sky, float3 uvw)
{
    Texture3D<float4> table = ResourceDescriptorHeap[sky.aerialTransmittance];
    return table.SampleLevel(gLinearClamp, uvw, 0.0f);
}

float CloudBaseSample(CloudData c, float3 uvw)
{
    Texture3D<float> base = ResourceDescriptorHeap[c.baseTexture];
    return base.SampleLevel(gLinearWrap, uvw, 0.0f);
}

float CloudDetailSample(CloudData c, float3 uvw)
{
    Texture3D<float> detail = ResourceDescriptorHeap[c.detailTexture];
    return detail.SampleLevel(gLinearWrap, uvw, 0.0f);
}

float CloudMajorantLoad(CloudData c, uint cell)
{
    StructuredBuffer<float> majorants = ResourceDescriptorHeap[c.majorants];
    return majorants[cell];
}

float CloudShadowSample(CloudData c, float2 uv)
{
    Texture2D<float> map = ResourceDescriptorHeap[c.shadowMap];
    return map.SampleLevel(gLinearWrap, uv, 0.0f);
}

float4 CloudSkySample(CloudData c, float2 uv)
{
    Texture2D<float4> map = ResourceDescriptorHeap[c.skyMap];
    return map.SampleLevel(gLinearClamp, uv, 0.0f);
}

VolumeData LoadVolume(uint table, uint index)
{
    StructuredBuffer<VolumeData> volumes = ResourceDescriptorHeap[table];
    return volumes[index];
}

float VolumeDensitySample(VolumeData v, float3 uvw)
{
    Texture3D<float> density = ResourceDescriptorHeap[v.density];
    return density.SampleLevel(gLinearClamp, uvw, 0.0f);
}

float VolumeMajorantLoad(VolumeData v, uint cell)
{
    StructuredBuffer<float> majorants = ResourceDescriptorHeap[v.majorants];
    return majorants[cell];
}

LightTreeNode LoadLightNode(uint node)
{
    StructuredBuffer<LightTreeNode> tree = ResourceDescriptorHeap[g.lightTree];
    return tree[node];
}

// The materials' textures (FrameData::textureSets) for the alpha test of cutouts, set by the kernel.
static uint gTextureSets;

#include "Cutout.hlsli"

// Whether a ray query's candidate is solid: the instances of cutout materials are non-opaque
// (Cutout.hlsli), so their triangles come as candidates the query commits unless the alpha test cuts
// them out; every other instance is forced opaque and never yields one. Every query over the scene
// runs `while (query.Proceed()) { if (CandidateIsSolid(...)) query.CommitNonOpaqueTriangleHit(); }`.
bool CandidateIsSolid(uint candidateType, uint instance, uint primitive, float2 barycentrics)
{
    return candidateType == CANDIDATE_NON_OPAQUE_TRIANGLE &&
           !AlphaCutsOut(gTextureSets, instance, primitive, barycentrics);
}

// Whether nothing among the instances of `mask` (TLAS instance masks, SceneShared.h) lies on the ray before tMax.
bool TraceVisibleMasked(float3 origin, float3 direction, float tMax, uint mask)
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[g.tlas];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = tMax;
    AIR_RAYQUERY(RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, mask, ray);
    while (query.Proceed())
    {
        if (CandidateIsSolid(query.CandidateType(), query.CandidateInstanceID(),
                             ClusterHitPrimitive(query.CandidatePrimitiveIndex(), query.CandidateGeometryIndex()),
                             query.CandidateTriangleBarycentrics()))
        {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    return query.CommittedStatus() == COMMITTED_NOTHING;
}

bool TraceVisible(float3 origin, float3 direction, float tMax)
{
    return TraceVisibleMasked(origin, direction, tMax, 0xFFu);
}

// How much of the sun's disc a surface point sees towards `direction`: a shadow ray. The trace kernel
// defines AIR_PT_SUN_VISIBILITY and its own, which reads the shadow maps of a rasterized first surface.
#ifndef AIR_PT_SUN_VISIBILITY
float SunVisibility(float3 origin, float3 direction, float3 normal, uint bounce)
{
    return TraceVisible(origin, direction, 1e30f) ? 1.0f : 0.0f;
}
#endif

#endif
