// The integrator's scene hooks (Integrator.hlsli) over the bindless scene buffers, and inline shadow
// rays: shared by the trace kernel and the ReSTIR passes. The including shader declares `g`, its push
// constants, with the fields tlas, instances, materials, lights, instanceLights, lightTree, bsdfLut and
// skyTable, and supplies TraceClosest itself (closest-hit shaders or an inline query). The clouds'
// and the aerial perspective's resources come with their CloudData and SkyData, the volumes' with
// their table (IntegratorParams::volumeTable).
#ifndef AIR_PT_SCENE_ACCESS_HLSLI
#define AIR_PT_SCENE_ACCESS_HLSLI

#include "air/renderer/shader/ClusterAccess.hlsli"
#include "air/renderer/shader/GlassShared.h"
#include "air/renderer/shader/FogShared.h"
#include "air/renderer/shader/OceanSample.hlsli"
#include "air/renderer/shader/CoastWaves.h"
#include "air/renderer/shader/PlantInstances.hlsli"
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
    if ((instance & kInstancePlant) != 0u) // a forest's plant (ForestShared.h)
    {
        return PlantInstanceData(instances, instance);
    }
    return instances[instance];
}

// LoadInstance but the transforms (left zero) where they cost something to make (a forest's plants): what the alpha test
// and a test of kInstanceHidden read.
InstanceData LoadInstanceMesh(uint instance)
{
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
    if ((instance & kInstancePlant) != 0u)
    {
        return PlantInstanceMesh(instances, instance);
    }
    return instances[instance];
}
#define AIR_PT_LOAD_INSTANCE_MESH LoadInstanceMesh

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
    float grass;
    float3 local = TerrainLocal(instance.objectToWorld0, instance.objectToWorld1, instance.objectToWorld2, position);
    if (!TerrainVirtualTexture(info, gLinearWrap, local, footprint, coarse, albedo, r, n, grass))
    {
        return false;
    }
    baseColor = albedo;
    roughness = r;
    normal = n;
    return true;
}

// The sea's material at a hit (docs/architecture.md §8.36), for LoadSurface and the water's shadow rays: at rest point
// `rest` (the hit's texture coordinates, OceanTriangleRest), over a footprint of `footprint` metres (0: the finest), the
// normal of the waves there, the variance of the slopes the footprint averages away (what widens the lobe: it adds to
// GGX's alpha^2, WidenRoughness), and its foam's coverage and albedo (water's foam layer, Water.hlsli).
void OceanMaterialSample(InstanceData instance, float2 rest, float3 displaced, float footprint,
                         out float3 normal, out float slopeVariance, out float foam, float3 absorption,
                         out float3 foamAlbedo)
{
    ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
    OceanHeader h = OceanLoadHeader(info);
    OceanShading o = OceanShade(h, gLinearWrap, rest, footprint);
    normal = o.normal; // the sea's axes are the world's (its instance only moves it)
    // The coast's swell follows the FFT in OceanVertices. Carry its slope into
    // the specular ray as well, keeping the cascades' filtered short waves.
    [branch]
    if (h.shallow.depthMap == kOceanNoDepth && h.shallow.depthTexel < 0.f)
    {
        OceanCoastConstants address = info.Load<OceanCoastConstants>(kOceanCoastOffset);
        CoastParameters model = CoastLoadParameters(address.parameters, address.offset);
        float4 coast = h.shallow.depthOrigin;
        // Only FFT textures live in rest space. The breaker was added
        // after horizontal displacement, at the actual vertex position.
        float2 p = displaced.xz + coast.xy;
        float y = CoastHeightFiltered(model, p.x, p.y, coast.z, coast.w, footprint);
        float2 sides = float2(CoastHeightFiltered(model, p.x + .2f, p.y, coast.z, coast.w, footprint),
                              CoastHeightFiltered(model, p.x, p.y + .2f, coast.z, coast.w, footprint));
        normal.xz -= (sides - y) * (5.f * normal.y);
        normal = normalize(normal);
    }
    slopeVariance = o.slopeVariance;
    foam = o.film.coverage;
    foamAlbedo = OceanFilmColor(o.film, absorption);
}

#include "air/renderer/shader/OceanField.hlsli"

// The variance of the sea's slopes at a hit that its triangle does not show: the waves its node's vertices filter out,
// over a footprint of two spacings (OceanFacetWeight).
float OceanTriangleSlopeVariance(InstanceData instance, uint primitive, float2 rest)
{
    if (IsSeaFieldHit(instance, primitive))
    {
        return 0.0f; // (the fields show them all)
    }
    ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
    OceanHeader h = OceanLoadHeader(info);
    float spacing = h.surface.spacing0 * float(1u << OceanSlotLevel(TerrainHitWord(info, primitive)));
    return OceanSlopeVariance(h, gLinearWrap, rest, 2.0f * spacing);
}

// Where the point of the sea a hit lies on was in the frame before (the waves moved it: OceanPreviousPosition), at the
// detail its node's vertices show (its spacing).
float3 OceanHitPreviousPosition(InstanceData instance, uint primitive, float2 barycentrics, float3 position)
{
    ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
    OceanHeader h = OceanLoadHeader(info);
    if (IsSeaFieldHit(instance, primitive)) // (its barycentrics are the rest point)
    {
        return OceanPreviousPosition(h, gLinearWrap, position, barycentrics, h.surface.spacing0);
    }
    uint3 index = TerrainTriangleVertices(info, primitive);
    float2 r0;
    float2 r1;
    float2 r2;
    OceanTriangleRest(info, primitive, index, r0, r1, r2);
    float2 rest = r0 * (1.0f - barycentrics.x - barycentrics.y) + r1 * barycentrics.x + r2 * barycentrics.y;
    uint level = OceanSlotLevel(TerrainHitWord(info, primitive));
    float spacing = h.surface.spacing0 * float(1u << level);
    float3 prev = OceanPreviousPosition(h, gLinearWrap, position, rest, spacing);
    [branch]
    if (h.shallow.depthMap == kOceanNoDepth && h.shallow.depthTexel < 0.f)
    {
        OceanCoastConstants address = info.Load<OceanCoastConstants>(kOceanCoastOffset);
        CoastParameters model = CoastLoadParameters(address.parameters, address.offset);
        float4 coast = h.shallow.depthOrigin;
        // Positions here are relative to the render origin. Cancel the
        // ocean instance translation to convert both hits to the coast's anchor frame.
        float2 origin = coast.xy - float2(instance.objectToWorld0.w, instance.objectToWorld2.w);
        float2 p = position.xz + origin;
        float2 prior = prev.xz + origin;
        float last = -h.shallow.depthTexel - 1.f;
        float gain = level < h.surface.flatLevel ? 1.f - smoothstep(2.f, 10.f, spacing) : 0.f;
        prev.y += gain * (CoastHeightFiltered(model, prior.x, prior.y, last, coast.w, 2.f * spacing)
                        - CoastHeightFiltered(model, p.x, p.y, coast.z, coast.w, 2.f * spacing));
    }
    return prev;
}

// A hit's triangle and material: a mesh's from its buffers, a clustered mesh's from the hit cluster's
// slot (ClusterShared.h): its three uint8 vertex indices in the geometry pool, then its vertices and their
// texture coordinates (ClusterAccess.hlsli); the corners its flags byte names (across a crease from their
// vertex's normal) take the face's normal. The terrain's from its slot's template and vertices
// (TerrainAccess.hlsli); the sea's likewise, its texture coordinates the vertices' rest points (OceanTriangleRest).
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
        if ((instance.flags & kInstanceOcean) != 0u)
        {
            float2 r0;
            float2 r1;
            float2 r2;
            OceanTriangleRest(info, primitive, index, r0, r1, r2);
            v0.u = r0.x;
            v0.v = r0.y;
            v1.u = r1.x;
            v1.v = r1.y;
            v2.u = r2.x;
            v2.v = r2.y;
        }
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

// LoadTriangle for a ray's hit along `direction` and the barycentrics it takes: a hit on the sea's fields
// (OceanField.hlsli) has no triangle, but one in the waves' tangent plane.
void LoadHitTriangle(InstanceData instance, HitInfo hit, float3 direction, out Vertex v0, out Vertex v1, out Vertex v2,
                     out uint material, out float2 barycentrics)
{
    barycentrics = hit.barycentrics;
    [branch]
    if (IsSeaFieldHit(instance, hit.primitive))
    {
        LoadSeaTriangle(instance, hit, direction, v0, v1, v2, material, barycentrics);
    }
    else
    {
        LoadTriangle(instance, hit.primitive, v0, v1, v2, material);
    }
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

// The trace, hybrid surface and ReSTIR variants with AIR_PT_LAYERED evaluate
// clear coats (Bsdf.hlsli, AIR_BSDF_COATS) and subsurface scattering
// (Subsurface.hlsli, AIR_PT_SUBSURFACE). The plain variants use the base
// material under a coat and a dielectric for a subsurface material.
// All variants sample the same material textures.
#ifndef AIR_PT_LAYERED
#define AIR_PT_LAYERED 0
#endif
#define AIR_BSDF_COATS AIR_PT_LAYERED
#define AIR_PT_SUBSURFACE AIR_PT_LAYERED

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

#define AIR_SKY_AERIAL_PARTS 1 // the air's light split by where it comes from (AerialPerspectiveParts)
float4 AerialMultipleSample(SkyData sky, float3 uvw)
{
    Texture3D<float4> table = ResourceDescriptorHeap[sky.aerialMultiple];
    return table.SampleLevel(gLinearClamp, uvw, 0.0f);
}

#include "air/renderer/shader/CloudBase.hlsli"

float CloudDetailSample(CloudData c, float3 uvw)
{
    Texture3D<float> detail = ResourceDescriptorHeap[c.detailTexture];
    return detail.SampleLevel(gLinearWrap, uvw, 0.0f);
}

float CloudMajorantLoad(CloudData c, uint cell)
{
    StructuredBuffer<float> majorants = ResourceDescriptorHeap[c.majorants];
    // Negative entries encode empty radii for the real-time march.
    return max(majorants[cell], 0.0f);
}

float CloudShadowSample(CloudData c, float2 uv)
{
    Texture2D<float> map = ResourceDescriptorHeap[c.shadowMap];
    return map.SampleLevel(gLinearWrap, uv, 0.0f);
}

#include "air/renderer/shader/ParticleShadeShared.h"

float2 ParticleShadeSample(ParticleShadeData s, float3 uvw)
{
    Texture3D<float2> depths = ResourceDescriptorHeap[s.depths];
    return depths.SampleLevel(gLinearClamp, uvw, 0.0f);
}

#include "air/renderer/shader/ParticleShade.hlsli"

// What the scene's particles let through of the sun's light to p, and its gases, times `gases`; `shade`:
// ParticleView::shade.
float ParticleSunTransmittance(uint shade, float3 p, float gases)
{
    if (shade == kInvalidIndex)
    {
        return 1.0f;
    }
    ByteAddressBuffer data = ResourceDescriptorHeap[shade];
    ParticleShadeData s = data.Load<ParticleShadeData>(0u);
    s.gases *= gases;
    return exp(-ParticleShadeDepth(s, ParticleShadeAxes(s, p)));
}

float ParticleSunTransmittance(uint shade, float3 p)
{
    return ParticleSunTransmittance(shade, p, 1.0f);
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

FogMedium LoadFogMedium(uint table, uint index)
{
    StructuredBuffer<FogMedium> media = ResourceDescriptorHeap[table];
    return media[index];
}

float FogGridSample(FogMedium m, float3 uvw)
{
    Texture3D<float> grid = ResourceDescriptorHeap[m.texture];
    return grid.SampleLevel(gLinearClamp, uvw, 0.0f);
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
// Only the hybrid frame with an active pane layer omits these hits. The reference
// and ordinary path kernels still trace the whole scene.
static uint gSceneMask = 0xFFu;
uint SceneRayMask(uint frameFlags)
{
    return (frameFlags & kFlagGlassLayer) != 0u ? 0xFFu & ~kInstanceMaskPane : 0xFFu;
}

#include "air/renderer/shader/Cutout.hlsli"

// Whether a ray query's candidate is solid: the instances of cutout materials are non-opaque
// (Cutout.hlsli), so their triangles come as candidates the query commits unless the alpha test cuts
// them out; every other instance is forced opaque and never yields one. Every query over the scene
// runs `while (query.Proceed()) { if (CandidateIsSolid(...)) query.CommitNonOpaqueTriangleHit(); }`.
bool CandidateIsSolid(uint candidateType, uint instance, uint primitive, float2 barycentrics)
{
    return candidateType == CANDIDATE_NON_OPAQUE_TRIANGLE &&
           !AlphaCutsOut(gTextureSets, instance, primitive, barycentrics);
}

// A shader that includes this may give the queries over the scene ray flags of its own (default: none), e.g. the
// hybrid GI's RAY_FLAG_FORCE_OMM_2_STATE: AIR_PT_RAY_FLAGS the closest hits' (ReSTIRCommon.hlsli's TraceClosest),
// AIR_PT_SHADOW_RAY_FLAGS the visibility tests' (by default the same).
#ifndef AIR_PT_RAY_FLAGS
#define AIR_PT_RAY_FLAGS RAY_FLAG_NONE
#endif
#ifndef AIR_PT_SHADOW_RAY_FLAGS
#define AIR_PT_SHADOW_RAY_FLAGS AIR_PT_RAY_FLAGS
#endif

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
    query.TraceRayInline(scene, AIR_PT_SHADOW_RAY_FLAGS, mask, ray);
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
    return TraceVisibleMasked(origin, direction, tMax, gSceneMask);
}

// The closest hit among the instances of `mask` before tMax (the water surfaces alone, kInstanceMaskWater: the water
// the camera is in, WaterScene.hlsli).
HitInfo TraceClosestMasked(float3 origin, float3 direction, float tMax, uint mask)
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[g.tlas];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = tMax;
    AIR_RAYQUERY(RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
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
    HitInfo hit;
    hit.hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    hit.t = hit.hit ? query.CommittedRayT() : -1.0f;
    hit.instance = hit.hit ? query.CommittedInstanceID() : 0u;
    hit.primitive = hit.hit ? ClusterHitPrimitive(query.CommittedPrimitiveIndex(), query.CommittedGeometryIndex()) : 0u;
    hit.barycentrics = hit.hit ? query.CommittedTriangleBarycentrics() : float2(0.0f, 0.0f);
    if ((mask & kInstanceMaskWater) != 0u)
    {
        hit = ClosestWithSea(hit, origin, direction, tMax);
    }
    return hit;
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
