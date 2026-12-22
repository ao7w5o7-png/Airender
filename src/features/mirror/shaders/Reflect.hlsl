// Mirror reflections after the denoiser (MirrorShared.h): one thread per output pixel. The camera ray through the
// pixel's centre; on a mirror material its reflection, the light the reflected ray meets times the Fresnel
// reflectance added to the frame. That light: the denoised frame's where the camera sees the point (or, for the sky,
// that direction), else a stand-in (the sun's direct light, the sky's, the emission).
//   MirrorConstants: frameData / frameOffset (MirrorFrame), frame (the frame, a copy), output (written at mirrors).

#include "MirrorShared.h"
#include "air/renderer/shader/PlantInstances.hlsli"

[[vk::push_constant]] ConstantBuffer<MirrorConstants> g : register(b0);
SamplerState gLinearClamp : register(s0);
SamplerState gLinearWrap : register(s2);

static MirrorFrame f;

// SkyLookup.hlsli's hooks (the aerial perspective is not used here).
float3 SkyTableLoad(uint texel)
{
    StructuredBuffer<float> table = ResourceDescriptorHeap[f.skyTable];
    return float3(table[texel * 3u], table[texel * 3u + 1u], table[texel * 3u + 2u]);
}

float4 AerialInscatterSample(SkyData sky, float3 uvw)
{
    return float4(0.0f, 0.0f, 0.0f, 0.0f);
}

float4 AerialTransmittanceSample(SkyData sky, float3 uvw)
{
    return float4(1.0f, 1.0f, 1.0f, 1.0f);
}

#include "air/renderer/shader/ClusterAccess.hlsli"
#include "air/renderer/shader/SkyLookup.hlsli"

static const float kInvPi = 0.318309886f;

struct Hit
{
    bool hit;
    float t;
    uint instance;
    uint primitive;
    float2 barycentrics;
};

struct Surface
{
    float3 position;
    float3 normal; // interpolated, facing the ray
    float2 uv;     // times the material's uvScale
    bool front;    // the ray met the side the triangle winds towards
    MaterialData material;
};

InstanceData LoadInstance(uint instance)
{
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[f.instances];
    if ((instance & kInstancePlant) != 0u) // a forest's plant (ForestShared.h)
    {
        return PlantInstanceData(instances, instance);
    }
    return instances[instance];
}

MaterialData LoadMaterial(uint material)
{
    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[f.materials];
    return materials[material];
}

Vertex LoadCorner(InstanceData instance, uint primitive, uint corner)
{
    StructuredBuffer<uint> indices = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
    StructuredBuffer<Vertex> vertices = ResourceDescriptorHeap[NonUniformResourceIndex(instance.vertexBuffer)];
    return vertices[indices[primitive * 3u + corner]];
}

float3 Row3(float4 r0, float4 r1, float4 r2, float3 v, float w)
{
    float4 p = float4(v, w);
    return float3(dot(r0, p), dot(r1, p), dot(r2, p));
}

float4 ColourTexture(MaterialData m, float2 uv)
{
    if (m.textureSet == kInvalidIndex)
    {
        return float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    StructuredBuffer<TextureSetData> sets = ResourceDescriptorHeap[f.textureSets];
    Texture2D<float4> colour = ResourceDescriptorHeap[NonUniformResourceIndex(sets[m.textureSet].color)];
    return colour.SampleLevel(gLinearWrap, uv, 0.0f);
}

// A cutout's hole (as the path tracer's Cutout.hlsli): the colour texture's alpha below the material's cutoff. A
// clustered mesh's cutout clusters are non-opaque too: `primitive` is then ClusterHitPrimitive's, its slot's
// corners, texture coordinates and material read from the geometry pool (ClusterAccess.hlsli).
bool CutsOut(uint instanceIndex, uint primitive, float2 b)
{
    InstanceData instance = LoadInstance(instanceIndex);
    uint material = instance.materialIndex;
    float2 uv[3];
    if ((instance.flags & kInstanceClustered) != 0u)
    {
        StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[NonUniformResourceIndex(instance.vertexBuffer)];
        ByteAddressBuffer pool = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
        ClusterSlotData s = slots[primitive >> kClusterTriangleBits];
        ClusterTriangleUvs(pool, s, ClusterTriangleVertices(pool, s, primitive & 0xFFu), uv);
        material = s.material;
    }
    else
    {
        Vertex v0 = LoadCorner(instance, primitive, 0u);
        Vertex v1 = LoadCorner(instance, primitive, 1u);
        Vertex v2 = LoadCorner(instance, primitive, 2u);
        uv[0] = float2(v0.u, v0.v);
        uv[1] = float2(v1.u, v1.v);
        uv[2] = float2(v2.u, v2.v);
    }
    MaterialData m = LoadMaterial(material);
    if (!(m.alphaCutoff > 0.0f) || m.textureSet == kInvalidIndex)
    {
        return false;
    }
    float b0 = 1.0f - b.x - b.y;
    return ColourTexture(m, (uv[0] * b0 + uv[1] * b.x + uv[2] * b.y) * m.uvScale).w < m.alphaCutoff;
}

Hit Trace(float3 origin, float3 direction, float tMax)
{
    RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[f.tlas];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
    query.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFF, ray);
    while (query.Proceed())
    {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            !CutsOut(query.CandidateInstanceID(),
                     ClusterHitPrimitive(query.CandidatePrimitiveIndex(), query.CandidateGeometryIndex()),
                     query.CandidateTriangleBarycentrics()))
        {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    Hit h;
    h.hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    h.t = h.hit ? query.CommittedRayT() : -1.0f;
    h.instance = h.hit ? query.CommittedInstanceID() : 0u;
    h.primitive = h.hit ? query.CommittedPrimitiveIndex() : 0u;
    h.barycentrics = h.hit ? query.CommittedTriangleBarycentrics() : float2(0.0f, 0.0f);
    return h;
}

// The hit's surface; false for a clustered mesh, whose triangles this pass does not read.
bool LoadSurface(Hit h, float3 direction, out Surface s)
{
    s = (Surface)0;
    InstanceData instance = LoadInstance(h.instance);
    if ((instance.flags & kInstanceClustered) != 0u)
    {
        return false;
    }
    Vertex v0 = LoadCorner(instance, h.primitive, 0u);
    Vertex v1 = LoadCorner(instance, h.primitive, 1u);
    Vertex v2 = LoadCorner(instance, h.primitive, 2u);
    float b1 = h.barycentrics.x;
    float b2 = h.barycentrics.y;
    float b0 = 1.0f - b1 - b2;
    float3 p0 = Row3(instance.objectToWorld0, instance.objectToWorld1, instance.objectToWorld2, v0.position, 1.0f);
    float3 p1 = Row3(instance.objectToWorld0, instance.objectToWorld1, instance.objectToWorld2, v1.position, 1.0f);
    float3 p2 = Row3(instance.objectToWorld0, instance.objectToWorld1, instance.objectToWorld2, v2.position, 1.0f);
    s.position = p0 * b0 + p1 * b1 + p2 * b2;
    s.front = dot(cross(p1 - p0, p2 - p0), direction) < 0.0f;
    float3 n = normalize(Row3(instance.normalToWorld0, instance.normalToWorld1, instance.normalToWorld2,
                              v0.normal * b0 + v1.normal * b1 + v2.normal * b2, 0.0f));
    s.normal = dot(n, direction) > 0.0f ? -n : n;
    s.material = LoadMaterial(instance.materialIndex);
    s.uv = (float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * b1 + float2(v2.u, v2.v) * b2) * s.material.uvScale;
    return true;
}

// Where a point (w = 1) or a direction (w = 0) shows in the image: false when it does not.
bool Project(float3 p, float w, out float2 uv)
{
    float3 d = p - f.position.xyz * w;
    float z = dot(d, f.forward.xyz);
    uv = float2(0.0f, 0.0f);
    if (z <= 1e-6f)
    {
        return false;
    }
    float x = dot(d, f.right.xyz) / (z * f.position.w * f.forward.w);
    float y = dot(d, f.up.xyz) / (z * f.position.w);
    uv = float2(x * 0.5f + 0.5f, 0.5f - y * 0.5f);
    return all(uv >= 0.0f) && all(uv <= 1.0f);
}

float3 SkyLight(float3 direction)
{
    float3 light = SkyRadiance(f.sky, direction);
    if (HasSun(f.sky) && dot(direction, f.sky.sunDirection) >= f.sky.sunCosRadius)
    {
        light += f.sky.sunRadiance;
    }
    return light;
}

// What a reflected ray meets where the camera does not see it: the sun's direct light and the sky's on its diffuse
// base (the sky towards its normal, as if nothing hid it), and its emission. Nits.
float3 StandIn(Hit h, float3 direction)
{
    Surface s;
    if (!LoadSurface(h, direction, s))
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 albedo = s.material.baseColor * ColourTexture(s.material, s.uv).xyz * (1.0f - saturate(s.material.metallic));
    float3 light = s.front ? s.material.emission : float3(0.0f, 0.0f, 0.0f);
    float3 origin = s.position + s.normal * (1e-3f + 1e-5f * length(s.position));
    float cosine = dot(s.normal, f.sky.sunDirection);
    if (HasSun(f.sky) && cosine > 0.0f && !Trace(origin, f.sky.sunDirection, 1e30f).hit)
    {
        light += albedo * kInvPi * f.sky.sunRadiance * (SunSolidAngle(f.sky) * cosine);
    }
    return light + albedo * SkyRadiance(f.sky, s.normal);
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.frameData];
    f = data.Load<MirrorFrame>(g.frameOffset);
    if (id.x >= f.width || id.y >= f.height)
    {
        return;
    }
    float2 ndc = float2((float(id.x) + 0.5f) / float(f.width) * 2.0f - 1.0f,
                        1.0f - (float(id.y) + 0.5f) / float(f.height) * 2.0f);
    float3 eye = f.position.xyz;
    float3 view = normalize(f.forward.xyz + f.right.xyz * (ndc.x * f.position.w * f.forward.w) +
                            f.up.xyz * (ndc.y * f.position.w));
    Hit first = Trace(eye, view, 1e30f);
    Surface mirror;
    if (!first.hit || !LoadSurface(first, view, mirror) || mirror.material.mirror == 0u)
    {
        return;
    }
    Texture2D<float4> frame = ResourceDescriptorHeap[g.frame];
    float3 n = mirror.normal;
    float3 r = reflect(view, n);
    float cosine = saturate(-dot(view, n));
    float3 f0 = lerp(float3(0.04f, 0.04f, 0.04f), mirror.material.baseColor, saturate(mirror.material.metallic));
    float3 fresnel = f0 + (1.0f - f0) * pow(1.0f - cosine, 5.0f);
    float3 origin = mirror.position + n * (1e-3f + 1e-5f * length(mirror.position));

    float3 light;
    float3 source; // kMirrorViewSource's colour
    float2 uv;
    Hit reflected = Trace(origin, r, 1e30f);
    if (!reflected.hit)
    {
        // The sky: as the frame shows it in that direction (with the clouds), where the camera looks that way too.
        if (Project(r, 0.0f, uv) && !Trace(eye, r, 1e30f).hit)
        {
            light = frame.SampleLevel(gLinearClamp, uv, 0.0f).xyz;
            source = float3(0.0f, 0.0f, 1.0f);
        }
        else
        {
            light = SkyLight(r) * f.exposure;
            source = float3(0.0f, 0.3f, 1.0f);
        }
    }
    else
    {
        float3 p = origin + r * reflected.t;
        float3 toPoint = p - eye;
        float distance = length(toPoint);
        float reach = max(distance - max(0.02f, distance * 1e-3f), 0.0f);
        if (Project(p, 1.0f, uv) && !Trace(eye, toPoint / distance, reach).hit)
        {
            light = frame.SampleLevel(gLinearClamp, uv, 0.0f).xyz; // the frame's own light there
            source = float3(0.0f, 1.0f, 0.0f);
        }
        else
        {
            light = StandIn(reflected, r) * f.exposure;
            source = float3(1.0f, 0.0f, 0.0f);
        }
    }

    RWTexture2D<float4> output = ResourceDescriptorHeap[g.output];
    float4 before = frame.Load(int3(id.xy, 0));
    if (f.view == kMirrorViewReflection)
    {
        output[id.xy] = float4(light, before.w);
    }
    else if (f.view == kMirrorViewSource)
    {
        output[id.xy] = float4(source, before.w);
    }
    else
    {
        output[id.xy] = float4(before.xyz + fresnel * light, before.w);
    }
}
