// The raster grass's maps around the camera (GrassShared.h, docs/architecture.md §8.31), a thread per texel, each map
// addressed by world texel modulo its size:
//   mode 0  the ground map: a texel whose world texel changed since the frame before (the camera moved), or every one
//           (kGrassMapAll), casts a ray straight down through the static instances' opaque triangles to the ground:
//           the first top of something that is not steep, past undersides and steep sides, and past a top without
//           grass more than a metre above the next one (a branch, a roof: grass grows under trees), but not into a
//           solid (a closed mesh's top entered and not left). Its height, normal, the albedo its material and
//           textures give it, and its material's grass density (renderer::Material::grass) on slopes grass holds on;
//           on the terrain where its own texture shows grass (not its soil, rock, scree or snow).
//   mode 1  the trample map: what pressed the blades down rises again over some 15 s; the dynamics' colliders (the
//           walker's legs, balls) press the blades they reach away from themselves and along their motion.
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/DynamicsShared.h"
#include "PathTracerShared.h"

[[vk::push_constant]] ConstantBuffer<GrassMapConstants> g : register(b0);
SamplerState gLinearWrap : register(s2);

#include "air/renderer/shader/ClusterAccess.hlsli"
#include "air/renderer/shader/PlantInstances.hlsli"
#include "air/renderer/shader/TerrainAccess.hlsli"
#include "air/renderer/shader/TerrainSample.hlsli"

#include "GrassBlade.hlsli"

// The world texel that storage texel `texel` holds for a window starting at `origin` (size a power of two).
int2 WorldTexel(int2 texel, int2 origin, uint size)
{
    return origin + ((texel - origin) & int(size - 1u));
}

// A hit triangle's world corners, texture coordinates, material and the side its surface faces (a regular mesh's by its
// vertex normals, a clustered mesh's and the terrain's by their winding), through the decoders every shader shares
// (ClusterAccess.hlsli, TerrainAccess.hlsli). `primitive` is ClusterHitPrimitive's: a clustered mesh's or the terrain's
// hit cluster is its slot, the CLAS's geometry index.
void HitTriangle(InstanceData instance, uint primitive, float2 b, out float3 p[3], out float2 uv[3], out uint material,
                 out float3 facing)
{
    float3 local[3];
    if ((instance.flags & kInstanceTerrain) != 0u)
    {
        ByteAddressBuffer pool = ResourceDescriptorHeap[NonUniformResourceIndex(instance.vertexBuffer)];
        ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
        uint3 index = TerrainTriangleVertices(info, primitive);
        local[0] = TerrainLoadVertex(pool, index.x).position;
        local[1] = TerrainLoadVertex(pool, index.y).position;
        local[2] = TerrainLoadVertex(pool, index.z).position;
        for (uint k = 0u; k < 3u; ++k)
        {
            uv[k] = local[k].xz; // the world's x and z (SceneAccess.hlsli's LoadTerrainVertex)
        }
        material = instance.materialIndex;
        facing = cross(local[1] - local[0], local[2] - local[0]);
    }
    else if ((instance.flags & kInstanceClustered) != 0u)
    {
        StructuredBuffer<ClusterSlotData> slots =
            ResourceDescriptorHeap[NonUniformResourceIndex(instance.vertexBuffer)];
        ByteAddressBuffer pool = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
        ClusterSlotData s = slots[primitive >> kClusterTriangleBits];
        uint3 corners = ClusterTriangleVertices(pool, s, primitive & 0xFFu);
        local[0] = asfloat(pool.Load3((s.vertexOffset + corners.x) * 16u)); // ClusterVertex
        local[1] = asfloat(pool.Load3((s.vertexOffset + corners.y) * 16u));
        local[2] = asfloat(pool.Load3((s.vertexOffset + corners.z) * 16u));
        ClusterTriangleUvs(pool, s, corners, uv);
        material = s.material;
        facing = cross(local[1] - local[0], local[2] - local[0]);
    }
    else
    {
        StructuredBuffer<uint> indices = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
        StructuredBuffer<Vertex> vertices = ResourceDescriptorHeap[NonUniformResourceIndex(instance.vertexBuffer)];
        float3 n[3];
        for (uint k = 0u; k < 3u; ++k)
        {
            Vertex v = vertices[indices[primitive * 3u + k]];
            local[k] = v.position;
            uv[k] = float2(v.u, v.v);
            n[k] = v.normal;
        }
        material = instance.materialIndex;
        facing = n[0] * (1.0f - b.x - b.y) + n[1] * b.x + n[2] * b.y;
    }
    for (uint k = 0u; k < 3u; ++k)
    {
        float4 q = float4(local[k], 1.0f);
        p[k] = float3(dot(instance.objectToWorld0, q), dot(instance.objectToWorld1, q),
                      dot(instance.objectToWorld2, q));
    }
    facing = float3(dot(instance.objectToWorld0.xyz, facing), dot(instance.objectToWorld1.xyz, facing),
                    dot(instance.objectToWorld2.xyz, facing));
}

void GroundTexel(uint2 texel, GrassData d)
{
    int2 origin = int2(d.groundOriginX, d.groundOriginZ);
    int2 world = WorldTexel(int2(texel), origin, kGrassMapSize);
    int2 before = WorldTexel(int2(texel), int2(g.previousGroundOriginX, g.previousGroundOriginZ), kGrassMapSize);
    if ((g.flags & kGrassMapAll) == 0u && all(world == before))
    {
        return;
    }
    float2 xz = (float2(world) + 0.5f) * kGrassMapTexel;
    float4 ground = float4(d.camera.y - 2.0f, 0.0f, 0.0f, 0.0f); // nothing below: no grass
    float3 albedo = float3(0.0f, 0.0f, 0.0f);
    RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[g.tlas];
    float top = g.top;
    uint inside = 0u; // tops entered and not left since the last top taken
    bool pending = false; // a top without grass, the ground unless the next top lies more than a metre below it
    float4 pendingGround = ground;
    float3 pendingAlbedo = albedo;
    bool found = false;
    for (uint step = 0u; step < 8u; ++step)
    {
        RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
        RayDesc ray;
        ray.Origin = float3(xz.x, top, xz.y);
        ray.Direction = float3(0.0f, -1.0f, 0.0f);
        ray.TMin = 0.0f;
        ray.TMax = 1e5f;
        query.TraceRayInline(tlas, RAY_FLAG_NONE, kInstanceMaskStatic | kInstanceMaskWater, ray); // water: no grass
        query.Proceed();
        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        {
            break;
        }
        float y = top - query.CommittedRayT();
        top = y - 0.005f;
        float3 p[3];
        float2 uv[3];
        uint material;
        float3 facing;
        float2 b = query.CommittedTriangleBarycentrics();
        StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
        const uint id = query.CommittedInstanceID();
        InstanceData instance;
        if ((id & kInstancePlant) != 0u)
        {
            instance = PlantInstanceData(instances, id);
        }
        else
        {
            instance = instances[id];
        }
        HitTriangle(instance, ClusterHitPrimitive(query.CommittedPrimitiveIndex(), query.CommittedGeometryIndex()), b,
                    p, uv, material, facing);
        if (facing.y <= 0.0f)
        {
            inside = inside > 0u ? inside - 1u : 0u; // an underside: out of what was entered
            continue;
        }
        float3 n = cross(p[1] - p[0], p[2] - p[0]);
        n = dot(n, n) > 1e-30f ? normalize(n) : float3(0.0f, 1.0f, 0.0f);
        n = n.y < 0.0f ? -n : n;
        if (inside > 0u || n.y < 0.5f)
        {
            ++inside; // a top inside something, or a steep side: into it
            continue;
        }
        if (pending && pendingGround.x - y < 1.0f)
        {
            break; // just below a top without grass: that top is the ground
        }
        float density = 0.0f;
        if (material < g.materialCount)
        {
            ByteAddressBuffer table = ResourceDescriptorHeap[g.grassTable];
            density = asfloat(table.Load(g.grassTableOffset + material * 4u));
        }
        density *= smoothstep(0.64f, 0.82f, n.y); // none on slopes steeper than some 50 degrees
        StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[g.materials];
        MaterialData m = materials[material];
        albedo = m.baseColor;
        if ((instance.flags & kInstanceTerrain) != 0u)
        {
            // The terrain's own grass: its virtual texture's coarse level (resident from the first frame, half a metre
            // a texel) where it looks green, none on its soil, rock, scree and snow, nor where it has no texture.
            ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
            float3 local = TerrainLocal(instance.objectToWorld0, instance.objectToWorld1, instance.objectToWorld2,
                                        float3(xz.x, y, xz.y));
            float3 texel = float3(0.0f, 0.0f, 0.0f);
            float roughness;
            float3 normal;
            bool textured = TerrainVirtualTexture(info, gLinearWrap, local, kGrassMapTexel, true, texel, roughness,
                                                  normal);
            float green = (texel.g - max(texel.r, texel.b)) / max(texel.g, 1e-4f);
            density *= textured ? smoothstep(0.05f, 0.3f, green) : 0.0f;
            albedo = textured ? texel : albedo;
        }
        else if (m.textureSet != kInvalidIndex)
        {
            float2 at = (uv[0] * (1.0f - b.x - b.y) + uv[1] * b.x + uv[2] * b.y) * m.uvScale;
            StructuredBuffer<TextureSetData> sets = ResourceDescriptorHeap[g.textureSets];
            TextureSetData set = sets[m.textureSet];
            if (set.color != kInvalidIndex)
            {
                Texture2D<float4> color = ResourceDescriptorHeap[NonUniformResourceIndex(set.color)];
                albedo *= color.SampleLevel(gLinearWrap, at, 4.0f).xyz; // about the patch a texel covers
            }
        }
        if (density > 0.0f)
        {
            ground = float4(y, n.x, n.z, density);
            found = true;
            break;
        }
        pending = true;
        pendingGround = float4(y, n.x, n.z, 0.0f);
        pendingAlbedo = albedo;
        inside = 1u;
    }
    if (!found && pending)
    {
        ground = pendingGround;
        albedo = pendingAlbedo;
    }
    RWTexture2D<float4> map = ResourceDescriptorHeap[g.groundMap];
    RWTexture2D<float4> color = ResourceDescriptorHeap[g.groundColor];
    map[texel] = ground;
    color[texel] = float4(albedo, 1.0f);
}

void TrampleTexel(uint2 texel, GrassData d)
{
    int2 world = WorldTexel(int2(texel), int2(d.trampleOriginX, d.trampleOriginZ), kTrampleMapSize);
    int2 before = WorldTexel(int2(texel), int2(g.previousTrampleOriginX, g.previousTrampleOriginZ), kTrampleMapSize);
    RWTexture2D<float4> map = ResourceDescriptorHeap[g.trampleMap];
    bool fresh = (g.flags & kGrassMapAll) != 0u || any(world != before);
    float2 pressed = fresh ? float2(0.0f, 0.0f) : map[texel].xy * exp(-g.timeStep / 15.0f);
    if (g.colliders != kInvalidIndex)
    {
        float2 xz = (float2(world) + 0.5f) * kTrampleMapTexel;
        float ground = GrassGround(d, xz).x;
        float reach = 1.4f * d.height; // the tallest blades'
        StructuredBuffer<Collider> colliders = ResourceDescriptorHeap[g.colliders];
        for (uint i = 0u; i < g.colliderCount; ++i)
        {
            Collider c = colliders[i];
            if (c.radius <= 0.0f)
            {
                continue;
            }
            // The point of its axis nearest the texel across the ground, and how far its surface comes down there.
            float2 axis = c.b.xz - c.a.xz;
            float t = dot(axis, axis) > 1e-12f ? saturate(dot(xz - c.a.xz, axis) / dot(axis, axis)) : 0.0f;
            float3 q = lerp(c.a, c.b, t);
            float2 away = xz - q.xz;
            float across = length(away);
            // The blades beside it lean away as well. A walker's foot stands for its leg, which parts the sward from
            // the ground to above the blades, as wide as a shin with the trousers around it.
            bool leg = i < kWalkerFeet;
            float r = leg ? max(1.3f * c.radius, 0.14f) : 1.3f * c.radius;
            if (across >= r)
            {
                continue;
            }
            float bottom = leg ? ground : q.y - sqrt(max(r * r - across * across, 0.0f));
            float depth = saturate((ground + reach - bottom) / reach);
            float2 direction = across > 1e-4f ? away / across : float2(0.0f, 0.0f);
            float2 moving = c.velocity.xz;
            direction = normalize(direction + 0.5f * moving / max(length(moving), 0.5f) + float2(1e-6f, 0.0f));
            float2 press = direction * depth * saturate(1.5f * (1.0f - across / r));
            pressed = dot(press, press) > dot(pressed, pressed) ? press : pressed;
        }
    }
    map[texel] = float4(pressed, 0.0f, 0.0f);
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    GrassData d = frames[g.frameSlot].grass;
    if (g.mode == 0u)
    {
        if (all(id.xy < uint2(kGrassMapSize, kGrassMapSize)))
        {
            GroundTexel(id.xy, d);
        }
    }
    else if (all(id.xy < uint2(kTrampleMapSize, kTrampleMapSize)))
    {
        TrampleTexel(id.xy, d);
    }
}
