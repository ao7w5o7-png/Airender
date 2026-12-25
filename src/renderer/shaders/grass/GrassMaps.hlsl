// The raster grass's maps around the camera (GrassFrameShared.h, docs/architecture.md §8.31), a thread per texel, each
// map addressed by world texel modulo its size:
//   kGrassMapGround   what the plants stand on, a level a dispatch: a texel whose world texel changed since the frame
//           before (the camera moved), whose row's turn it is, or every one (kGrassMapAll) casts a ray straight down
//           through the static instances' opaque triangles to the ground: the first top of something that is not steep,
//           past undersides and steep sides, and past a top without grass more than a metre above the next one (a
//           branch, a roof: grass grows under trees), but not into a solid (a closed mesh's top entered and not left).
//           In water it stands to its ankles; plants that sway (kInstanceMaskSways) are passed by. None grows where
//           something without grass lies on the ground (Covered: a path).
//           Its height and normal, how much grass its material lets grow (renderer::Material::grass) on slopes grass
//           holds on, on the terrain where its grass layer lies; what the sward is like there (GrassSwardAt) and what
//           stands above it (GrassHeadsOver); and the sun's share past the shrubs around.
//   kGrassMapTrample  what pressed the plants down: the dynamics' colliders (the walker's legs, balls) and the scene's
//           figures press what they reach away from themselves and along their motion; left alone it springs back part
//           of the way at once and rises for good over the next minute.
//   kGrassMapWind     the wind the plants feel, all levels in one dispatch: the scene's (WindField.hlsli) in fronts
//           that cross the sward with it, as gusts do.
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/DynamicsShared.h"
#include "air/renderer/shader/GrassFrameShared.h"

[[vk::push_constant]] ConstantBuffer<GrassMapConstants> g : register(b0);
SamplerState gLinearWrap : register(s2);

#include "air/renderer/shader/ClusterAccess.hlsli"
#include "air/renderer/shader/PlantInstances.hlsli"
#include "air/renderer/shader/TerrainAccess.hlsli"
#include "air/renderer/shader/TerrainSample.hlsli"
#include "air/renderer/shader/WindField.hlsli"

#include "GrassPlant.hlsli"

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

struct GroundHit
{
    float height;
    float3 normal;
    float density;
    float3 albedo;
};

static const float kGrassDeepest = 0.1f; // metres of water grass still stands in

// The ground below xz as the header says; false where nothing lies there. `texel`: metres the answer stands for.
bool FindGround(GrassFrame d, float2 xz, float texel, out GroundHit ground)
{
    ground.height = d.eye.y - 1000.0f;
    ground.normal = float3(0.0f, 1.0f, 0.0f);
    ground.density = 0.0f;
    ground.albedo = float3(0.0f, 0.0f, 0.0f);
    RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[g.tlas];
    float top = g.top;
    uint inside = 0u; // tops entered and not left since the last top taken
    bool pending = false; // a top without grass, the ground unless the next top lies more than a metre below it
    bool wet = false; // `ground` is a water's surface, pending until its bed is found
    for (uint step = 0u; step < 48u; ++step) // under a tree every branch takes two
    {
        RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
        RayDesc ray;
        ray.Origin = float3(xz.x, top, xz.y);
        ray.Direction = float3(0.0f, -1.0f, 0.0f);
        ray.TMin = 0.0f;
        ray.TMax = 1e5f;
        query.TraceRayInline(tlas, RAY_FLAG_NONE, kInstanceMaskStatic | kInstanceMaskWater, ray);
        query.Proceed();
        bool met = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
        float y = met ? top - query.CommittedRayT() : -1e30f;
        top = y - 0.005f;
        if (!wet && inside == 0u && y < g.sea)
        {
            // The sea where the TLAS leaves it out (slots::kSeaLevel), as still water at its mean level.
            ground.height = g.sea;
            ground.normal = float3(0.0f, 1.0f, 0.0f);
            pending = true;
            wet = true;
        }
        if (!met)
        {
            return pending;
        }
        if (wet && ground.height - y > kGrassDeepest)
        {
            return true;
        }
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
        if (pending && !wet && ground.height - y < 1.0f)
        {
            return true; // just below a top without grass: that top is the ground
        }
        float density = 0.0f;
        if (material < d.materialCount)
        {
            ByteAddressBuffer table = ResourceDescriptorHeap[d.grassTable];
            density = asfloat(table.Load(d.grassTableOffset + material * 4u));
        }
        density *= smoothstep(0.5f, 0.7f, n.y); // all of it to 45 degrees, none beyond 60
        StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[g.materials];
        MaterialData m = materials[material];
        float3 albedo = m.baseColor;
        if (m.waterIor > 0.0f)
        {
            if (!wet)
            {
                ground.height = y;
                ground.normal = float3(0.0f, 1.0f, 0.0f);
                pending = true;
                wet = true;
            }
            continue;
        }
        if ((instance.flags & kInstanceTerrain) != 0u)
        {
            // The terrain's own grass: where its grass layer lies (its virtual texture's coarse levels, resident from
            // the first frame, half a metre a texel), none on its soil, rock, scree and snow, nor where it has no
            // texture.
            ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
            float3 local = TerrainLocal(instance.objectToWorld0, instance.objectToWorld1, instance.objectToWorld2,
                                        float3(xz.x, y, xz.y));
            float3 colour = float3(0.0f, 0.0f, 0.0f);
            float roughness;
            float3 normal;
            float grassy = 0.0f;
            bool textured = TerrainVirtualTexture(info, gLinearWrap, local, texel, true, colour, roughness, normal,
                                                  grassy);
            density *= textured ? smoothstep(0.15f, 0.7f, grassy) : 0.0f;
            albedo = textured ? colour : albedo;
            n = textured ? normal : n;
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
        density *= wet ? 1.0f - smoothstep(0.3f, 1.0f, (ground.height - y) / kGrassDeepest) : 1.0f;
        if (density > 0.0f || !pending)
        {
            ground.height = y;
            ground.normal = n;
            ground.density = density;
            ground.albedo = albedo;
        }
        if (density > 0.0f || wet)
        {
            return true;
        }
        pending = true;
        inside = 1u;
    }
    return pending;
}

// How far something without grass covers the ground at `height` around xz, 0 - 1: a top that lies on it, or dips into
// it by a hand's breadth (planks laid over uneven ground, a paved path). Four short rays, about `reach` metres to each
// side: the gap between two planks is no ground.
float Covered(GrassFrame d, float2 xz, float height, float reach)
{
    RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[g.tlas];
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
    ByteAddressBuffer table = ResourceDescriptorHeap[d.grassTable];
    float covered = 0.0f;
    for (uint k = 0u; k < 4u; ++k)
    {
        float2 side = (k & 1u) != 0u ? float2(-0.35f, 1.0f) : float2(1.0f, 0.35f); // a square, turned a little
        float2 at = xz + ((k & 2u) != 0u ? -reach : reach) * side;
        float top = height + 0.12f;
        for (uint step = 0u; step < 3u; ++step)
        {
            RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
            RayDesc ray;
            ray.Origin = float3(at.x, top, at.y);
            ray.Direction = float3(0.0f, -1.0f, 0.0f);
            ray.TMin = 0.0f;
            ray.TMax = top - (height - 0.1f);
            if (ray.TMax <= 0.0f)
            {
                break; // the last top lay at the reach's end
            }
            query.TraceRayInline(tlas, RAY_FLAG_NONE, kInstanceMaskStatic, ray);
            query.Proceed();
            if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
            {
                break;
            }
            top -= query.CommittedRayT() + 0.005f;
            const uint id = query.CommittedInstanceID();
            if ((id & kInstancePlant) != 0u)
            {
                continue;
            }
            float3 p[3];
            float2 uv[3];
            uint material;
            float3 facing;
            HitTriangle(instances[id],
                        ClusterHitPrimitive(query.CommittedPrimitiveIndex(), query.CommittedGeometryIndex()),
                        query.CommittedTriangleBarycentrics(), p, uv, material, facing);
            float3 n = normalize(facing + float3(0.0f, 1e-20f, 0.0f));
            if (n.y > 0.7f && (material >= d.materialCount ||
                               !(asfloat(table.Load(d.grassTableOffset + material * 4u)) > 0.0f)))
            {
                covered += 0.25f;
                break;
            }
        }
    }
    return covered;
}

void GroundTexel(uint2 texel, GrassFrame d)
{
    uint level = g.level;
    int2 stored = int2(texel) - int2(d.groundPhase[2u * level], d.groundPhase[2u * level + 1u]);
    int2 world = WorldTexel(stored, int2(d.groundWindow[2u * level], d.groundWindow[2u * level + 1u]), kGrassMapSize);
    int2 before = WorldTexel(stored, int2(d.previousGroundWindow[2u * level],
                                          d.previousGroundWindow[2u * level + 1u]), kGrassMapSize);
    bool turn = (texel.y >> 3u) % g.refresh == g.row;
    if ((g.flags & kGrassMapAll) == 0u && all(world == before) && !turn)
    {
        return;
    }
    float size = kGrassMapTexel * float(1u << level);
    float2 xz = (float2(world) + 0.5f) * size;
    GroundHit ground;
    FindGround(d, xz, size, ground);
    if (ground.density > 0.0f)
    {
        ground.density *= saturate(1.0f - 2.0f * Covered(d, xz, ground.height, min(0.4f * size, 0.2f)));
    }
    GrassSward sward = GrassSwardAt(d, xz, ground.albedo, size);
    ground.density *= sward.closed;
    float light = GrassShrubShade(d, xz, ground.height, ground.normal, ground.density);
    RWTexture2DArray<float2> heights = ResourceDescriptorHeap[g.output0];
    RWTexture2DArray<float4> covers = ResourceDescriptorHeap[g.output1];
    RWTexture2DArray<float4> colors = ResourceDescriptorHeap[g.output2];
    RWTexture2DArray<float4> heads = ResourceDescriptorHeap[g.output3];
    uint3 at = uint3(texel, level);
    heights[at] = float2(ground.height, sward.tall);
    covers[at] = float4(0.5f * ground.normal.x + 0.5f, 0.5f * ground.normal.z + 0.5f, saturate(ground.density), light);
    colors[at] = float4(sqrt(saturate(sward.fresh)), sward.dry);
    float4 above = GrassHeadsOver(d, xz, ground.density);
    heads[at] = float4(sqrt(saturate(above.xyz)), sqrt(saturate(above.w / kGrassMostHeads)));
}

// How the collider `c` presses what stands at xz on ground at `ground`, plants reaching `reach` metres: the direction
// they are pressed to times how far (0 - 1).
float2 Press(Collider c, float2 xz, float ground, float reach, bool leg)
{
    if (c.radius <= 0.0f)
    {
        return float2(0.0f, 0.0f);
    }
    // The point of its axis nearest the texel across the ground.
    float2 axis = c.b.xz - c.a.xz;
    float along = dot(axis, axis);
    float t = along > 1e-6f ? saturate(dot(xz - c.a.xz, axis) / along) : 0.0f;
    float2 away = xz - lerp(c.a.xz, c.b.xz, t);
    float across = length(away);
    // The plants beside it lean away as well. A walker's foot stands for its leg, which parts the sward from the ground
    // to above the blades, as wide as a shin with the trousers around it.
    float r = leg ? max(1.3f * c.radius, 0.14f) : 1.3f * c.radius;
    if (across >= r)
    {
        return float2(0.0f, 0.0f);
    }
    float bottom = ground;
    if (!leg)
    {
        // The lowest its surface comes over the texel: of the part of its axis within its radius across the ground (all
        // of it, where it stands upright) at the nearest point or at that part's lower end.
        float half = along > 1e-6f ? sqrt((r * r - across * across) / along) : 1.0f;
        float low = c.a.y < c.b.y ? saturate(t - half) : saturate(t + half);
        float2 rest = xz - lerp(c.a.xz, c.b.xz, low);
        bottom = min(lerp(c.a.y, c.b.y, t) - sqrt(max(r * r - across * across, 0.0f)),
                     lerp(c.a.y, c.b.y, low) - sqrt(max(r * r - dot(rest, rest), 0.0f)));
    }
    float depth = saturate((ground + reach - bottom) / reach);
    float2 direction = across > 1e-4f ? away / across : float2(0.0f, 0.0f);
    float2 moving = c.velocity.xz;
    direction = normalize(direction + 0.5f * moving / max(length(moving), 0.5f) + float2(1e-6f, 0.0f));
    return direction * (depth * saturate(1.5f * (1.0f - across / r)));
}

void TrampleTexel(uint2 texel, GrassFrame d)
{
    int2 world = WorldTexel(int2(texel), int2(d.trampleWindow[0], d.trampleWindow[1]), kTrampleMapSize);
    int2 before = WorldTexel(int2(texel), int2(d.previousTrampleWindow[0], d.previousTrampleWindow[1]),
                             kTrampleMapSize);
    RWTexture2D<float4> map = ResourceDescriptorHeap[g.output0];
    RWTexture2D<float> settled = ResourceDescriptorHeap[g.settled];
    bool fresh = (g.flags & kGrassMapAll) != 0u || any(world != before);
    float2 last = fresh ? float2(0.0f, 0.0f) : map[texel].xy;
    float stays = fresh ? 0.0f : settled[texel];
    // Stems spring back within a second to how far they were broken, and stand up again over the next minute.
    stays *= exp(-d.timeStep / 40.0f);
    float down = length(last);
    float rises = stays + (down - stays) * exp(-d.timeStep / 0.45f);
    float2 pressed = down > 1e-4f ? last * (max(rises, 0.0f) / down) : float2(0.0f, 0.0f);
    if (g.colliderCount + g.presserCount > 0u)
    {
        float2 xz = (float2(world) + 0.5f) * kTrampleMapTexel;
        GrassGround ground = GrassGroundAt(d, xz);
        float reach = 1.4f * d.height * ground.tall; // the tallest blades'
        for (uint i = 0u; i < g.colliderCount + g.presserCount; ++i)
        {
            Collider c;
            bool leg = i < kWalkerFeet && g.colliderCount > 0u;
            if (i < g.colliderCount)
            {
                StructuredBuffer<Collider> colliders = ResourceDescriptorHeap[g.colliders];
                c = colliders[i];
            }
            else
            {
                ByteAddressBuffer pressers = ResourceDescriptorHeap[g.pressers];
                c = pressers.Load<Collider>(g.pressersOffset + (i - g.colliderCount) * 48u);
            }
            float2 press = Press(c, xz, ground.height, reach, leg);
            pressed = dot(press, press) > dot(pressed, pressed) ? press : pressed;
        }
        stays = max(stays, 0.5f * length(pressed));
    }
    map[texel] = float4(pressed, last);
    settled[texel] = stays;
}

// The fronts of the gusts over the sward: noise that drifts with the wind (GrassFrame::gustCells, gustOffset), drawn
// out across it, sharp where it arrives. Relative to the wind's mean, about 1.
float GustFronts(float2 xz, float2 across, int2 cells0, float2 offset0, int2 cells1, float2 offset1)
{
    float broad = 0.0f;
    float narrow = 0.0f;
    for (int k = -1; k <= 1; ++k)
    {
        broad += GrassNoise(xz / kGrassGustSize0 + across * (float(k) * 0.6f) + offset0, cells0);
        narrow += GrassNoise(xz / kGrassGustSize1 + across * (float(k) * 0.9f) + offset1, cells1);
    }
    float v = (0.62f * broad + 0.38f * narrow) * (1.0f / 3.0f);
    return lerp(0.5f, 1.9f, smoothstep(0.38f, 0.68f, v));
}

void WindTexel(uint3 texel, GrassFrame d)
{
    uint level = texel.z;
    float size = kGrassWindTexel * float(1u << level);
    int2 world = WorldTexel(int2(texel.xy), int2(d.windWindow[2u * level], d.windWindow[2u * level + 1u]),
                            kGrassWindSize);
    float2 xz = (float2(world) + 0.5f) * size;
    float4 v = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (d.wind.speed > 0.0f)
    {
        WindData w = d.wind;
        // What is finer than the level's texels would alias.
        for (uint i = 0u; i < kWindEddyModes; ++i)
        {
            float wavelength = 6.2831853f / max(length(w.eddies[i].wave), 1e-4f);
            w.eddies[i].amplitude *= saturate(0.5f * wavelength / size - 0.5f);
        }
        float3 p = float3(xz.x, 0.0f, xz.y); // (the field at the plants' own heights hardly differs)
        float fronts = saturate(3.0f * w.gustiness);
        float2 along = w.mean.xz / max(w.speed, 1e-3f);
        float2 across = float2(-along.y, along.x);
        float now = GustFronts(xz, across, int2(d.gustCells[0], d.gustCells[1]),
                               float2(d.gustOffset[0], d.gustOffset[1]), int2(d.gustCells[2], d.gustCells[3]),
                               float2(d.gustOffset[2], d.gustOffset[3]));
        float then = GustFronts(xz, across, int2(d.previousGustCells[0], d.previousGustCells[1]),
                                float2(d.previousGustOffset[0], d.previousGustOffset[1]),
                                int2(d.previousGustCells[2], d.previousGustCells[3]),
                                float2(d.previousGustOffset[2], d.previousGustOffset[3]));
        v.xy = WindVelocity(w, p, d.height).xz * lerp(1.0f, now, fronts);
        for (uint e = 0u; e < kWindEddyModes; ++e)
        {
            w.eddies[e].phase = d.previousPhases[e >> 2u][e & 3u];
        }
        for (uint k = 0u; k < kWindGustModes; ++k)
        {
            w.gusts[k].z = d.previousPhases[3][k];
        }
        v.zw = WindVelocity(w, p, d.height).xz * lerp(1.0f, then, fronts);
    }
    RWTexture2DArray<float4> map = ResourceDescriptorHeap[g.output0];
    map[texel] = v;
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    GrassFrame d = LoadGrassFrame(g.grass, g.grassOffset);
    if (g.mode == kGrassMapGround)
    {
        GroundTexel(id.xy, d);
    }
    else if (g.mode == kGrassMapTrample)
    {
        TrampleTexel(id.xy, d);
    }
    else
    {
        WindTexel(id, d);
    }
}
