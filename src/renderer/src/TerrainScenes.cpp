// The terrain's test scenes (docs/architecture.md §8.30): the procedural world (Terrain.h, 8 x 8 km of eroded
// mountains, hills and plains, made of noise: no downloads) under the physical sky, seen from three cameras, the world
// strewn with boulders made as clustered meshes (one memory budget for both), and a patch of it for validation, as
// clusters and as a plain mesh of the same samples.

#include "air/core/TaskSystem.h"
#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Scene.h"
#include "air/renderer/Terrain.h"

#include "PortableMath.h"
#include "SceneBuilders.h"
#include "TerrainNoise.h"

#include <algorithm>
#include <format>
#include <unordered_map>

namespace air::renderer::detail
{

namespace
{

using hlsl::float3;

// The afternoon sky over a terrain seen from `eye`: the world's heights are above sea level, and the sky's viewer
// stands at the camera's (the air in front of what lies below the horizon reaches as far as the ground under the
// viewer).
Sky TerrainSky(float3 eye)
{
    return {.physical = true, .sunElevation = 27.0f, .sunAzimuth = 215.0f, .altitude = std::max(eye.y, 1.0f)};
}

// The world under the afternoon sun, its camera at `eye` (`lift` metres above the ground under it) looking at `target`
// (`targetLift` metres above the ground under it).
SceneDesc MakeTerrainWorld(const char* name, float3 eye, float lift, float3 target, float targetLift, float fov)
{
    SceneDesc scene;
    scene.name = name;
    const std::shared_ptr<const Terrain> terrain = MakeProceduralTerrain({});
    const TerrainLook& look = terrain->Look();
    scene.terrain = terrain;
    scene.terrainMaterial =
        AddMaterial(scene, {.name = "Ground", .baseColor = look.plainAlbedo, .roughness = look.plainRoughness});
    const float3 from = terrain->Drop(eye, lift);
    scene.sky = TerrainSky(from);
    LookAt(scene.camera, from, terrain->Drop(target, targetLift));
    scene.camera.verticalFov = fov;
    scene.camera.ev100 = 14.0f;
    return scene;
}

// The validation patch (terrain_patch, terrain_patch_mesh): 512 x 512 m of the range's north face cut out of the world
// (its gullies and spurs), plain grey (no virtual texture), seen from its upper corner.
constexpr u32 kPatchX = 3072;
constexpr u32 kPatchZ = 5056;
constexpr u32 kPatchQuads = 512;

std::shared_ptr<const Terrain> MakePatch()
{
    ProceduralTerrain desc;
    desc.windowX = kPatchX;
    desc.windowZ = kPatchZ;
    desc.windowQuads = kPatchQuads;
    desc.textureSize = 0;
    desc.look.plainOnly = true;
    return MakeProceduralTerrain(desc);
}

// --- Boulders (terrain_boulders) ---

// Value noise of unit lattice cells in 3D, quintic fades: about [-1, 1].
float ValueNoise3(float3 p, u32 seed)
{
    const float3 f(std::floor(p.x), std::floor(p.y), std::floor(p.z));
    const i32 ix = i32(f.x);
    const i32 iy = i32(f.y);
    const i32 iz = i32(f.z);
    const auto fade = [](float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); };
    const float u = fade(p.x - f.x);
    const float v = fade(p.y - f.y);
    const float w = fade(p.z - f.z);
    const auto at = [&](i32 dx, i32 dy, i32 dz)
    {
        const u32 h = detail::NoiseHash(ix + dx, iy + dy, seed + u32(iz + dz) * 0x632be5abu);
        return detail::NoiseUnit(h) * 2.0f - 1.0f;
    };
    const auto mix = [](float a, float b, float t) { return a + (b - a) * t; };
    const float front = mix(mix(at(0, 0, 0), at(1, 0, 0), u), mix(at(0, 1, 0), at(1, 1, 0), u), v);
    const float back = mix(mix(at(0, 0, 1), at(1, 0, 1), u), mix(at(0, 1, 1), at(1, 1, 1), u), v);
    return mix(front, back, w);
}

struct Boulder
{
    std::vector<float3> positions;
    std::vector<u32> indices;
};

// A boulder of about unit radius: an icosphere subdivided `subdivisions` times (20 4^n triangles) shaped into a
// flattened ellipsoid cut by a dozen random planes (its fracture faces), rounded where they meet and roughened by
// noise.
Boulder MakeBoulder(u32 seed, u32 subdivisions)
{
    Boulder b;
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;
    b.positions = {{-1, t, 0},  {1, t, 0},  {-1, -t, 0}, {1, -t, 0}, {0, -1, t},  {0, 1, t},
                   {0, -1, -t}, {0, 1, -t}, {t, 0, -1},  {t, 0, 1},  {-t, 0, -1}, {-t, 0, 1}};
    b.indices = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4,  11, 10, 2,  10, 7, 6, 7, 1, 8,
                 3, 9,  4, 3, 4, 2, 3, 2, 6, 3, 6, 8,  3, 8,  9,  4, 9, 5, 2, 4,  11, 6,  2,  10, 8,  6, 7, 9, 8, 1};
    for (float3& p : b.positions)
    {
        p = hlsl::normalize(p);
    }
    for (u32 level = 0; level < subdivisions; ++level)
    {
        std::unordered_map<u64, u32> midpoints;
        const auto mid = [&](u32 a, u32 c)
        {
            const u64 key = u64(std::min(a, c)) << 32 | std::max(a, c);
            const auto [it, added] = midpoints.try_emplace(key, u32(b.positions.size()));
            if (added)
            {
                b.positions.push_back(hlsl::normalize(b.positions[a] + b.positions[c]));
            }
            return it->second;
        };
        std::vector<u32> finer;
        finer.reserve(b.indices.size() * 4);
        for (size_t i = 0; i < b.indices.size(); i += 3)
        {
            const u32 v0 = b.indices[i];
            const u32 v1 = b.indices[i + 1];
            const u32 v2 = b.indices[i + 2];
            const u32 m01 = mid(v0, v1);
            const u32 m12 = mid(v1, v2);
            const u32 m20 = mid(v2, v0);
            finer.insert(finer.end(), {v0, m01, m20, v1, m12, m01, v2, m20, m12, m01, m12, m20});
        }
        b.indices.swap(finer);
    }
    u32 state = detail::NoiseHash(i32(seed), 7, 0x5eedu);
    const auto next = [&]
    {
        state = detail::NoiseHash(i32(state), 13, seed);
        return detail::NoiseUnit(state);
    };
    // At most one draw a call: a call's arguments are evaluated in an order each compiler picks (MSVC from the last,
    // Clang from the first), and the boulders must be the same everywhere. These keep MSVC's order.
    const float axisZ = 0.65f + 0.3f * next();
    const float3 axes(1.0f, 0.5f + 0.3f * next(), axisZ);
    const auto ellipsoid = [&](float3 d)
    {
        const float3 q = d / axes;
        return 1.0f / std::sqrt(hlsl::dot(q, q));
    };
    struct Plane
    {
        float3 normal;
        float offset;
    };
    std::vector<Plane> planes(8 + u32(next() * 7.0f));
    for (Plane& plane : planes)
    {
        float3 n;
        do
        {
            const float z = next();
            const float y = next();
            n = float3(next(), y, z) * 2.0f - 1.0f;
        } while (hlsl::dot(n, n) > 1.0f || hlsl::dot(n, n) < 0.01f);
        plane.normal = hlsl::normalize(n);
        plane.offset = (0.6f + 0.28f * next()) * ellipsoid(plane.normal);
    }
    // A polynomial smooth minimum: the faces meet in edges rounded over about `k`.
    const auto smoothMin = [](float a, float c, float k)
    {
        const float h = std::max(k - std::abs(a - c), 0.0f) / k;
        return std::min(a, c) - h * h * k * 0.25f;
    };
    for (float3& p : b.positions)
    {
        const float3 d = p;
        float r = ellipsoid(d);
        for (const Plane& plane : planes)
        {
            const float c = hlsl::dot(d, plane.normal);
            if (c > 0.05f)
            {
                r = smoothMin(r, plane.offset / c, 0.07f);
            }
        }
        // Weathering: bumps and hollows over the faces.
        float noise = 0.0f;
        float amplitude = 0.5f;
        float frequency = 2.5f;
        for (u32 o = 0; o < 5; ++o)
        {
            noise += amplitude * ValueNoise3(d * frequency, seed + o * 31u);
            amplitude *= 0.5f;
            frequency *= 2.1f;
        }
        p = d * (r * (1.0f + 0.05f * noise));
    }
    return b;
}

// Boulders strewn over the ground within `radius` metres of `center`: more on steeper ground, in patches and around the
// camera (none within 3 m of it), most of them small (0.3 to 3.5 m across, their number falling off as a power of their
// size), each turned at random, its lowest point a little below the lowest ground under it. Clustered meshes: eight
// shapes of 82k triangles.
void AddBoulders(SceneDesc& scene, const Terrain& terrain, float3 center, float radius)
{
    const float3 eye = scene.camera.position;
    constexpr u32 kShapes = 8;
    std::vector<Boulder> shapes(kShapes);
    TaskSystem::Current().ParallelFor(kShapes, [&](u32 i) { shapes[i] = MakeBoulder(i * 7919u + 1u, 6); });
    scene.clusterGeometry =
        BuildClusterGeometry(kShapes,
                             [&](u32 i, std::vector<ClusterMeshPart>& parts)
                             {
                                 parts.push_back({.positions = shapes[i].positions, .indices = shapes[i].indices});
                                 return std::format("Boulder{}", i);
                             });
    const auto srgb = [](float r, float g, float b)
    {
        const auto decode = [](float c)
        { return float(detail::PortablePow((double(c) / 255.0 + 0.055) / 1.055, 2.4)); };
        return float3(decode(r), decode(g), decode(b));
    };
    const float3 tints[4] = {srgb(128, 123, 115), srgb(108, 103, 96), srgb(140, 131, 117), srgb(97, 95, 92)};
    u32 firstMaterial = 0;
    for (u32 i = 0; i < 4; ++i)
    {
        const u32 m =
            AddMaterial(scene, {.name = std::format("Boulder{}", i), .baseColor = tints[i], .roughness = 0.8f});
        firstMaterial = i == 0 ? m : firstMaterial;
    }
    constexpr float kCell = 3.0f;
    constexpr float kSmallest = 0.3f;
    constexpr float kLargest = 3.5f;
    constexpr double kExponent = 1.6; // of the sizes' distribution's tail
    const double tail = 1.0 - detail::PortablePow(kSmallest / kLargest, kExponent);
    const i32 cells = i32(radius / kCell);
    for (i32 gz = -cells; gz <= cells; ++gz)
    {
        for (i32 gx = -cells; gx <= cells; ++gx)
        {
            const u32 h = detail::NoiseHash(gx, gz, 0xb01du);
            const float x = center.x + (float(gx) + detail::NoiseUnit(h)) * kCell;
            const float z = center.z + (float(gz) + detail::NoiseUnit(h * 31u + 7u)) * kCell;
            const float dx = x - center.x;
            const float dz = z - center.z;
            if (dx * dx + dz * dz > radius * radius || !terrain.Contains(x, z))
            {
                continue;
            }
            const float slope = 1.0f - terrain.NormalAt(x, z).y;
            const float patches = detail::SmoothStep(-0.2f, 0.5f, detail::Fbm(x / 60.0f, z / 60.0f, 0xb02du, 3));
            const float around = std::sqrt((x - eye.x) * (x - eye.x) + (z - eye.z) * (z - eye.z));
            if (around < 3.0f)
            {
                continue;
            }
            const float density = (0.04f + 0.5f * detail::SmoothStep(0.05f, 0.3f, slope)) * patches +
                                  0.3f * detail::SmoothStep(30.0f, 8.0f, around);
            if (detail::NoiseUnit(h * 17u + 3u) >= density)
            {
                continue;
            }
            const double u = detail::NoiseUnit(h * 13u + 5u);
            const float size = float(kSmallest * detail::PortablePow(1.0 - u * tail, -1.0 / kExponent));
            // A random turn: a unit quaternion.
            float q[4];
            u32 k = h;
            float length = 0.0f;
            do
            {
                for (float& c : q)
                {
                    k = detail::NoiseHash(i32(k), 29, 0xb03du);
                    c = detail::NoiseUnit(k) * 2.0f - 1.0f;
                }
                length = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            } while (length > 1.0f || length < 0.01f);
            const float n = 1.0f / std::sqrt(length);
            const float w = q[0] * n;
            const float qx = q[1] * n;
            const float qy = q[2] * n;
            const float qz = q[3] * n;
            const float rotation[3][3] = {
                {1.0f - 2.0f * (qy * qy + qz * qz), 2.0f * (qx * qy - w * qz), 2.0f * (qx * qz + w * qy)},
                {2.0f * (qx * qy + w * qz), 1.0f - 2.0f * (qx * qx + qz * qz), 2.0f * (qy * qz - w * qx)},
                {2.0f * (qx * qz - w * qy), 2.0f * (qy * qz + w * qx), 1.0f - 2.0f * (qx * qx + qy * qy)}};
            const u32 shape = (h >> 7) % kShapes;
            float lowest = 0.0f;
            for (size_t v = 0; v < shapes[shape].positions.size(); v += 7)
            {
                const float3 p = shapes[shape].positions[v];
                lowest = std::min(lowest, rotation[1][0] * p.x + rotation[1][1] * p.y + rotation[1][2] * p.z);
            }
            float ground = terrain.HeightAt(x, z);
            for (u32 c = 0; c < 4; ++c)
            {
                const float ox = (c & 1u ? 0.4f : -0.4f) * size;
                const float oz = (c & 2u ? 0.4f : -0.4f) * size;
                if (terrain.Contains(x + ox, z + oz))
                {
                    ground = std::min(ground, terrain.HeightAt(x + ox, z + oz));
                }
            }
            // A clustered mesh's instances share its material (its clusters' slots name it).
            ClusterInstance instance{
                .name = std::format("Boulder{}_{}", gx, gz), .mesh = shape, .materialBase = firstMaterial + shape % 4u};
            for (u32 r = 0; r < 3; ++r)
            {
                for (u32 c = 0; c < 3; ++c)
                {
                    instance.transform[r][c] = rotation[r][c] * size;
                }
            }
            instance.transform[0][3] = x;
            instance.transform[1][3] = ground - lowest * size - 0.12f * size;
            instance.transform[2][3] = z;
            scene.clusterInstances.push_back(std::move(instance));
        }
    }
}

SceneDesc MakePatchScene(const char* name, const Terrain& terrain)
{
    SceneDesc scene;
    scene.name = name;
    const Terrain::Desc& d = terrain.GetDesc();
    const float size = terrain.Size();
    const float3 center(d.originX + 0.5f * size, 0.0f, d.originZ + 0.5f * size);
    const float3 eye = terrain.Drop(center + float3(-0.45f * size, 0.0f, 0.42f * size), 60.0f);
    scene.sky = TerrainSky(eye);
    LookAt(scene.camera, eye, terrain.Drop(center, 0.0f));
    scene.camera.verticalFov = 0.75f;
    scene.camera.ev100 = 14.0f;
    return scene;
}

} // namespace

SceneDesc MakeTerrain()
{
    // On a slope above the valley north of the range, looking across it at the range's highest peak and its sunlit
    // face, the gullies running down it.
    return MakeTerrainWorld("terrain", {300.0f, 0.0f, -700.0f}, 1.7f, {-836.0f, 0.0f, 1728.0f}, -150.0f, 0.85f);
}

SceneDesc MakeTerrainRidge()
{
    // On the crest of a ridge east of the valley, 790 m up, looking across the valley at the range.
    return MakeTerrainWorld("terrain_ridge", {2688.0f, 0.0f, -250.0f}, 1.7f, {-400.0f, 0.0f, 1500.0f}, -200.0f, 0.8f);
}

SceneDesc MakeTerrainVista()
{
    // High above the plains to the east, over the whole range, the sun from the left.
    return MakeTerrainWorld("terrain_vista", {3600.0f, 0.0f, -3000.0f}, 650.0f, {-600.0f, 0.0f, 1300.0f}, 0.0f, 0.7f);
}

SceneDesc MakeTerrainBoulders()
{
    // In the hills east of the valley, looking across a hollow at the slope rising behind it, both strewn with boulders
    // (170 m around the hollow): clustered meshes on the terrain, one memory-driven level of detail scale for both
    // (--cluster-memory, --terrain-memory).
    SceneDesc scene =
        MakeTerrainWorld("terrain_boulders", {1340.0f, 0.0f, -1612.0f}, 1.7f, {1258.0f, 0.0f, -1486.0f}, 10.0f, 0.9f);
    const float3 ahead = scene.camera.position + scene.camera.Forward() * 70.0f;
    AddBoulders(scene, *scene.terrain, ahead, 170.0f);
    return scene;
}

namespace
{

// Ground the walker presses (terrain_snow, terrain_mud): the world with `look`, the camera 1.8 m above the valley's
// flat floor (28 m up, a slope of 1 - 2%), looking down at the ground 6 m ahead, the range beyond, where
// `--walker-path` across the view leaves prints (TerrainScene's deformation; docs/architecture.md §8.30). The walker
// is on: in the editor its feet step under a camera that moves within 2.5 m of the ground (a still camera's stand out
// of its view).
SceneDesc MakeTrampledGround(const char* name, const TerrainLook& look, float ev100)
{
    SceneDesc scene;
    scene.name = name;
    ProceduralTerrain desc;
    desc.look = look;
    const std::shared_ptr<const Terrain> terrain = MakeProceduralTerrain(desc);
    scene.terrain = terrain;
    scene.terrainMaterial =
        AddMaterial(scene, {.name = "Ground", .baseColor = look.plainAlbedo, .roughness = look.plainRoughness});
    const float3 eye = terrain->Drop({100.0f, 0.0f, 0.0f}, 1.8f);
    const float3 ahead(-0.476f, 0.0f, 0.879f); // towards the range's highest peak
    scene.sky = TerrainSky(eye);
    LookAt(scene.camera, eye, terrain->Drop(eye + ahead * 6.0f, 0.0f));
    scene.camera.verticalFov = 0.8f;
    scene.camera.ev100 = ev100;
    scene.dynamics.walker = true;
    return scene;
}

} // namespace

SceneDesc MakeTerrainSnow()
{
    // Winter: snow down to the valley (all but the steepest faces), 16 cm of it giving under a boot; exposed for the
    // snow under the afternoon sun (27 degrees up), which a metered exposure takes for middle grey.
    TerrainLook look;
    look.snowLine = -400.0f;
    return MakeTrampledGround("terrain_snow", look, 13.6f);
}

SceneDesc MakeTerrainMud()
{
    // After rain: the meadow's soil soaked, prints 5 - 9 cm deep in it, a couple in the grass.
    TerrainLook look;
    look.mud = 1.0f;
    return MakeTrampledGround("terrain_mud", look, 14.0f);
}

SceneDesc MakeTerrainPatch()
{
    const std::shared_ptr<const Terrain> terrain = MakePatch();
    SceneDesc scene = MakePatchScene("terrain_patch", *terrain);
    scene.terrain = terrain;
    scene.terrainMaterial = AddMaterial(
        scene,
        {.name = "Ground", .baseColor = terrain->Look().plainAlbedo, .roughness = terrain->Look().plainRoughness});
    return scene;
}

SceneDesc MakeTerrainPatchMesh()
{
    const std::shared_ptr<const Terrain> terrain = MakePatch();
    SceneDesc scene = MakePatchScene("terrain_patch_mesh", *terrain);
    const u32 material = AddMaterial(
        scene,
        {.name = "Ground", .baseColor = terrain->Look().plainAlbedo, .roughness = terrain->Look().plainRoughness});
    AddInstance(scene, "Patch", AddMesh(scene, MakeTerrainMesh(*terrain, 0, 0, terrain->Quads())), material);
    return scene;
}

} // namespace air::renderer::detail
