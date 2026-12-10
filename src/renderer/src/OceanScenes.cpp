// The sea's scenes (docs/architecture.md §8.36): the open sea to the horizon under a low sun (ocean, from just above
// the waves; ocean_vista, from 120 m up), and the procedural world as an island in it (coast, on a beach; coast_cliff,
// on a cliff's top; coast_vista, from above the sea), the terrain's forest on its land. The coast's cameras are found
// on the terrain (where its coastline meets a ray from the world's centre), so that they follow the generator.

#include "air/core/Assert.h"
#include "air/renderer/Ocean.h"
#include "air/renderer/Scene.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/Water.h"

#include "SceneBuilders.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace air::renderer
{

void AddSea(SceneDesc& scene, const OceanDesc& sea)
{
    scene.sea = sea;
    scene.sea.enabled = true;
    // Water of the open sea's kind (docs/architecture.md §8.37), its foam white: the sea's own foam layer gives each
    // hit its coverage and albedo (OceanMaterialSample).
    Material water = MakeWaterMaterial("Sea", MakeWaterMedium(WaterKind::Sea), 0.03f);
    water.foamColor = {1.0f, 1.0f, 1.0f};
    scene.sea.material = detail::AddMaterial(scene, water);
}

namespace detail
{
namespace
{

using hlsl::float2;
using hlsl::float3;

constexpr float kDegrees = std::numbers::pi_v<float> / 180.0f;

// The open sea: a fresh breeze (Beaufort 5, 9 m/s at 10 m, 7.7 m/s at 2 m) blowing over 300 km, a swell from a storm
// far away under it, the sun 7 degrees up ahead of the camera, its glitter on the waves.
SceneDesc MakeOpenSea(const char* name, float height, float pitch, float fov)
{
    SceneDesc scene;
    scene.name = name;
    OceanDesc sea;
    sea.waves.fetch = 300e3f;
    sea.waves.swell = {.height = 1.1f, .period = 11.0f, .heading = 250.0f, .spread = 30.0f};
    AddSea(scene, sea);
    scene.dynamics.wind = {.speed = 7.7f, .heading = 235.0f, .gustiness = 0.4f};
    scene.sky = {.physical = true, .sunElevation = 7.0f, .sunAzimuth = 200.0f, .altitude = height};
    // Towards the sun, a little to its side.
    const float yaw = (200.0f + 12.0f) * kDegrees;
    const float3 eye(0.0f, height, 0.0f);
    LookAt(scene.camera, eye, eye + float3(std::sin(yaw), std::tan(pitch * kDegrees), std::cos(yaw)));
    scene.camera.verticalFov = fov;
    scene.camera.ev100 = 13.0f;
    return scene;
}

// The island world: the procedural terrain with a coast all round (TerrainCoast's defaults), the sea at its level, the
// wind and a swell coming in from the open sea (the coast's heading), the forest on its land.
struct Island
{
    std::shared_ptr<const Terrain> terrain;
    TerrainCoast coast;
};

Island MakeIsland()
{
    ProceduralTerrain world;
    world.coast.enabled = true;
    return {MakeProceduralTerrain(world), world.coast};
}

// Where the coastline crosses the ray from the world's centre towards `degrees` (from +x towards +z): coming in from
// the open sea 3.5 km out in 2 m steps, the last point under the sea before the land; and the land's height `inland`
// metres back from it.
struct Shore
{
    float2 at{};
    float2 seaward{};
    float rise = 0.0f; // the land's height above the sea `inland` metres back
};

Shore FindShore(const Terrain& terrain, float sea, float degrees, float inland)
{
    const float2 d(std::cos(degrees * kDegrees), std::sin(degrees * kDegrees));
    for (float r = 3500.0f; r > 0.0f; r -= 2.0f)
    {
        const float2 p = d * r;
        if (terrain.HeightAt(p.x, p.y) >= sea)
        {
            const float2 shore = d * (r + 2.0f);
            const float2 back = shore - d * inland;
            return {shore, d, terrain.HeightAt(back.x, back.y) - sea};
        }
    }
    return {d * 500.0f, d, 0.0f};
}

// The coast's scene, its camera at `eye` looking at `target` (sea coordinates: y above the sea).
SceneDesc MakeCoastScene(const char* name, const Island& island, float3 eye, float3 target, float fov)
{
    SceneDesc scene;
    scene.name = name;
    scene.terrain = island.terrain;
    const TerrainLook& look = island.terrain->Look();
    scene.terrainMaterial = AddMaterial(
        scene, {.name = "Ground", .baseColor = look.plainAlbedo, .roughness = look.plainRoughness, .grass = 1.0f});
    OceanDesc sea;
    sea.level = island.coast.seaLevel;
    sea.waves.fetch = 150e3f;
    sea.waves.swell = {.height = 1.3f, .period = 12.0f, .heading = island.coast.heading - 180.0f, .spread = 40.0f};
    AddSea(scene, sea);
    // A moderate breeze (Beaufort 4, 6.5 m/s at 10 m) from the open sea onto the land.
    scene.dynamics.wind = {.speed = 5.5f, .heading = island.coast.heading - 180.0f + 15.0f, .gustiness = 0.5f};
    const float3 from = eye + float3(0.0f, sea.level, 0.0f);
    scene.sky = {.physical = true, .sunElevation = 14.0f, .sunAzimuth = 250.0f, .altitude = std::max(eye.y, 1.0f)};
    LookAt(scene.camera, from, target + float3(0.0f, sea.level, 0.0f));
    scene.camera.verticalFov = fov;
    scene.camera.ev100 = 13.5f;
    AddTerrainForest(scene, sea.level + 3.0f);
    return scene;
}

} // namespace

SceneDesc MakeOcean()
{
    return MakeOpenSea("ocean", 2.5f, -4.0f, 0.75f);
}

SceneDesc MakeOceanVista()
{
    return MakeOpenSea("ocean_vista", 120.0f, -9.0f, 0.9f);
}

SceneDesc MakeCoast()
{
    // On a beach 30 m back from the water, 1.7 m above the sand, looking along the shore out to sea.
    const Island island = MakeIsland();
    const float sea = island.coast.seaLevel;
    Shore best = FindShore(*island.terrain, sea, island.coast.heading, 120.0f);
    best.rise = 1e9f;
    for (float a = -40.0f; a <= 40.0f; a += 5.0f) // the lowest land behind its shore (above the water): a beach
    {
        const Shore s = FindShore(*island.terrain, sea, island.coast.heading + a, 120.0f);
        best = s.rise < best.rise && s.rise > 1.0f ? s : best;
    }
    const float2 side(-best.seaward.y, best.seaward.x);
    const float2 eye = best.at - best.seaward * 30.0f;
    const float2 target = best.at + best.seaward * 150.0f + side * 120.0f;
    const float ground = island.terrain->HeightAt(eye.x, eye.y) - sea;
    return MakeCoastScene("coast", island, float3(eye.x, std::max(ground, 0.5f) + 1.7f, eye.y),
                          float3(target.x, 0.5f, target.y), 0.9f);
}

SceneDesc MakeCoastCliff()
{
    // On the edge of a high cliff, 1 m back from it, looking down at the sea 150 m out and 20 degrees along the coast:
    // of the shores within 90 degrees of the open sea's heading whose camera sees that water over the edge (the ground
    // below its line of sight), the one whose land stands highest 40 m in. The edge: the first point in from the shore
    // where the land stands at 90% of that height.
    const Island island = MakeIsland();
    const Terrain& terrain = *island.terrain;
    const float sea = island.coast.seaLevel;
    const auto ground = [&](float2 p) { return terrain.HeightAt(p.x, p.y) - sea; };
    float bestRise = -1.0f;
    float3 bestEye{};
    float3 bestTarget{};
    for (float a = -90.0f; a <= 90.0f; a += 5.0f)
    {
        const Shore s = FindShore(terrain, sea, island.coast.heading + a, 40.0f);
        if (s.rise <= bestRise)
        {
            continue;
        }
        float2 edge = s.at - s.seaward * 40.0f;
        for (float d = 0.0f; d < 40.0f; d += 0.5f)
        {
            const float2 p = s.at - s.seaward * d;
            if (ground(p) >= 0.9f * s.rise)
            {
                edge = p;
                break;
            }
        }
        const float2 side(-s.seaward.y, s.seaward.x);
        const float2 eye = edge - s.seaward;
        const float2 target = s.at + s.seaward * 150.0f + side * 55.0f;
        const float height = ground(eye) + 1.7f;
        const float reach = length(target - eye);
        bool clear = true;
        for (float r = 2.0f; r < reach && clear; r += 1.0f)
        {
            const float f = r / reach;
            clear = height * (1.0f - f) > ground(eye + (target - eye) * f) + 0.3f;
        }
        if (clear)
        {
            bestRise = s.rise;
            bestEye = float3(eye.x, height, eye.y);
            bestTarget = float3(target.x, 0.0f, target.y);
        }
    }
    AIR_CHECK(bestRise > 0.0f, "coast_cliff: no shore whose cliff sees the sea");
    return MakeCoastScene("coast_cliff", island, bestEye, bestTarget, 0.9f);
}

SceneDesc MakeCoastVista()
{
    // 250 m above the sea, 900 m out from the coast, looking back at the island.
    const Island island = MakeIsland();
    const Shore shore = FindShore(*island.terrain, island.coast.seaLevel, island.coast.heading, 100.0f);
    const float2 eye = shore.at + shore.seaward * 900.0f;
    const float2 target = shore.at - shore.seaward * 600.0f;
    return MakeCoastScene("coast_vista", island, float3(eye.x, 250.0f, eye.y), float3(target.x, 30.0f, target.y), 0.9f);
}

} // namespace detail
} // namespace air::renderer
