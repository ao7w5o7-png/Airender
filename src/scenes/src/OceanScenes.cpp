// The sea's scenes (docs/architecture.md §8.36): the open sea to the horizon under a low sun (ocean, from just above
// the waves), and the procedural world as an island in it (coast, on a beach), the terrain's forest on its land. The
// coast's camera is found on the terrain (where its coastline meets a ray from the world's centre), so that it follows
// the generator.

#include "air/core/Assert.h"
#include "air/renderer/Ocean.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/Water.h"
#include "air/renderer/detail/SceneBuilders.h"

#include "BuiltinScenes.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace air::scenes
{

using namespace renderer;
using namespace renderer::detail;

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

} // namespace air::scenes
