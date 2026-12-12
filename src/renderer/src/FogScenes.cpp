// The fog's test scenes (Fog.h, docs/architecture.md §8.38), registered in SceneLibrary.cpp.

#include "SceneBuilders.h"

#include "air/renderer/Terrain.h"

namespace air::renderer::detail
{

// The forest meadow (MakeForest) on a still autumn morning: mist lying in the wood, the sun low behind the oak at the
// clearing's edge, so that its light comes through the canopy in shafts towards the camera (the fog's anisotropy
// scatters it forwards) and the trunks' shadows lie across the mist.
SceneDesc MakeForestFog()
{
    SceneDesc scene = MakeForest();
    scene.name = "forest_fog";
    scene.sky.sunElevation = 11.0f;
    scene.sky.sunAzimuth = -160.0f; // behind the oak's crown (from +z towards +x)
    scene.fog.layer = {.enabled = true,
                       .density = 0.03f,
                       .height = 0.0f,
                       .falloff = 14.0f,
                       .albedo = 0.97f,
                       .anisotropy = 0.8f,
                       .noise = 0.35f,
                       .noiseScale = 18.0f};
    scene.camera.ev100 = 13.0f;
    return scene;
}

// The braziers' yard (MakeBraziers) at the end of the blue hour, damp: a thin fog over the town, a denser bank of it
// drifting along the back wall, and two lanterns whose light it shows in glowing cones (their shadows, of the braziers
// and the walls, cut through it), the braziers' smoke among them.
SceneDesc MakeFogLamps()
{
    SceneDesc scene = MakeBraziers();
    scene.name = "fog_lamps";
    scene.sky.sunElevation = -5.0f; // after sunset: the sky's afterglow alone
    const u32 lantern = AddMaterial(scene, {.name = "Lantern2",
                                            .baseColor = {0.8f, 0.8f, 0.8f},
                                            .roughness = 0.5f,
                                            .emissionColor = {0.75f, 0.85f, 1.0f},
                                            .emissionNits = 40000.0f});
    SetTransform(AddInstance(scene, "Lantern2", AddMesh(scene, MakeSphere("Lantern2", 0.08f, 24)), lantern),
                 {-2.6f, 2.9f, -1.2f});
    scene.fog.layer = {.enabled = true,
                       .density = 0.05f,
                       .height = 0.0f,
                       .falloff = 30.0f,
                       .albedo = 0.95f,
                       .anisotropy = 0.5f,
                       .noise = 0.3f,
                       .noiseScale = 6.0f};
    scene.fog.volumes.push_back({.shape = FogShape::Ellipsoid,
                                 .position = {-0.5f, 0.8f, -2.0f},
                                 .size = {9.0f, 2.2f, 3.0f},
                                 .yaw = 8.0f,
                                 .density = 0.6f,
                                 .edge = 0.8f,
                                 .albedo = 0.96f,
                                 .anisotropy = 0.4f,
                                 .noise = 0.6f,
                                 .noiseScale = 1.5f});
    scene.dynamics.wind = {.speed = 0.6f, .heading = 10.0f};
    scene.camera.ev100 = 6.0f;
    return scene;
}

// The snow of terrain_snow at dawn, a layer of ground fog in the valley a simulation moves (Fluid): it drifts with a
// breeze, and the walker (aircli --walker-path 94.34,29.83,2.06,101.38,29.83,5.86,1.4,10, as on terrain_snow) stirs it
// with every step, and steam rises from a warm spring by its path; the camera looks across the path towards the low
// sun, which lights the fog from behind.
SceneDesc MakeFogFluid()
{
    SceneDesc scene = MakeTerrainSnow();
    scene.name = "fog_fluid";
    scene.sky.sunElevation = 9.0f;
    const Terrain& terrain = *scene.terrain;
    const float3 eye = terrain.Drop({104.0f, 0.0f, 15.0f}, 1.3f);
    LookAt(scene.camera, eye, terrain.Drop({97.0f, 0.0f, 3.0f}, 0.4f));
    scene.camera.verticalFov = 0.7f;
    const float3 centre = terrain.Drop({98.0f, 0.0f, 4.0f}, 0.0f);
    Fluid fluid;
    fluid.position = centre - float3(0.0f, 0.3f, 0.0f); // its floor under the ground's: the terrain's cells are walls
    fluid.size = {24.0f, 8.0f, 24.0f};
    fluid.resolution = 96;
    fluid.density = 0.8f; // per metre where the fluid's density is 1: the steam
    fluid.albedo = 0.97f;
    fluid.anisotropy = 0.5f;
    fluid.initialDensity = 0.35f; // a layer of thinner, cold fog over the snow
    fluid.buoyancy = 1.5f;        // what is warm rises
    fluid.weight = 0.3f;          // what is cold lies low
    fluid.vorticity = 3.0f;
    fluid.dissipation = 0.02f;
    fluid.cooling = 0.4f;
    fluid.windDrag = 0.05f;
    // Steam from a warm spring by the path: it rises, cools, and the breeze bends it over.
    fluid.sources.push_back({.position = terrain.Drop({96.5f, 0.0f, 1.0f}, 0.2f),
                             .radius = 0.6f,
                             .rate = 4.0f,
                             .temperature = 3.0f,
                             .velocity = {0.0f, 0.8f, 0.0f}});
    scene.fog.fluids.push_back(fluid);
    scene.dynamics.wind = {.speed = 0.4f, .heading = 30.0f, .gustiness = 0.2f, .turbulence = 0.1f};
    scene.camera.ev100 = 12.6f;
    return scene;
}

} // namespace air::renderer::detail
