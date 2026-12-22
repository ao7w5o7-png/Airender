#pragma once

// Helpers for the built-in scene definitions (SceneLibrary.cpp, TestScenes.cpp). Internal to the
// renderer module.

#include "air/renderer/Scene.h"

#include <string>

namespace air::renderer::detail
{

u32 AddMaterial(SceneDesc& scene, Material material);
u32 AddMesh(SceneDesc& scene, Mesh mesh);
Instance& AddInstance(SceneDesc& scene, std::string name, u32 mesh, u32 material);

// Points the camera from `eye` at `target` (camera yaw 0 / pitch 0 looks down -z).
void LookAt(Camera& camera, float3 eye, float3 target);

// Disc in the plane through `center` facing `normal`, as a triangle fan.
Mesh MakeDisc(std::string name, float3 center, float3 normal, float radius, u32 segments);

// Deterministic random numbers (PCG32): the same sequence on every compiler and standard library,
// so generated scenes, and the images rendered from them, match across platforms.
class Random
{
public:
    explicit Random(u64 seed) : mState(seed * 6364136223846793005ull + 1442695040888963407ull) {}
    u32 NextU32()
    {
        const u64 old = mState;
        mState = old * 6364136223846793005ull + 1442695040888963407ull;
        const u32 shifted = u32(((old >> 18u) ^ old) >> 27u);
        const u32 rotation = u32(old >> 59u);
        return (shifted >> rotation) | (shifted << ((32u - rotation) & 31u));
    }
    float Next() { return float(NextU32() >> 8) * (1.0f / 16777216.0f); } // [0, 1)
    float Range(float lo, float hi) { return lo + (hi - lo) * Next(); }

private:
    u64 mState;
};

// Linear RGB for a hue in [0, 1) at full saturation and value.
float3 Hue(float h);

// Test scenes (TestScenes.cpp), registered in SceneLibrary.cpp; see Scene.h for what each one tests.
SceneDesc MakeVeachMis();
SceneDesc MakeManyLights();
SceneDesc MakeSunset();
SceneDesc MakeCumulus();
SceneDesc MakeGoldenCumulus();
SceneDesc MakeSmoke();
SceneDesc MakeBraziers();
SceneDesc MakeTextured();
SceneDesc MakeCoated();
SceneDesc MakeSubsurface();
// The water's (WaterScenes.cpp, docs/architecture.md §8.37).
SceneDesc MakePool();
SceneDesc MakeStillSea();
// The terrain's (TerrainScenes.cpp, docs/architecture.md §8.30).
SceneDesc MakeTerrain();
SceneDesc MakeTerrainRidge();
SceneDesc MakeTerrainVista();
SceneDesc MakeTerrainBoulders();
SceneDesc MakeTerrainPatch();
SceneDesc MakeTerrainPatchMesh();
SceneDesc MakeTerrainSnow();
SceneDesc MakeTerrainMud();
// The vegetation's (VegetationScene.cpp, docs/architecture.md §8.31).
SceneDesc MakeForest();
SceneDesc MakeForestMesh();
SceneDesc MakeTerrainForest();
SceneDesc MakeTerrainForestEdge();
SceneDesc MakeTerrainForestVista();
// The forest of terrain_forest on scene.terrain (VegetationScene.cpp), its plants on ground above `shore` metres (a
// sea's beaches stay bare); without the vegetation assets, none.
void AddTerrainForest(SceneDesc& scene, float shore);
// The forest pack's (ForestScenes.cpp, docs/architecture.md §8.42).
SceneDesc MakeWoods();
SceneDesc MakeWoodsFull();
SceneDesc MakeWoodsBare();
SceneDesc MakeWoodsVista();
SceneDesc MakeWoodsGallery();
SceneDesc MakeWoodsLods();
SceneDesc MakeWoodsLodsFull();
// The fog's (FogScenes.cpp, docs/architecture.md §8.38).
SceneDesc MakeForestFog();
SceneDesc MakeFogLamps();
SceneDesc MakeFogFluid();
// The sea's scenes (OceanScenes.cpp, docs/architecture.md §8.36).
SceneDesc MakeOcean();
SceneDesc MakeOceanVista();
SceneDesc MakeCoast();
SceneDesc MakeCoastCliff();
SceneDesc MakeCoastVista();

} // namespace air::renderer::detail
