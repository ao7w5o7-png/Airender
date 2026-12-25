#pragma once

// The built-in scenes that BuiltinScenes.cpp lists, by the file that makes them; Scenes.h says what each is for.
// Internal to air_scenes.

#include "air/renderer/SceneDesc.h"

namespace air::scenes
{

using renderer::SceneDesc;

// TestScenes.cpp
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
SceneDesc MakeStillSea();
// The terrain's (TerrainScenes.cpp, docs/architecture.md §8.30).
SceneDesc MakeTerrain();
SceneDesc MakeTerrainVista();
SceneDesc MakeTerrainBoulders();
SceneDesc MakeTerrainPatch();
SceneDesc MakeTerrainPatchMesh();
SceneDesc MakeTerrainSnow();
// The vegetation's (VegetationScene.cpp, docs/architecture.md §8.31).
SceneDesc MakeForest();
SceneDesc MakeForestMesh();
SceneDesc MakeTerrainForest();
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
// The open grassland (GrasslandScene.cpp, docs/architecture.md §8.31).
SceneDesc MakeGrassland();
// The fog's (FogScenes.cpp, docs/architecture.md §8.38).
SceneDesc MakeForestFog();
SceneDesc MakeFogFluid();
// The particles' (ParticleScenes.cpp, docs/architecture.md §8.44).
SceneDesc MakeParticleYard();
SceneDesc MakeParticleSnow();
SceneDesc MakeParticleBlast();
// The sea's scenes (OceanScenes.cpp, docs/architecture.md §8.36).
SceneDesc MakeOcean();
SceneDesc MakeCoast();

} // namespace air::scenes
