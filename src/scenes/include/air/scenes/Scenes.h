#pragma once

// The scenes the engine is shown and tested with, by name: made in code, or composed of downloaded models. A library of
// its own (air_scenes) that the tools and the tests link: a game makes its own scenes and leaves this one out.

#include "air/renderer/SceneDesc.h"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace air::scenes
{

// Built-in scenes (all procedural and deterministic, so their images match across platforms):
//   cornell_box    the default: a 2 m box with a ceiling light, a tall box and a gold sphere
// and the test scenes, the fixtures of tests and checks: made by name (MakeBuiltinScene, --scene NAME) but
// left out of the scene lists (SceneNames: the editor's, aircli scenes), but for the showcases of the large worlds
// and the sea, which the lists hold with cornell_box: prop_world, terrain_vista, forest, terrain_forest, grassland,
// ocean and coast:
//   furnace        spheres of increasing roughness in a uniform environment: with
//                  energy-conserving white materials they become invisible
//   veach_mis      4 glossy plates reflecting 4 spherical lights of equal power and very different
//                  sizes (Veach's MIS test): NEE and BSDF sampling each fail somewhere
//   many_lights    a hall lit by ~370 lights spanning two orders of magnitude: light selection
//   sunset         a plain under a low sun: the physical sky's colours, long shadows
//   cumulus        a meadow under fair-weather cumulus: the clouds' light, shadows and silver
//                  linings
//   smoke          smoke rising from a brazier against a wall at sunset (a volume, Volume.h): light
//                  scattered in a medium from embers, the sun and the sky
//   braziers       three plumes that overlap, lit by the dusk sun, their embers and a lantern among
//                  them: several volumes and light groups near and inside them
//   textured       a courtyard corner of textured materials (tiles, bricks, metal plates) in the
//                  afternoon sun: normal maps, glazed and metallic texels (MaterialTextures)
//   coated         the courtyard with clear coats: car paint, lacquered tiles, coated metal plates
//                  (Material::coat)
//   subsurface     marble, jade, skin and wax balls and a thin jade slab against a low sun
//                  (Material::subsurfaceRadius)
//   still_sea      a calm sea over a sandy beach, boulders, foam along the waterline (Material::water):
//                  depth, foam, Snell's window from below (move the camera under the water)
//   prop_world     a world of cells (World.h): 4 x 4 km of meadow with villages, ruins, stone circles,
//                  towers, windmills and crags, streamed around the camera
//   forest         a meadow among oaks and hazels placed by cell on rolling ground (Vegetation.h, the
//                  vegetation assets; without them the meadow alone), the plants clustered meshes;
//                  forest_mesh the same as meshes
//   forest_fog     the forest in morning mist, the low sun behind an oak: light shafts through the canopy (Fog.h)
//   fog_fluid      terrain_snow at dawn, a layer of ground fog a simulation moves (ParticleGas): the walker stirs it
//   particles      a yard at sunset: a fire with its smoke and embers, sparks that bounce off the ground, steam from a
//                  drain, dust in the light (Particles.h)
//   particles_snow terrain_snow in a storm: a million flakes in the wind around the camera
//   particles_blast a charge that goes off before a brick wall every seven seconds: fire that turns into smoke, rubble
//                  that draws trails of dust, grit and sparks
//   terrain_forest a forest over the terrain's valleys and lower slopes, made cell by cell around the
//                  camera (World.h)
//   grassland      a rolling plain of grass in flower, herbs and low shrubs to the horizon (GroundCover.h,
//                  docs/architecture.md §8.31)
//   ocean          the open sea to the horizon under a low sun (Ocean.h, docs/architecture.md §8.36)
//   coast          a beach of the procedural world as an island (TerrainCoast.h), the sea and the forest
//   woods          a valley under 12 million plants of a published forest pack (ForestPack.h, docs/architecture.md
//                  §8.42; on the procedural world where it is not fetched); woods_vista, woods_full, woods_bare,
//                  woods_gallery, woods_lods and woods_lods_full, what they are for: docs/playbooks/forest.md
renderer::SceneDesc MakeCornellBox();
renderer::SceneDesc MakeFurnaceScene();
// Every built-in scene, the test scenes included.
std::vector<std::string> BuiltinSceneNames();
// Whether `name` is one of the test scenes (above) that the scene lists leave out (not cornell_box, not a showcase).
bool IsTestScene(std::string_view name);
std::optional<renderer::SceneDesc> MakeBuiltinScene(std::string_view name);

// The file scenes (docs/architecture.md §8.18): models composed under a sky. `tools/air.py fetch-scenes` downloads
// their assets from pinned commits into .deps/scenes/<scene>/ (AIR_SCENE_ASSETS elsewhere); nothing of them is
// committed.
//   picapica   the PICA PICA assets of SEED (Electronic Arts; CC BY-NC 4.0): a toy factory of plastic
//              machines, pallets, books and robots around the mini diorama, in the afternoon sun
//   sponza     the Sponza atrium (Crytek; Khronos glTF sample assets, under the license that names):
//              textures, normal maps and cutout foliage under the sky through the open roof
//   zorah      the geometry export of NVIDIA's RTX Kit Zorah sample (MIT): a palace courtyard of 1.6
//              billion triangles as clustered meshes (ImportClusteredModel, docs/architecture.md §8.22);
//              zorah_courtyard leaves its mountains out
//   landscape  Laubwerk's Landscape from pbrt-v4's scenes (CC BY 4.0): a meadow between woods with a pond, a brook
//              and a lake; its trees clustered meshes that sway (docs/architecture.md §8.31), its meadow the raster
//              grass, its brook running water (River.h, §8.43)
std::vector<std::string> FileSceneNames();
// A file scene; nullopt with `error` saying what is missing and how to fetch it.
std::optional<renderer::SceneDesc> MakeFileScene(std::string_view name, std::string* error);

// The scene list (the editor's, aircli scenes): the built-in scenes but the test scenes (above), then the
// file scenes. MakeScene makes any scene by name, the test scenes too, and also takes the path of a model
// file (MakeModelScene).
std::vector<std::string> SceneNames();
std::optional<renderer::SceneDesc> MakeScene(std::string_view name, std::string* error = nullptr);

} // namespace air::scenes
