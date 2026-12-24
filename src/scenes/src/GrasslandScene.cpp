// The open grassland (docs/architecture.md §8.31): the plains of the procedural world under a windy afternoon, the
// range far behind them, all of what grows there the raster grass's: a sward of blades with flowering grasses, flowers,
// herbs and small shrubs in patches (renderer::GroundCover), to the horizon. No assets.

#include "air/renderer/SceneDesc.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/detail/SceneBuilders.h"

#include "BuiltinScenes.h"

#include <algorithm>
#include <memory>

namespace air::scenes
{

using namespace renderer;
using namespace renderer::detail;

SceneDesc MakeGrassland()
{
    SceneDesc scene;
    scene.name = "grassland";
    const std::shared_ptr<const Terrain> terrain = MakeProceduralTerrain({});
    const TerrainLook& look = terrain->Look();
    scene.terrain = terrain;
    scene.terrainMaterial = AddMaterial(
        scene, {.name = "Ground", .baseColor = look.plainAlbedo, .roughness = look.plainRoughness, .grass = 1.0f});

    GroundCover& cover = scene.groundCover;
    cover.density = 1500.0f;
    cover.height = 0.3f;
    cover.width = 0.0045f;
    cover.tussock = 0.65f;
    cover.arch = 0.65f;
    cover.gaps = 0.3f;
    cover.variety = 0.75f;
    cover.fresh = {0.085f, 0.135f, 0.032f};
    cover.groundTint = 0.5f;
    cover.dry = {0.36f, 0.275f, 0.14f};
    cover.dryness = 0.24f;
    using Form = GroundPlantForm;
    cover.plants = {
        {.form = Form::Shrub, .density = 0.05f, .height = 0.8f, .patchSize = 32.0f, .patchShare = 0.35f},
        {.form = Form::Feather,
         .density = 1.6f,
         .height = 0.58f,
         .patchSize = 32.0f,
         .patchShare = 0.3f,
         .color = {0.46f, 0.41f, 0.31f}},
        {.form = Form::Panicle, .density = 9.0f, .height = 0.62f, .patchSize = 32.0f, .patchShare = 0.7f},
        {.form = Form::Spike, .density = 6.0f, .height = 0.55f, .patchSize = 16.0f, .patchShare = 0.5f},
        {.form = Form::Tuft, .density = 3.0f, .height = 0.34f, .patchSize = 4.0f, .patchShare = 0.45f},
        {.form = Form::Spray, .density = 1.2f, .height = 0.65f, .patchSize = 16.0f, .patchShare = 0.3f},
        {.form = Form::Daisy, .density = 4.0f, .height = 0.38f, .patchSize = 8.0f, .patchShare = 0.22f},
        {.form = Form::Buttercup, .density = 3.0f, .height = 0.4f, .patchSize = 16.0f, .patchShare = 0.25f},
        {.form = Form::Sage, .density = 4.0f, .height = 0.45f, .patchSize = 4.0f, .patchShare = 0.18f},
        {.form = Form::Herb, .density = 4.0f, .height = 0.16f, .patchSize = 4.0f, .patchShare = 0.45f},
    };

    // On the plains north of the valley, over rolling meadows at the range.
    const float3 from = terrain->Drop({-900.0f, 0.0f, -2600.0f}, 1.6f);
    LookAt(scene.camera, from, {-700.0f, 150.0f, 1200.0f});
    scene.camera.verticalFov = 0.87f;
    scene.camera.ev100 = 14.0f;
    scene.sky = {.physical = true, .sunElevation = 31.0f, .sunAzimuth = 236.0f, .altitude = std::max(from.y, 1.0f)};
    scene.dynamics.wind = {.speed = 5.5f, .heading = 25.0f, .gustiness = 0.55f};
    // The walker's feet under a camera that moves near the ground tread the grass down (in the editor: a trail).
    scene.dynamics.walker = true;
    // Fair-weather cumulus above the peaks, drifting with the wind: their shadows cross the plains.
    scene.clouds = {.enabled = true,
                    .bottom = 1900.0f,
                    .top = 3700.0f,
                    .coverage = 0.3f,
                    .towering = 0.0f,
                    .seed = 3,
                    .windSpeed = 2.0f * scene.dynamics.wind.speed,
                    .windHeading = scene.dynamics.wind.heading};
    return scene;
}

} // namespace air::scenes
