#include "air/stage/StageScene.h"

#include "LevelBodies.h"
#include "Shapes.h"

#include "air/core/Profiler.h"
#include "air/renderer/Scene.h"
#include "air/renderer/SceneFiles.h"
#include "air/renderer/detail/SceneBuilders.h"

#include <algorithm>
#include <format>
#include <iterator>
#include <map>
#include <mutex>
#include <utility>

namespace air::stage
{

namespace
{

using gameplay::Picture;
using hlsl::float3;
using physics::Vec3;
using renderer::SceneDesc;

float3 ToRenderer(Vec3 v)
{
    return {v.x, v.y, v.z};
}

// A camera in broad daylight.
constexpr float kDaylightEv = 14.0f;

renderer::Sky ClearDay()
{
    renderer::Sky sky;
    sky.physical = true;
    sky.sunElevation = 45.0f;
    sky.sunAzimuth = 35.0f;
    return sky;
}

void Change(const gameplay::SkySetup& setup, renderer::Sky& sky, renderer::Clouds& clouds)
{
    sky.physical = sky.physical || setup != gameplay::SkySetup{}; // day breaks as soon as a game says something of it
    sky.sunElevation = setup.sunElevation.value_or(sky.sunElevation);
    sky.sunAzimuth = setup.sunAzimuth.value_or(sky.sunAzimuth);
    sky.aerosolDepth = setup.haze.value_or(sky.aerosolDepth);
    if (setup.clouds)
    {
        clouds.enabled = *setup.clouds > 0.0f;
        clouds.coverage = *setup.clouds;
    }
}

// Nothing but the things under a clear sky.
SceneDesc MakeEmptyLevel()
{
    SceneDesc scene;
    scene.name = "Game";
    scene.sky = ClearDay();
    scene.camera.ev100 = kDaylightEv;
    renderer::detail::LookAt(scene.camera, {0.0f, 4.0f, 12.0f}, {0.0f, 1.0f, 0.0f});
    return scene;
}

// Makes meshes that do not bend of the figures, which stand as they were modelled.
void BakeFigures(SceneDesc& scene)
{
    for (renderer::Figure& figure : scene.figures)
    {
        figure.clip = renderer::kNoClip;
    }
    renderer::PoseFigures(scene);
}

std::optional<SceneDesc> MakeLevel(const std::string& name, const StageSceneDesc& desc, std::string& error)
{
    if (name.empty())
    {
        return MakeEmptyLevel();
    }
    std::optional<SceneDesc> level;
    if (renderer::IsModelFile(name))
    {
        level = renderer::MakeModelScene(desc.assets / name, &error);
    }
    else if (desc.makeLevel)
    {
        level = desc.makeLevel(name, &error);
    }
    else
    {
        error = std::format("'{}' is no model file", name);
    }
    if (level)
    {
        error = renderer::Validate(*level);
    }
    if (!error.empty() || !level)
    {
        error = std::format("scene.level: {}", error);
        return std::nullopt;
    }
    BakeFigures(*level);
    // The game's things are the scene's movers: what the level would have moved stands still.
    level->moverCount = 0;
    level->firstMoverWake = false;
    return level;
}

gpu::JointMatrix PlaceAt(Vec3 offset, float scale = 1.0f)
{
    return renderer::ToMatrix(renderer::JointPose{ToRenderer(offset), {}, float3(scale)});
}

bool IsSame(const Picture::Thing& a, const Picture::Thing& b)
{
    return a.scale == b.scale && (a.scale == 0.0f || (a.jumps == b.jumps && a.pose.position == b.pose.position &&
                                                      a.pose.orientation == b.pose.orientation));
}

} // namespace

std::optional<StageScene> StageScene::Make(const gameplay::StageSetup& setup, const StageSceneDesc& desc,
                                           std::string& error)
{
    error.clear();
    std::optional<SceneDesc> level = MakeLevel(setup.level, desc, error);
    if (!level)
    {
        return std::nullopt;
    }
    StageScene stage;
    stage.mDesc = std::move(*level);
    SceneDesc& scene = stage.mDesc;
    if (setup.solidLevel)
    {
        stage.mLevel = std::make_shared<LevelBodies>(scene);
    }

    stage.mFieldOfView = scene.camera.verticalFov;
    stage.mExposure = scene.camera.ev100;
    stage.mSky = scene.sky;
    if (!scene.sky.physical)
    {
        stage.mSky = ClearDay();
        stage.mSky.physical = false; // until the game says something of it
    }
    stage.mClouds = scene.clouds;
    stage.mSkySetup = setup.sky;
    if (renderer::Sky sky = stage.mSky; setup.sky != gameplay::SkySetup{})
    {
        Change(setup.sky, sky, scene.clouds);
        scene.sky = sky;
    }
    scene.camera.ev100 = stage.GetExposure();

    scene.firstMover = u32(scene.instances.size());
    u32 things = 0;
    for (const auto& [name, model] : setup.models)
    {
        stage.mModels.push_back({things, model.count, {}});
        things += model.count;
        if (model.shape)
        {
            const u32 mesh = renderer::detail::AddMesh(scene, MakeShape(name, *model.shape, model.size));
            const u32 material = renderer::detail::AddMaterial(scene, {.name = name,
                                                                       .baseColor = ToRenderer(model.color),
                                                                       .roughness = model.roughness,
                                                                       .metallic = model.metallic});
            stage.AddPart(stage.mModels.back(), name, mesh, material, PlaceAt(model.offset));
            continue;
        }
        error = stage.AddFile(stage.mModels.back(), name, model, desc.assets / model.file);
        if (!error.empty())
        {
            error = std::format("scene.models.{}: {}", name, error);
            return std::nullopt;
        }
    }
    stage.mShown.resize(things);
    if (setup.level.empty() && things == 0)
    {
        // A scene has an instance at least; this one stays hidden.
        Model nothing{.count = 1, .parts = {}};
        const u32 mesh = renderer::detail::AddMesh(scene, renderer::MakeBox("Nothing", float3(0.5f)));
        stage.AddPart(nothing, "Nothing", mesh, renderer::detail::AddMaterial(scene, {.name = "Nothing"}), PlaceAt({}));
    }
    error = renderer::Validate(scene);
    if (!error.empty())
    {
        error = std::format("scene: {}", error);
        return std::nullopt;
    }
    return stage;
}

void StageScene::AddPart(Model& model, const std::string& name, u32 mesh, u32 material, const gpu::JointMatrix& place)
{
    model.parts.push_back({mDesc.moverCount, place});
    renderer::Instance instance{.name = name, .mesh = mesh, .material = material, .hidden = true};
    renderer::FromMatrix(place, instance.transform);
    mDesc.instances.insert(mDesc.instances.end(), model.count, instance);
    mDesc.moverCount += model.count;
}

std::string StageScene::AddFile(Model& model, const std::string& name, const gameplay::ModelSetup& setup,
                                const std::filesystem::path& path)
{
    std::string error;
    SceneDesc file;
    if (renderer::ImportModel(file, path, {}, &error))
    {
        error = renderer::Validate(file);
    }
    if (!error.empty())
    {
        return error;
    }
    BakeFigures(file);
    for (const renderer::Material& material : file.materials)
    {
        if (material.water || material.emissionNits > 0.0f)
        {
            return std::format("the material '{}' of {} {}, which a thing that moves cannot be", material.name,
                               setup.file, material.water ? "is water" : "is a light");
        }
    }
    const u32 firstMesh = u32(mDesc.meshes.size());
    const u32 firstMaterial = u32(mDesc.materials.size());
    const u32 firstTextures = u32(mDesc.textureSets.size());
    std::ranges::move(file.meshes, std::back_inserter(mDesc.meshes));
    std::ranges::move(file.textureSets, std::back_inserter(mDesc.textureSets));
    for (renderer::Material& material : file.materials)
    {
        material.textures += material.textures == renderer::kNoTextures ? 0u : firstTextures;
        mDesc.materials.push_back(std::move(material));
    }
    const gpu::JointMatrix place = PlaceAt(setup.offset, setup.scale);
    for (const renderer::Instance& instance : file.instances)
    {
        AddPart(model, name, firstMesh + instance.mesh, firstMaterial + instance.material,
                renderer::Mul(place, renderer::ToMatrix(instance.transform)));
    }
    return {};
}

void StageScene::Show(const Picture& picture, renderer::Scene& scene, renderer::Camera& camera, bool free)
{
    AIR_PROFILE_SCOPE("Stage.Show");
    const u32 firstMover = scene.Desc().firstMover;
    for (const Model& model : mModels)
    {
        for (u32 i = 0; i < model.count; ++i)
        {
            const size_t index = size_t(model.first) + i;
            const Picture::Thing thing = index < picture.things.size() ? picture.things[index] : Picture::Thing{};
            Picture::Thing& shown = mShown[index];
            if (IsSame(thing, shown))
            {
                continue;
            }
            const bool jumped = shown.scale == 0.0f || shown.jumps != thing.jumps;
            const physics::Quat& turn = thing.pose.orientation;
            const gpu::JointMatrix pose = renderer::ToMatrix(renderer::JointPose{
                ToRenderer(thing.pose.position), {turn.x, turn.y, turn.z, turn.w}, float3(thing.scale)});
            for (const Part& part : model.parts)
            {
                const u32 mover = firstMover + part.firstMover + i;
                float transform[3][4];
                renderer::FromMatrix(renderer::Mul(pose, part.place), transform);
                // One too small to have a volume is refused, and not to be seen.
                if (thing.scale == 0.0f ||
                    !(jumped ? scene.PlaceMover(mover, transform) : scene.SetMoverTransform(mover, transform)))
                {
                    scene.HideMover(mover);
                }
            }
            shown = thing;
        }
    }
    if (picture.hasCamera && !free)
    {
        const auto toRender = [&](Vec3 point)
        { return (renderer::WorldPosition{} + ToRenderer(point) - scene.RenderOrigin()).ToFloat(); };
        renderer::detail::LookAt(camera, toRender(picture.eye), toRender(picture.target));
        camera.verticalFov = picture.fieldOfView > 0.0f ? picture.fieldOfView : mFieldOfView;
        camera.cuts += std::exchange(mCameraCuts, picture.cameraCuts) != picture.cameraCuts ? 1 : 0;
    }
    if (picture.sky != mSkySetup)
    {
        const float before = GetExposure();
        mSkySetup = picture.sky;
        camera.ev100 = GetExposure() == before ? camera.ev100 : GetExposure();
        renderer::Sky sky = mSky;
        renderer::Clouds clouds = mClouds;
        Change(mSkySetup, sky, clouds);
        scene.SetSky(sky);
        scene.SetClouds(clouds);
    }
}

float StageScene::GetExposure() const
{
    return mSky.physical || mSkySetup == gameplay::SkySetup{} ? mExposure : kDaylightEv;
}

void StageScene::AddLevel(physics::World& world) const
{
    if (mLevel)
    {
        mLevel->AddTo(world);
    }
}

gameplay::LevelLoader LoadLevels(const StageSceneDesc& desc)
{
    struct Known
    {
        std::mutex mutex;
        std::map<std::string, std::shared_ptr<const LevelBodies>> levels;
    };
    return [desc, known = std::make_shared<Known>()](const gameplay::StageSetup& setup, physics::World& world)
    {
        std::string error;
        std::shared_ptr<const LevelBodies> level;
        {
            const std::scoped_lock lock(known->mutex);
            const auto found = known->levels.find(setup.level);
            level = found == known->levels.end() ? nullptr : found->second;
        }
        if (!level)
        {
            // Not under the lock: the thread waits for tasks of its own there, and may meet one that asks for a level.
            const std::optional<SceneDesc> scene = MakeLevel(setup.level, desc, error);
            if (!scene)
            {
                return error;
            }
            level = std::make_shared<LevelBodies>(*scene);
            const std::scoped_lock lock(known->mutex);
            level = known->levels.try_emplace(setup.level, level).first->second;
        }
        level->AddTo(world);
        return error;
    };
}

} // namespace air::stage
