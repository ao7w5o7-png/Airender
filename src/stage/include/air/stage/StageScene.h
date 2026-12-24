#pragma once

// What a game shows (gameplay::Stage) as a scene of the renderer: its level, then room for all that its models may show
// at the same time. Showing, hiding and moving a thing writes its transforms and nothing else.
//
// A thing of a file has the file's meshes and materials. Its figures stand as they were modelled: scripts play no clips
// yet.

#include "air/gameplay/Services.h"
#include "air/renderer/Camera.h"
#include "air/renderer/SceneDesc.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace air::renderer
{
class Scene;
} // namespace air::renderer

namespace air::stage
{

class LevelBodies;

struct StageSceneDesc
{
    std::filesystem::path assets; // the files of the level and the models are found below it
    // Makes a level that is no file there: a tool gives the engine's scenes (scenes::MakeScene), a game its own. Empty:
    // every level is a file.
    std::function<std::optional<renderer::SceneDesc>(const std::string& name, std::string* error)> makeLevel;
};

class StageScene
{
public:
    // Empty and `error`: the level or a model cannot be read, or cannot be shown (a model that shines, or of water).
    static std::optional<StageScene> Make(const gameplay::StageSetup& setup, const StageSceneDesc& desc,
                                          std::string& error);

    // What renderer::Scene is made from: the level, and the things as its movers, all of them hidden. The camera is the
    // level's until a game sets one. It is given away, once: a big level is not kept twice.
    renderer::SceneDesc TakeDesc() { return std::move(mDesc); }

    // Puts the things, the camera and the sky where the picture has them, before Scene::FollowCamera and Update of the
    // frame that shows them. `scene`: made from TakeDesc. `free`: the camera is not the game's to move, but its
    // exposure follows the sky all the same.
    void Show(const gameplay::Picture& picture, renderer::Scene& scene, renderer::Camera& camera, bool free = false);

    // Camera::ev100 for the sky that is shown: what a camera that somebody has exposed otherwise goes back to.
    float GetExposure() const;

    // The level's instances as static bodies, for SessionDesc::level. Nothing where the setup's level is not solid.
    void AddLevel(physics::World& world) const;

private:
    // One mesh of a model: thing i of the model has the mover firstMover + i for it.
    struct Part
    {
        u32 firstMover = 0;
        gpu::JointMatrix place; // in the thing's frame
    };
    struct Model
    {
        u32 first = 0, count = 0; // Picture::things
        std::vector<Part> parts;
    };

    // The part of a mesh and a material in every thing of the model.
    void AddPart(Model& model, const std::string& name, u32 mesh, u32 material, const gpu::JointMatrix& place);
    std::string AddFile(Model& model, const std::string& name, const gameplay::ModelSetup& setup,
                        const std::filesystem::path& path);

    renderer::SceneDesc mDesc;
    std::vector<Model> mModels;
    std::vector<gameplay::Picture::Thing> mShown;
    std::shared_ptr<const LevelBodies> mLevel; // none where bodies fall through it
    // The level's own, or a clear day's, and what the game says of them.
    renderer::Sky mSky;
    renderer::Clouds mClouds;
    gameplay::SkySetup mSkySetup;
    float mFieldOfView = 0.0f;
    float mExposure = 0.0f; // the level camera's own
    u32 mCameraCuts = 0;    // Picture::cameraCuts
};

// For SessionDesc::level of games that nobody sees: plays, tests and servers have the bodies that StageScene gives the
// game on the screen. It keeps every level that it has read, and several threads may use it.
gameplay::LevelLoader LoadLevels(const StageSceneDesc& desc);

} // namespace air::stage
