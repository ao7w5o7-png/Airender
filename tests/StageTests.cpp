// A game on the screen: what its scripts show as movers of a scene, the level as bodies, and the player that runs the
// steps beside the rendering.

#include "Await.h"
#include "TestFolder.h"
#include "TestHelpers.h"

#include "../apps/aircli/RenderedGame.h"

#include "air/renderer/Terrain.h"
#include "air/stage/Player.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <numbers>
#include <thread>

using namespace air;
using gameplay::Picture;
using gameplay::StageSetup;
using physics::Vec3;
using renderer::SceneDesc;

namespace
{

bool Near(float a, float b, float tolerance = 1e-4f)
{
    if (std::abs(a - b) <= tolerance)
    {
        return true;
    }
    std::printf("  %g is not near %g\n", a, b);
    return false;
}

bool Near(Vec3 a, Vec3 b, float tolerance = 1e-4f)
{
    return Near(a.x, b.x, tolerance) && Near(a.y, b.y, tolerance) && Near(a.z, b.z, tolerance);
}

bool Holds(const std::string& text, std::string_view part)
{
    if (text.find(part) == std::string::npos)
    {
        std::printf("  \"%s\" does not hold \"%s\"\n", text.c_str(), std::string(part).c_str());
        return false;
    }
    return true;
}

// A slab of 2 m x 2 m that faces up, twice: a red one, and a second one 3 m above it, half as big. `extra` belongs to
// the second one's material.
std::string SlabFile(const std::string& extra = {})
{
    return R"({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
  "nodes": [{"mesh": 0}, {"mesh": 1, "translation": [0, 3, 0], "scale": [0.5, 0.5, 0.5]}],
  "meshes": [{"name": "Low", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]},
             {"name": "High", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 1}]}],
  "materials": [{"name": "Red", "pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}},
                {"name": "Blue", "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 1, 1]})" +
           extra +
           R"(}],
  "accessors": [
    {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, 0, -1], "max": [1, 0, 1]},
    {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}],
  "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 12}],
  "buffers": [{"byteLength": 60, "uri": "data:application/octet-stream;base64,)"
           R"(AACAvwAAAAAAAIA/AACAPwAAAAAAAIA/AACAPwAAAAAAAIC/AACAvwAAAAAAAIC/AAABAAIAAAACAAMA"}]})";
}

std::optional<stage::StageScene> MakeStage(const StageSetup& setup, const stage::StageSceneDesc& desc,
                                           std::string& error)
{
    std::optional<stage::StageScene> made = stage::StageScene::Make(setup, desc, error);
    if (!made)
    {
        std::printf("  %s\n", error.c_str());
    }
    return made;
}

Vec3 PlaceOf(const renderer::Instance& instance)
{
    return {instance.transform[0][3], instance.transform[1][3], instance.transform[2][3]};
}

// A player of a game in a headless renderer, and what becomes of it.
struct Playing
{
    explicit Playing(stage::PlayerDesc desc, std::shared_ptr<const script::Source> scripts)
        : h({"raytracing"}), player(Fill(desc, std::move(scripts)))
    {
    }
    explicit Playing(const std::string& main, stage::PlayerDesc desc = {})
        : Playing(std::move(desc),
                  std::make_shared<script::MemorySource>(std::map<std::string, std::string>{{"main.luau", main}}))
    {
    }
    ~Playing() { player.Wait(); }
    stage::PlayerDesc Fill(stage::PlayerDesc& desc, std::shared_ptr<const script::Source> scripts)
    {
        desc.session.scripts = std::move(scripts);
        desc.session.tasks = &h.tasks;
        return desc;
    }
    bool Load()
    {
        std::optional<SceneDesc> desc = player.Load();
        if (desc)
        {
            desc->sky.physical = false; // none of these tests looks at it, and it takes seconds in a debug build
            h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(*desc));
            h.camera = h.scene->Desc().camera;
        }
        return desc.has_value();
    }
    bool Start() { return Load() && player.Start(); }
    renderer::FrameResult Frame(double seconds = gameplay::Session::kStep, const gameplay::Actions& actions = {})
    {
        player.Update(seconds, actions, View());
        return Render();
    }
    renderer::FrameResult Render()
    {
        h.scene->FollowCamera(h.camera);
        renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        return frame;
    }
    // Pictures until the player has seen a reload.
    bool AwaitReload()
    {
        const u32 before = reloads;
        const bool came = airtest::Await([&] { return reloads != before; },
                                         [&]
                                         {
                                             player.Update(0.0, gameplay::Actions{}, View());
                                             reloads = player.Wait().GetReloadCount();
                                         });
        player.Update(0.0, gameplay::Actions{}, View());
        return came;
    }
    stage::View View() { return {*h.scene, h.camera, *h.runner}; }
    const renderer::Instance& Mover(u32 i) const { return h.scene->Desc().instances[h.scene->Desc().firstMover + i]; }
    double Value(const std::string& name) const
    {
        const auto value = player.GetValues().find(name);
        return value == player.GetValues().end() ? std::nan("") : value->second;
    }
    std::string Errors() const
    {
        std::string text;
        for (const script::Error& error : player.GetErrors())
        {
            text += error.message + "\n";
        }
        return text;
    }

    airtest::Headless h;
    stage::Player player;
    u32 reloads = 0;
};

} // namespace

TEST(Stage_ShapesFillTheirBoxes)
{
    using gameplay::Shape;
    StageSetup setup;
    setup.models["box"] = {.shape = Shape::Box, .size = {1.0f, 2.0f, 3.0f}};
    setup.models["capsule"] = {.shape = Shape::Capsule, .size = {0.6f, 1.8f, 0.6f}};
    setup.models["cylinder"] = {.shape = Shape::Cylinder, .size = {1.0f, 0.2f, 2.0f}};
    setup.models["flat"] = {.shape = Shape::Capsule, .size = {2.0f, 0.5f, 2.0f}};
    setup.models["sheet"] = {.shape = Shape::Box, .size = {2.0f, 0.0f, 2.0f}};
    setup.models["sphere"] = {.shape = Shape::Sphere, .size = {0.1f, 4.0f, 3.0f}};
    std::string error;
    std::optional<stage::StageScene> made = MakeStage(setup, {}, error);
    EXPECT(made.has_value());
    const SceneDesc desc = made->TakeDesc();
    auto model = setup.models.begin();
    for (const renderer::Mesh& mesh : desc.meshes)
    {
        hlsl::float3 lo(1e30f), hi(-1e30f);
        for (const gpu::Vertex& v : mesh.vertices)
        {
            lo = hlsl::min(lo, v.position);
            hi = hlsl::max(hi, v.position);
            EXPECT(Near(hlsl::length(v.normal), 1.0f));
        }
        const Vec3 size = model->second.size;
        EXPECT(mesh.name == model->first);
        EXPECT(Near(Vec3{hi.x, hi.y, hi.z}, Vec3{size.x, std::max(size.y, 0.001f), size.z} * 0.5f));
        EXPECT(Near(Vec3{lo.x, lo.y, lo.z}, Vec3{size.x, std::max(size.y, 0.001f), size.z} * -0.5f));
        // Every triangle has an area and faces out, as its normals do.
        for (size_t i = 0; i < mesh.indices.size(); i += 3)
        {
            const gpu::Vertex& a = mesh.vertices[mesh.indices[i]];
            const gpu::Vertex& b = mesh.vertices[mesh.indices[i + 1]];
            const gpu::Vertex& c = mesh.vertices[mesh.indices[i + 2]];
            const hlsl::float3 face = hlsl::cross(b.position - a.position, c.position - a.position);
            EXPECT(hlsl::dot(face, a.position + b.position + c.position) > 0.0f);
            EXPECT(hlsl::dot(face, a.normal) > 0.0f && hlsl::dot(face, b.normal) > 0.0f &&
                   hlsl::dot(face, c.normal) > 0.0f);
        }
        ++model;
    }
    EXPECT(model == setup.models.end());
}

// A thing of a file is an instance for each of its meshes, and stands where the picture has it: its pose, its scale,
// the model's offset and scale, then the mesh's place in the file.
TEST(Stage_ThingsAreMovers)
{
    const TestFolder assets("stage_things");
    assets.Write("slabs.gltf", SlabFile());
    StageSetup setup;
    setup.models["ball"] = {.shape = gameplay::Shape::Sphere, .color = {0.1f, 0.2f, 0.3f}, .count = 3};
    setup.models["slabs"] = {.file = "slabs.gltf", .scale = 2.0f, .offset = {0.0f, 1.0f, 0.0f}, .count = 2};
    setup.models["slabs2"] = {.file = "slabs.gltf"};
    std::string error;
    std::optional<stage::StageScene> made = MakeStage(setup, {.assets = assets.path}, error);
    EXPECT(made.has_value());
    SceneDesc desc = made->TakeDesc();
    EXPECT(desc.moverCount == 3 + 2 * 2 + 2 && desc.firstMover == 0 && desc.instances.size() == desc.moverCount);
    EXPECT(desc.materials[desc.instances[0].material].baseColor.z == 0.3f);
    // The second of the slabs' two things: its red part, and the blue one above it.
    const auto isRed = [&](u32 i) { return desc.materials[desc.instances[i].material].name == "Red"; };
    EXPECT(isRed(3) == isRed(4) && isRed(5) == isRed(6) && isRed(4) != isRed(6));
    const u32 red = isRed(4) ? 4 : 6;
    const u32 blue = 10 - red;
    EXPECT(desc.sky.physical && !desc.clouds.enabled); // no level: a clear day
    for (const renderer::Instance& instance : desc.instances)
    {
        EXPECT(instance.hidden);
    }

    airtest::Headless h({"raytracing"});
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    const std::vector<renderer::Instance>& instances = h.scene->Desc().instances;
    Picture picture;
    picture.things.resize(6);
    // The second thing of the slabs a quarter turn to the left, half as big.
    const Vec3 at{10.0f, 0.0f, 5.0f};
    picture.things[4] = {{at, physics::FromHeading(std::numbers::pi_v<float> / 2.0f)}, 0.5f, 1};
    picture.things[1] = {{{1.0f, 2.0f, 3.0f}, {}}, 1.0f, 1};
    made->Show(picture, *h.scene, h.camera);
    EXPECT(h.Frame().validationErrors.empty());
    for (u32 i = 0; i < instances.size(); ++i)
    {
        EXPECT(instances[i].hidden == (i != 1 && i != red && i != blue));
    }
    EXPECT(Near(PlaceOf(instances[1]), {1.0f, 2.0f, 3.0f}));
    EXPECT(Near(PlaceOf(instances[red]), at + Vec3{0.0f, 0.5f, 0.0f}));
    EXPECT(Near(PlaceOf(instances[blue]), at + Vec3{0.0f, 0.5f + 0.5f * 2.0f * 3.0f, 0.0f}));
    EXPECT(Near(instances[red].transform[2][0], -1.0f) && Near(instances[red].transform[0][2], 1.0f)); // +z is now +x
    EXPECT(Near(instances[blue].transform[2][0], -0.5f));
    // A thing without a size, and one of no number, are not to be seen; the others stay.
    picture.things[1].scale = 1e-20f;
    picture.things[4].pose.position.x = std::nanf("");
    picture.things[5] = {{}, 1.0f, 1};
    made->Show(picture, *h.scene, h.camera);
    EXPECT(h.Frame().validationErrors.empty());
    EXPECT(instances[1].hidden && instances[4].hidden && instances[6].hidden);
    EXPECT(!instances[7].hidden && !instances[8].hidden);
    // Another game's picture has fewer things.
    made->Show({}, *h.scene, h.camera);
    EXPECT(instances[7].hidden && instances[8].hidden);
}

TEST(Stage_ShowsTheCameraAndTheSky)
{
    StageSetup setup;
    setup.sky = {.sunElevation = 20.0f, .clouds = 0.5f};
    std::string error;
    std::optional<stage::StageScene> made = MakeStage(setup, {}, error);
    airtest::Headless h({"raytracing"});
    h.scene = std::make_unique<renderer::Scene>(*h.device, made->TakeDesc());
    const SceneDesc& desc = h.scene->Desc();
    EXPECT(desc.sky.physical && desc.sky.sunElevation == 20.0f && desc.clouds.enabled && desc.clouds.coverage == 0.5f);
    const float azimuth = desc.sky.sunAzimuth;
    const renderer::Camera before = h.camera = desc.camera;
    Picture picture;
    picture.sky = setup.sky;
    made->Show(picture, *h.scene, h.camera);
    EXPECT(h.camera == before); // a game that sets no camera leaves the level's
    picture.hasCamera = true;
    picture.eye = {5.0f, 2.0f, 0.0f};
    picture.target = {0.0f, 2.0f, 0.0f};
    picture.fieldOfView = 1.0f;
    picture.sky = {.sunElevation = 60.0f, .haze = 0.2f};
    made->Show(picture, *h.scene, h.camera);
    EXPECT(h.camera.position.x == 5.0f && Near(h.camera.Forward().x, -1.0f) && h.camera.verticalFov == 1.0f);
    EXPECT(desc.sky.sunElevation == 60.0f && desc.sky.aerosolDepth == 0.2f && desc.sky.sunAzimuth == azimuth);
    EXPECT(!desc.clouds.enabled); // what is no longer said is a clear day's again
    picture.fieldOfView = 0.0f;
    made->Show(picture, *h.scene, h.camera);
    EXPECT(h.camera.verticalFov == before.verticalFov && h.Frame().validationErrors.empty());
    // A cut is one for whichever camera shows the picture, whatever it has cut itself.
    EXPECT(h.camera.cuts == before.cuts);
    h.camera.cuts = 7;
    picture.cameraCuts = 1;
    made->Show(picture, *h.scene, h.camera);
    EXPECT(h.camera.cuts == 8);
    made->Show(picture, *h.scene, h.camera);
    EXPECT(h.camera.cuts == 8);
}

// A part of a file that was squeezed flat, to hide it, is left out, one that is only small is not: compressed files
// count the places of vertices in whole numbers, and scale them down.
TEST(Stage_LeavesOutWhatHasNoVolume)
{
    const TestFolder assets("stage_flat");
    const auto parts = [&](std::string_view scale)
    {
        std::string slabs = SlabFile();
        const std::string_view half = "[0.5, 0.5, 0.5]";
        slabs.replace(slabs.find(half), half.size(), scale);
        assets.Write("slabs.gltf", slabs);
        std::string error;
        std::optional<stage::StageScene> made = MakeStage({.level = "slabs.gltf"}, {.assets = assets.path}, error);
        return made ? made->TakeDesc().instances.size() : 0;
    };
    EXPECT(parts("[0.5, 0, 0.5]") == 1 && parts("[0, 0, 0]") == 1);
    EXPECT(parts("[0.00006, 0.00006, 0.00006]") == 2 && parts("[0.00001, 5000, 5000]") == 2);
    // Flat after a turn, where rounding leaves some volume.
    const float flat[3][4] = {{0.6f, 0.6f, 0.0f, 1.0f}, {0.8f, 0.8f, 1e-7f, 2.0f}, {0.0f, 0.0f, 1.0f, 3.0f}};
    const float thin[3][4] = {{0.6f, 0.6f, 0.0f, 1.0f}, {0.8f, 0.8001f, 0.0f, 2.0f}, {0.0f, 0.0f, 1.0f, 3.0f}};
    EXPECT(!renderer::ValidInstanceTransform(flat) && renderer::ValidInstanceTransform(thin));
}

// A room with a light of its own is exposed for it, but while the game makes it day.
TEST(Stage_ExposesForTheSkyThereIs)
{
    const auto level = [](const std::string&, std::string*)
    {
        SceneDesc room = scenes::MakeCornellBox();
        room.camera.ev100 = 3.0f;
        return std::optional(room);
    };
    std::string error;
    std::optional<stage::StageScene> made = MakeStage({.level = "room"}, {.makeLevel = level}, error);
    airtest::Headless h({"raytracing"});
    h.scene = std::make_unique<renderer::Scene>(*h.device, made->TakeDesc());
    h.camera = h.scene->Desc().camera;
    Picture picture;
    const auto exposure = [&](const gameplay::SkySetup& sky)
    {
        picture.sky = sky;
        made->Show(picture, *h.scene, h.camera);
        return h.camera.ev100;
    };
    EXPECT(exposure({}) == 3.0f && !h.scene->Desc().sky.physical);
    const SceneDesc day =
        MakeStage({.level = "room", .sky = {.sunElevation = 60.0f}}, {.makeLevel = level}, error)->TakeDesc();
    EXPECT(day.camera.ev100 == 14.0f && day.sky.physical);
    EXPECT(exposure({.sunElevation = 60.0f}) == 14.0f && h.scene->Desc().sky.physical);
    h.camera.ev100 = 12.0f; // the host's own, which another hour leaves alone
    EXPECT(exposure({.sunElevation = 50.0f}) == 12.0f);
    EXPECT(exposure({}) == 3.0f && !h.scene->Desc().sky.physical);
    // A camera that the host moves shows the same sky.
    const float x = h.camera.position.x;
    picture.hasCamera = true;
    picture.eye = {x + 5.0f, 2.0f, 0.0f};
    picture.sky = {.sunElevation = 60.0f};
    made->Show(picture, *h.scene, h.camera, true);
    EXPECT(h.camera.ev100 == 14.0f && h.camera.position.x == x);
    made->Show(picture, *h.scene, h.camera);
    EXPECT(h.camera.ev100 == 14.0f && h.camera.position.x == x + 5.0f);
}

TEST(Stage_RefusesWhatItCannotShow)
{
    const TestFolder assets("stage_refuses");
    assets.Write("lamp.gltf", SlabFile(R"(, "emissiveFactor": [1, 1, 1])"));
    const auto fault = [&](const StageSetup& setup)
    {
        std::string error;
        return stage::StageScene::Make(setup, {.assets = assets.path}, error) ? "it was made" : error;
    };
    StageSetup setup;
    setup.models["lamp"] = {.file = "lamp.gltf"};
    EXPECT(Holds(fault(setup), "scene.models.lamp: the material 'Blue' of lamp.gltf is a light"));
    setup.models = {{"car", {.file = "car.glb"}}};
    EXPECT(Holds(fault(setup), "scene.models.car: "));
    setup.models.clear();
    setup.level = "hall.glb";
    EXPECT(Holds(fault(setup), "scene.level: "));
    setup.level = "hall";
    EXPECT(Holds(fault(setup), "scene.level: 'hall' is no model file"));
}

// Bodies stand on what the level shows, however its instances are placed, and fall through what moves.
TEST(Stage_TheLevelIsSolid)
{
    const auto level = [](const std::string& name, std::string* error) -> std::optional<SceneDesc>
    {
        if (name != "yard")
        {
            *error = "no level is called " + name;
            return std::nullopt;
        }
        SceneDesc scene;
        scene.meshes.push_back(renderer::MakeBox("Box", {0.5f, 0.5f, 0.5f}));
        scene.meshes.push_back(renderer::MakeBox("Fine", {5e6f, 5e6f, 5e6f}));
        scene.materials.push_back({.name = "Stone"});
        scene.materials.push_back({.name = "Grass", .foliage = true});
        const auto add = [&](float x, u32 material, const float(&linear)[3][3], u32 mesh = 0)
        {
            renderer::Instance instance{.name = "Part", .mesh = mesh, .material = material};
            for (int row = 0; row < 3; ++row)
            {
                std::copy_n(linear[row], 3, instance.transform[row]);
            }
            instance.transform[0][3] = x;
            scene.instances.push_back(instance);
        };
        add(0.0f, 0, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}});
        add(5.0f, 0, {{0, 0, 2}, {0, 4, 0}, {-2, 0, 0}});  // turned, 4 m high
        add(10.0f, 0, {{-1, 0, 0}, {0, 3, 0}, {0, 0, 1}}); // mirrored
        add(15.0f, 0, {{1, 0, 0}, {1, 2, 0}, {0, 0, 1}});  // sheared: its top rises along x
        add(20.0f, 1, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}});  // grass gives way
        add(25.0f, 0, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}});  // the level's mover stands still, and is solid
        add(30.0f, 0, {{-1, 0, 0}, {1, 2, 0}, {0, 0, 1}}); // sheared and mirrored: its top falls along x
        constexpr float kFine = 1e-7f;                     // a scale that the physics library takes for none
        add(35.0f, 0, {{kFine, 0, 0}, {0, kFine, 0}, {0, 0, kFine}}, 1);
        std::swap(scene.instances[5], scene.instances[7]);
        scene.firstMover = 7;
        scene.moverCount = 1;
        return scene;
    };
    StageSetup setup;
    setup.level = "yard";
    setup.models["box"] = {.shape = gameplay::Shape::Box};
    std::string error;
    const std::optional<stage::StageScene> made = MakeStage(setup, {.makeLevel = level}, error);
    EXPECT(made.has_value());
    physics::World world;
    made->AddLevel(world);
    EXPECT(world.BodyCount() == 7);
    const auto height = [&](float x)
    {
        physics::Hit hit;
        return world.CastRay({x, 20.0f, 0.1f}, {0.0f, -1.0f, 0.0f}, 40.0f, {}, hit) ? hit.point.y : -100.0f;
    };
    EXPECT(Near(height(0.1f), 0.5f, 1e-3f) && Near(height(5.1f), 2.0f, 1e-3f) && Near(height(10.1f), 1.5f, 1e-3f));
    EXPECT(Near(height(15.25f), 1.25f, 1e-3f) && Near(height(14.75f), 0.75f, 1e-3f));
    EXPECT(height(20.1f) == -100.0f && Near(height(25.1f), 0.5f, 1e-3f));
    EXPECT(Near(height(30.25f), 0.75f, 1e-3f) && Near(height(29.75f), 1.25f, 1e-3f));
    EXPECT(Near(height(35.1f), 0.5f, 1e-3f) && height(35.6f) == -100.0f);
    // Parts share the shape of their mesh, but for those that are no scaled body of it.
    const auto shape = [&](float x)
    {
        physics::Hit hit;
        EXPECT(world.CastRay({x, 20.0f, 0.1f}, {0.0f, -1.0f, 0.0f}, 40.0f, {}, hit));
        EXPECT(Near(world.BodyPose(hit.body).position, {std::floor(x), 0.0f, 0.0f})); // no shape has it in its vertices
        return world.ShapeOf(hit.body);
    };
    EXPECT(shape(0.1f) == shape(25.1f) && shape(0.1f) != shape(15.25f));
    setup.solidLevel = false;
    physics::World empty;
    MakeStage(setup, {.makeLevel = level}, error)->AddLevel(empty);
    EXPECT(empty.BodyCount() == 0);
    setup.level = "cellar";
    EXPECT(!stage::StageScene::Make(setup, {.makeLevel = level}, error) &&
           Holds(error, "scene.level: no level is called cellar"));
}

// The level is there wherever the game runs: a play that nobody sees ends as the one on the screen.
TEST(Stage_PlaysWithoutAPictureStandOnTheLevel)
{
    const TestFolder folder("stage_level");
    folder.Write("slabs.gltf", SlabFile());
    const auto scripts = std::make_shared<script::MemorySource>(std::map<std::string, std::string>{{"main.luau", R"(
        return {
            scene = { level = "slabs.gltf", models = { ball = { shape = "sphere" } } },
            start = function()
                return { ball = air.physics.createSphere(0.25, { position = vector.create(0.6, 1, 0) }) }
            end,
            values = function(state) return { y = air.physics.position(state.ball).y } end,
        }
    )"}});
    const json::Value play =
        *json::Parse(R"({"seconds": 2, "expect": [{"at": 2, "value": "y", "min": 0.24, "max": 0.26}]})");
    gameplay::SessionDesc session{.scripts = scripts, .assets = folder.path};
    EXPECT(!gameplay::RunPlay(play, session).Find("ok")->AsBool()); // it falls and falls
    session.level = stage::LoadLevels({.assets = folder.path});
    const json::Value report = gameplay::RunPlay(play, session);
    EXPECT(report.Find("ok")->AsBool());
    std::filesystem::remove(folder.path / "slabs.gltf"); // read once, however many plays there are
    EXPECT(gameplay::RunPlay(play, session).Find("hash")->AsString() == report.Find("hash")->AsString());
    folder.Write("slabs.gltf", SlabFile());
    stage::PlayerDesc desc;
    desc.beside = false;
    desc.session.assets = folder.path;
    Playing game(desc, scripts);
    EXPECT(game.Start());
    for (int i = 0; i < 120; ++i)
    {
        game.player.Update(gameplay::Session::kStep, gameplay::Actions{}, game.View());
    }
    EXPECT(game.player.Wait().GetHash() == report.Find("hash")->AsString());
    // What cannot be read ends the play, with the reason.
    std::filesystem::remove(folder.path / "slabs.gltf");
    session.level = stage::LoadLevels({.assets = folder.path});
    const json::Value failed = gameplay::RunPlay(play, session);
    EXPECT(!failed.Find("ok")->AsBool() &&
           Holds(failed.Find("failures")->AsArray().front().AsString(), "scene.level: "));
}

// Plays run side by side, and each asks for its level: it gets all of it, however many read one at once.
TEST(Stage_LoadsLevelsForManyAtOnce)
{
    std::atomic<u32> made{0};
    const auto level = [&](const std::string& name, std::string*)
    {
        ++made;
        SceneDesc scene;
        scene.meshes.push_back(renderer::MakeBox("Box", {0.5f, 0.5f, 0.5f}));
        scene.materials.push_back({.name = "Stone"});
        scene.instances.assign(name == "three" ? 3 : 1, renderer::Instance{.name = "Part"});
        return std::optional(scene);
    };
    const gameplay::LevelLoader load = stage::LoadLevels({.makeLevel = level});
    const auto bodies = [&](const std::string& name)
    {
        StageSetup setup;
        setup.level = name;
        physics::World world;
        return load(setup, world).empty() ? world.BodyCount() : 0;
    };
    std::atomic<u32> right{0};
    TaskSystem::Current().ParallelFor(16, [&](u32 i) { right += bodies(i % 2 ? "three" : "one") == (i % 2 ? 3 : 1); });
    const u32 read = made;
    EXPECT(right == 16 && read >= 2);
    EXPECT(bodies("three") == 3 && bodies("one") == 1 && made == read); // they are kept
}

TEST(Stage_TheTerrainIsSolid)
{
    StageSetup setup;
    setup.level = "terrain_patch";
    std::string error;
    const std::optional<stage::StageScene> made = MakeStage(
        setup, {.makeLevel = [](const std::string& name, std::string*) { return scenes::MakeBuiltinScene(name); }},
        error);
    const SceneDesc level = airtest::BuiltinScene("terrain_patch");
    EXPECT(made.has_value() && level.terrain);
    physics::World world;
    made->AddLevel(world);
    const renderer::Terrain::Desc& desc = level.terrain->GetDesc();
    const float size = level.terrain->Size();
    float farthest = 0.0f;
    for (int i = 0; i < 200; ++i)
    {
        const float x = desc.originX + size * (0.013f + 0.0049f * float(i));
        const float z = desc.originZ + size * (0.987f - 0.0047f * float(i * 7 % 200));
        physics::Hit hit;
        EXPECT(world.CastRay({x, 5000.0f, z}, {0.0f, -1.0f, 0.0f}, 10000.0f, {}, hit));
        farthest = std::max(farthest, std::abs(hit.point.y - level.terrain->HeightAt(x, z)));
    }
    std::printf("  the ground is at most %.3f m off\n", farthest);
    EXPECT(farthest < 0.1f);
}

// The fixture game with its things: what moves in it moves on the screen, frame by frame, without validation errors.
TEST(Stage_PlaysTheYard)
{
    stage::PlayerDesc desc;
    desc.beside = false;
    Playing game(desc, script::OpenFolder(AIR_SOURCE_DIR "/tests/stage/scripts"));
    EXPECT(game.Start());
    const SceneDesc& scene = game.h.scene->Desc();
    EXPECT(scene.moverCount == 1 + 4 * 8 + 12 + 1 + 1 + 1);
    const auto find = [&](std::string_view name)
    { return std::ranges::find(scene.instances, name, &renderer::Instance::name); };
    u32 shown = 0, gone = 0;
    float lowest = 100.0f, highest = -100.0f;
    for (int i = 0; i < 300; ++i)
    {
        const bool lamp = !find("lamp")->hidden;
        game.Frame(gameplay::Session::kStep, {{}, {}, {0.0f, 1.0f}}); // forward
        shown += !lamp && !find("lamp")->hidden ? 1 : 0;
        gone += lamp && find("lamp")->hidden ? 1 : 0;
        const float height = find("crate")->hidden ? 1.0f : PlaceOf(*find("crate")).y;
        lowest = std::min(lowest, height);
        highest = std::max(highest, height);
    }
    EXPECT(game.Errors().empty());
    EXPECT(shown == 5 && gone == 5);
    EXPECT(highest > 4.0f && lowest < 0.6f && lowest > 0.3f); // it falls, and rests on the floor
    // The walker's capsule stands on its feet, where the game says it is.
    const Vec3 walker = PlaceOf(*find("walker"));
    EXPECT(Near(walker, {float(game.Value("x")), 0.9f, float(game.Value("z"))}, 0.02f) && game.Value("z") < 0.0);
    EXPECT(game.Value("coins") == 1.0 && Near(float(game.Value("time")), 5.0f, 0.001f));
    EXPECT(Near(float(game.player.GetTime()), 5.0f, 0.001f) && game.player.GetStats().steps == 1);
    EXPECT(game.player.GetLabels().at("coins").text == "1 coins");
    // The camera looks at the walker's head from behind.
    EXPECT(Near(game.h.camera.position.x, walker.x, 0.01f) && game.h.camera.position.z > walker.z + 6.0f);
}

// The same input makes the same game, whether its steps run beside the rendering or before it. Beside it, what is seen
// is a picture old.
TEST(Stage_StepsBesideTheRenderingAreTheSameGame)
{
    const auto scripts = script::OpenFolder(AIR_SOURCE_DIR "/tests/stage/scripts");
    std::string hashes[2], walker[2];
    for (const bool beside : {false, true})
    {
        stage::PlayerDesc desc;
        desc.beside = beside;
        Playing game(desc, scripts);
        EXPECT(game.Start());
        for (int i = 0; i < 90; ++i)
        {
            const float turn = i >= 40 && i < 50 ? 0.05f : 0.0f;
            // Two steps in every second picture: a slow frame.
            game.Frame(gameplay::Session::kStep * (i % 2 ? 2.0 : 1.0),
                       {{}, {turn, 0.0f}, {i < 60 ? 1.0f : 0.0f, 1.0f}});
        }
        gameplay::Session& session = game.player.Wait();
        EXPECT(session.GetStepCount() == 135);
        hashes[beside] = session.GetHash();
        if (beside)
        {
            EXPECT(Near(float(game.Value("time")), 133.0f / 60.0f, 1e-4f));
            game.player.Update(0.0, gameplay::Actions{}, game.View()); // the last steps' picture
        }
        EXPECT(Near(float(game.Value("time")), 135.0f / 60.0f, 1e-4f));
        const Vec3 place =
            PlaceOf(*std::ranges::find(game.h.scene->Desc().instances, "walker", &renderer::Instance::name));
        walker[beside] = std::format("{} {} {}", place.x, place.y, place.z);
        EXPECT(game.Errors().empty());
    }
    EXPECT(hashes[0] == hashes[1] && walker[0] == walker[1]);
}

TEST(Stage_PausesAndGoesOnStepByStep)
{
    Playing game(R"(
        return {
            controls = { go = { keys = { "D" } } },
            scene = { models = { box = { shape = "box" } } },
            start = function() return { steps = 0, x = 0, box = air.scene.show("box", vector.zero) } end,
            step = function(state)
                state.steps += 1
                state.x += air.input.value("go")
                air.scene.place(state.box, vector.create(state.steps, 0, 0))
            end,
            values = function(state) return { steps = state.steps, x = state.x } end,
        }
    )");
    EXPECT(game.Start() && game.player.IsRunning());
    EXPECT(game.Mover(0).hidden);
    gameplay::Devices devices;
    devices.down.set(size_t(gameplay::Key::D));
    const auto update = [&] { game.player.Update(gameplay::Session::kStep, devices, game.View()); };
    update();
    EXPECT(!game.Mover(0).hidden && game.Value("steps") == 0.0); // as it started
    update();
    update();
    EXPECT(game.Value("steps") == 2.0 && game.Value("x") == 2.0);
    game.player.SetPaused(true);
    update(); // the step that ran beside the last picture
    EXPECT(game.Value("steps") == 3.0);
    update();
    update();
    EXPECT(game.Value("steps") == 3.0 && game.player.IsPaused());
    game.player.StepOnce();
    update();
    update();
    EXPECT(game.Value("steps") == 4.0 && PlaceOf(game.Mover(0)).x == 3.0f); // on its way from the third step
    update();
    EXPECT(game.Value("steps") == 4.0);
    game.player.SetPaused(false);
    update();
    update();
    EXPECT(game.Value("steps") == 5.0);
    // Anew: as it started, once more.
    EXPECT(game.player.Start());
    update();
    EXPECT(game.Value("steps") == 0.0 && PlaceOf(game.Mover(0)).x == 0.0f);
    game.player.Stop();
    update();
    EXPECT(!game.player.IsRunning() && game.player.GetValues().empty() && game.Errors().empty());
    // The host may ask and move the session itself.
    EXPECT(game.player.Start());
    game.player.Wait().Step({{1.0f, 0.0f}});
    update();
    EXPECT(game.Value("steps") == 1.0 && game.Value("x") == 1.0);
}

// The step that a paused game is moved on by has the input of the controls that were read for it, also when others are
// taken over beside the same picture.
TEST(Stage_StepsBeforeItTakesOtherControls)
{
    const auto game = [](const std::string& controls)
    {
        return "return {controls = {" + controls +
               " jump = {keys = {'Space'}}}, start = function() return {n = 0, held = 0} end,\n"
               "step = function(state) state.n += 1 state.held += if air.input.isHeld('jump') then 1 else 0 end,\n"
               "values = function(state) return state end}";
    };
    const auto source = std::make_shared<script::MemorySource>(
        std::map<std::string, std::string>{{"main.luau", game("aim = {keys = {'A'}},")}});
    stage::PlayerDesc desc;
    desc.session.watch = true;
    Playing playing(desc, source);
    EXPECT(playing.Start());
    playing.player.SetPaused(true);
    source->Set("main.luau", game("")); // `jump` is now the first of the actions
    gameplay::Devices devices;
    devices.down.set(size_t(gameplay::Key::Space));
    const auto step = [&]
    {
        playing.player.StepOnce();
        playing.player.Update(0.0, devices, playing.View());
    };
    EXPECT(airtest::Await([&] { return playing.player.Wait().GetReloadCount() == 1; }, step));
    EXPECT(playing.player.Wait().GetControls().size() == 1);
    step();
    step();
    EXPECT(playing.Value("n") > 1.0 && playing.Value("held") == playing.Value("n") && playing.Errors().empty());
}

TEST(Stage_SetsParametersOnce)
{
    Playing game(R"(
        return {
            scene = {
                parameters = {
                    ["raytracing.spp"] = 2, ["raytracing.shine"] = 1, ["raytracing.maxBounces"] = 3, ["glow.size"] = 1,
                },
            },
            start = function() return { steps = 0 } end,
            step = function(state)
                state.steps += 1
                if state.steps == 2 then
                    air.scene.setParameter("raytracing.spp", 3)
                    air.scene.write("hint", "Press D", 0.5, 0.25, 0.1)
                end
            end,
        }
    )",
                 {.kept = {"pathtracer.maxBounces"}}); // by the name the feature once had
    EXPECT(game.Start());
    const auto read = [&](std::string_view name)
    {
        for (const auto& entry : game.h.runner->FindFeature("raytracing")->Parameters().Entries())
        {
            if (entry.name == name)
            {
                return *std::get<u32*>(entry.value);
            }
        }
        return 0u;
    };
    const auto spp = [&] { return read("spp"); };
    const u32 bounces = read("maxBounces");
    const u32 initial = spp();
    game.Frame();
    EXPECT(spp() == 2 && read("maxBounces") == bounces && bounces != 3); // the host has kept that to itself
    // A parameter that a feature does not have is a mistake. That a feature is not there is none.
    EXPECT(game.player.GetErrors().size() == 1 && Holds(game.Errors(), "raytracing.shine"));
    EXPECT(game.h.runner->SetParameter("raytracing.spp", "5")); // somebody else's: the game says nothing new
    game.Frame();
    EXPECT(spp() == 5 && game.player.GetLabels().empty());
    game.Frame();
    game.Frame();
    EXPECT(spp() == 3 && game.player.GetErrors().size() == 1);
    EXPECT((game.player.GetLabels().at("hint") == gameplay::Label{"Press D", 0.5f, 0.25f, 0.1f}));
    game.player.ClearErrors();
    game.Frame();
    EXPECT(game.player.GetErrors().empty());
    // Another runner gets them too. A game that starts anew has said nothing of the 3 yet, and one that is left leaves
    // the renderer as it was.
    game.h.runner->SetParameter("raytracing.spp", "7");
    renderer::FrameRunner other(*game.h.device, game.h.tasks, {.width = 64, .height = 32});
    renderer::FeatureRegistry registry;
    renderer::RegisterBuiltinFeatures(registry);
    EXPECT(other.AddFeature("raytracing", registry.Create("raytracing")));
    game.player.Update(0.0, gameplay::Actions{}, {*game.h.scene, game.h.camera, other});
    EXPECT(other.GetParameter("raytracing.spp") == "3");
    EXPECT(game.player.Start());
    game.Frame();
    EXPECT(spp() == 2);
    game.player.Leave(*game.h.runner);
    EXPECT(spp() == initial && !game.player.IsRunning() && game.player.GetLabels().empty());
    EXPECT(!game.player.Wait().GetServices().HasWorld()); // nothing of it is kept in memory
}

// A feature that was renamed: a game may give its parameters by either name, and change from one to the other while it
// runs.
TEST(Stage_KnowsAParameterByItsFormerName)
{
    const TestFolder folder("stage_former_name");
    const auto write = [&](const char* parameters, const char* step)
    {
        folder.Write("main.luau", std::format(R"(
            return {{
                scene = {{ parameters = {{ {} }} }},
                start = function() return {{}} end,
                step = function(state) {} end,
            }}
        )",
                                              parameters, step));
    };
    write(R"(["pathtracer.spp"] = 2, ["pathtracer.maxBounces"] = 3)", "");
    stage::PlayerDesc desc;
    desc.session.watch = true;
    desc.session.assets = folder.path;
    desc.kept = {"raytracing.maxBounces"};
    Playing game(desc, script::OpenFolder(folder.path));
    const auto get = [&](const char* name) { return game.h.runner->GetParameter(name).value_or("none"); };
    const std::string initial = get("raytracing.spp");
    const std::string bounces = get("raytracing.maxBounces");
    EXPECT(initial != "2" && initial != "6" && bounces != "3");
    EXPECT(game.Start());
    game.Frame();
    EXPECT(get("raytracing.spp") == "2" && get("raytracing.maxBounces") == bounces);
    // The scripts take today's name.
    write(R"(["raytracing.spp"] = 2)", "");
    EXPECT(game.AwaitReload() && game.player.GetReload()->ok && !game.player.NeedsLoad());
    game.Frame();
    game.Frame();
    EXPECT(get("raytracing.spp") == "2");
    // By both: today's counts.
    write(R"(["pathtracer.spp"] = 2)", R"(air.scene.setParameter("raytracing.spp", 6))");
    EXPECT(game.AwaitReload() && game.player.GetReload()->ok);
    game.Frame();
    game.Frame();
    game.Frame();
    EXPECT(get("raytracing.spp") == "6" && game.Errors().empty());
    game.player.Leave(*game.h.runner);
    EXPECT(get("raytracing.spp") == initial);
}

// What was wrong with scripts that are gone is not said of the new ones, also where it went wrong in the very step
// after which they came. What is wrong with both is said again.
TEST(Stage_ForgetsTheErrorsOfScriptsThatAreGone)
{
    const auto game = [](const std::string& parameter, const std::string& step, const std::string& more = {})
    {
        return "return {scene = {parameters = {" + parameter +
               "}}, start = function() return {n = 0} end,\n"
               "step = function(state) " +
               step + " end, values = function(state) return state end" + more + "}";
    };
    const std::string wrong = "['raytracing.shine'] = 1";
    for (const bool beside : {true, false})
    {
        const auto source = std::make_shared<script::MemorySource>(
            std::map<std::string, std::string>{{"main.luau", game(wrong, "error('old')")}});
        stage::PlayerDesc desc;
        desc.session.watch = true;
        desc.beside = beside;
        Playing playing(desc, source);
        EXPECT(playing.Start());
        playing.Frame();
        playing.Frame();
        EXPECT(playing.player.GetErrors().size() == 2 && Holds(playing.Errors(), "old"));
        const auto change = [&](const std::string& main)
        {
            const u32 before = playing.player.Wait().GetReloadCount();
            source->Set("main.luau", main);
            const auto step = [&]
            { playing.player.Update(gameplay::Session::kStep, gameplay::Actions{}, playing.View()); };
            EXPECT(airtest::Await([&] { return playing.player.Wait().GetReloadCount() != before; }, step));
        };
        change(game(wrong, "state.n += 1"));
        EXPECT(!beside || playing.player.GetErrors().empty()); // what is told again is told in the next picture
        playing.Frame();
        playing.Frame();
        EXPECT(playing.player.GetErrors().size() == 1 && Holds(playing.Errors(), "raytracing.shine"));
        playing.player.ClearErrors();
        playing.Frame();
        EXPECT(playing.Errors().empty());
        EXPECT(playing.Start());
        playing.Frame();
        EXPECT(playing.player.GetErrors().size() == 1); // loaded anew
        change(game("", "state.n += 1"));
        playing.Frame();
        playing.Frame();
        EXPECT(playing.Errors().empty() && playing.Value("n") > 0.0);
        // What goes wrong as they come is the new ones', and stays.
        change(game("", "state.n += 1", ", reloaded = function() error('new') end"));
        playing.Frame();
        playing.Frame();
        EXPECT(playing.player.GetErrors().size() == 1 && Holds(playing.Errors(), "new"));
    }
}

// Scripts are taken over while the game runs. What they say of the sky and the parameters changes where it is, all else
// of the scene asks for another one.
TEST(Stage_TakesChangedScriptsOver)
{
    const TestFolder folder("stage_reload");
    const auto write = [&](const char* sun, const char* count, const char* step)
    {
        folder.Write("main.luau", std::format(R"(
            return {{
                scene = {{ sky = {{ sunElevation = {} }}, models = {{ box = {{ shape = "box", count = {} }} }} }},
                start = function() return {{ x = 0, box = air.scene.show("box", vector.zero) }} end,
                step = function(state) {} end,
                values = function(state) return {{ x = state.x }} end,
            }}
        )",
                                              sun, count, step));
    };
    write("30", "1", "state.x += 1");
    stage::PlayerDesc desc;
    desc.session.watch = true;
    desc.session.assets = folder.path;
    Playing game(desc, script::OpenFolder(folder.path));
    EXPECT(game.Start());
    for (int i = 0; i < 4; ++i)
    {
        game.Frame();
    }
    const double x = game.Value("x");
    EXPECT(x == 3.0 && !game.player.GetReload());
    // Another step and another sky: the same game goes on.
    write("50", "1", "state.x += 100");
    EXPECT(game.AwaitReload() && game.player.GetReload()->ok && !game.player.NeedsLoad());
    game.Frame();
    game.Frame();
    EXPECT(game.Value("x") > 100.0 && std::fmod(game.Value("x"), 100.0) == 4.0);
    EXPECT(game.h.scene->Desc().sky.sunElevation == 50.0f);
    // A mistake at every step is told once, and is forgotten with the scripts that made it.
    write("50", "1", "state.x += state.y");
    EXPECT(game.AwaitReload());
    for (int i = 0; i < 5; ++i)
    {
        game.Frame();
    }
    EXPECT(game.player.GetErrors().size() == 1 && Holds(game.Errors(), "main.luau:5") && game.player.IsRunning());
    // One that cannot be compiled is refused, and the old one goes on.
    write("50", "1", "state.x +=");
    EXPECT(game.AwaitReload() && !game.player.GetReload()->ok && !game.player.GetReload()->error.empty());
    // More things: the scene is made again.
    write("50", "3", "state.x += 1");
    EXPECT(game.AwaitReload() && game.player.NeedsLoad() && game.Errors().empty());
    // Until then the game stands still. It goes on where it was if the scripts want the old scene after all.
    const auto awaitTime = [&]
    {
        const double time = game.player.Wait().GetTime();
        game.Frame();
        game.Frame();
        return game.player.Wait().GetTime() - time;
    };
    EXPECT(awaitTime() == 0.0 && !game.player.Start() && awaitTime() == 0.0 && game.player.NeedsLoad());
    write("50", "1", "state.x += 1");
    EXPECT(game.AwaitReload() && !game.player.NeedsLoad() && awaitTime() > 0.0 && game.Value("x") > 100.0);
    write("50", "3", "state.x += 1");
    EXPECT(game.AwaitReload() && game.player.NeedsLoad());
    EXPECT(game.Start() && !game.player.NeedsLoad() && game.h.scene->Desc().moverCount == 3);
    game.Frame();
    game.Frame();
    EXPECT(game.Value("x") == 1.0 && !game.Mover(0).hidden);
    game.player.Wait();
}

// A game that failed to load, or to start, does as soon as its scripts are mended.
TEST(Stage_RecoversWhenItsScriptsAreMended)
{
    const TestFolder folder("stage_recover");
    folder.Write("main.luau", "return { scene = { models = { box = { shape = 'bix' } } } }");
    stage::PlayerDesc desc;
    desc.session.watch = true;
    Playing game(desc, script::OpenFolder(folder.path));
    EXPECT(!game.Load() && Holds(game.Errors(), "bix") && !game.player.NeedsLoad() && !game.player.Start());
    game.Frame(); // of whatever scene there is
    folder.Write("main.luau",
                 "return { scene = { models = { box = { shape = 'box' } } }, start = function() error('no') end }");
    EXPECT(game.AwaitReload() && game.player.NeedsLoad());
    EXPECT(game.Load() && game.Errors().empty());
    EXPECT(!game.player.Start() && Holds(game.Errors(), "no"));
    game.Frame();
    folder.Write("main.luau", R"(
        return {
            scene = { models = { box = { shape = 'box' } } },
            start = function() return { box = air.scene.show("box", vector.zero) } end,
        }
    )");
    EXPECT(game.AwaitReload() && !game.player.NeedsLoad());
    EXPECT(game.player.IsRunning() && game.Errors().empty());
    game.Frame();
    EXPECT(!game.Mover(0).hidden);
    game.player.Wait();
}

// aircli render --play: every step has the play's input for it, however many steps a frame has or how many ran before
// the first. So the play ends as it does without a renderer.
TEST(Stage_RendersAPlayAsItIs)
{
    const std::string scripts = AIR_SOURCE_DIR "/tests/stage/scripts";
    const std::string play = AIR_SOURCE_DIR "/tests/stage/plays/walk.json";
    std::ifstream file(play);
    const std::optional<json::Value> json = json::Parse(std::string{std::istreambuf_iterator<char>(file), {}});
    EXPECT(json.has_value());
    const json::Value expected = gameplay::RunPlay(*json, {.scripts = script::OpenFolder(scripts)});
    airtest::Headless h({"raytracing"});
    for (const double frame : {1.0 / 60.0, 1.0 / 20.0, 1.0 / 144.0})
    {
        std::string error;
        const std::vector<std::string> sets = {"raytracing.spp=1"};
        const auto game = cli::RenderedGame::Open({.scripts = scripts, .play = play, .from = 5.0}, sets, error);
        EXPECT(game != nullptr && error.empty());
        std::optional<SceneDesc> scene = game->Load();
        EXPECT(scene.has_value());
        scene->sky.physical = false; // seconds of a debug build
        h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(*scene));
        EXPECT(game->Start());
        const stage::View view{*h.scene, h.camera, *h.runner};
        game->Update(0.0, view);
        EXPECT(Near(float(game->DescribeFrame()["time"].AsNumber()), 5.0f));
        for (int i = 0; i < int(std::lround(1.0 / frame)); ++i)
        {
            game->Update(frame, view);
        }
        EXPECT(h.Frame().validationErrors.empty());
        const json::Value report = game->Describe();
        EXPECT(report.Find("hash")->AsString() == expected.Find("hash")->AsString());
        EXPECT(report.Find("values")->Dump() == expected.Find("final")->Dump());
        EXPECT(report.Find("errors")->AsArray().empty() && !report.Find("labels")->AsObject().empty());
    }
    std::string error;
    EXPECT(!cli::RenderedGame::Open({.scripts = scripts, .play = "none.json"}, {}, error) &&
           Holds(error, "--play none.json: cannot be read"));
    EXPECT(!cli::RenderedGame::Open({.scripts = scripts + "/none"}, {}, error) && Holds(error, "no such folder"));
}

// The command's camera goes before the game's: where it stands, how it moves, and how it is exposed.
TEST(Stage_RendersWithTheCommandsCamera)
{
    const TestFolder scripts("stage_camera");
    scripts.Write("main.luau", R"(
        return {
            scene = { level = "cornell_box", solidLevel = false, models = { box = { shape = "box" } } },
            start = function()
                air.scene.setCamera(vector.create(0, 2, 8), vector.create(0, 2, 0))
                return { steps = 0 }
            end,
            step = function(state)
                state.steps += 1
                air.scene.setCamera(vector.create(state.steps, 2, 8), vector.create(state.steps, 2, 0))
                if state.steps == 2 then air.scene.setSky({ sunElevation = 60 }) end
            end,
        }
    )");
    // After three frames, before each of which the command moves it by a metre.
    const auto shown = [&](const cli::CommandCamera& given)
    {
        std::string error;
        const auto game = cli::RenderedGame::Open({.scripts = scripts.path.string(), .camera = given}, {}, error);
        EXPECT(game != nullptr);
        airtest::Headless h({"raytracing"});
        h.scene = std::make_unique<renderer::Scene>(*h.device, *game->Load());
        h.camera = h.scene->Desc().camera;
        h.camera.position = {-4.0f, 1.0f, 5.0f};
        EXPECT(game->Start());
        game->Update(0.0, {*h.scene, h.camera, *h.runner});
        for (int i = 0; i < 3; ++i)
        {
            h.camera.position.z += 1.0f;
            game->Update(1.0 / 60.0, {*h.scene, h.camera, *h.runner});
        }
        return h.camera;
    };
    const auto stands = [](const renderer::Camera& camera, Vec3 at, float ev100)
    { return Near({camera.position.x, camera.position.y, camera.position.z}, at) && Near(camera.ev100, ev100); };
    EXPECT(stands(shown({}), {2.0f, 2.0f, 8.0f}, 14.0f)); // a picture lies between the last two steps
    EXPECT(stands(shown({.placed = true}), {-4.0f, 1.0f, 8.0f}, 14.0f));
    EXPECT(stands(shown({.moves = true}), {0.0f, 2.0f, 11.0f}, 14.0f));
    EXPECT(stands(shown({.placed = true, .moves = true, .ev100 = 5.0f}), {-4.0f, 1.0f, 8.0f}, 5.0f));
}

TEST(Stage_ReadsWhatToRender)
{
    const auto fault = [](std::vector<std::string_view> args)
    {
        cli::GameOptions options;
        size_t at = 0;
        const auto next = [&] { return at < args.size() ? args[at++] : std::string_view(); };
        while (at < args.size())
        {
            EXPECT(options.Parse(next(), next));
        }
        return options.FindFault();
    };
    EXPECT(fault({}).empty() && fault({"--scripts", "a", "--play-from", "2.5", "--alias", "design=b"}).empty());
    for (const std::string_view from : {"abc", "2s", "-1", "inf", ""})
    {
        EXPECT(Holds(fault({"--scripts", "a", "--play-from", from}), "a number of seconds is wanted"));
    }
    for (const std::string_view alias : {"design", "=b", "design=", ""})
    {
        EXPECT(Holds(fault({"--scripts", "a", "--alias", alias}), "NAME=FOLDER is wanted"));
    }
    EXPECT(Holds(fault({"--play", "walk.json"}), "are for the game of --scripts"));
    cli::GameOptions options;
    EXPECT(!options.Parse("--frames", [] { return "3"; }));
}

// Thousands of things cost the frame's thread what changes of them. The figures count in a Release build.
TEST(Stage_TenThousandThings)
{
    StageSetup setup;
    setup.models["box"] = {.shape = gameplay::Shape::Box, .count = 10000};
    std::string error;
    std::optional<stage::StageScene> made = MakeStage(setup, {}, error);
    airtest::Headless h({"raytracing"}, 64, 32, false);
    h.scene = std::make_unique<renderer::Scene>(*h.device, made->TakeDesc());
    Picture picture;
    picture.things.resize(10000);
    const auto place = [&](u32 i, float y)
    {
        const u32 row = i / 100;
        picture.things[i] = {{{float(i % 100), y, float(row)}, {}}, 1.0f, 1};
    };
    const auto frame = [&](const char* what)
    {
        const auto start = std::chrono::steady_clock::now();
        made->Show(picture, *h.scene, h.camera);
        const auto shown = std::chrono::steady_clock::now();
        const renderer::FrameResult result = h.Frame();
        const auto end = std::chrono::steady_clock::now();
        EXPECT(result.validationErrors.empty());
        std::printf("  %s: Show %.3f ms, the frame %.3f ms\n", what,
                    std::chrono::duration<double, std::milli>(shown - start).count(),
                    std::chrono::duration<double, std::milli>(end - shown).count());
        return airtest::CountLines(result.commands, "CopyBuffer buf 'Game.Instances'");
    };
    for (int i = 0; i < 4; ++i)
    {
        frame("hidden");
    }
    for (u32 i = 0; i < 10000; ++i)
    {
        place(i, 0.0f);
    }
    frame("all come");
    frame("they settle");
    EXPECT(frame("nothing moves") == 0);
    for (u32 i = 0; i < 100; ++i)
    {
        place(i * 100, 1.0f);
    }
    EXPECT(frame("a hundred move") == 100);
    frame("they settle");
    for (int k = 2; k < 5; ++k)
    {
        for (u32 i = 0; i < 10000; ++i)
        {
            place(i, float(k));
        }
        EXPECT(frame("all move") == 1);
    }
}
