// Particle effects as files (renderer/ParticleFiles.h): text and back, what a mistake says, and placing into a scene.

#include "TestFolder.h"
#include "TestHelpers.h"

#include "air/core/Json.h"
#include "air/renderer/Forest.h"
#include "air/renderer/ParticleFiles.h"
#include "air/renderer/SceneFiles.h"

#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <string>

using namespace air;
using namespace airtest;

namespace
{

using hlsl::float3;
using hlsl::float4;
using renderer::ParticleAsset;
using renderer::ParticleEmitter;
using renderer::ParticleFile;
using renderer::ParticleForce;
using renderer::ParticlePose;
using renderer::Particles;
using renderer::ParticleSolid;

// How many members an aggregate has: as many as its braces take.
struct Anything
{
    template <class T> operator T() const; // NOLINT(google-explicit-constructor): only asked about
};
template <class T, class... Members> consteval size_t MemberCount()
{
    if constexpr (requires { T{Members{}..., Anything{}}; })
    {
        return MemberCount<T, Members..., Anything>();
    }
    else
    {
        return sizeof...(Members);
    }
}

// Every field of an emitter at something else than its default. A field added to ParticleEmitter and forgotten here
// (or in the table of ParticleFiles.cpp) fails RoundTripsEveryField: the keys written are counted against the members.
ParticleEmitter EveryField()
{
    ParticleEmitter e;
    e.name = "every \"field\"";
    e.enabled = false;
    e.position = {1.5f, -2.0f, 0.1f};
    e.direction = {0.5f, 0.5f, 0.0f};
    e.turn = 15.0f;
    e.shape = renderer::ParticleShape::Ring;
    e.extent = {0.2f, 0.3f, 0.4f};
    e.shell = 0.5f;
    e.rate = 120.0f;
    e.perMetre = 3.0f;
    e.bursts = {{0.5f, 20, 2.0f}, {0.0f, 7, 0.0f}};
    e.delay = 0.25f;
    e.duration = 4.0f;
    e.repeat = 1.0f;
    e.warmUp = 2.0f;
    e.capacity = 4096;
    e.seed = 7;
    e.parent = 0;
    e.parentAge = 0.5f;
    e.lifetime = {0.5f, 1.5f};
    e.speed = {1.0f, 2.0f};
    e.spread = 25.0f;
    e.radial = 0.5f;
    e.inherit = 0.75f;
    e.size = {0.01f, 0.03f};
    e.gravity = 0.5f;
    e.buoyancy = 2.0f;
    e.cooling = 1.5f;
    e.drag = 0.8f;
    e.dragSquared = 0.1f;
    e.wind = 0.5f;
    e.eddies = 0.3f;
    e.eddySize = 0.4f;
    e.eddyRate = 2.0f;
    e.flutter = 0.6f;
    e.ground = 1.0f;
    e.forces = false;
    e.bodies = false;
    e.around = {5.0f, 3.0f, 5.0f};
    e.collide = true;
    e.bounce = 0.6f;
    e.friction = 0.4f;
    e.contact = 0.8f;
    e.stick = true;
    e.dieOnHit = true;
    e.hitEmitter = 0;
    e.hits = 3;
    e.hitAtEnd = true;
    e.gas = 1;
    e.gasDensity = 0.05f;
    e.gasHeat = 100.0f;
    e.gasPush = 2.0f;
    e.look = renderer::ParticleLook::Mesh;
    e.color.keys = {{0.0f, {1.0f, 0.5f, 0.25f}}, {1.0f, {0.1f, 0.1f, 0.1f}}};
    e.opacity = 0.7f;
    e.opacityCurve.keys = {{0.0f, 0.0f}, {0.2f, 1.0f}, {1.0f, 0.0f}};
    e.sizeCurve.keys = {{0.0f, 2.0f}};
    e.emission.keys = {{0.0f, {1.0f, 0.6f, 0.2f}}};
    e.emissionNits = 5000.0f;
    e.emissionCurve.keys = {{0.5f, 0.5f}};
    e.forever = 5.0f;
    e.rotation = 45.0f;
    e.spin = {-90.0f, 90.0f};
    e.stretch = 0.02f;
    e.lit = false;
    e.anisotropy = -0.2f;
    e.detail = 0.5f;
    e.softness = 2.0f;
    e.shadow = 0.5f;
    e.material = 2;
    e.columns = 8;
    e.rows = 4;
    e.framesPerSecond = 24.0f;
    e.distance = 100.0f;
    e.meshes = {{3, 1}, {0, 2}};
    e.body = renderer::ParticleBody::Plate;
    e.bodyDensity = 0.1f;
    e.firstInstance = 10;
    e.instanceCount = 4;
    e.dropped = {0, 2};
    e.reach = {1.0f, 2.5f};
    return e;
}

ParticleForce EveryForceField()
{
    ParticleForce f;
    f.enabled = false;
    f.type = renderer::ParticleForceType::Vortex;
    f.position = {1.0f, 2.0f, 3.0f};
    f.axis = {1.0f, 0.0f, 0.0f};
    f.radius = 2.0f;
    f.strength = 3.0f;
    f.core = 0.25f;
    f.lift = 0.5f;
    f.pull = 0.125f;
    return f;
}

ParticleFile ParseOk(std::string_view text)
{
    std::string error;
    const std::optional<ParticleFile> file = renderer::ParseParticleFile(text, &error);
    if (!file)
    {
        std::fprintf(stderr, "  %s\n", error.c_str());
    }
    EXPECT(file.has_value());
    return file.value_or(ParticleFile{});
}

// The error of a text that must not parse holds every one of `words`.
bool Refused(std::string_view text, std::initializer_list<std::string_view> words)
{
    std::string error;
    if (renderer::ParseParticleFile(text, &error))
    {
        return false;
    }
    for (std::string_view word : words)
    {
        if (error.find(word) == std::string::npos)
        {
            std::fprintf(stderr, "  '%s' does not say '%.*s'\n", error.c_str(), int(word.size()), word.data());
            return false;
        }
    }
    return true;
}

float3 Rotate(float4 q, float3 v)
{
    const float3 a{q.x, q.y, q.z};
    return v + hlsl::cross(a, hlsl::cross(a, v) + v * q.w) * 2.0f;
}

bool Near(float3 a, float3 b)
{
    return hlsl::length(a - b) < 1e-4f;
}

bool Near(float a, float b)
{
    return std::abs(a - b) <= 1e-5f * std::max(1.0f, std::abs(b));
}

// The scene is what it was before an effect that does not fit.
bool Same(const renderer::SceneDesc& a, const renderer::SceneDesc& b)
{
    return a.particles == b.particles && a.meshes.size() == b.meshes.size() &&
           a.materials.size() == b.materials.size() && a.textureSets.size() == b.textureSets.size();
}

// The scene the files are placed in.
renderer::SceneDesc Room()
{
    return scenes::MakeScene("cornell_box", nullptr).value_or(renderer::SceneDesc{});
}

void Write(const std::filesystem::path& file, std::string_view text)
{
    std::ofstream(file, std::ios::binary) << text;
}

// A 4 x 4 picture of these bytes (blue, green, red, alpha for each texel), grey unless given: uncompressed, 32 bits.
void WriteTga(const std::filesystem::path& file, const std::string& texels = std::string(4 * 4 * 4, '\x80'))
{
    const char header[18] = {0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 4, 0, 32, 8};
    std::ofstream out(file, std::ios::binary);
    out.write(header, sizeof(header));
    out << texels;
}

renderer::ParticleGas EveryGasField()
{
    return {.name = "a gas",
            .enabled = false,
            .position = {1.0f, 0.5f, -1.0f},
            .size = {2.0f, 3.0f, 6.0f},
            .resolution = 48,
            .density = 2.0f,
            .albedo = 0.5f,
            .anisotropy = 0.1f,
            .buoyancy = 4.0f,
            .weight = 0.25f,
            .vorticity = 1.0f,
            .dissipation = 0.2f,
            .cooling = 0.125f,
            .windDrag = 1.0f,
            .bodies = false,
            .initialDensity = 0.75f};
}

} // namespace

TEST(ParticleFile_RoundTripsEveryField)
{
    ParticleFile file;
    file.particles.emitters.resize(2);
    file.particles.emitters[0].name = "first";
    file.particles.emitters[1] = EveryField();
    file.particles.forces = {EveryForceField()};
    file.particles.gases = {{}, EveryGasField()};

    const std::string text = renderer::WriteParticleFile(file);
    EXPECT(ParseOk(text) == file);
    EXPECT(text.find("\"gas\": \"a gas\"") != std::string::npos);

    // Every member of every struct was written: none is at its default, none is missing from the tables.
    const std::optional<json::Value> root = json::Parse(text);
    EXPECT(root.has_value());
    if (!root)
    {
        return;
    }
    EXPECT(root->AsObject().size() == MemberCount<Particles>());
    const json::Value& e = root->Find("emitters")->AsArray()[1];
    EXPECT(e.AsObject().size() == MemberCount<ParticleEmitter>());
    EXPECT(root->Find("forces")->AsArray()[0].AsObject().size() == MemberCount<ParticleForce>());
    EXPECT(root->Find("gases")->AsArray()[1].AsObject().size() == MemberCount<renderer::ParticleGas>());
    EXPECT(e.Find("bursts")->AsArray()[0].AsObject().size() == MemberCount<renderer::ParticleBurst>());
    EXPECT(e.Find("meshes")->AsArray()[0].AsObject().size() == MemberCount<renderer::ParticleMesh>());
}

TEST(ParticleFile_NamesEveryEnumValue)
{
    ParticleFile file;
    for (u32 i = 0; i <= u32(renderer::ParticleLook::Flame); ++i)
    {
        ParticleEmitter e;
        e.name = std::to_string(i);
        e.look = renderer::ParticleLook(i);
        e.shape = renderer::ParticleShape(i % (u32(renderer::ParticleShape::Ring) + 1));
        e.body = renderer::ParticleBody(i % (u32(renderer::ParticleBody::Plate) + 1));
        file.particles.emitters.push_back(e);
    }
    for (u32 i = 0; i <= u32(renderer::ParticleForceType::Blast); ++i)
    {
        ParticleForce f;
        f.type = renderer::ParticleForceType(i);
        file.particles.forces.push_back(f);
    }
    EXPECT(ParseOk(renderer::WriteParticleFile(file)) == file);
}

TEST(ParticleFile_LeavesDefaultsOut)
{
    ParticleFile file;
    file.particles.emitters.resize(1);
    file.particles.emitters[0].rate = 10.0f;
    EXPECT(renderer::WriteParticleFile(file) == "{\n  \"emitters\": [\n    {\n      \"rate\": 10\n    }\n  ]\n}\n");
    EXPECT(renderer::WriteParticleFile({}) == "{}\n");
    EXPECT(ParseOk("{}") == ParticleFile{});

    const ParticleFile brief = ParseOk(R"({"emitters": [{"name": "a", "lifetime": 2, "size": [0.1, 0.2],
        "opacityCurve": 0.5, "color": [1, 0, 0], "bursts": [{"count": 5}]},
        {"name": "b", "parent": "a", "hitEmitter": 0, "hits": 1}]})");
    const ParticleEmitter& a = brief.particles.emitters.at(0);
    EXPECT(a.lifetime == renderer::ParticleRange(2.0f));
    EXPECT(a.size == renderer::ParticleRange(0.1f, 0.2f));
    EXPECT(a.opacityCurve.At(0.7f) == 0.5f);
    EXPECT(a.color.At(0.5f).x == 1.0f && a.color.At(0.5f).y == 0.0f);
    EXPECT(a.bursts.size() == 1 && a.bursts[0].count == 5 && a.bursts[0].every == 0.0f);
    EXPECT(brief.particles.emitters.at(1).parent == 0 && brief.particles.emitters.at(1).hitEmitter == 0);
}

TEST(ParticleFile_SaysWhatIsWrong)
{
    EXPECT(Refused("{", {"not JSON"}));
    EXPECT(Refused("[]", {"an object"}));
    EXPECT(Refused(R"({"emiters": []})", {"'emiters'", "'emitters'"}));
    EXPECT(Refused(R"({"emitters": [{"name": "fire", "rat": 2}]})", {"emitter 0 ('fire')", "'rat'", "'rate'"}));
    EXPECT(Refused(R"({"emitters": [{}, {"rate": "many"}]})", {"emitter 1", "'rate'", "a number"}));
    EXPECT(Refused(R"({"emitters": [{"look": "Soft"}]})", {"'look'", "\"streak\""}));
    EXPECT(Refused(R"({"emitters": [{"capacity": 1.5}]})", {"'capacity'", "whole"}));
    EXPECT(Refused(R"({"emitters": [{"position": [1, 2]}]})", {"'position'", "[x, y, z]"}));
    EXPECT(Refused(R"({"emitters": [{"size": [1, 2, 3]}]})", {"'size'", "[min, max]"}));
    EXPECT(Refused(R"({"emitters": [{"color": [[0, 1, 1]]}]})", {"'color'", "[r, g, b]"}));
    EXPECT(Refused(R"({"emitters": [{"bursts": [{"cout": 1}]}]})", {"bursts[0]", "'count'"}));
    EXPECT(Refused(R"({"emitters": [{"name": "a", "parent": "b"}]})", {"'parent'", "'b'", "no emitter"}));
    EXPECT(Refused(R"({"emitters": [{"name": "a"}, {"name": "a"}, {"hitEmitter": "a"}]})", {"more than one"}));
    EXPECT(Refused(R"({"emitters": [{"parent": 4}]})", {"not in the file"}));
    EXPECT(Refused(R"({"emitters": [{"gas": "smoke"}]})", {"'gas'", "'smoke'", "no gas"}));
    EXPECT(Refused(R"({"emitters": [{"gas": 1}], "gases": [{}]})", {"a gas that is not in the file"}));
    EXPECT(Refused(R"({"emitters": [{"image": "a.png"}]})", {"'image'", "look"}));
    EXPECT(Refused(R"({"emitters": [{"meshes": [{"box": [1, 0, 1]}]}]})", {"meshes[0]", "above 0"}));
    EXPECT(Refused(R"({"emitters": [{"meshes": [{"box": [1, 1, 1], "mesh": 1}]}]})", {"'mesh'", "twice"}));
    EXPECT(Refused(R"({"emitters": [{"meshes": [{"material": 1, "color": [1, 1, 1]}]}]})", {"'material'", "twice"}));
    EXPECT(Refused(R"({"forces": [{"type": "wind"}]})", {"force 0", "'type'"}));
}

// A number beyond a float's would be infinity: refused by its key, wherever it stands.
TEST(ParticleFile_RefusesNumbersTooLargeForAFloat)
{
    EXPECT(Refused(R"({"emitters": [{"name": "a", "gravity": 1e39}]})", {"('a')", "'gravity'", "float"}));
    EXPECT(Refused(R"({"emitters": [{"speed": -1e39}]})", {"'speed'", "float"}));
    EXPECT(Refused(R"({"emitters": [{"speed": [0, 1e39]}]})", {"'speed'", "float"}));
    EXPECT(Refused(R"({"emitters": [{"position": [0, 1e300, 0]}]})", {"'position'", "float"}));
    EXPECT(Refused(R"({"emitters": [{"sizeCurve": [[0, 1], [1, 1e39]]}]})", {"'sizeCurve'", "float"}));
    EXPECT(Refused(R"({"emitters": [{"bursts": [{"at": 1e39}]}]})", {"bursts[0]", "'at'", "float"}));
    EXPECT(Refused(R"({"emitters": [{"meshes": [{"sphere": 1e39}]}]})", {"meshes[0]", "'sphere'", "float"}));
    EXPECT(Refused(R"({"forces": [{"strength": 1e39}]})", {"force 0", "'strength'", "float"}));
    EXPECT(Refused(R"({"gases": [{"density": 1e39}]})", {"gas 0", "'density'", "float"}));
    EXPECT(ParseOk(R"({"emitters": [{"gravity": 3e38, "seed": 4294967295}]})").particles.emitters.size() == 1);
}

TEST(ParticleFile_RoundTripsWhatItNames)
{
    ParticleFile file;
    file.particles.emitters.resize(2);
    ParticleEmitter& flame = file.particles.emitters[0];
    flame.name = "flame";
    flame.look = renderer::ParticleLook::Image;
    ParticleEmitter& debris = file.particles.emitters[1];
    debris.name = "debris";
    debris.look = renderer::ParticleLook::Mesh;
    debris.meshes = {{}, {}, {}, {.mesh = 0, .material = 7}, {.mesh = 5, .material = 0}, {.mesh = 5, .material = 7}};
    file.assets = {
        {.emitter = 0, .image = "flame.png", .normalMap = "flame_n.png"},
        {.emitter = 1, .mesh = 0, .solid = ParticleSolid::Box, .size = {0.1f, 0.2f, 0.3f}},
        {.emitter = 1, .mesh = 1, .solid = ParticleSolid::Sphere, .size = {0.1f, 0.0f, 0.0f}, .color = {0.5f, 0, 0}},
        {.emitter = 1,
         .mesh = 2,
         .image = "leaf.png",
         .solid = ParticleSolid::Quad,
         .size = {0.1f, 0.0f, 0.05f},
         .roughness = 0.4f,
         .metallic = 1.0f},
        // One half of a body the file's, the other the scene's.
        {.emitter = 1, .mesh = 3, .solid = ParticleSolid::Sphere, .size = {0.2f, 0.0f, 0.0f}, .makesMaterial = false},
        {.emitter = 1, .mesh = 4},
    };
    const ParticleFile back = ParseOk(renderer::WriteParticleFile(file));
    EXPECT(back.particles == file.particles);
    EXPECT(back.assets.size() == file.assets.size());
    for (const ParticleAsset& a : file.assets)
    {
        EXPECT(std::find(back.assets.begin(), back.assets.end(), a) != back.assets.end());
    }
}

TEST(ParticleFile_PosesAndScales)
{
    Particles p;
    ParticleEmitter e = EveryField();
    e.instanceCount = 0;
    e.parent = e.hitEmitter = -1;
    p.emitters = {e, e};
    p.emitters[1].direction = {0.0f, -1.0f, 0.0f}; // straight down: ParticleTurn's special frame
    p.emitters[1].repeat = -1.0f;
    ParticleForce attract;
    attract.position = {1.0f, 0.0f, 0.0f};
    attract.strength = 2.0f;
    ParticleForce fan = attract;
    fan.type = renderer::ParticleForceType::Fan;
    fan.axis = {1.0f, 0.0f, 0.0f};
    p.forces = {attract, fan};
    p.gases = {{}, EveryGasField()};

    // The first follows the camera: it does so wherever it is placed, only its offset is turned and scaled.
    EXPECT(p.emitters[0].FollowsCamera());
    p.emitters[1].around = {5.0f, 0.0f, 5.0f};
    // The first's bodies are plates, whose density is per square metre, the second's chunks.
    p.emitters[1].body = renderer::ParticleBody::Chunk;

    EXPECT(renderer::PoseParticles(p, {}) == p); // nothing moves, to the bit

    const ParticlePose pose{.position = {10.0f, 1.0f, -2.0f}, .yaw = 90.0f, .scale = 4.0f};
    const Particles out = renderer::PoseParticles(p, pose);
    // Turned a quarter about +y: x goes to -z, z to x.
    const auto turned = [](float3 v) { return float3(v.z, v.y, -v.x); };
    for (size_t i = 0; i < p.emitters.size(); ++i)
    {
        const ParticleEmitter& a = p.emitters[i];
        const ParticleEmitter& b = out.emitters[i];
        EXPECT(Near(b.position, turned(a.position * 4.0f) + (i == 0 ? float3{} : pose.position)));
        EXPECT(Near(b.bodyDensity, a.bodyDensity * (i == 0 ? 4.0f : 1.0f)));
        const float4 before = renderer::ParticleTurn(a.direction, a.turn);
        const float4 after = renderer::ParticleTurn(b.direction, b.turn);
        for (const float3 axis : {float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1)})
        {
            EXPECT(Near(Rotate(after, axis), turned(Rotate(before, axis))));
        }
        // Lengths by 4, times and speeds by 2, gravity as it was: as many particles, a bigger effect.
        EXPECT(Near(b.extent, a.extent * 4.0f));
        EXPECT(Near(b.size.max, a.size.max * 4.0f));
        EXPECT(Near(b.speed.max, a.speed.max * 2.0f));
        EXPECT(Near(b.lifetime.max, a.lifetime.max * 2.0f));
        EXPECT(Near(b.rate, a.rate / 2.0f));
        EXPECT(Near(b.rate * b.lifetime.max, a.rate * a.lifetime.max));
        EXPECT(Near(b.bursts[0].at, a.bursts[0].at * 2.0f));
        EXPECT(b.bursts[0].count == a.bursts[0].count);
        EXPECT(b.gravity == a.gravity && b.buoyancy == a.buoyancy && b.opacity == a.opacity);
        EXPECT(Near(b.drag, a.drag / 2.0f) && Near(b.dragSquared, a.dragSquared / 4.0f));
        // Four times the length of smoke as thin: as dark a cloud, of 64 times the volume.
        EXPECT(Near(b.gasDensity, a.gasDensity * 16.0f) &&
               Near(b.gasHeat * b.lifetime.max, a.gasHeat * 64.0f * a.lifetime.max));
    }
    const renderer::ParticleGas& gas = out.gases[1];
    EXPECT(Near(gas.position, turned(p.gases[1].position * 4.0f) + pose.position));
    EXPECT(Near(gas.size, float3(24.0f, 12.0f, 8.0f))); // a quarter turn: its sides change places
    EXPECT(gas.resolution == 48 && gas.buoyancy == 4.0f && Near(gas.density, 0.5f) && Near(gas.cooling, 0.0625f));
    EXPECT(out.emitters[1].repeat == -1.0f);
    EXPECT(out.forces[0].strength == 2.0f); // an acceleration
    EXPECT(out.forces[1].strength == 4.0f); // a speed
    EXPECT(Near(out.forces[1].axis, float3(0.0f, 0.0f, -1.0f)));
    EXPECT(Near(out.forces[0].radius, attract.radius * 4.0f));
}

TEST(ParticleFile_ParsesACommandLinesPlace)
{
    const auto plain = renderer::ParseParticleSpec("effects/fire.json");
    EXPECT(plain && plain->file == "effects/fire.json" && plain->pose == ParticlePose{});
    const auto placed = renderer::ParseParticleSpec("fire.json@1,2,-3");
    EXPECT(placed && placed->file == "fire.json" && placed->pose.position.z == -3.0f && placed->pose.scale == 1.0f);
    const auto full = renderer::ParseParticleSpec("a@b/fire.json@1,2,3,90,0.5");
    EXPECT(full && full->file == "a@b/fire.json" && full->pose.yaw == 90.0f && full->pose.scale == 0.5f);
    const auto folder = renderer::ParseParticleSpec("a@b/fire.json");
    EXPECT(folder && folder->file == "a@b/fire.json");
    for (const char* bad : {"", "@1,2,3", "f@1,2", "f@1,2,x", "f@1,2,3,4,0", "f@1,2,3,4,5,6", "f@"})
    {
        EXPECT(!renderer::ParseParticleSpec(bad));
    }
}

TEST(ParticleFile_PlacesTwice)
{
    const TestFolder files("particle_files_twice");
    const std::filesystem::path& folder = files.path;
    WriteTga(folder / "flame.tga");
    Write(folder / "fire.json", R"({"emitters": [
        {"name": "flame", "rate": 10, "look": "image", "image": "flame.tga", "gas": "smoke"},
        {"name": "sparks", "rate": 2, "parent": "flame", "hitEmitter": 2, "hits": 1, "collide": true},
        {"look": "mesh", "meshes": [{"box": [0.1, 0.1, 0.1]}, {"sphere": 0.1, "color": [1, 0, 0]}]}],
        "forces": [{"type": "fan"}], "gases": [{"name": "smoke"}]})");

    renderer::SceneDesc scene = Room();
    ParticleEmitter own;
    own.name = "flame";
    own.rate = 1.0f;
    scene.particles.emitters = {own};
    const size_t meshes = scene.meshes.size();
    const size_t materials = scene.materials.size();
    const size_t textures = scene.textureSets.size();
    if (!renderer::ModelFilesAvailable())
    {
        return; // no image reader in this build
    }

    std::string error;
    const auto first = renderer::AddParticleFile(scene, folder / "fire.json", {}, &error);
    const auto second = renderer::AddParticleFile(scene, folder / "fire.json", {.position = {1, 0, 0}}, &error);
    EXPECT(first && second);
    if (!first || !second)
    {
        std::fprintf(stderr, "  %s\n", error.c_str());
        return;
    }
    const std::vector<ParticleEmitter>& e = scene.particles.emitters;
    EXPECT(e.size() == 7 && scene.particles.forces.size() == 2);
    EXPECT(first->firstEmitter == 1 && first->emitterCount == 3 && second->firstEmitter == 4);
    EXPECT(second->firstForce == 1 && second->forceCount == 1);
    EXPECT(scene.particles.gases.size() == 2 && second->firstGas == 1 && second->gasCount == 1);
    EXPECT(e[1].gas == 0 && e[2].gas == -1 && e[4].gas == 1);
    EXPECT(e[1].name == "flame 2" && e[4].name == "flame 3");
    EXPECT(e[2].name == "sparks" && e[5].name == "sparks 2");
    EXPECT(e[3].name == "emitter" && e[6].name == "emitter 2");
    EXPECT(e[2].parent == 1 && e[2].hitEmitter == 3 && e[5].parent == 4 && e[5].hitEmitter == 6);
    EXPECT(e[4].position.x == 1.0f);
    // One of each, however often: a material and its textures for the picture, two bodies and their materials.
    EXPECT(scene.textureSets.size() == textures + 1);
    EXPECT(scene.materials.size() == materials + 3);
    EXPECT(scene.meshes.size() == meshes + 2);
    EXPECT(e[1].material == e[4].material && e[1].material >= i32(materials));
    EXPECT(scene.materials[size_t(e[1].material)].textures == u32(textures));
    EXPECT(e[3].meshes == e[6].meshes && e[3].meshes[0].mesh == u32(meshes));
    EXPECT(e[3].meshes[1].mesh == u32(meshes) + 1);
    EXPECT(renderer::Validate(scene).empty());

    // What does not fit leaves the scene as it was.
    Write(folder / "missing.json", R"({"emitters": [{"rate": 1, "look": "image", "image": "none.png"}]})");
    Write(folder / "numbers.json", R"({"emitters": [{"rate": 1, "look": "mesh", "meshes": [{"mesh": 999}]}]})");
    const renderer::Particles before = scene.particles;
    EXPECT(!renderer::AddParticleFile(scene, folder / "missing.json", {}, &error));
    EXPECT(error.find("none.png") != std::string::npos);
    EXPECT(!renderer::AddParticleFile(scene, folder / "numbers.json", {}, &error));
    EXPECT(error.find("not in the scene") != std::string::npos);
    EXPECT(!renderer::AddParticleFile(scene, folder / "no.json", {}, &error));
    EXPECT(scene.particles == before && scene.materials.size() == materials + 3);
}

// Whatever a Scene would stop at the loader says, the scene as it was: what a file brings, the bodies, the whole.
TEST(ParticleFile_RefusesWhatStopsAScene)
{
    renderer::SceneDesc scene = Room();
    const auto refused = [&](const std::string& text, std::string_view word)
    {
        const renderer::SceneDesc before = scene;
        std::string error;
        const bool placed = renderer::PlaceParticles(scene, ParseOk(text), {}, {}, &error).has_value();
        if (placed || error.find(word) == std::string::npos)
        {
            std::fprintf(stderr, "  '%s' does not say '%.*s'\n", error.c_str(), int(word.size()), word.data());
            return false;
        }
        return Same(scene, before);
    };
    u32 light = 0;
    while (scene.materials.at(light).emissionNits <= 0.0f)
    {
        ++light;
    }
    const auto body = [](const std::string& worn, const char* more = "")
    { return R"({"emitters": [{"bursts": [{"count": 5}], "look": "mesh", "meshes": [)" + worn + "]" + more + "}]}"; };
    EXPECT(refused(body(R"({"box": [0.1, 0.1, 0.1], "roughness": 2})"), "roughness"));
    EXPECT(refused(body(std::format(R"({{"mesh": 0, "material": {}}})", light)), "emit"));
    EXPECT(refused(body(R"({"box": [0.1, 0.1, 0.1]})", R"(, "capacity": 300000)"), "at most"));
    EXPECT(refused(body(R"({"box": [1e20, 1, 1]})"), "km away"));
    scene.forest = std::make_shared<renderer::Forest>();
    EXPECT(renderer::Validate(scene).empty());
    EXPECT(refused(body(R"({"box": [0.1, 0.1, 0.1]})"), "forest"));
    // A scale that takes numbers beyond a float's.
    std::string error;
    EXPECT(!renderer::PlaceParticles(scene, ParseOk(R"({"emitters": [{"rate": 1, "extent": [1e30, 0, 0]}]})"), {},
                                     {.scale = 1e20f}, &error));
    EXPECT(error.find("'extent'") != std::string::npos);
}

// Files' names are UTF-8, whatever the system's code page has of them; what is none is an error like any other.
TEST(ParticleFile_NamesFilesInUtf8)
{
    if (!renderer::ModelFilesAvailable())
    {
        return; // no image reader in this build
    }
    const TestFolder files("particle_files_names");
    const std::filesystem::path folder = files.path / std::filesystem::path(u8"Bl\u00e4tter \u706b");
    std::filesystem::create_directories(folder);
    const char8_t* const kNames[] = {u8"Bl\u00e4tter.tga", u8"\u706b.tga", u8"\u0416\U0001f525.tga"};
    renderer::SceneDesc scene = Room();
    std::string error;
    for (const char8_t* name : kNames)
    {
        WriteTga(folder / std::filesystem::path(name));
        const std::string utf8(reinterpret_cast<const char*>(name));
        Write(folder / "effect.json", R"({"emitters": [{"rate": 1, "look": "image", "image": ")" + utf8 + "\"}]}");
        const auto placed = renderer::AddParticleFile(scene, folder / "effect.json", {}, &error);
        EXPECT(placed && placed->assets.size() == 1 && placed->assets[0].image.ends_with(utf8));
    }
    const renderer::SceneDesc before = scene;
    // Not there, half a character of two, a file saved as Latin-1.
    for (const char* name : {"\xe7\x81\xab_none.tga", "\\uDC00.tga", "Bl\xe4tter.tga"})
    {
        error.clear();
        Write(folder / "effect.json",
              std::string(R"({"emitters": [{"rate": 1, "look": "image", "image": ")") + name + "\"}]}");
        EXPECT(!renderer::AddParticleFile(scene, folder / "effect.json", {}, &error) && !error.empty());
        EXPECT(Same(scene, before));
    }
    EXPECT(!renderer::LoadParticleFile(folder / u8"\u706b.json", &error) && !error.empty());
}

// A body is cut out of its picture: under the holes stands the colour of what is around them, not the black that files
// keep there, which the levels of detail would mix in.
TEST(ParticleFile_FillsTheColourUnderABodysCutout)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    const TestFolder files("particle_files_leaf");
    const std::filesystem::path& folder = files.path;
    std::string leaf(4 * 4 * 4, '\0'); // black and transparent, but its lower half
    for (size_t i = 0; i < 8; ++i)
    {
        leaf.replace(i * 4, 4, "\x10\x80\x20\xff");
    }
    WriteTga(folder / "leaf.tga", leaf);
    renderer::SceneDesc scene = Room();
    std::string error;
    EXPECT(renderer::PlaceParticles(scene, ParseOk(R"({"emitters": [{"rate": 1, "look": "mesh", "body": "plate",
        "bodyDensity": 0.1, "meshes": [{"quad": [0.05, 0.03], "image": "leaf.tga"}]}]})"),
                                    folder, {}, &error));
    EXPECT(!scene.textureSets.empty() && scene.materials.back().alphaCutoff > 0.0f);
    for (const u32 texel : scene.textureSets.empty() ? std::vector<u32>{} : scene.textureSets.back().color)
    {
        EXPECT(((texel >> 8) & 0xFFu) == 0x80u);
    }
}

// One half of a body the file's, the other the scene's, by its number.
TEST(ParticleFile_PlacesHalvesOfBodies)
{
    renderer::SceneDesc scene = Room();
    const u32 meshes = u32(scene.meshes.size());
    const u32 materials = u32(scene.materials.size());
    std::string error;
    EXPECT(renderer::PlaceParticles(scene, ParseOk(R"({"emitters": [{"rate": 1, "look": "mesh", "meshes": [
        {"box": [0.1, 0.1, 0.1], "material": 1}, {"mesh": 1, "color": [1, 0, 0]}, {"mesh": 1, "material": 1}]}]})"),
                                    {}, {}, &error));
    EXPECT(scene.meshes.size() == meshes + 1 && scene.materials.size() == materials + 1);
    const std::vector<renderer::ParticleMesh> worn = {
        {.mesh = meshes, .material = 1}, {.mesh = 1, .material = materials}, {.mesh = 1, .material = 1}};
    EXPECT(scene.particles.emitters.size() == 1 && scene.particles.emitters[0].meshes == worn);
}

TEST(ParticleFile_RunsInAScene)
{
    const ParticleFile file = ParseOk(R"({"emitters": [{"name": "dust", "rate": 100, "lifetime": 2, "warmUp": 1}]})");
    renderer::SceneDesc scene = Room();
    std::string error;
    EXPECT(renderer::PlaceParticles(scene, file, {}, {.position = {0.0f, 1.0f, 0.0f}, .scale = 0.5f}, &error));
    Headless headless({});
    headless.scene = std::make_unique<renderer::Scene>(*headless.device, std::move(scene));
    headless.scene->SetTimeStep(1.0f / 60.0f);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT(headless.Frame().validationErrors.empty());
    }
    EXPECT(headless.scene->GetParticleStats().capacity > 0);
}
