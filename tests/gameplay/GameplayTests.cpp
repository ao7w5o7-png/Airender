// Sessions: scripts, physics, input, sounds and the stage moved on together, and what scripts call of the engine.

#include "Await.h"
#include "TestFolder.h"
#include "TestFramework.h"
#include "air/audio/Wav.h"
#include "air/core/TaskSystem.h"
#include "air/gameplay/Bind.h"
#include "air/gameplay/Session.h"
#include "air/script/Tests.h"

#include <cmath>
#include <filesystem>
#include <string>

using namespace air;
using gameplay::Actions;
using gameplay::Session;

namespace
{

bool Holds(const std::string& text, std::string_view part)
{
    if (text.find(part) == std::string::npos)
    {
        std::printf("  \"%s\" does not hold \"%s\"\n", text.c_str(), std::string(part).c_str());
        return false;
    }
    return true;
}

// A session from files in memory that keeps its errors.
struct Fixture
{
    explicit Fixture(std::map<std::string, std::string> files, gameplay::SessionDesc desc = {})
        : source(std::make_shared<script::MemorySource>(std::move(files))), session(Fill(std::move(desc)))
    {
    }
    gameplay::SessionDesc Fill(gameplay::SessionDesc desc)
    {
        desc.scripts = source;
        desc.onError = [this](const script::Error& error) { errors.push_back(error); };
        return desc;
    }
    void Run(int steps, const Actions& actions = {})
    {
        for (int i = 0; i < steps; ++i)
        {
            session.Step(actions);
        }
    }
    double Value(const std::string& name)
    {
        const std::map<std::string, double> values = session.GetValues();
        const auto value = values.find(name);
        return value == values.end() ? std::nan("") : value->second;
    }
    std::string LastError() const { return errors.empty() ? std::string() : errors.back().message; }

    std::vector<script::Error> errors;
    std::shared_ptr<script::MemorySource> source;
    Session session;
};

bool Near(double value, double expected, double tolerance)
{
    if (std::abs(value - expected) <= tolerance)
    {
        return true;
    }
    std::printf("  %g is not near %g\n", value, expected);
    return false;
}

// A ball that falls onto a sensor over a floor, a person who walks, a visual that follows the ball.
const std::map<std::string, std::string> kPlayground = {{"main.luau", R"(
        local Game = require("@air/game")
        return Game.define({
            controls = {
                move = { left = { "A" }, right = { "D" }, down = { "S" }, up = { "W" } },
                jump = { keys = { "Space" } },
            },
            scene = { models = { ball = { shape = "sphere", size = vector.one, count = 2 } } },
            systems = { require("./people"), require("./balls") },
            start = function(world)
                world:spawn({ body = air.physics.createBox(vector.create(40, 1, 40), {
                    position = vector.create(0, -0.5, 0), motion = "static" }) })
                world:spawn({ sensor = true, body = air.physics.createBox(vector.create(2, 1, 2), {
                    position = vector.create(5, 1, 0), motion = "static", sensor = true }) })
                world:spawn({ ball = true, body = air.physics.createSphere(0.5, { position = vector.create(5, 6, 0) }),
                    visual = air.scene.show("ball", vector.create(5, 6, 0)) })
                world:spawn({ person = true, jumps = 0, character = air.character.create({
                    position = vector.create(-5, 0, 0) }) })
            end,
            values = function(world)
                local person = world:query("person")[1]
                local ball = world:query("ball")[1]
                local at = air.character.position(person.character)
                return {
                    x = at.x, height = at.y, z = at.z, jumps = person.jumps,
                    ball = if ball then air.physics.position(ball.body).y else -1,
                    passed = world.state.balls.passed or 0,
                    left = world.state.balls.left or 0,
                }
            end,
        })
    )"},
                                                        {"people.luau", R"(
        return {
            name = "people",
            query = { "person" },
            step = function(_, _, people)
                local move = air.input.vector("move")
                for _, person in people do
                    local jump = air.input.wasPressed("jump")
                    person.jumps += if jump then 1 else 0
                    air.character.steer(person.character, vector.create(move.x, 0, -move.y), "walk", jump)
                end
            end,
        }
    )"},
                                                        {"balls.luau", R"(
        return {
            name = "balls",
            on = {
                touched = function(world, touch)
                    if touch.entity.sensor and touch.other and touch.other.ball then
                        world.state.balls.passed = (world.state.balls.passed or 0) + 1
                    end
                end,
                parted = function(world, touch)
                    world.state.balls.left = (world.state.balls.left or 0) + 1
                end,
            },
        }
    )"}};

// The actions of kPlayground: jump, move (sorted by name).
Actions Do(bool jump, float x, float y)
{
    return {{jump ? 1.0f : 0.0f, 0.0f}, {x, y}};
}

} // namespace

TEST(Gameplay_Session_MovesScriptsPhysicsAndInputTogether)
{
    Fixture test(kPlayground);
    EXPECT(test.session.Start());
    test.Run(45, Do(false, 1.0f, 0.0f));
    EXPECT(test.session.GetStepCount() == 45 && test.session.GetTime() == 0.75);
    EXPECT(Near(test.Value("x"), -5.0 + 0.75 * 1.4, 0.15)); // at walking pace
    EXPECT(Near(test.Value("z"), 0.0, 1e-3));
    EXPECT(Near(test.Value("ball"), 6.0 - 0.5 * 9.81 * 0.75 * 0.75, 0.1) && test.Value("passed") == 0.0);
    test.Run(75, Do(false, 0.0f, 1.0f));
    EXPECT(test.Value("z") < -1.0); // up is forward, along -z
    EXPECT(test.Value("passed") == 1.0);
    EXPECT(Near(test.Value("ball"), 0.5, 0.02)); // and lies on the floor
    EXPECT(test.errors.empty());
    if (!test.errors.empty())
    {
        std::printf("  %s\n%s\n", test.errors[0].message.c_str(), test.errors[0].trace.c_str());
    }
}

TEST(Gameplay_Session_TwoRunsAgreeInEveryBit)
{
    const auto run = [&](u32 workers, script::NativeCode native)
    {
        TaskSystem tasks(workers);
        Fixture test(kPlayground, {.native = native, .tasks = &tasks});
        EXPECT(test.session.Start());
        test.Run(100, Do(false, 1.0f, 0.5f));
        test.Run(20, Do(true, 0.0f, 1.0f));
        return test.session.GetHash();
    };
    const std::string hash = run(1, script::NativeCode::Off);
    EXPECT(hash.size() == 33);
    EXPECT(run(7, script::NativeCode::All) == hash);
    Fixture other(kPlayground);
    EXPECT(other.session.Start());
    other.Run(120, Do(false, 1.0f, 0.5f));
    EXPECT(other.session.GetHash() != hash);
}

TEST(Gameplay_Session_AdvancesInFixedStepsWhateverTheRate)
{
    const auto run = [&](double rate)
    {
        Fixture test(kPlayground);
        EXPECT(test.session.Start());
        while (test.session.GetStepCount() < 90)
        {
            test.session.Advance(1.0 / rate, Do(false, 1.0f, 0.0f));
        }
        EXPECT(test.errors.empty());
        return std::pair(test.session.GetHash(), test.session.GetStepCount());
    };
    const auto slow = run(30.0);
    const auto fast = run(240.0);
    EXPECT(slow.second == 90 && slow == fast);
    // A long stop is not caught up with.
    Fixture test(kPlayground);
    EXPECT(test.session.Start());
    test.session.Advance(10.0, Do(false, 0.0f, 0.0f));
    EXPECT(test.session.GetStepCount() == Session::kMostSteps);
}

TEST(Gameplay_Session_AShortTapIsHeldForAStep)
{
    Fixture test(kPlayground);
    EXPECT(test.session.Start());
    const double picture = 1.0 / 240.0; // four pictures a step
    test.session.Advance(picture, Do(true, 0.0f, 0.0f));
    test.session.Advance(picture, Do(false, 0.0f, 0.0f));
    test.session.Advance(picture, Do(false, 0.0f, 0.0f));
    test.session.Advance(picture * 1.5, Do(false, 0.0f, 0.0f));
    EXPECT(test.session.GetStepCount() == 1 && test.Value("jumps") == 1.0);
    // Held through two steps of one picture it is pressed once.
    test.session.Advance(Session::kStep, Do(false, 0.0f, 0.0f));
    test.session.Advance(2.0 * Session::kStep, Do(true, 0.0f, 0.0f));
    EXPECT(test.session.GetStepCount() == 4 && test.Value("jumps") == 2.0);
    test.Run(30, Do(true, 0.0f, 0.0f));
    EXPECT(test.Value("jumps") == 2.0);
}

TEST(Gameplay_Session_CapturesThingsBetweenTheSteps)
{
    Fixture test(kPlayground);
    EXPECT(test.session.Start());
    test.Run(30);
    const auto height = [&](double seconds)
    {
        test.session.Advance(seconds, Do(false, 0.0f, 0.0f));
        gameplay::Picture picture;
        test.session.Capture(picture);
        // One of the two that may look like a ball is shown.
        EXPECT(picture.things.size() == 2 && picture.things[0].scale == 1.0f && picture.things[1].scale == 0.0f);
        return picture.things[0].pose.position.y;
    };
    // From the step before the last to the last.
    const float before = height(0.0);
    const float half = height(0.5 * Session::kStep);
    EXPECT(Near(test.Value("ball"), before - 0.5 * 9.81 / 60.0, 0.005));
    EXPECT(Near(half, 0.5 * (before + test.Value("ball")), 1e-4));
    // Where the last step ended the next picture's way begins.
    const double last = test.Value("ball");
    EXPECT(Near(height(0.5 * Session::kStep), last, 1e-4) && test.session.GetStepCount() == 31);
}

TEST(Gameplay_Session_MovesItsCameraOrCuts)
{
    Fixture test({{"main.luau", R"(
        return {
            start = function()
                air.scene.setCamera(vector.create(0, 0, 0), vector.create(0, 0, -9))
                return { step = 0 }
            end,
            step = function(state)
                state.step += 1
                local x = state.step * 10
                air.scene.setCamera(vector.create(x, 0, 0), vector.create(x, 0, -9), nil, state.step == 3)
            end,
        }
    )"}});
    EXPECT(test.session.Start());
    gameplay::Picture picture;
    u32 cuts = 0;
    const auto advance = [&](double seconds)
    {
        test.session.Advance(seconds, {});
        cuts = picture.cameraCuts;
        test.session.Capture(picture);
        return picture.eye.x;
    };
    advance(0.0);
    EXPECT(Near(advance(1.5 * Session::kStep), 5.0, 1e-3)); // on its way from 0 to 10
    EXPECT(Near(advance(Session::kStep), 15.0, 1e-3) && picture.cameraCuts == cuts);
    EXPECT(Near(advance(Session::kStep), 30.0, 1e-3) && picture.cameraCuts == cuts + 1);
    EXPECT(Near(advance(Session::kStep), 35.0, 1e-3) && picture.cameraCuts == cuts);
    EXPECT(test.errors.empty());
}

// A picture tells what moved from what is somewhere else at once: a renderer gives the one motion and the other none.
TEST(Gameplay_Session_TellsWhatJumped)
{
    Fixture test({{"main.luau", R"(
        return {
            scene = { models = { thing = { shape = "box", count = 3 } } },
            start = function()
                local body = air.physics.createBox(vector.one, { position = vector.create(0, 9, 0) })
                local falls = air.scene.show("thing", vector.zero)
                air.scene.follow(falls, body)
                local moves = air.scene.show("thing", vector.zero)
                return { step = 0, body = body, moves = moves, goes = air.scene.show("thing", vector.zero) }
            end,
            step = function(state)
                state.step += 1
                air.scene.place(state.moves, vector.create(state.step, 0, 0), nil, state.step == 2)
                if state.step == 3 then
                    air.physics.setPose(state.body, vector.create(5, 9, 0))
                elseif state.step == 4 then
                    air.scene.hide(state.goes)
                    state.goes = air.scene.show("thing", vector.zero)
                end
            end,
        }
    )"}});
    EXPECT(test.session.Start());
    gameplay::Picture before, picture;
    test.Run(1);
    test.session.Capture(before);
    const int jumps[][3] = {{0, 1, 0}, {1, 0, 0}, {0, 0, 1}, {0, 0, 0}}; // in the steps 2 .. 5
    for (const auto& expected : jumps)
    {
        test.Run(1);
        test.session.Capture(picture);
        for (size_t i = 0; i < 3; ++i)
        {
            EXPECT(int(picture.things[i].jumps != before.things[i].jumps) == expected[i]);
        }
        std::swap(before, picture);
    }
    EXPECT(test.errors.empty());
}

// A thing on a body that jumped once: it jumps with the body, and not when it turns on it, lets go of it or loses it.
TEST(Gameplay_Stage_TellsNoJumpWhereAThingLetsGo)
{
    Fixture test({{"main.luau", R"(
        return {
            scene = { models = { thing = { shape = "sphere", count = 2 } } },
            start = function()
                local state = { step = 0, bodies = {}, things = {} }
                for i = 1, 2 do
                    state.bodies[i] = air.physics.createSphere(0.5, { position = vector.create(i * 5, 9, 0) })
                    air.physics.setPose(state.bodies[i], vector.create(i * 5, 19, 0)) -- before anything follows it
                    state.things[i] = air.scene.show("thing", vector.zero)
                    air.scene.follow(state.things[i], state.bodies[i])
                end
                return state
            end,
            step = function(state)
                state.step += 1
                if state.step == 2 then
                    air.physics.setPose(state.bodies[1], vector.create(5, 9, 0))
                elseif state.step == 3 then
                    air.scene.follow(state.things[1], state.bodies[1], nil, vector.create(0, 1, 0))
                elseif state.step == 4 then
                    air.scene.place(state.things[1], vector.create(5, 8, 0))
                    air.physics.destroy(state.bodies[2])
                end
            end,
        }
    )"}});
    EXPECT(test.session.Start());
    gameplay::Picture before, picture;
    test.session.Capture(before);
    for (int step = 1; step <= 5; ++step)
    {
        test.Run(1);
        test.session.Capture(picture);
        EXPECT((picture.things[0].jumps != before.things[0].jumps) == (step == 2));
        EXPECT(picture.things[1].jumps == before.things[1].jumps);
        std::swap(before, picture);
    }
    EXPECT(test.errors.empty());
}

TEST(Gameplay_Session_ReloadsUnderARunningGame)
{
    Fixture test(kPlayground);
    EXPECT(test.session.Start());
    test.Run(30, Do(false, 1.0f, 0.0f));
    const double x = test.Value("x");
    std::string people = kPlayground.at("people.luau");
    people.replace(people.find("\"walk\""), 6, "\"sprint\"");
    test.source->Set("people.luau", people);
    const script::ReloadResult result = test.session.GetProgram().Reload();
    EXPECT(result.ok);
    test.Run(60, Do(false, 1.0f, 0.0f));
    EXPECT(test.Value("x") > x + 4.0); // the same person, faster
    EXPECT(test.errors.empty());
}

TEST(Gameplay_Session_KeepsItsControlsUntilThePictureIsMade)
{
    const auto game = [](const std::string& controls)
    {
        return "return {controls = {" + controls +
               " jump = {keys = {'Space'}}}, start = function() return {n = 0, held = 0} end,\n"
               "step = function(state) state.n += 1 state.held += if air.input.isHeld('jump') then 1 else 0 end,\n"
               "values = function(state) return state end}";
    };
    Fixture test({{"main.luau", game("aim = {keys = {'A'}},")}}, {.watch = true});
    EXPECT(test.session.Start());
    test.source->Set("main.luau", game("")); // `jump` is now the first of the actions
    // As a program with a window does it: the devices are read for the controls there are.
    gameplay::Devices devices;
    devices.down.set(size_t(gameplay::Key::Space));
    Actions actions;
    const auto picture = [&]
    {
        gameplay::Evaluate(test.session.GetControls(), devices, actions);
        test.session.Advance(Session::kStep, actions);
    };
    airtest::Await([&] { return test.session.GetReload().has_value(); }, picture);
    EXPECT(test.session.GetReload() && test.session.GetReload()->ok && test.session.GetControls().size() == 1);
    picture();
    EXPECT(test.Value("n") > 1.0 && test.Value("held") == test.Value("n"));
    EXPECT(test.errors.empty());
}

TEST(Gameplay_Session_SaysThatItsWorldIsFull)
{
    const auto fill = [](const std::string& make)
    {
        Fixture test({{"main.luau", "return {start = function() while true do " + make + " end end}"}},
                     {.physics = {.maxBodies = 8}});
        EXPECT(!test.session.Start());
        return test.LastError();
    };
    EXPECT(Holds(fill("air.character.create()"), "air.character.create: the world is full: it holds 8 bodies"));
    EXPECT(Holds(fill("air.physics.createSphere(1)"), "air.physics.createSphere: the world is full: it holds 8"));
}

TEST(Gameplay_Sounds_TellTheMixerWhatEndsAndLetTheirBuffersGo)
{
    const TestFolder assets("air_gameplay_sounds");
    const std::vector<float> tone(audio::kSampleRate / 5, 0.5f); // 0.1 s, stereo
    EXPECT(audio::WriteWav(assets.path / "tone.wav", tone));
    physics::World world;
    audio::Mixer mixer;
    gameplay::Sounds sounds(assets.path, &mixer);
    // Tells the mixer, and has it play for a tenth of a second: how loud its end is.
    const auto listen = [&]
    {
        sounds.Update({}, physics::kForward);
        std::vector<float> stereo(audio::kSampleRate / 5);
        mixer.Render(stereo.data(), unsigned(stereo.size() / 2));
        return std::abs(stereo.back());
    };
    const std::optional<gameplay::VoiceId> loop = sounds.Play("tone.wav", {.loop = true}, world);
    EXPECT(loop && listen() > 0.05f && listen() > 0.05f);
    // Another sound takes the place of the loop and is over, both before the mixer hears of anything.
    sounds.Stop(*loop);
    const std::optional<gameplay::VoiceId> brief = sounds.Play("tone.wav", {}, world);
    EXPECT(brief.has_value());
    sounds.Stop(*brief);
    listen();
    EXPECT(sounds.GetPlayingCount() == 0 && listen() < 1e-3f); // but for the echo
    // What gave way is freed while the game goes on telling the mixer where the ear is.
    for (int i = 0; i < 20; ++i)
    {
        const std::optional<gameplay::VoiceId> voice = sounds.Play("tone.wav", {}, world);
        EXPECT(voice.has_value());
        listen();
        sounds.Stop(*voice);
        listen();
    }
    EXPECT(sounds.GetRetiredCount() <= 1);
}

TEST(Gameplay_Session_StartsAnew)
{
    Fixture test(kPlayground);
    EXPECT(test.session.Start());
    const std::string first = test.session.GetHash();
    test.Run(90, Do(false, 1.0f, 0.0f));
    EXPECT(test.session.GetHash() != first);
    EXPECT(test.session.Start());
    EXPECT(test.session.GetHash() == first && test.session.GetStepCount() == 0);
    test.session.Stop();
    EXPECT(!test.session.IsRunning() && test.session.GetValues().empty());
    EXPECT(test.errors.empty());
}

TEST(Gameplay_Session_RefusesWhatItCannotUse)
{
    const auto error = [](const std::string& main)
    {
        Fixture test({{"main.luau", main}});
        return test.session.Start() ? "nothing" : test.LastError();
    };
    EXPECT(Holds(error("return {controls = {jump = {keys = {'Spcae'}}}}"),
                 "controls.jump.keys[1]: expected Key (A, B, C"));
    EXPECT(Holds(error("return {controls = {look = {mouse = 1, keys = {'A'}}}}"), "controls.look: the mouse makes"));
    EXPECT(Holds(error("return {scene = {models = {a = {}}}}"), "scene.models.a: a model has either"));
    EXPECT(Holds(
        error("return {scene = {models = {a = {shape = 'box', count = 900000}, b = {shape = 'box', count = 100001}"
              "}}}"),
        "scene.models: 1000001 things at the same time, more than 1000000"));
    EXPECT(Holds(error("return {scene = {models = {a = {shape = 'box', colour = 1}}}}"),
                 "scene.models.a: Model has no field colour"));
    EXPECT(Holds(error("return {scene = {models = {a = {file = '../../a.gltf'}}}}"),
                 "scene.models.a: \"../../a.gltf\" is no path below the assets' folder"));
    EXPECT(Holds(error("return {scene = {level = 'C:/a.gltf'}}"), "scene.level: \"C:/a.gltf\" is no path below"));
    EXPECT(
        Holds(error("return {scene = {parameters = {['a.b'] = math.huge}}}"), "scene.parameters: a.b cannot be inf"));
    EXPECT(Holds(error("return {start = function() end}"), "main.luau: `start` returned nothing"));
    EXPECT(Holds(error("return {start = function() error('no') end}"), "main.luau:1: no"));
}

TEST(Gameplay_Library_PassesItsTests)
{
    const std::shared_ptr<const script::Source> scripts = script::OpenFolder(AIR_SOURCE_DIR "/tests/gameplay/library");
    EXPECT(scripts != nullptr);
    const TestFolder assets("air_gameplay_library");
    EXPECT(audio::WriteWav(assets.path / "tone.wav", std::vector<float>(audio::kSampleRate, 0.1f))); // 0.5 s, stereo
    const std::vector<script::TestResult> results =
        script::RunTests({.vm = {.api = &gameplay::GetApi()},
                          .scripts = scripts,
                          .prepare = gameplay::PrepareTests({.assets = assets.path})});
    EXPECT(results.size() > 30);
    for (const script::TestResult& result : results)
    {
        if (!result.ok)
        {
            std::printf("  %s: %s\n    %s\n%s\n", result.file.c_str(), result.name.c_str(),
                        result.error.message.c_str(), result.error.trace.c_str());
        }
        EXPECT(result.ok);
    }
}
