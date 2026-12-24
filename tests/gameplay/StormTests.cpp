// Nothing a script does may bring the engine down: everything scripts can call, called at random (storm/storm.luau).
// AIR_STORM_SEEDS=100-160 goes through other calls than the tests do every time.

#include "TestFolder.h"
#include "TestFramework.h"
#include "air/audio/Wav.h"
#include "air/core/Json.h"
#include "air/gameplay/Session.h"
#include "air/script/Tests.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>

using namespace air;

namespace
{

std::shared_ptr<const script::Source> Storm()
{
    const std::shared_ptr<const script::Source> folder =
        script::OpenFolder(std::filesystem::path(AIR_SOURCE_DIR) / "tests/gameplay/storm");
    std::map<std::string, std::string> files;
    for (const script::SourceFile& file : folder->List())
    {
        files[file.name] = folder->Read(file.name).value_or("");
    }
    json::Value definitions;
    definitions["text"] = gameplay::GetApi().WriteDefinitions();
    files["definitions.json"] = definitions.Dump();
    return std::make_shared<script::MemorySource>(std::move(files));
}

bool IsFinite(physics::Vec3 v)
{
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

} // namespace

TEST(Gameplay_Storm_ASessionLivesThroughAnyCalls)
{
    const TestFolder assets("air_gameplay_storm");
    EXPECT(audio::WriteWav(assets.path / "tone.wav", std::vector<float>(audio::kSampleRate / 5, 0.5f)));
    u32 first = 1, last = 3;
    if (const char* seeds = std::getenv("AIR_STORM_SEEDS"); seeds != nullptr)
    {
        EXPECT(std::sscanf(seeds, "%u-%u", &first, &last) == 2);
    }
    std::map<std::string, double> worked;
    for (u32 seed = first; seed <= last; ++seed)
    {
        audio::Mixer mixer;
        std::vector<script::Error> errors;
        gameplay::Session session({.scripts = Storm(),
                                   .assets = assets.path,
                                   .seed = seed,
                                   .physics = {.maxBodies = 96},
                                   .mixer = &mixer,
                                   .onError = [&](const script::Error& error) { errors.push_back(error); }});
        EXPECT(session.Start());
        gameplay::Picture picture;
        std::vector<float> stereo(audio::kSampleRate / 30);
        for (int i = 0; i < 200; ++i)
        {
            session.Advance(gameplay::Session::kStep, {});
            session.Capture(picture);
            mixer.Render(stereo.data(), unsigned(stereo.size() / 2));
            for (const gameplay::Picture::Thing& thing : picture.things)
            {
                EXPECT(IsFinite(thing.pose.position) && std::isfinite(thing.scale));
            }
            for (const float sample : stereo)
            {
                EXPECT(std::isfinite(sample));
            }
        }
        for (const auto& [name, count] : session.GetValues())
        {
            worked[name] += count;
        }
        for (const script::Error& error : errors)
        {
            std::printf("  seed %u: %s\n%s\n", seed, error.message.c_str(), error.trace.c_str());
        }
        EXPECT(errors.empty());
    }
    // A function that refuses whatever the storm hands it is not tested: storm.luau has to learn what it wants.
    // `air.testing` is for tests, and refuses every call here.
    EXPECT(worked.size() > 80);
    for (const auto& [name, count] : worked)
    {
        if ((count > 0.0) == name.starts_with("testing."))
        {
            std::printf("  %s: %g calls worked\n", name.c_str(), count);
            EXPECT(false);
        }
    }
}

TEST(Gameplay_Storm_ATestsWorldLivesThroughAnyCalls)
{
    const TestFolder assets("air_gameplay_storm_test");
    EXPECT(audio::WriteWav(assets.path / "tone.wav", std::vector<float>(audio::kSampleRate / 5, 0.5f)));
    const std::vector<script::TestResult> results =
        script::RunTests({.vm = {.api = &gameplay::GetApi()},
                          .scripts = Storm(),
                          .prepare = gameplay::PrepareTests({.assets = assets.path, .physics = {.maxBodies = 96}})});
    EXPECT(results.size() == 1);
    for (const script::TestResult& result : results)
    {
        if (!result.ok)
        {
            std::printf("  %s\n%s\n", result.error.message.c_str(), result.error.trace.c_str());
        }
        EXPECT(result.ok);
    }
}
