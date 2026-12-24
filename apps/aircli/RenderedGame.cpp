#include "RenderedGame.h"

#include "air/scenes/Scenes.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <utility>

namespace air::cli
{

namespace
{

constexpr double kLongestCall = 30.0; // s: an endless loop ends as an error

std::optional<gameplay::PlayInput> ReadPlay(const std::string& path, std::string& error)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        error = std::format("--play {}: cannot be read", path);
        return std::nullopt;
    }
    const std::string text{std::istreambuf_iterator<char>(file), {}};
    const std::optional<json::Value> json = json::Parse(text, &error);
    std::optional<gameplay::PlayInput> play = json ? gameplay::ReadPlayInput(*json, error) : std::nullopt;
    if (!play)
    {
        error = std::format("--play {}: {}", path, error);
    }
    return play;
}

} // namespace

bool GameOptions::Parse(std::string_view arg, const std::function<std::string_view()>& next)
{
    if (arg == "--scripts")
    {
        scripts = next();
    }
    else if (arg == "--assets")
    {
        assets = next();
    }
    else if (arg == "--alias")
    {
        const std::string alias(next());
        const size_t split = std::min(alias.find('='), alias.size());
        const std::string folder = alias.substr(std::min(split + 1, alias.size()));
        fault = split == 0 || folder.empty() ? std::format("--alias {}: NAME=FOLDER is wanted", alias) : fault;
        aliases[alias.substr(0, split)] = folder;
    }
    else if (arg == "--play")
    {
        play = next();
    }
    else if (arg == "--play-from")
    {
        const std::string_view text = next();
        const auto [read, code] = std::from_chars(text.data(), text.data() + text.size(), from);
        fault = code != std::errc() || read != text.data() + text.size() || !std::isfinite(from) || from < 0.0
                    ? std::format("--play-from {}: a number of seconds is wanted", text)
                    : fault;
    }
    else
    {
        return false;
    }
    return true;
}

std::string GameOptions::FindFault() const
{
    const bool given = !aliases.empty() || !assets.empty() || !play.empty() || from > 0.0;
    return !fault.empty()             ? fault
           : scripts.empty() && given ? "--alias, --assets, --play and --play-from are for the game of --scripts DIR"
                                      : "";
}

std::unique_ptr<RenderedGame> RenderedGame::Open(const GameOptions& options, std::span<const std::string> sets,
                                                 std::string& error)
{
    std::optional<gameplay::PlayInput> play;
    if (!options.play.empty())
    {
        play = ReadPlay(options.play, error);
        if (!play)
        {
            return nullptr;
        }
    }
    stage::PlayerDesc desc;
    desc.session.scripts = script::OpenFolder(options.scripts, options.aliases);
    if (!desc.session.scripts)
    {
        error = std::format("--scripts {}: no such folder", options.scripts);
        return nullptr;
    }
    desc.session.assets = options.assets;
    desc.session.callLimit = kLongestCall;
    desc.scene.makeLevel = scenes::MakeScene;
    desc.beside = false;
    for (const std::string& set : sets)
    {
        desc.kept.insert(set.substr(0, set.find('=')));
    }
    if (play)
    {
        desc.session.seed = play->seed;
    }
    return std::unique_ptr<RenderedGame>(
        new RenderedGame(options, desc, play ? std::move(*play) : gameplay::PlayInput{}));
}

RenderedGame::RenderedGame(const GameOptions& options, const stage::PlayerDesc& desc, gameplay::PlayInput play)
    : mOptions(options), mPlay(std::move(play)), mPlayer(desc)
{
}

bool RenderedGame::Start()
{
    const bool started = mPlayer.Start();
    gameplay::Session& session = mPlayer.Wait();
    while (session.IsRunning() && session.GetTime() + gameplay::Session::kStep / 2.0 < mOptions.from)
    {
        session.Step(ReadActions(session));
    }
    return started;
}

const gameplay::Actions& RenderedGame::ReadActions(gameplay::Session& session)
{
    mPlay.Fill(session.GetStepCount() + 1, session.GetServices().GetInput(), mActions);
    return mActions;
}

void RenderedGame::Update(double seconds, const stage::View& view)
{
    constexpr double kStep = gameplay::Session::kStep;
    static const gameplay::Actions kNone;
    gameplay::Session& session = mPlayer.Wait();
    const auto actions = [&](double time) -> const gameplay::Actions&
    { return session.IsStepDue(time) ? ReadActions(session) : kNone; };
    for (; seconds > kStep * 1.001; seconds -= kStep)
    {
        session.Advance(kStep, actions(kStep));
        Measure(session.GetStats());
    }
    const CommandCamera& given = mOptions.camera;
    const bool free = view.cameraFree || given.placed || (given.moves && std::exchange(mShown, true));
    mPlayer.Update(seconds, actions(seconds), {view.scene, view.camera, view.runner, free});
    view.camera.ev100 = given.ev100.value_or(view.camera.ev100);
    Measure(mPlayer.GetStats());
}

void RenderedGame::Measure(const gameplay::SessionStats& stats)
{
    if (stats.steps > 0)
    {
        mScripts.Add(stats.scriptMs);
        mPhysics.Add(stats.physicsMs);
    }
}

void RenderedGame::Cost::Add(double ms)
{
    sum += ms;
    worst = std::max(worst, ms);
    ++steps;
}

json::Value RenderedGame::Cost::Describe() const
{
    json::Value cost;
    cost["mean"] = steps ? sum / steps : 0.0;
    cost["worst"] = worst;
    return cost;
}

json::Value RenderedGame::DescribeFrame() const
{
    json::Value frame;
    frame["time"] = mPlayer.GetTime();
    frame["scriptMs"] = mPlayer.GetStats().scriptMs;
    frame["physicsMs"] = mPlayer.GetStats().physicsMs;
    frame["values"] = json::Value::MakeObject();
    for (const auto& [name, value] : mPlayer.GetValues())
    {
        frame["values"][name] = value;
    }
    return frame;
}

json::Value RenderedGame::Describe()
{
    json::Value game = DescribeFrame();
    game["scripts"] = mOptions.scripts;
    game["play"] = mOptions.play;
    game["from"] = mOptions.from;
    game["scriptMs"] = mScripts.Describe();
    game["physicsMs"] = mPhysics.Describe();
    game["labels"] = json::Value::MakeObject();
    for (const auto& [name, label] : mPlayer.GetLabels())
    {
        game["labels"][name] = label.text;
    }
    game["errors"] = json::Value::MakeArray();
    for (const script::Error& error : mPlayer.GetErrors())
    {
        json::Value entry;
        entry["message"] = error.message;
        entry["trace"] = error.trace;
        game["errors"].Push(std::move(entry));
    }
    game["hash"] = mPlayer.Wait().GetHash();
    return game;
}

} // namespace air::cli
