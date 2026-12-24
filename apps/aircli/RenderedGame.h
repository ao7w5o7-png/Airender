#pragma once

// A game made of scripts as the scene of `aircli render --scripts`: every frame moves it on by the command's step, with
// the input of a play or none.

#include "air/core/Json.h"
#include "air/gameplay/Play.h"
#include "air/stage/Player.h"

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace air::cli
{

// The command's own camera, which goes before the game's.
struct CommandCamera
{
    bool placed = false;        // it stands where the command has put it
    bool moves = false;         // it moves as the command says, from where the game first looks from
    std::optional<float> ev100; // its exposure under every sky that the game makes
};

struct GameOptions
{
    std::string scripts; // empty: the scene is no game
    std::map<std::string, std::filesystem::path> aliases;
    std::string assets;
    std::string play;
    double from = 0.0; // s of the game before the first frame
    CommandCamera camera;
    std::string fault; // of a value that cannot be read

    // True when `arg` was one of these options, whose value `next` takes.
    bool Parse(std::string_view arg, const std::function<std::string_view()>& next);
    // What is wrong with them, once all are read. Empty: nothing.
    std::string FindFault() const;
};

class RenderedGame
{
public:
    // Null and `error`: there are no such scripts, or the play cannot be read. The game leaves the renderer's
    // parameters alone that `sets` ("feature.parameter=value") names.
    static std::unique_ptr<RenderedGame> Open(const GameOptions& options, std::span<const std::string> sets,
                                              std::string& error);

    // The scene, then the game in it, up to GameOptions::from. Empty and false: the scripts failed, and the log says
    // why.
    std::optional<renderer::SceneDesc> Load() { return mPlayer.Load(); }
    bool Start();
    // Moves the game on and shows it. Every step has the play's input for it, however many a frame has. The first
    // one shows it as Start has left it.
    void Update(double seconds, const stage::View& view);

    const std::vector<script::Error>& GetErrors() const { return mPlayer.GetErrors(); }
    json::Value DescribeFrame() const; // as the last Update left it
    json::Value Describe();            // the whole run

private:
    // Milliseconds of a step.
    struct Cost
    {
        double sum = 0.0, worst = 0.0;
        u32 steps = 0;

        void Add(double ms);
        json::Value Describe() const;
    };

    RenderedGame(const GameOptions& options, const stage::PlayerDesc& desc, gameplay::PlayInput play);
    // Of the step that comes next.
    const gameplay::Actions& ReadActions(gameplay::Session& session);
    void Measure(const gameplay::SessionStats& stats);

    GameOptions mOptions;
    gameplay::PlayInput mPlay;
    gameplay::Actions mActions;
    bool mShown = false; // by an Update
    stage::Player mPlayer;
    Cost mScripts, mPhysics;
};

} // namespace air::cli
