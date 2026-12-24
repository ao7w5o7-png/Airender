#pragma once

// The command line around a game's scripts, `aircli script ...`. A game whose scripts call functions of its own hands
// its Api to this in a program of a few lines, and has the same commands.

#include "air/gameplay/Session.h"

#include <filesystem>
#include <functional>
#include <span>
#include <string_view>

namespace air::gameplay
{

// A line or two for each command, as `aircli script`'s.
inline constexpr std::string_view kToolUsage =
    "  aircli script check DIR [--json FILE]        (type errors and lints of the scripts in DIR)\n"
    "  aircli script test DIR [FILTER]              (runs the *.test.luau files; FILTER: a part of \"file: name\")\n"
    "  aircli script play DIR PLAY... [--report FILE]\n"
    "                                               (runs plays: input and what must come of it, a file or a folder)\n"
    "  aircli script bench [DIR] [--seconds N] [--report FILE]\n"
    "                                               (what the game's steps cost; without DIR: the machine's figures)\n"
    "  aircli script types --out FOLDER             (for code editors: the engine's definitions, air.d.luau, and its\n"
    "                                               library, air/, which .luaurc names as the alias \"air\")\n"
    "  aircli script pack DIR --out FILE            (compiles checked scripts into one file)\n"
    "    with DIR: --alias NAME=FOLDER (in place of the one in .luaurc); test, play and bench: --assets FOLDER\n"
    "    (sounds and models)\n";

// Makes what loads the games' levels (SessionDesc::level), whose files are found in the folder of --assets.
using LevelLoaderMaker = std::function<LevelLoader(const std::filesystem::path& assets)>;

// The arguments after `aircli script`. 0: success; 1: what was looked at failed; 2: arguments nobody understands, or
// nothing there to read.
int RunTool(std::span<const std::string_view> args, const script::Api& api = GetApi(),
            const LevelLoaderMaker& levels = {});

} // namespace air::gameplay
