#pragma once

// Plays: what a player does, and what must come of it, as data. A designer states an intent with one, a tester a fault,
// and both hold for every later change:
//
//   {
//     "about": "Walking straight ahead reaches the goal with time to spare.",
//     "seed": 1,
//     "seconds": 30,
//     "input": [ { "from": 0, "to": 30, "move": 1 }, { "from": 2, "to": 2.1, "jump": true } ],
//     "expect": [
//       { "by": 20, "value": "won", "min": 1 },
//       { "at": 30, "value": "coins", "min": 5 },
//       { "always": true, "value": "lost", "max": 0 }
//     ]
//   }
//
// In `input` every key but `from` and `to` is an action of the game's controls: a number (from left to right), true for
// a button that is held, or [x, y]. Of entries that overlap the later one counts. `expect` is about the numbers the
// game shows (`values` in main.luau). A test of what lies behind them is written in Luau (@air/play).

#include "air/core/Json.h"
#include "air/gameplay/Session.h"

namespace air::gameplay
{

// What the player does in a play, for a program that shows it.
struct PlayInput
{
    struct Span
    {
        double from = 0.0, to = 0.0; // s
        std::map<std::string, Axes> actions;
    };
    double seconds = 0.0; // how long the play lasts
    u32 seed = 1;         // SessionDesc::seed
    std::vector<Span> spans;

    // The actions of a step, the first is 1, in the order of the game's controls.
    void Fill(u64 step, const Input& input, Actions& actions) const;
};
// Empty and `error`: the play cannot be read.
std::optional<PlayInput> ReadPlayInput(const json::Value& play, std::string& error);

// Runs a play from its first step to its last, in a session of its own (`desc.seed` and `desc.onError` are the play's).
// The report holds `ok`, `failures` (a line each: expectations and errors of the scripts), `final` (every value at the
// end), `timeline` (every value once a second) and `hash` (of the state at the end). A play that cannot be read, or
// that says what nobody knows, fails with the reason.
json::Value RunPlay(const json::Value& play, const SessionDesc& desc);

} // namespace air::gameplay
