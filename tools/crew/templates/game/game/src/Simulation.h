#pragma once

// The game's rules, and nothing else: no window, no clock, no files. A step depends on the state, the tuning and the
// input alone, so that a play runs again exactly, headless and faster than real time. The first game here is a
// placeholder (a walker collects coins on the way to a goal): replace its rules and keep the shape.

#include "air/core/Json.h"
#include "air/core/Types.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace game
{

inline constexpr double kStepSeconds = 1.0 / 60.0;

// What a designer tunes: design/rules.json, whose schema gives the ranges.
struct Tuning
{
    double walkSpeed = 0.0;    // m/s
    double goalDistance = 0.0; // m
    double timeLimit = 0.0;    // s
    int coins = 0;             // on the way, placed by the play's seed

    // Reads the design data. On a missing or wrong number: nullopt, and `error` names it.
    static std::optional<Tuning> Load(const air::json::Value& design, std::string& error);
};

// What a player does in one step. A gamepad, a play script and an agent all fill in this.
struct Input
{
    double move = 0.0; // -1 back to 1 forward
};

class Simulation
{
public:
    Simulation(const Tuning& tuning, air::u64 seed);

    void Step(const Input& input);

    // Everything a test, a report or an agent can see, by name. Flags are 0 or 1. A new number of the state is
    // added here once, and plays can ask for it.
    std::vector<std::pair<std::string, double>> Values() const;

private:
    Tuning mTuning;
    std::vector<double> mCoins; // where those not collected yet lie, in m
    air::u64 mSteps = 0;
    double mPosition = 0.0;
    int mCollected = 0;
    bool mWon = false;
    bool mLost = false;
};

} // namespace game
