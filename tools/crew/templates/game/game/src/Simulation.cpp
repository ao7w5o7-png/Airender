#include "Simulation.h"

#include <algorithm>
#include <type_traits>

namespace game
{

namespace
{

// A small generator of our own: the standard library's distributions differ between compilers.
double Random(air::u64& state)
{
    state += 0x9E3779B97F4A7C15ull;
    air::u64 z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return double((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
}

} // namespace

std::optional<Tuning> Tuning::Load(const air::json::Value& design, std::string& error)
{
    const auto read = [&](const char* group, const char* name, auto& out)
    {
        const air::json::Value* values = design.Find(group);
        const air::json::Value* value = values ? values->Find(name) : nullptr;
        if (!value || !value->IsNumber())
        {
            error = std::string(group) + "." + name + " is missing or not a number";
            return false;
        }
        out = static_cast<std::remove_reference_t<decltype(out)>>(value->AsNumber());
        return true;
    };
    Tuning tuning;
    if (!read("walker", "speed", tuning.walkSpeed) || !read("course", "length", tuning.goalDistance) ||
        !read("course", "timeLimit", tuning.timeLimit) || !read("course", "coins", tuning.coins))
    {
        return std::nullopt;
    }
    return tuning;
}

Simulation::Simulation(const Tuning& tuning, air::u64 seed) : mTuning(tuning)
{
    for (int i = 0; i < tuning.coins; ++i)
    {
        mCoins.push_back(Random(seed) * tuning.goalDistance);
    }
}

void Simulation::Step(const Input& input)
{
    ++mSteps;
    if (mWon || mLost)
    {
        return;
    }
    const double move = std::clamp(input.move, -1.0, 1.0) * mTuning.walkSpeed * kStepSeconds;
    mPosition = std::clamp(mPosition + move, 0.0, mTuning.goalDistance);
    mCollected += int(std::erase_if(mCoins, [&](double coin) { return coin <= mPosition; }));
    mWon = mPosition >= mTuning.goalDistance;
    mLost = !mWon && double(mSteps) * kStepSeconds >= mTuning.timeLimit;
}

std::vector<std::pair<std::string, double>> Simulation::Values() const
{
    return {{"time", double(mSteps) * kStepSeconds},
            {"position", mPosition},
            {"coins", double(mCollected)},
            {"won", mWon ? 1.0 : 0.0},
            {"lost", mLost ? 1.0 : 0.0}};
}

} // namespace game
