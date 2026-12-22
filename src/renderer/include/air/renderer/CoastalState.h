#pragma once

#include <array>

namespace air::renderer
{
// Optional simulation time and weather inputs, applied only when SceneDesc::coast.enabled is positive.
// Ordinary ocean scenes publish no state.
struct CoastalState
{
    float time = -1;
    std::array<float, 4> air{};   // cloud, precipitation, wind, thunder
    std::array<float, 4> storm{}; // funnel, cyclone, flash, strike number

    void Publish(auto& board) const
    {
        if (time < 0)
            return;
        board.SetValue("coast.time", time);
        for (int i = 0; i < 4; ++i)
        {
            board.SetValue(kAir[i], air[i]);
            board.SetValue(kStorm[i], storm[i]);
        }
    }
    static CoastalState Read(const auto& board)
    {
        CoastalState state;
        state.time = float(board.GetValue("coast.time", -1));
        if (state.time >= 0)
            for (int i = 0; i < 4; ++i)
            {
                state.air[i] = float(board.GetValue(kAir[i]));
                state.storm[i] = float(board.GetValue(kStorm[i]));
            }
        return state;
    }

private:
    static constexpr const char* kAir[] = {"coast.cloud", "coast.rain", "coast.wind", "coast.thunder"};
    static constexpr const char* kStorm[] = {"coast.funnel", "coast.cyclone", "coast.flash", "coast.strike"};
};
} // namespace air::renderer
