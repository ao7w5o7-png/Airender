#pragma once

// air_physics: the rigid-body world and the dynamics of vehicles, hulls and wings built on it.

namespace air::physics
{

// The simulation's fixed step. Rendering interpolates between steps; dynamics that need a shorter one
// (tyres) sub-step inside it.
inline constexpr float kStepSeconds = 1.0f / 60.0f;

// The library's version, raised when a change alters simulation results (replays recorded before it no
// longer match).
int Version();

} // namespace air::physics
