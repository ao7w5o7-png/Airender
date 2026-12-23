#pragma once

// Plays: scripted input and what must come of it, as data (tests/plays/*.json, described in docs/qa/README.md).
// They are the tests a designer or a tester writes without touching C++.

#include "Simulation.h"

namespace game
{

// Runs a play from its first step to its last. The report holds `ok`, `failures` (a line each), `final` (every value
// at the end) and `timeline` (every value once a second). A play that cannot be read fails with the reason.
air::json::Value RunPlay(const air::json::Value& play, const Tuning& tuning);

} // namespace game
