#pragma once

#include "air/core/Json.h"
#include "air/gameplay/Session.h"

namespace air::gameplay
{

// What single things cost, interpreted and as machine code: prints a line each, and returns them.
json::Value BenchMachine(const script::Api& api);
// Runs a game without input for this long in its own time, both ways: what its steps cost. Null: it does not start.
json::Value BenchGame(const SessionDesc& desc, double seconds);

} // namespace air::gameplay
