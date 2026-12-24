#pragma once

#include "air/core/Json.h"

struct lua_State;

namespace air::script
{

// A JSON value as a script's: null members are left out. `readOnly`: no table of it can be changed.
void PushJson(lua_State* lua, const json::Value& value, bool readOnly);
// The value at an index as JSON. Fails on what JSON cannot hold (functions, handles, tables with other keys than
// strings beside an array) and on tables that contain themselves.
json::Value ReadJson(lua_State* lua, int index);

} // namespace air::script
