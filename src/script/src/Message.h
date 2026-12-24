#pragma once

// Data on its way from one machine to another, as bytes: nil, booleans, numbers, strings, vectors, buffers, handles and
// tables of these. A table arrives as a new one without a metatable; one that is in two places arrives twice.

#include <string>
#include <string_view>

struct lua_State;

namespace air::script
{

// Appends the value at an index. Fails on a function, a coroutine and a table inside itself.
void Encode(lua_State* lua, int index, std::string& out);
// Takes one value from the front and pushes it.
void Decode(lua_State* lua, std::string_view& in);

} // namespace air::script
