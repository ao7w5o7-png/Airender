#pragma once

// Luau source to bytecode. Thread-safe: hot reload compiles on a background task.

#include <string>

namespace air::script
{

struct CompileSettings
{
    // Calls stay calls and locals keep their names, so that a trace shows both. Without it small functions are written
    // into their callers, as in a pack; a module that starts with --!optimize 2 is compiled so in any case.
    bool traceable = true;
};

struct Compiled
{
    std::string bytecode;
    std::string error; // "path:line: message"; empty: it compiled
};

// `chunkName` as Luau takes it: "@" and a path, or "=" and any text.
Compiled Compile(const std::string& chunkName, const std::string& source, const CompileSettings& settings);

} // namespace air::script
