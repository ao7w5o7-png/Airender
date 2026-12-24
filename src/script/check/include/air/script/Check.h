#pragma once

// The static type checker of scripts (air_script_check, for tools): every script of a source and what it requires,
// against the definitions of an Api. `require` means what it means at run time (ResolveModule), a .json module is a
// table of exactly its content, and what the machine takes from the language is unknown here too.
//
//   const script::CheckResult result = script::CheckScripts(*script::OpenFolder("scripts"), api);
//
// Files are strict unless they say --!nonstrict or --!nocheck. Beside the type errors: the language's lints, fields
// that the type of a table does not have, writes to globals (read-only at run time), and state kept in a module's
// locals, which a hot reload loses.

#include "air/script/Api.h"
#include "air/script/Source.h"

#include <string>
#include <vector>

namespace air::script
{

struct Finding
{
    std::string file; // as Source::PathOf
    u32 line = 0;     // from 1
    u32 column = 0;   // from 1, in bytes
    std::string message;
    bool error = true; // else a warning

    bool operator==(const Finding&) const = default;
};

struct CheckResult
{
    std::vector<Finding> findings; // sorted by file, line, column
    u32 files = 0;                 // of the source: scripts and data

    bool Passed() const; // no error
};

// May be called from any thread; calls share nothing but the process-wide settings of the checker.
CheckResult CheckScripts(const Source& scripts, const Api& api);

} // namespace air::script
