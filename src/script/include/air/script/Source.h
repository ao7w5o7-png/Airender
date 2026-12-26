#pragma once

// Where scripts come from: a folder while a game is made, one packed file when it ships.
//
// A module is a file with one name everywhere: its path below the scripts' folder with forward slashes
// ("systems/weapons.luau"), or an alias and a path ("@air/world.luau", "@design/rules.json"). A `.luaurc` file in the
// scripts' folder names the aliases, for the engine as for code editors:
//
//   { "languageMode": "strict", "aliases": { "design": "../design" } }
//
// "@air" is the library the engine's modules bring along (Api::AddLibrary), which every program finds.
//
// `require` takes a path from the requiring file ("./weapons", "../items/list") or from an alias ("@air/world"),
// without the ending of a script. A .json file, named with its ending, is a read-only table.

#include "air/core/Types.h"

#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace air::script
{

struct SourceFile
{
    std::string name;
    u64 stamp = 0; // another number once the file changed

    bool operator==(const SourceFile&) const = default;
};

// Its functions may be called from any thread.
class Source
{
public:
    virtual ~Source() = default;
    virtual std::vector<SourceFile> List() const = 0; // the scripts and data files, sorted by name
    virtual std::optional<std::string> Read(const std::string& name) const = 0;
    // The file as a person finds it, for messages.
    virtual std::string PathOf(const std::string& name) const { return name; }
    // Read gives compiled scripts.
    virtual bool IsCompiled() const { return false; }
};

// Null and an error in the log when the folder or its .luaurc cannot be read. `aliases` go before those of the file:
// the same scripts with other data.
std::shared_ptr<const Source> OpenFolder(const std::filesystem::path& folder,
                                         const std::map<std::string, std::filesystem::path>& aliases = {});

// Files in memory, for tests and tools. They may be changed at any time: a program that watches its files lists and
// reads them on another thread.
class MemorySource final : public Source
{
public:
    explicit MemorySource(std::map<std::string, std::string> files = {});
    void Set(const std::string& name, std::string text);
    void Remove(const std::string& name);

    std::vector<SourceFile> List() const override;
    std::optional<std::string> Read(const std::string& name) const override;

private:
    struct File
    {
        std::string text;
        u64 stamp = 0;
    };
    mutable std::mutex mMutex; // guards both below
    std::map<std::string, File> mFiles;
    u64 mStamps = 0;
};
// Compiles every script of a source but its tests (Tests.h) into one file, which OpenPack reads. Empty: written; else
// the errors, a line each.
std::string WritePack(const Source& source, const std::filesystem::path& file);
std::shared_ptr<const Source> OpenPack(const std::filesystem::path& file);

// Whether a path that a script names stays below the folder it is meant in, on every system: no "..", no drive, no
// backslash, nothing empty.
bool IsInside(std::string_view path);

// The file that `require(request)` means in the file `from`. Empty: it cannot name one, and `error` says why.
std::string ResolveModule(std::string_view from, std::string_view request, std::string& error);

} // namespace air::script
