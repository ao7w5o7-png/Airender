#pragma once

// The modules of a program: files that run once, in the order they require one another, and what each returns.
//
// Hot reload. Reload() takes changed files, runs them and every module that leads to them again, and puts the new
// values in place of the old ones only when all of it worked: a mistake in the new code leaves the old running. So a
// module holds code and constants, never the state of a game, which would be lost: its value is read-only, and a file
// outside its first run cannot require anything. State lives where the program keeps it (Program.h).

#include "air/script/Source.h"
#include "air/script/Vm.h"

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace air::script
{

// Files read and compiled ahead, on any thread.
struct PreparedFile
{
    std::shared_ptr<const std::string> code; // bytecode, or the text of a data file; null: `error` says why
    std::string error;
};
using PreparedFiles = std::map<std::string, PreparedFile>;

struct ReloadResult
{
    bool ok = false;                  // false: the old modules stayed
    std::vector<std::string> changed; // the files
    std::vector<std::string> ran;     // the modules that ran again
    std::string error;
    double milliseconds = 0.0; // on the machine's thread
};

class Modules
{
public:
    // Both must outlive this. A machine has one Modules.
    Modules(Vm& vm, std::shared_ptr<const Source> scripts);
    ~Modules();
    Modules(const Modules&) = delete;
    Modules& operator=(const Modules&) = delete;

    // What a module returns ("main", "systems/weapons", "@design/rules.json"); it runs when it is first asked for.
    // Invalid: it failed, and the error has been reported.
    const Ref& Get(const std::string& name);
    // The files that have run, in the order they finished.
    std::vector<std::string> GetLoaded() const;
    bool IsLoading() const { return !mLoading.empty(); } // a module runs for the first time

    static PreparedFiles Prepare(const Source& source, const std::vector<std::string>& files);
    ReloadResult Reload(PreparedFiles files);

    // The file of the module that returns the function at an index of the stack, the first of several. Where none does
    // any more, that of the one that did. Empty when none ever did.
    std::string FileOf(lua_State* lua, int index) const;
    bool IsLoaded(const std::string& file) const { return mModules.contains(file); }
    // The code of the modules that run, compiled: other machines run the same from it, on other threads too.
    std::shared_ptr<const Source> Snapshot() const;

    // The machine's `require`.
    static int Require(lua_State* lua);

private:
    struct Module
    {
        std::string path; // for messages
        Ref value;
        u32 order = 0; // in which it finished
    };

    void PushValue(lua_State* lua, const std::string& file); // runs the module where it has not run; raises errors
    void Run(lua_State* lua, const std::string& file, Module& module);
    PreparedFile& Code(const std::string& file);

    Vm& mVm;
    std::shared_ptr<const Source> mSource;
    std::map<std::string, std::unique_ptr<Module>> mModules;
    std::map<std::string, std::set<std::string>> mRequires; // the files a file has required
    std::map<std::string, std::string> mFileOfPath;
    PreparedFiles mCode; // of every file loaded: modules that run again need no second compilation
    std::vector<std::string> mLoading;
    std::set<std::string> mRoots; // the files that Get was asked for: the others are there because a file requires them
    u32 mOrder = 0;
    Ref mFileOfFunction; // a table that keeps no function alive
    Ref mNone;
};

} // namespace air::script
