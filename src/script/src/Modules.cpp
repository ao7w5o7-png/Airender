#include "air/script/Modules.h"

#include "Compile.h"
#include "PushJson.h"
#include "VmImpl.h"

#include "air/core/Profiler.h"

#include <algorithm>
#include <chrono>
#include <set>

namespace air::script
{

namespace
{

bool IsScript(const std::string& file)
{
    return file.ends_with(".luau");
}

constexpr std::string_view kMissing = " does not exist";

// The code a program runs, as a source for other machines.
class SnapshotSource final : public Source
{
public:
    struct File
    {
        std::shared_ptr<const std::string> code;
        std::string path;
    };

    explicit SnapshotSource(std::map<std::string, File> files) : mFiles(std::move(files)) {}

    std::vector<SourceFile> List() const override
    {
        std::vector<SourceFile> files;
        files.reserve(mFiles.size());
        for (const auto& [name, file] : mFiles)
        {
            files.push_back({name, 0});
        }
        return files;
    }
    std::optional<std::string> Read(const std::string& name) const override
    {
        const auto file = mFiles.find(name);
        return file == mFiles.end() ? std::nullopt : std::optional(*file->second.code);
    }
    std::string PathOf(const std::string& name) const override
    {
        const auto file = mFiles.find(name);
        return file == mFiles.end() ? name : file->second.path;
    }
    bool IsCompiled() const override { return true; }

private:
    std::map<std::string, File> mFiles;
};

std::string PathOf(const Source& scripts, const std::string& file)
{
    return file.starts_with("@air/") ? file : scripts.PathOf(file);
}

// `library`: where it is not among the scripts, or null.
PreparedFile PrepareFile(const Source& scripts, const Source* library, const std::string& file)
{
    std::optional<std::string> text = scripts.Read(file);
    bool compiled = scripts.IsCompiled();
    if (!text && library)
    {
        text = library->Read(file);
        compiled = false;
    }
    if (!text)
    {
        return {nullptr, PathOf(scripts, file) + std::string(kMissing)};
    }
    if (IsScript(file) && !compiled)
    {
        Compiled result = Compile("@" + PathOf(scripts, file), *text, {});
        if (!result.error.empty())
        {
            return {nullptr, std::move(result.error)};
        }
        text = std::move(result.bytecode);
    }
    return {std::make_shared<const std::string>(std::move(*text)), {}};
}

// Ends a call with a message that already says where it comes from.
[[noreturn]] void Raise(lua_State* lua, const std::string& message)
{
    lua_pushlstring(lua, message.data(), message.size());
    lua_error(lua);
}

} // namespace

Modules::Modules(Vm& vm, std::shared_ptr<const Source> scripts) : mVm(vm), mSource(std::move(scripts))
{
    mVm.Provide<Modules>(this);
    lua_State* lua = mVm.GetState();
    lua_checkstack(lua, LUA_MINSTACK);
    lua_newtable(lua);
    lua_createtable(lua, 0, 1);
    lua_pushstring(lua, "k");
    lua_setfield(lua, -2, "__mode");
    lua_setmetatable(lua, -2);
    mFileOfFunction = mVm.TakeTop(lua);
}

Modules::~Modules()
{
    mVm.Provide<Modules>(nullptr);
}

PreparedFiles Modules::Prepare(const Source& source, const std::vector<std::string>& files)
{
    PreparedFiles prepared;
    for (const std::string& file : files)
    {
        prepared[file] = PrepareFile(source, nullptr, file);
    }
    return prepared;
}

PreparedFile& Modules::Code(const std::string& file)
{
    const auto known = mCode.find(file);
    if (known != mCode.end())
    {
        return known->second;
    }
    const Api* api = mVm.GetDesc().api;
    return mCode[file] = PrepareFile(*mSource, api ? &api->GetLibrary() : nullptr, file);
}

const Ref& Modules::Get(const std::string& name)
{
    const std::string file = name.ends_with(".json") ? name : name + ".luau";
    mRoots.insert(file);
    if (const auto module = mModules.find(file); module != mModules.end() && module->second->value.IsValid())
    {
        return module->second->value;
    }
    // Under the handler and the limits of a call.
    const auto run = [](lua_State* lua)
    {
        const std::string* wanted = static_cast<const std::string*>(lua_tolightuserdata(lua, 1));
        Vm::Of(lua).Find<Modules>()->PushValue(lua, *wanted);
        return 0;
    };
    lua_State* lua = mVm.GetState();
    lua_checkstack(lua, LUA_MINSTACK);
    lua_pushcfunction(lua, run, "load");
    lua_pushlightuserdata(lua, const_cast<std::string*>(&file));
    if (!mVm.GetImpl().Call(lua, 1, 0))
    {
        mVm.Report(mVm.GetImpl().pending);
        return mNone;
    }
    return mModules[file]->value;
}

std::string Modules::FileOf(lua_State* lua, int index) const
{
    index = lua_absindex(lua, index);
    lua_checkstack(lua, LUA_MINSTACK);
    mVm.Push(lua, mFileOfFunction);
    lua_pushvalue(lua, index);
    lua_rawget(lua, -2);
    size_t length = 0;
    const char* text = lua_isstring(lua, -1) ? lua_tolstring(lua, -1, &length) : "";
    std::string file(text, length);
    lua_pop(lua, 2);
    const auto returnsIt = [&](const Module& module)
    {
        mVm.Push(lua, module.value);
        const bool same = lua_rawequal(lua, -1, index);
        lua_pop(lua, 1);
        return same;
    };
    const auto noted = mModules.find(file);
    if (file.empty() || (noted != mModules.end() && returnsIt(*noted->second)))
    {
        return file;
    }
    // The module has run again since, or is gone. Another one may still hand the same function on.
    u32 first = ~0u;
    for (const auto& [name, module] : mModules)
    {
        if (module->order < first && returnsIt(*module))
        {
            first = module->order;
            file = name;
        }
    }
    return file;
}

std::shared_ptr<const Source> Modules::Snapshot() const
{
    std::map<std::string, SnapshotSource::File> files;
    for (const auto& [file, module] : mModules)
    {
        files[file] = {mCode.at(file).code, module->path};
    }
    return std::make_shared<SnapshotSource>(std::move(files));
}

std::vector<std::string> Modules::GetLoaded() const
{
    std::vector<std::string> files;
    files.reserve(mModules.size());
    for (const auto& [file, module] : mModules)
    {
        files.push_back(file);
    }
    std::sort(files.begin(), files.end(), [&](const std::string& a, const std::string& b)
              { return mModules.at(a)->order < mModules.at(b)->order; });
    return files;
}

void Modules::PushValue(lua_State* lua, const std::string& file)
{
    if (const auto module = mModules.find(file); module != mModules.end())
    {
        return mVm.Push(lua, module->second->value);
    }
    if (std::find(mLoading.begin(), mLoading.end(), file) != mLoading.end())
    {
        std::string circle;
        for (auto it = std::find(mLoading.begin(), mLoading.end(), file); it != mLoading.end(); ++it)
        {
            circle += *it + " -> ";
        }
        Raise(lua, "modules require each other in a circle: " + circle + file);
    }
    auto module = std::make_unique<Module>();
    module->path = PathOf(*mSource, file);
    mFileOfPath["@" + module->path] = file;
    {
        // An error passes here, to a script that catches it or to Get.
        struct Loading
        {
            Loading(std::vector<std::string>& files, const std::string& file) : loading(files)
            {
                files.push_back(file);
            }
            ~Loading() { loading.pop_back(); }
            std::vector<std::string>& loading;
        } const loading(mLoading, file);
        Run(lua, file, *module);
    }
    if (lua_isfunction(lua, -1) && FileOf(lua, -1).empty()) // else the module hands on what another one returns
    {
        mVm.Push(lua, mFileOfFunction);
        lua_pushvalue(lua, -2);
        lua_pushlstring(lua, file.data(), file.size());
        lua_rawset(lua, -3);
        lua_pop(lua, 1);
    }
    lua_pushvalue(lua, -1);
    module->value = mVm.TakeTop(lua);
    module->order = ++mOrder;
    mModules[file] = std::move(module);
}

void Modules::Run(lua_State* lua, const std::string& file, Module& module)
{
    const PreparedFile& code = Code(file);
    if (!code.code)
    {
        const std::string error = code.error;
        mCode.erase(file); // read again when it is asked for again
        Raise(lua, error);
    }
    lua_checkstack(lua, LUA_MINSTACK);
    if (!IsScript(file))
    {
        std::string error;
        const std::optional<json::Value> data = json::Parse(*code.code, &error);
        if (!data)
        {
            Raise(lua, module.path + ": " + error);
        }
        PushJson(lua, *data, true);
        return;
    }
    if (!mVm.GetImpl().Load(lua, "@" + module.path, *code.code))
    {
        lua_error(lua); // the message is on top
    }
    lua_call(lua, 0, 1);
    if (lua_isnil(lua, -1))
    {
        Raise(lua, module.path + " returns nothing: a module ends with `return` and its value");
    }
    if (lua_istable(lua, -1))
    {
        lua_setreadonly(lua, -1, true);
    }
}

int Modules::Require(lua_State* lua)
{
    Modules* modules = Vm::Of(lua).Find<Modules>();
    size_t length = 0;
    const char* request = luaL_checklstring(lua, 1, &length);
    lua_Debug caller{};
    if (!modules || !lua_getinfo(lua, 1, "s", &caller))
    {
        luaL_error(lua, "require: this machine has no modules");
    }
    const auto from = modules->mFileOfPath.find(caller.source);
    if (from == modules->mFileOfPath.end() || modules->mLoading.empty() || modules->mLoading.back() != from->second)
    {
        luaL_error(lua, "require belongs at the top of a module, where it runs once while the module loads");
    }
    std::string error;
    const std::string file = ResolveModule(from->second, {request, length}, error);
    if (file.empty())
    {
        luaL_error(lua, "require: %s", error.c_str());
    }
    if (const PreparedFile& code = modules->Code(file); !code.code && code.error.ends_with(kMissing))
    {
        lua_pushlstring(lua, code.error.data(), code.error.size());
        modules->mCode.erase(file); // looked for again when it is asked for again
        luaL_error(lua, "require: %s", lua_tostring(lua, -1));
    }
    modules->PushValue(lua, file);
    // The module of the caller is still being made: its requirements are kept beside it until it is done.
    modules->mRequires[from->second].insert(file);
    return 1;
}

ReloadResult Modules::Reload(PreparedFiles files)
{
    AIR_PROFILE_SCOPE("Script.Reload");
    const auto start = std::chrono::steady_clock::now();
    ReloadResult result;
    std::set<std::string> affected;
    for (const auto& [file, code] : files)
    {
        result.changed.push_back(file);
        if (mModules.contains(file))
        {
            affected.insert(file);
        }
    }
    for (bool grew = true; grew;)
    {
        grew = false;
        for (const auto& [file, required] : mRequires)
        {
            if (!affected.contains(file) && std::any_of(required.begin(), required.end(), [&](const std::string& other)
                                                        { return affected.contains(other); }))
            {
                affected.insert(file);
                grew = true;
            }
        }
    }

    // The old state, whole: what comes back when the new code fails.
    PreparedFiles oldCode;
    std::map<std::string, std::unique_ptr<Module>> old;
    const std::map<std::string, std::set<std::string>> oldRequires = mRequires;
    std::set<std::string> kept;
    for (auto& [file, code] : files)
    {
        if (const auto known = mCode.find(file); known != mCode.end())
        {
            oldCode[file] = std::move(known->second);
        }
        mCode[file] = std::move(code);
    }
    // The roots run again and load what they require now: a file that nothing requires any more is forgotten.
    std::vector<std::string> order = GetLoaded();
    std::erase_if(order, [&](const std::string& file) { return !affected.contains(file) || !mRoots.contains(file); });
    for (const std::string& file : affected)
    {
        if (const auto module = mModules.find(file); module != mModules.end())
        {
            old[file] = std::move(module->second);
            mModules.erase(module);
        }
        mRequires.erase(file);
    }
    for (const auto& [file, module] : mModules)
    {
        kept.insert(file);
    }

    result.ok = true;
    for (const std::string& file : order)
    {
        const std::string name = IsScript(file) ? file.substr(0, file.size() - 5) : file;
        if (!Get(name).IsValid())
        {
            const std::optional<Error>& error = mVm.GetError();
            result.ok = false;
            result.error = error ? error->message : "";
            break;
        }
    }
    if (result.ok)
    {
        for (const std::string& file : GetLoaded())
        {
            if (!kept.contains(file))
            {
                result.ran.push_back(file);
            }
        }
    }
    else
    {
        std::erase_if(mModules, [&](const auto& entry) { return !kept.contains(entry.first); });
        for (auto& [file, module] : old)
        {
            mModules[file] = std::move(module);
        }
        for (const std::string& file : result.changed)
        {
            mCode.erase(file);
        }
        for (auto& [file, code] : oldCode)
        {
            mCode[file] = std::move(code);
        }
        mRequires = oldRequires;
    }
    result.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
}

} // namespace air::script
