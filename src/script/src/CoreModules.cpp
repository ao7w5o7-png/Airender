// The engine's modules that need nothing but the machine: air.log, air.json, air.debug.

#include "PushJson.h"
#include "VmImpl.h"

#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/script/Jobs.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <unordered_map>

// The files of library/ (src/script/CMakeLists.txt).
namespace air::embedded
{
std::string_view ScriptLibrary(size_t index, std::string_view& name);
}

namespace air::script
{

namespace
{

constexpr int kDeepest = 64; // tables inside tables

// The text with the script's line behind it.
template <LogLevel kLevel> int Log(lua_State* lua)
{
    size_t length = 0;
    const char* text = luaL_checklstring(lua, 1, &length);
    std::string message(text, length);
    lua_Debug caller{};
    if (lua_getinfo(lua, 1, "sl", &caller) && caller.currentline > 0)
    {
        message += std::format("  ({}:{})", caller.short_src, caller.currentline);
    }
    LogMessage(kLevel, "Script", message);
    return 0;
}

int ParseJson(lua_State* lua)
{
    size_t length = 0;
    const char* text = luaL_checklstring(lua, 1, &length);
    std::string error;
    const std::optional<json::Value> value = json::Parse({text, length}, &error);
    if (!value)
    {
        lua_pushnil(lua);
        lua_pushlstring(lua, error.data(), error.size());
        return 2;
    }
    PushJson(lua, *value, false);
    return 1;
}

int WriteJson(lua_State* lua)
{
    luaL_checkany(lua, 1);
    const std::string text = ReadJson(lua, 1).Dump(luaL_optboolean(lua, 2, 0) ? 2 : 0);
    lua_pushlstring(lua, text.data(), text.size());
    return 1;
}

// A hash of plain data that depends on nothing but its contents: not on where tables lie, nor on the order in which
// their fields were set.
class Hasher
{
public:
    explicit Hasher(lua_State* lua) : mLua(lua) {}

    void Add(int index, int depth)
    {
        lua_State* lua = mLua;
        const int type = lua_type(lua, index);
        Mix(u64(type));
        switch (type)
        {
        case LUA_TNIL: return;
        case LUA_TBOOLEAN: return Mix(u64(lua_toboolean(lua, index)));
        case LUA_TNUMBER: return Mix(std::bit_cast<u64>(lua_tonumber(lua, index)));
        case LUA_TVECTOR:
        {
            const float* v = lua_tovector(lua, index);
            Mix(std::bit_cast<u32>(v[0]) | u64(std::bit_cast<u32>(v[1])) << 32);
            return Mix(std::bit_cast<u32>(v[2]));
        }
        case LUA_TSTRING:
        {
            size_t length = 0;
            const char* text = lua_tolstring(lua, index, &length);
            return MixText({text, length});
        }
        case LUA_TLIGHTUSERDATA:
        {
            // Of a handle only its kind: the number in it is the engine's, and differs between runs that do the same.
            const char* kind = lua_getlightuserdataname(lua, lua_lightuserdatatag(lua, index));
            return MixText(kind ? kind : "");
        }
        case LUA_TBUFFER:
        {
            size_t length = 0;
            const void* bytes = lua_tobuffer(lua, index, &length);
            return MixText({static_cast<const char*>(bytes), length});
        }
        case LUA_TTABLE: return AddTable(lua_absindex(lua, index), depth);
        case LUA_TFUNCTION:
        case LUA_TTHREAD: return; // that there is one, as in a task that waits: what it holds cannot be read
        default: luaL_error(lua, "air.debug.hash: a %s has no contents to hash", luaL_typename(lua, index));
        }
    }

    u64 Get() const { return mHash; }

private:
    void Mix(u64 value)
    {
        u64 z = mHash ^ (value + 0x9E3779B97F4A7C15ull + (mHash << 6) + (mHash >> 2));
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        mHash = z ^ (z >> 31);
    }

    void MixText(std::string_view text)
    {
        Mix(text.size());
        for (size_t i = 0; i < text.size(); i += 8)
        {
            u64 word = 0;
            std::memcpy(&word, text.data() + i, std::min<size_t>(8, text.size() - i));
            Mix(word);
        }
    }

    void AddTable(int table, int depth)
    {
        lua_State* lua = mLua;
        // A table met again (two fields name it, or it contains itself) stands for its first place.
        const auto [met, isNew] = mTables.try_emplace(lua_topointer(lua, table), mTables.size());
        if (!isNew)
        {
            return Mix(met->second);
        }
        if (depth >= kDeepest)
        {
            luaL_error(lua, "air.debug.hash: more than %d tables inside one another", kDeepest);
        }
        lua_checkstack(lua, 8);
        const int length = lua_objlen(lua, table);
        Mix(u64(length));
        for (int i = 1; i <= length; ++i)
        {
            lua_rawgeti(lua, table, i);
            Add(-1, depth + 1);
            lua_pop(lua, 1);
        }
        // The other fields in the order of their names; then the numbers'.
        std::vector<std::string> names;
        std::vector<double> numbers;
        for (int i = 0; (i = lua_rawiter(lua, table, i)) >= 0; lua_pop(lua, 2))
        {
            if (lua_type(lua, -2) == LUA_TSTRING)
            {
                size_t size = 0;
                const char* name = lua_tolstring(lua, -2, &size);
                names.emplace_back(name, size);
            }
            else if (lua_type(lua, -2) == LUA_TNUMBER)
            {
                const double key = lua_tonumber(lua, -2);
                if (!(key >= 1 && key <= length && key == std::floor(key)))
                {
                    numbers.push_back(key);
                }
            }
            else
            {
                luaL_error(lua, "air.debug.hash: a table has a %s as a key, which has no order",
                           luaL_typename(lua, -2));
            }
        }
        std::sort(names.begin(), names.end());
        std::sort(numbers.begin(), numbers.end());
        for (const std::string& name : names)
        {
            MixText(name);
            lua_pushlstring(lua, name.data(), name.size());
            lua_rawget(lua, table);
            Add(-1, depth + 1);
            lua_pop(lua, 1);
        }
        for (const double key : numbers)
        {
            Mix(std::bit_cast<u64>(key));
            lua_pushnumber(lua, key);
            lua_rawget(lua, table);
            Add(-1, depth + 1);
            lua_pop(lua, 1);
        }
    }

    lua_State* mLua;
    u64 mHash = 0;
    std::unordered_map<const void*, u64> mTables; // and the how manieth each was
};

int Hash(lua_State* lua)
{
    luaL_checkany(lua, 1);
    Hasher hasher(lua);
    hasher.Add(1, 0);
    const std::string text = std::format("{:016x}", hasher.Get());
    lua_pushlstring(lua, text.data(), text.size());
    return 1;
}

// guard(name, call, ...): `call` as a piece of work of its own. An error in it is reported and ends nothing else.
int Guard(lua_State* lua)
{
    size_t length = 0;
    const char* name = luaL_checklstring(lua, 1, &length);
    luaL_checktype(lua, 2, LUA_TFUNCTION);
    ProfileScope scope(std::string_view(name, length));
    Vm& vm = Vm::Of(lua);
    const bool ok = vm.GetImpl().Call(lua, lua_gettop(lua) - 2, 0);
    if (!ok)
    {
        vm.Report(vm.GetImpl().pending);
    }
    lua_pushboolean(lua, ok);
    return 1;
}

json::Value ReadJsonAt(lua_State* lua, int index, int depth)
{
    switch (lua_type(lua, index))
    {
    case LUA_TNIL: return nullptr;
    case LUA_TBOOLEAN: return lua_toboolean(lua, index) != 0;
    case LUA_TNUMBER:
    {
        const double number = lua_tonumber(lua, index);
        if (!std::isfinite(number))
        {
            luaL_error(lua, "JSON has no number for %f", number);
        }
        return number;
    }
    case LUA_TSTRING: return std::string(detail::ReadString(lua, index));
    case LUA_TVECTOR:
    {
        const float* v = lua_tovector(lua, index);
        return json::Value::Array{v[0], v[1], v[2]};
    }
    case LUA_TTABLE: break;
    default: luaL_error(lua, "JSON cannot hold a %s", luaL_typename(lua, index));
    }
    if (depth >= kDeepest)
    {
        luaL_error(lua, "JSON: more than %d tables inside one another, or one inside itself", kDeepest);
    }
    lua_checkstack(lua, 8);
    const int table = lua_absindex(lua, index);
    const int length = lua_objlen(lua, table);
    json::Value value = length > 0 ? json::Value::MakeArray() : json::Value::MakeObject();
    for (int i = 1; i <= length; ++i)
    {
        lua_rawgeti(lua, table, i);
        value.Push(ReadJsonAt(lua, -1, depth + 1));
        lua_pop(lua, 1);
    }
    for (int i = 0; (i = lua_rawiter(lua, table, i)) >= 0; lua_pop(lua, 2))
    {
        if (length > 0 && lua_type(lua, -2) == LUA_TNUMBER && lua_tonumber(lua, -2) >= 1 &&
            lua_tonumber(lua, -2) <= length)
        {
            continue;
        }
        if (length > 0 || lua_type(lua, -2) != LUA_TSTRING)
        {
            luaL_error(lua, "JSON: a table is either a list or has names for keys");
        }
        value[std::string(detail::ReadString(lua, -2))] = ReadJsonAt(lua, -1, depth + 1);
    }
    return value;
}

} // namespace

void PushJson(lua_State* lua, const json::Value& value, bool readOnly)
{
    lua_checkstack(lua, 8);
    if (value.IsBool())
    {
        lua_pushboolean(lua, value.AsBool());
    }
    else if (value.IsNumber())
    {
        lua_pushnumber(lua, value.AsNumber());
    }
    else if (value.IsString())
    {
        detail::PushString(lua, value.AsString());
    }
    else if (value.IsArray())
    {
        const json::Value::Array& items = value.AsArray();
        lua_createtable(lua, int(items.size()), 0);
        for (size_t i = 0; i < items.size(); ++i)
        {
            PushJson(lua, items[i], readOnly);
            lua_rawseti(lua, -2, int(i + 1));
        }
        lua_setreadonly(lua, -1, readOnly);
    }
    else if (value.IsObject())
    {
        const json::Value::Object& members = value.AsObject();
        lua_createtable(lua, 0, int(members.size()));
        for (const auto& [name, member] : members)
        {
            PushJson(lua, member, readOnly);
            detail::SetField(lua, name);
        }
        lua_setreadonly(lua, -1, readOnly);
    }
    else
    {
        lua_pushnil(lua);
    }
}

json::Value ReadJson(lua_State* lua, int index)
{
    return ReadJsonAt(lua, index, 0);
}

void AddCoreModules(Api& api)
{
    api.Module("air.log", "Lines in the engine's log, with the script's file and line behind them. `print` is info.")
        .Raw("info", "(text: string) -> ()", "", Log<LogLevel::Info>)
        .Raw("warning", "(text: string) -> ()", "", Log<LogLevel::Warning>)
        .Raw("error", "(text: string) -> ()", "Only a line: `error(...)` is what ends a call.", Log<LogLevel::Error>);
    api.Module("air.json", "Data as text.")
        .Raw(
            "parse", "(text: string) -> (any, string?)",
            "The value of a JSON text; nil and what is wrong with it when it cannot be read. Members that are null are "
            "left out.",
            ParseJson)
        .Raw("write", "(value: any, readable: boolean?) -> string",
             "A value as JSON; `readable` breaks it into lines. A vector is a list of three numbers. An error for what "
             "JSON cannot hold: functions, handles, and tables that mix a list with names.",
             WriteJson);
    api.Module("air.debug", "For tests, tools and the framework.")
        .Raw("hash", "(value: any) -> string",
             "A number, in text, that two values share when they hold the same data: to compare two runs of a game. Of "
             "a handle, a function and a thread only the kind counts.",
             Hash)
        .Raw("guard", "<A...>(name: string, call: (A...) -> (), A...) -> boolean",
             "Calls a function as a piece of work of its own: a scope in the profiler, and an error in it is reported "
             "and ends nothing else. False when it failed.",
             Guard);
    Jobs::AddModule(api);
    api.AddLibrary(&embedded::ScriptLibrary);
}

} // namespace air::script
