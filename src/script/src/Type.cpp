#include "air/script/Type.h"

#include "air/core/Assert.h"
#include "air/script/Api.h"

#include "VmImpl.h"

#include <atomic>
#include <bit>
#include <limits>

namespace air::script::detail
{

namespace
{

constexpr double kNoNumber = std::numeric_limits<double>::quiet_NaN();

// One that is infinite or no number has all bits of its exponent set.
bool IsFinite(float value)
{
    return (std::bit_cast<u32>(value) & 0x7F800000u) != 0x7F800000u;
}

// What a value is, for an error message.
std::string Found(lua_State* lua, int index)
{
    switch (lua_type(lua, index))
    {
    case LUA_TNONE: return "nothing";
    case LUA_TNUMBER: return std::format("number {}", lua_tonumber(lua, index));
    case LUA_TBOOLEAN: return lua_toboolean(lua, index) ? "true" : "false";
    case LUA_TVECTOR:
    {
        const float* v = lua_tovector(lua, index);
        return std::format("vector {}, {}, {}", v[0], v[1], v[2]);
    }
    case LUA_TSTRING:
    {
        size_t length = 0;
        const char* text = lua_tolstring(lua, index, &length);
        return std::format("string \"{}{}\"", std::string_view(text, std::min<size_t>(length, 40)),
                           length > 40 ? "..." : "");
    }
    case LUA_TLIGHTUSERDATA:
    {
        const char* name = lua_getlightuserdataname(lua, lua_lightuserdatatag(lua, index));
        return name ? name : "userdata";
    }
    default: return luaL_typename(lua, index);
    }
}

} // namespace

void ThrowMismatch(lua_State* lua, int index, std::string_view expected)
{
    throw Mismatch(std::format("expected {}, got {}", expected, Found(lua, index)));
}

void ThrowBeyond(lua_State* lua, int index, const Limits& limits)
{
    ThrowMismatch(lua, index,
                  std::format("{} from {:g} to {:g}", lua_isvector(lua, index) ? "a vector with parts" : "a number",
                              limits.least, limits.most));
}

void ThrowUnknownName(lua_State* lua, int index, std::string_view type, const std::string& known)
{
    throw Mismatch(std::format("expected {} ({}), got {}", type, known, Found(lua, index)));
}

void ThrowUnknownField(lua_State* lua, std::string_view record, const std::string& known)
{
    const std::string key = lua_type(lua, -2) == LUA_TSTRING ? std::string(FieldName(lua)) : "[" + Found(lua, -2) + "]";
    throw Mismatch(std::format("{} has no field {} (it has {})", record, key, known));
}

void ThrowMissingField(std::string_view record, std::string_view field)
{
    throw Mismatch(std::format("{} needs its field {}", record, field));
}

bool IsNil(lua_State* lua, int index)
{
    return lua_isnoneornil(lua, index);
}

bool ReadBoolean(lua_State* lua, int index)
{
    if (!lua_isboolean(lua, index)) [[unlikely]]
    {
        ThrowMismatch(lua, index, "boolean");
    }
    return lua_toboolean(lua, index) != 0;
}

double ReadNumber(lua_State* lua, int index)
{
    const double value = lua_type(lua, index) == LUA_TNUMBER ? lua_tonumber(lua, index) : kNoNumber;
    if (value != value) [[unlikely]] // 0/0 as well: it would spread through whatever the engine computes with it
    {
        ThrowMismatch(lua, index, "number");
    }
    return value;
}

float ReadFloat(lua_State* lua, int index)
{
    const float value = float(ReadNumber(lua, index)); // infinite when it is too large for a float
    if (!IsFinite(value)) [[unlikely]]
    {
        ThrowMismatch(lua, index, "a finite number");
    }
    return value;
}

double ReadInteger(lua_State* lua, int index, double lowest, double highest)
{
    const double value = ReadNumber(lua, index);
    if (!(value >= lowest && value <= highest) || value != std::floor(value)) [[unlikely]]
    {
        ThrowMismatch(lua, index, std::format("a whole number from {} to {}", lowest, highest));
    }
    return value;
}

std::string_view ReadString(lua_State* lua, int index)
{
    if (lua_type(lua, index) != LUA_TSTRING) [[unlikely]]
    {
        ThrowMismatch(lua, index, "string");
    }
    size_t length = 0;
    const char* text = lua_tolstring(lua, index, &length);
    return {text, length};
}

const float* ReadVector(lua_State* lua, int index)
{
    const float* value = lua_tovector(lua, index);
    if (!value || !IsFinite(value[0]) || !IsFinite(value[1]) || !IsFinite(value[2])) [[unlikely]]
    {
        ThrowMismatch(lua, index, value ? "a vector of finite numbers" : "vector");
    }
    return value;
}

u64 ReadHandle(lua_State* lua, int index, int tag, std::string_view name)
{
    const void* value = lua_tolightuserdatatagged(lua, index, tag);
    if (!value) [[unlikely]]
    {
        ThrowMismatch(lua, index, name);
    }
    return reinterpret_cast<uintptr_t>(value);
}

int ReadTable(lua_State* lua, int index, std::string (*name)())
{
    if (!lua_istable(lua, index)) [[unlikely]]
    {
        ThrowMismatch(lua, index, name());
    }
    return lua_absindex(lua, index);
}

size_t Length(lua_State* lua, int table)
{
    return size_t(lua_objlen(lua, table));
}

void PushNil(lua_State* lua)
{
    lua_pushnil(lua);
}

void PushBoolean(lua_State* lua, bool value)
{
    lua_pushboolean(lua, value);
}

void PushNumber(lua_State* lua, double value)
{
    lua_pushnumber(lua, value);
}

void PushString(lua_State* lua, std::string_view value)
{
    lua_pushlstring(lua, value.data(), value.size());
}

void PushVector(lua_State* lua, float x, float y, float z)
{
    lua_pushvector(lua, x, y, z);
}

void PushHandle(lua_State* lua, u64 bits, int tag)
{
    static_assert(sizeof(void*) == sizeof(u64));
    AIR_DCHECK(bits != 0, "a handle packs to a number other than 0");
    lua_pushlightuserdatatagged(lua, reinterpret_cast<void*>(uintptr_t(bits)), tag);
}

void PushName(lua_State* lua, u32 id, std::string_view name)
{
    std::vector<int>& names = Vm::Of(lua).GetImpl().names;
    if (id >= names.size())
    {
        names.resize(id + 1, LUA_REFNIL);
    }
    if (names[id] == LUA_REFNIL)
    {
        PushString(lua, name);
        names[id] = lua_ref(lua, -1);
        return;
    }
    lua_getref(lua, names[id]);
}

void PushArray(lua_State* lua, size_t size)
{
    lua_checkstack(lua, 4);
    lua_createtable(lua, int(size), 0);
}

void PushRecord(lua_State* lua, size_t fields)
{
    lua_checkstack(lua, 4);
    lua_createtable(lua, 0, int(fields));
}

void PushElement(lua_State* lua, int table, size_t index)
{
    lua_checkstack(lua, 4);
    lua_rawgeti(lua, table, int(index));
}

void SetElement(lua_State* lua, size_t index)
{
    lua_rawseti(lua, -2, int(index));
}

void SetField(lua_State* lua, std::string_view name)
{
    PushString(lua, name);
    lua_insert(lua, -2);
    lua_rawset(lua, -3);
}

bool NextField(lua_State* lua, int table, int& iterator)
{
    if (iterator == 0)
    {
        lua_checkstack(lua, 4);
    }
    iterator = lua_rawiter(lua, table, iterator);
    return iterator >= 0;
}

std::string_view FieldName(lua_State* lua)
{
    return lua_type(lua, -2) == LUA_TSTRING ? ReadString(lua, -2) : std::string_view();
}

void Pop(lua_State* lua, int count)
{
    lua_pop(lua, count);
}

int NextHandleTag()
{
    static std::atomic<int> next{1}; // 0 is the untagged pointer
    const int tag = next.fetch_add(1, std::memory_order_relaxed);
    AIR_CHECK(tag < LUA_LUTAG_LIMIT, "too many kinds of script handles");
    return tag;
}

u32 ReserveNames(u32 count)
{
    static std::atomic<u32> next{0};
    return next.fetch_add(count, std::memory_order_relaxed);
}

} // namespace air::script::detail
