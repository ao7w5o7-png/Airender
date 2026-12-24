#include "Message.h"

#include "air/core/Assert.h"
#include "air/script/Type.h"

#include <lua.h>
#include <lualib.h>

#include <cstring>

namespace air::script
{

namespace
{

constexpr int kDeepest = 64; // tables inside tables

enum class Kind : u8
{
    Nil,
    False,
    True,
    Number,
    Vector,
    String,
    Buffer,
    Handle,
    Table
};

template <typename T> void Append(std::string& out, const T& value)
{
    static_assert(std::is_trivially_copyable_v<T>);
    out.append(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T> T Take(std::string_view& in)
{
    T value;
    AIR_CHECK(in.size() >= sizeof(T), "a message between script machines is cut short");
    in.copy(reinterpret_cast<char*>(&value), sizeof(T));
    in.remove_prefix(sizeof(T));
    return value;
}

void AppendText(std::string& out, Kind kind, const void* bytes, size_t size)
{
    Append(out, kind);
    Append(out, u32(size));
    out.append(static_cast<const char*>(bytes), size);
}

std::string_view TakeText(std::string_view& in)
{
    const u32 size = Take<u32>(in);
    AIR_CHECK(in.size() >= size, "a message between script machines is cut short");
    const std::string_view text = in.substr(0, size);
    in.remove_prefix(size);
    return text;
}

void EncodeAt(lua_State* lua, int index, std::string& out, int depth)
{
    switch (lua_type(lua, index))
    {
    case LUA_TNONE:
    case LUA_TNIL: return Append(out, Kind::Nil);
    case LUA_TBOOLEAN: return Append(out, lua_toboolean(lua, index) ? Kind::True : Kind::False);
    case LUA_TNUMBER: Append(out, Kind::Number); return Append(out, lua_tonumber(lua, index));
    case LUA_TVECTOR:
        Append(out, Kind::Vector);
        out.append(reinterpret_cast<const char*>(lua_tovector(lua, index)), 3 * sizeof(float));
        return;
    case LUA_TSTRING:
    {
        size_t size = 0;
        const char* text = lua_tolstring(lua, index, &size);
        return AppendText(out, Kind::String, text, size);
    }
    case LUA_TBUFFER:
    {
        size_t size = 0;
        const void* bytes = lua_tobuffer(lua, index, &size);
        return AppendText(out, Kind::Buffer, bytes, size);
    }
    case LUA_TLIGHTUSERDATA:
    {
        const int tag = lua_lightuserdatatag(lua, index);
        Append(out, Kind::Handle);
        Append(out, tag);
        return Append(out, u64(reinterpret_cast<uintptr_t>(lua_tolightuserdatatagged(lua, index, tag))));
    }
    case LUA_TTABLE: break;
    default: Fail("a {} cannot go to another thread, only data can", luaL_typename(lua, index));
    }
    if (depth >= kDeepest)
    {
        Fail("more than {} tables inside one another, or one inside itself", kDeepest);
    }
    lua_checkstack(lua, 8);
    const int table = lua_absindex(lua, index);
    const int length = lua_objlen(lua, table);
    Append(out, Kind::Table);
    Append(out, u32(length));
    const size_t countAt = out.size();
    Append(out, u32(0));
    for (int i = 1; i <= length; ++i)
    {
        lua_rawgeti(lua, table, i);
        EncodeAt(lua, -1, out, depth + 1);
        lua_pop(lua, 1);
    }
    u32 fields = 0;
    for (int i = 0; (i = lua_rawiter(lua, table, i)) >= 0; lua_pop(lua, 2))
    {
        if (lua_type(lua, -2) == LUA_TNUMBER)
        {
            const double key = lua_tonumber(lua, -2);
            if (key >= 1 && key <= length && key == std::floor(key))
            {
                continue; // in the list above
            }
        }
        EncodeAt(lua, -2, out, depth + 1);
        EncodeAt(lua, -1, out, depth + 1);
        ++fields;
    }
    std::memcpy(out.data() + countAt, &fields, sizeof(fields));
}

} // namespace

void Encode(lua_State* lua, int index, std::string& out)
{
    EncodeAt(lua, index, out, 0);
}

void Decode(lua_State* lua, std::string_view& in)
{
    switch (Take<Kind>(in))
    {
    case Kind::Nil: return lua_pushnil(lua);
    case Kind::False: return lua_pushboolean(lua, false);
    case Kind::True: return lua_pushboolean(lua, true);
    case Kind::Number: return lua_pushnumber(lua, Take<double>(in));
    case Kind::Vector:
    {
        const float x = Take<float>(in);
        const float y = Take<float>(in);
        const float z = Take<float>(in);
        return lua_pushvector(lua, x, y, z);
    }
    case Kind::String:
    {
        const std::string_view text = TakeText(in);
        return lua_pushlstring(lua, text.data(), text.size());
    }
    case Kind::Buffer:
    {
        const std::string_view bytes = TakeText(in);
        void* buffer = lua_newbuffer(lua, bytes.size());
        std::memcpy(buffer, bytes.data(), bytes.size());
        return;
    }
    case Kind::Handle:
    {
        const int tag = Take<int>(in);
        return lua_pushlightuserdatatagged(lua, reinterpret_cast<void*>(uintptr_t(Take<u64>(in))), tag);
    }
    case Kind::Table:
    {
        const u32 length = Take<u32>(in);
        const u32 fields = Take<u32>(in);
        lua_checkstack(lua, 8);
        lua_createtable(lua, int(length), int(fields));
        for (u32 i = 1; i <= length; ++i)
        {
            Decode(lua, in);
            lua_rawseti(lua, -2, int(i));
        }
        for (u32 i = 0; i < fields; ++i)
        {
            Decode(lua, in);
            Decode(lua, in);
            lua_rawset(lua, -3);
        }
        return;
    }
    }
    AIR_CHECK(false, "a message between script machines is damaged");
}

} // namespace air::script
