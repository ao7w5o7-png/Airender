#pragma once

// How C++ values look to scripts: Type<T> converts them and names their Luau type.
//
//   C++                                   Luau
//   bool, numbers                         boolean, number (an integer outside its type's range is an error, and so is a
//                                         float that is not finite; a double may be math.huge, but not nan)
//   std::string_view, std::string         string
//   a struct of three floats x, y, z      vector: a value, never allocated
//   std::optional<T>                      T? (nil or left out: empty)
//   std::vector<T>                        { T }
//   std::map<std::string, T>              { [string]: T }
//   std::tuple<A, B> as a result          several results: A, B
//   an enum with Enum<T>                  one of its names: "static" | "dynamic"
//   a struct with Record<T>               a table with its fields
//   an id with Handle<T>                  an opaque value that can be compared, printed and used as a key
//
// Handles, vectors, numbers and enum names cost no allocation; a record costs a table each time. So functions called
// often take and return the former, and several results rather than a record.
//
// Enum, Record and Handle are specialised beside the functions that use them:
//
//   template <> struct air::script::Enum<Motion>
//   {
//       static constexpr std::string_view kName = "Motion";
//       static constexpr EnumValue<Motion> kValues[] = {{"static", Motion::Static}, {"dynamic", Motion::Dynamic}};
//   };
//   template <> struct air::script::Record<Blast>
//   {
//       static constexpr std::string_view kName = "Blast";
//       static constexpr std::string_view kAbout = "An explosion.";
//       static constexpr auto kFields = std::tuple(Required("position", &Blast::position, "Its centre."),
//                                                  Field("radius", &Blast::radius, "m; 5 when left out.", {0.1, 1e3}));
//   };
//   template <> struct air::script::Handle<BodyId>
//   {
//       static constexpr std::string_view kName = "Body";
//       static constexpr std::string_view kAbout = "A rigid body.";
//       static u64 Pack(BodyId id) { return u64(id.value) + 1; } // never 0
//       static BodyId Unpack(u64 bits) { return {u32(bits - 1)}; }
//   };

#include "air/core/Types.h"

#include <cmath>
#include <concepts>
#include <format>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

struct lua_State;

namespace air::script
{

class Api;

// Thrown by an engine function to end the script's call with an error. The binding puts the function's name and the
// script's line before the message. No exception leaves a Vm.
class Failure : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

template <typename... Args> [[noreturn]] void Fail(std::format_string<Args...> format, Args&&... args)
{
    throw Failure(std::format(format, std::forward<Args>(args)...));
}

// The numbers that a field or a parameter takes: for a vector, each of its parts. A mistake in a script ends at the
// line that made it, and not where the engine computes with it.
struct Limits
{
    double least = -std::numeric_limits<double>::infinity();
    double most = std::numeric_limits<double>::infinity();
};

template <typename T> struct Enum;
template <typename T> struct Record;
template <typename T> struct Handle;

template <typename T> struct EnumValue
{
    std::string_view name;
    T value;
};

template <typename T, typename M> struct RecordField
{
    using Member = M;

    std::string_view name;
    M T::*member;
    std::string_view about;
    Limits limits; // the definitions say them after `about`
    bool required;
};

// A field scripts may leave out: it keeps the value the struct starts with.
template <typename T, typename M>
constexpr RecordField<T, M> Field(std::string_view name, M T::*member, std::string_view about, Limits limits = {})
{
    return {name, member, about, limits, false};
}

template <typename T, typename M>
constexpr RecordField<T, M> Required(std::string_view name, M T::*member, std::string_view about, Limits limits = {})
{
    return {name, member, about, limits, true};
}

template <typename T>
concept BoundEnum = std::is_enum_v<T> && requires { Enum<T>::kValues; };
template <typename T>
concept BoundRecord = requires { Record<T>::kFields; };
template <typename T>
concept BoundHandle = requires { Handle<T>::kName; };
template <typename T>
concept Vector3 = std::is_aggregate_v<T> && sizeof(T) == 3 * sizeof(float) && requires(T v) {
    { v.x } -> std::same_as<float&>;
    { v.y } -> std::same_as<float&>;
    { v.z } -> std::same_as<float&>;
};

namespace detail
{

// A value the function cannot take. `path` grows outwards while the error passes the records, arrays and maps around
// the value: ".shape.radius", "[3]".
class Mismatch : public Failure
{
public:
    using Failure::Failure;
    std::string path;
};

// The stack of the machine. Reading throws a Mismatch when the value is of another type.
bool IsNil(lua_State* lua, int index); // also where there is no argument
bool ReadBoolean(lua_State* lua, int index);
double ReadNumber(lua_State* lua, int index);
float ReadFloat(lua_State* lua, int index);
double ReadInteger(lua_State* lua, int index, double lowest, double highest);
std::string_view ReadString(lua_State* lua, int index); // valid while the value is on the stack
const float* ReadVector(lua_State* lua, int index);     // three floats
u64 ReadHandle(lua_State* lua, int index, int tag, std::string_view name);
// The table's index from the bottom of the stack, which stays right while values are pushed. `name` says what was
// expected when there is none.
int ReadTable(lua_State* lua, int index, std::string (*name)());
size_t Length(lua_State* lua, int table);

void PushNil(lua_State* lua);
void PushBoolean(lua_State* lua, bool value);
void PushNumber(lua_State* lua, double value);
void PushString(lua_State* lua, std::string_view value);
void PushVector(lua_State* lua, float x, float y, float z);
void PushHandle(lua_State* lua, u64 bits, int tag);
void PushName(lua_State* lua, u32 id, std::string_view name); // an enum's name: made once per Vm
void PushArray(lua_State* lua, size_t size);
void PushRecord(lua_State* lua, size_t fields);

void PushElement(lua_State* lua, int table, size_t index); // table[index]
void SetElement(lua_State* lua, size_t index);             // pops a value: table[index] = value, the table below it
void SetField(lua_State* lua, std::string_view name);      // the same for table.name
bool NextField(lua_State* lua, int table, int& iterator);  // pushes a key and its value
std::string_view FieldName(lua_State* lua);                // of the pair NextField pushed; "" when not a string
void Pop(lua_State* lua, int count);

[[noreturn]] void ThrowMismatch(lua_State* lua, int index, std::string_view expected);
[[noreturn]] void ThrowBeyond(lua_State* lua, int index, const Limits& limits);
[[noreturn]] void ThrowUnknownName(lua_State* lua, int index, std::string_view type, const std::string& known);
[[noreturn]] void ThrowUnknownField(lua_State* lua, std::string_view record, const std::string& known);
[[noreturn]] void ThrowMissingField(std::string_view record, std::string_view field);

// Numbers that name a type in the whole process.
int NextHandleTag();
u32 ReserveNames(u32 count);
template <typename T> inline const int kHandleTag = NextHandleTag();
template <typename T> inline const u32 kFirstName = ReserveNames(u32(std::size(Enum<T>::kValues)));

// The Luau definitions of bound types (Api.cpp). Each is written once, the types it needs before it.
struct FieldText
{
    std::string_view name;
    std::string type;
    std::string about;
    bool required = false;
};
std::string AboutWith(std::string_view about, const Limits& limits);
void DefineEnum(Api& api, std::string_view name, const std::vector<std::string_view>& values);
void DefineRecord(Api& api, std::string_view name, std::string_view about, const std::vector<FieldText>& fields);
void DefineHandle(Api& api, std::string_view name, std::string_view about, int tag);

template <typename T> bool IsWithin(const Limits& limits, const T& value)
{
    if constexpr (Vector3<T>)
    {
        return IsWithin(limits, value.x) && IsWithin(limits, value.y) && IsWithin(limits, value.z);
    }
    else if constexpr (requires { value.has_value(); })
    {
        return !value || IsWithin(limits, *value);
    }
    else if constexpr (std::is_floating_point_v<T>)
    {
        return value >= T(limits.least) && value <= T(limits.most); // in its own bits: 0.01 lies between 0.01 and 1
    }
    else if constexpr (std::is_arithmetic_v<T>)
    {
        return double(value) >= limits.least && double(value) <= limits.most;
    }
    else
    {
        return true;
    }
}

} // namespace detail

// A parameter that lies within its limits; else the call ends with an error about `what`.
template <typename T> T Within(const Limits& limits, T value, std::string_view what)
{
    if (!detail::IsWithin(limits, value)) [[unlikely]]
    {
        if constexpr (Vector3<T>)
        {
            Fail("{} is {}, {}, {}: each part must lie between {:g} and {:g}", what, value.x, value.y, value.z,
                 limits.least, limits.most);
        }
        else
        {
            Fail("{} is {}: it must lie between {:g} and {:g}", what, value, limits.least, limits.most);
        }
    }
    return value;
}

// Name(): the Luau type. Read(): the value at an index of the stack. Push(): puts a value onto it. Describe(), where a
// type needs a definition of its own: writes it into the Api.
template <typename T> struct Type;

namespace detail
{

template <typename T> void Describe(Api& api)
{
    if constexpr (requires { Type<T>::Describe(api); })
    {
        Type<T>::Describe(api);
    }
}

} // namespace detail

template <> struct Type<bool>
{
    static std::string Name() { return "boolean"; }
    static bool Read(lua_State* lua, int index) { return detail::ReadBoolean(lua, index); }
    static void Push(lua_State* lua, bool value) { detail::PushBoolean(lua, value); }
};

template <> struct Type<float>
{
    static std::string Name() { return "number"; }
    static float Read(lua_State* lua, int index) { return detail::ReadFloat(lua, index); }
    static void Push(lua_State* lua, float value) { detail::PushNumber(lua, double(value)); }
};

template <> struct Type<double>
{
    static std::string Name() { return "number"; }
    static double Read(lua_State* lua, int index) { return detail::ReadNumber(lua, index); }
    static void Push(lua_State* lua, double value) { detail::PushNumber(lua, value); }
};

template <std::integral T> struct Type<T>
{
    // Numbers are doubles, exact up to 2^53.
    static constexpr double kLimit = 9007199254740992.0;
    static constexpr double kLowest =
        double(std::numeric_limits<T>::min()) < -kLimit ? -kLimit : double(std::numeric_limits<T>::min());
    static constexpr double kHighest = double(std::numeric_limits<T>::max()) > kLimit
                                           ? kLimit
                                           : double(std::numeric_limits<T>::max());

    static std::string Name() { return "number"; }
    static T Read(lua_State* lua, int index) { return T(detail::ReadInteger(lua, index, kLowest, kHighest)); }
    static void Push(lua_State* lua, T value) { detail::PushNumber(lua, double(value)); }
};

template <> struct Type<std::string_view>
{
    static std::string Name() { return "string"; }
    static std::string_view Read(lua_State* lua, int index) { return detail::ReadString(lua, index); }
    static void Push(lua_State* lua, std::string_view value) { detail::PushString(lua, value); }
};

template <> struct Type<std::string>
{
    static std::string Name() { return "string"; }
    static std::string Read(lua_State* lua, int index) { return std::string(detail::ReadString(lua, index)); }
    static void Push(lua_State* lua, const std::string& value) { detail::PushString(lua, value); }
};

template <> struct Type<const char*>
{
    static std::string Name() { return "string"; }
    static void Push(lua_State* lua, const char* value) { detail::PushString(lua, value); }
};

template <Vector3 T> struct Type<T>
{
    static std::string Name() { return "vector"; }
    static T Read(lua_State* lua, int index)
    {
        const float* v = detail::ReadVector(lua, index);
        return {v[0], v[1], v[2]};
    }
    static void Push(lua_State* lua, const T& value) { detail::PushVector(lua, value.x, value.y, value.z); }
};

template <BoundHandle T> struct Type<T>
{
    static std::string Name() { return std::string(Handle<T>::kName); }
    static T Read(lua_State* lua, int index)
    {
        return Handle<T>::Unpack(detail::ReadHandle(lua, index, detail::kHandleTag<T>, Handle<T>::kName));
    }
    static void Push(lua_State* lua, const T& value)
    {
        detail::PushHandle(lua, Handle<T>::Pack(value), detail::kHandleTag<T>);
    }
    static void Describe(Api& api)
    {
        detail::DefineHandle(api, Handle<T>::kName, Handle<T>::kAbout, detail::kHandleTag<T>);
    }
};

template <BoundEnum T> struct Type<T>
{
    static std::string Name() { return std::string(Enum<T>::kName); }
    static T Read(lua_State* lua, int index)
    {
        const std::string_view text = detail::ReadString(lua, index);
        for (const EnumValue<T>& value : Enum<T>::kValues)
        {
            if (value.name == text)
            {
                return value.value;
            }
        }
        std::string known;
        for (const EnumValue<T>& value : Enum<T>::kValues)
        {
            known += (known.empty() ? "" : ", ") + std::string(value.name);
        }
        detail::ThrowUnknownName(lua, index, Enum<T>::kName, known);
    }
    static void Push(lua_State* lua, T value)
    {
        for (u32 i = 0; i < std::size(Enum<T>::kValues); ++i)
        {
            if (Enum<T>::kValues[i].value == value)
            {
                return detail::PushName(lua, detail::kFirstName<T> + i, Enum<T>::kValues[i].name);
            }
        }
        Fail("a value of {} has no name for scripts", Enum<T>::kName);
    }
    static void Describe(Api& api)
    {
        std::vector<std::string_view> names;
        for (const EnumValue<T>& value : Enum<T>::kValues)
        {
            names.push_back(value.name);
        }
        detail::DefineEnum(api, Enum<T>::kName, names);
    }
};

template <typename T> struct Type<std::optional<T>>
{
    static std::string Name() { return Type<T>::Name() + "?"; }
    static std::optional<T> Read(lua_State* lua, int index)
    {
        return detail::IsNil(lua, index) ? std::nullopt : std::optional<T>(Type<T>::Read(lua, index));
    }
    static void Push(lua_State* lua, const std::optional<T>& value)
    {
        value ? Type<T>::Push(lua, *value) : detail::PushNil(lua);
    }
    static void Describe(Api& api) { detail::Describe<T>(api); }
};

template <typename T> struct Type<std::vector<T>>
{
    static std::string Name() { return "{ " + Type<T>::Name() + " }"; }
    static std::vector<T> Read(lua_State* lua, int index)
    {
        const int table = detail::ReadTable(lua, index, &Name);
        std::vector<T> values(detail::Length(lua, table));
        for (size_t i = 0; i < values.size(); ++i)
        {
            detail::PushElement(lua, table, i + 1);
            try
            {
                values[i] = Type<T>::Read(lua, -1);
            }
            catch (detail::Mismatch& mismatch)
            {
                mismatch.path = std::format("[{}]{}", i + 1, mismatch.path);
                throw;
            }
            detail::Pop(lua, 1);
        }
        return values;
    }
    static void Push(lua_State* lua, const std::vector<T>& values)
    {
        detail::PushArray(lua, values.size());
        for (size_t i = 0; i < values.size(); ++i)
        {
            Type<T>::Push(lua, values[i]);
            detail::SetElement(lua, i + 1);
        }
    }
    static void Describe(Api& api) { detail::Describe<T>(api); }
};

template <typename T> struct Type<std::map<std::string, T>>
{
    static std::string Name() { return "{ [string]: " + Type<T>::Name() + " }"; }
    static std::map<std::string, T> Read(lua_State* lua, int index)
    {
        const int table = detail::ReadTable(lua, index, &Name);
        std::map<std::string, T> values;
        for (int iterator = 0; detail::NextField(lua, table, iterator);)
        {
            const std::string name(detail::ReadString(lua, -2));
            try
            {
                values.emplace(name, Type<T>::Read(lua, -1));
            }
            catch (detail::Mismatch& mismatch)
            {
                mismatch.path = std::format(".{}{}", name, mismatch.path);
                throw;
            }
            detail::Pop(lua, 2);
        }
        return values;
    }
    static void Push(lua_State* lua, const std::map<std::string, T>& values)
    {
        detail::PushRecord(lua, values.size());
        for (const auto& [name, value] : values)
        {
            Type<T>::Push(lua, value);
            detail::SetField(lua, name);
        }
    }
    static void Describe(Api& api) { detail::Describe<T>(api); }
};

template <BoundRecord T> struct Type<T>
{
    static std::string Name() { return std::string(Record<T>::kName); }

    // Every key of the table must be a field, so that a misspelt one is an error and not a default.
    static T Read(lua_State* lua, int index)
    {
        const int table = detail::ReadTable(lua, index, &Name);
        T record{};
        u64 found = 0;
        for (int iterator = 0; detail::NextField(lua, table, iterator);)
        {
            const std::string_view key = detail::FieldName(lua);
            u64 bit = 1;
            const bool known =
                std::apply([&](const auto&... field)
                           { return (ReadField(lua, record, field, key, found, bit) || ...); }, Record<T>::kFields);
            if (!known)
            {
                detail::ThrowUnknownField(lua, Record<T>::kName, Names());
            }
            detail::Pop(lua, 2);
        }
        u64 bit = 1;
        std::apply([&](const auto&... field) { (CheckField(field, found, bit), ...); }, Record<T>::kFields);
        return record;
    }

    static void Push(lua_State* lua, const T& record)
    {
        detail::PushRecord(lua, std::tuple_size_v<decltype(Record<T>::kFields)>);
        std::apply([&](const auto&... field) { (PushField(lua, record, field), ...); }, Record<T>::kFields);
    }

    static void Describe(Api& api)
    {
        std::vector<detail::FieldText> fields;
        std::apply([&](const auto&... field) { (DescribeField(api, field, fields), ...); }, Record<T>::kFields);
        detail::DefineRecord(api, Record<T>::kName, Record<T>::kAbout, fields);
    }

private:
    static_assert(std::tuple_size_v<decltype(Record<T>::kFields)> <= 64);

    template <typename F>
    static bool ReadField(lua_State* lua, T& record, const F& field, std::string_view key, u64& found, u64& bit)
    {
        if (field.name != key)
        {
            bit <<= 1;
            return false;
        }
        found |= bit;
        try
        {
            record.*field.member = Type<typename F::Member>::Read(lua, -1);
            if (!detail::IsWithin(field.limits, record.*field.member))
            {
                detail::ThrowBeyond(lua, -1, field.limits);
            }
        }
        catch (detail::Mismatch& mismatch)
        {
            mismatch.path = std::format(".{}{}", field.name, mismatch.path);
            throw;
        }
        return true;
    }

    template <typename F> static void CheckField(const F& field, u64 found, u64& bit)
    {
        if (field.required && !(found & bit))
        {
            detail::ThrowMissingField(Record<T>::kName, field.name);
        }
        bit <<= 1;
    }

    template <typename F> static void PushField(lua_State* lua, const T& record, const F& field)
    {
        Type<typename F::Member>::Push(lua, record.*field.member);
        detail::SetField(lua, field.name);
    }

    template <typename F> static void DescribeField(Api& api, const F& field, std::vector<detail::FieldText>& fields)
    {
        detail::Describe<typename F::Member>(api);
        fields.push_back({field.name, Type<typename F::Member>::Name(), detail::AboutWith(field.about, field.limits),
                          field.required});
    }

    static std::string Names()
    {
        std::string names;
        std::apply([&](const auto&... field)
                   { ((names += (names.empty() ? "" : ", ") + std::string(field.name)), ...); }, Record<T>::kFields);
        return names;
    }
};

} // namespace air::script
