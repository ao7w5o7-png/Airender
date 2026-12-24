#pragma once

// What scripts may call. One registration makes a C++ function callable, gives it its Luau type (for the type checker
// and the code editor) and documents it:
//
//   std::tuple<std::optional<float>, Vec3> CastRay(physics::World& world, Vec3 origin, Vec3 direction, float reach);
//
//   script::ApiModule& physics = api.Module("air.physics", "Rigid bodies and what they meet.");
//   physics.Function<&CastRay>("castRay", "origin, direction, reach",
//                              "How far along the ray the nearest body is, and the point; nil when there is none.");
//
// is `air.physics.castRay(origin, direction, reach)` in every script. The engine's modules lie under `air`; a game that
// adds functions of its own registers them under a name of its own ("game.board").
//
// A parameter that is a reference to a non-const object is a service: the object the host gave the machine
// (Vm::Provide), or an error that says it is missing. Scripts do not see it. The others are converted by Type<T>
// (Type.h). A member function takes its object as a service. A function ends the script's call with an error by Fail().
//
// Scripts of the engine's own come with it: a library that every program finds under "@air/".
//
// An Api is filled once, before the first Vm that uses it, and then only read: many machines on many threads may share
// it.

#include "air/script/Source.h"
#include "air/script/Type.h"

#include <deque>
#include <string>
#include <string_view>
#include <typeinfo>
#include <vector>

namespace air::script
{

using NativeFunction = int (*)(lua_State*);

struct ApiFunction
{
    std::string name;      // "castRay"
    std::string fullName;  // "air.physics.castRay"
    std::string signature; // "(origin: vector, direction: vector, reach: number) -> (number?, vector)"
    std::string about;
    std::vector<std::string> parameters; // their names
    NativeFunction call = nullptr;
};

struct ApiConstant
{
    std::string name;
    double value = 0.0;
    std::string about;
};

struct ApiType
{
    std::string name;
    std::string definition; // Luau, as in a definitions file
    int handleTag = 0;      // of a handle, else 0
};

namespace detail
{

u32 NextServiceIndex();
template <typename T> inline const u32 kServiceIndex = NextServiceIndex();
void* RequireService(lua_State* lua, u32 index, const std::type_info& type);

template <typename T>
inline constexpr bool kIsService = std::is_lvalue_reference_v<T> && !std::is_const_v<std::remove_reference_t<T>>;
// What a call holds for a parameter while the function runs.
template <typename T> using Held = std::conditional_t<kIsService<T>, T, std::remove_cvref_t<T>>;

// `argument` counts what has been read, for the error that names the argument.
template <typename T> Held<T> ReadArgument(lua_State* lua, int& argument)
{
    if constexpr (kIsService<T>)
    {
        using Service = std::remove_reference_t<T>;
        return *static_cast<Service*>(RequireService(lua, kServiceIndex<Service>, typeid(Service)));
    }
    else
    {
        return Type<std::remove_cvref_t<T>>::Read(lua, ++argument);
    }
}

template <typename T> struct Result
{
    static std::string Name() { return Type<T>::Name(); }
    static void Describe(Api& api) { detail::Describe<T>(api); }
    static int Push(lua_State* lua, const T& value)
    {
        Type<T>::Push(lua, value);
        return 1;
    }
};
template <typename... T> struct Result<std::tuple<T...>>
{
    static std::string Name()
    {
        std::string names;
        ((names += (names.empty() ? "" : ", ") + Type<T>::Name()), ...);
        return "(" + names + ")";
    }
    static void Describe(Api& api) { (detail::Describe<T>(api), ...); }
    static int Push(lua_State* lua, const std::tuple<T...>& values)
    {
        std::apply([&](const T&... value) { (Type<T>::Push(lua, value), ...); }, values);
        return int(sizeof...(T));
    }
};
template <> struct Result<void>
{
    static std::string Name() { return "()"; }
    static void Describe(Api&) {}
};

template <typename R, typename... Args> struct Binding
{
    template <auto kFunction> static int Call(lua_State* lua, [[maybe_unused]] int& argument)
    {
        // Braces: the arguments are read from left to right.
        std::tuple<Held<Args>...> arguments{ReadArgument<Args>(lua, argument)...};
        if constexpr (std::is_void_v<R>)
        {
            std::apply(kFunction, std::move(arguments));
            return 0;
        }
        else
        {
            return Result<std::remove_cvref_t<R>>::Push(lua, std::apply(kFunction, std::move(arguments)));
        }
    }
    static void Describe(Api& api, std::vector<std::string>& parameters)
    {
        (DescribeParameter<Args>(api, parameters), ...);
        Result<std::remove_cvref_t<R>>::Describe(api);
    }
    static std::string ResultName() { return Result<std::remove_cvref_t<R>>::Name(); }

private:
    template <typename T> static void DescribeParameter(Api& api, std::vector<std::string>& parameters)
    {
        if constexpr (!kIsService<T>)
        {
            detail::Describe<std::remove_cvref_t<T>>(api);
            parameters.push_back(Type<std::remove_cvref_t<T>>::Name());
        }
    }
};

template <typename F> struct BindingOf;
template <typename R, typename... Args> struct BindingOf<R (*)(Args...)> : Binding<R, Args...>
{
};
template <typename R, typename C, typename... Args> struct BindingOf<R (C::*)(Args...)> : Binding<R, C&, Args...>
{
};
template <typename R, typename C, typename... Args> struct BindingOf<R (C::*)(Args...) const> : Binding<R, C&, Args...>
{
};

// Puts the message with the function's name (and the argument's, when it was at fault) onto the stack; raises it.
void PushFailure(lua_State* lua, int argument, const Failure& failure);
[[noreturn]] void RaisePushed(lua_State* lua);

template <auto kFunction> int Invoke(lua_State* lua)
{
    int argument = 0;
    try
    {
        return BindingOf<decltype(kFunction)>::template Call<kFunction>(lua, argument);
    }
    catch (const Failure& failure)
    {
        PushFailure(lua, argument, failure);
    }
    RaisePushed(lua);
}

} // namespace detail

class ApiModule
{
public:
    ApiModule(Api& api, std::string_view name, std::string_view about) : mApi(&api), mName(name), mAbout(about) {}

    // `parameters` names what scripts pass, in order: "origin, direction, reach".
    template <auto kFunction>
    ApiModule& Function(std::string_view name, std::string_view parameters, std::string_view about)
    {
        using Binding = detail::BindingOf<decltype(kFunction)>;
        std::vector<std::string> types;
        Binding::Describe(*mApi, types);
        return Add(name, parameters, types, Binding::ResultName(), about, &detail::Invoke<kFunction>);
    }
    ApiModule& Constant(std::string_view name, double value, std::string_view about);
    // A function that works on the machine's stack itself, for values of any type (CoreModules.cpp).
    ApiModule& Raw(std::string_view name, std::string_view signature, std::string_view about, NativeFunction call);

    const std::string& GetName() const { return mName; }
    const std::string& GetAbout() const { return mAbout; }
    const std::deque<ApiFunction>& GetFunctions() const { return mFunctions; }
    const std::vector<ApiConstant>& GetConstants() const { return mConstants; }

private:
    ApiModule& Add(std::string_view name, std::string_view parameters, const std::vector<std::string>& types,
                   const std::string& result, std::string_view about, NativeFunction call);
    void CheckName(std::string_view name) const; // new in this module

    Api* mApi;
    std::string mName; // "air.physics"
    std::string mAbout;
    std::deque<ApiFunction> mFunctions; // a deque: machines keep pointers to the full names
    std::vector<ApiConstant> mConstants;
};

class Api
{
public:
    Api() = default;
    Api(const Api&) = delete;
    Api& operator=(const Api&) = delete;

    // The module of that name ("air.physics": a global and at most one field), made when it is new.
    ApiModule& Module(std::string_view name, std::string_view about = {});
    const std::deque<ApiModule>& GetModules() const { return mModules; }
    const std::vector<ApiType>& GetTypes() const { return mTypes; }
    void AddType(ApiType type); // once per name; the same again is ignored

    const ApiFunction* FindFunction(std::string_view fullName) const;

    // Declares a type that no function takes or returns, for scripts to name.
    template <typename T> Api& Declare()
    {
        detail::Describe<T>(*this);
        return *this;
    }

    // The files `list` gives, one by one until a name is empty (air_embed_scripts makes such functions), as
    // "@air/<name>". A name that is taken is an error.
    void AddLibrary(std::string_view (*list)(size_t index, std::string_view& name));
    const Source& GetLibrary() const { return mLibrary; }

    // Everything above as a Luau definitions file: what the type checker and code editors read.
    std::string WriteDefinitions() const;

private:
    std::deque<ApiModule> mModules;
    std::vector<ApiType> mTypes;
    MemorySource mLibrary;
};

// What needs nothing but the machine and its program: air.log, air.json, air.debug and air.jobs, and of the library
// @air/world, @air/tasks, @air/random and @air/test.
void AddCoreModules(Api& api);

} // namespace air::script
