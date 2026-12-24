#pragma once

// The script machine: one Luau state under the engine's rules (docs/architecture.md §11).
//
//   script::Vm vm({.api = &api});
//   vm.Provide(&world);                            // the World& of bound functions (Api.h)
//   script::Modules modules(vm, script::OpenFolder("scripts"));
//   const script::Ref& main = modules.Get("main"); // what main.luau returns
//
//   * One thread owns a machine: it alone calls into it, changes it and destroys it. Machines on different threads run
//     side by side.
//   * An error ends the call that met it and nothing else: Call returns false, and the error went to
//     VmDesc::onError. No exception leaves a machine.
//   * Scripts reach what the Api names and the language's own libraries: no files, processes, clocks or network.
//     Globals are read-only, and so is all that the engine hands out.
//   * Memory has a limit, calls can have one (an endless loop ends as an error), and garbage is collected in the time
//     CollectGarbage is given between frames.
//   * The same calls give the same results: math.random follows VmDesc::seed, and native code computes the bits the
//     interpreter does.

#include "air/script/Api.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace air::script
{

struct Error
{
    std::string message; // "scripts/weapons.luau:41: attempt to index nil with 'body'"
    std::string trace;   // the calls that led there, innermost first, a line each with the values of their locals
};

enum class NativeCode : u8
{
    Off,    // interpreted
    Marked, // modules that start with --!native become machine code
    All
};

struct VmDesc
{
    const Api* api = nullptr;               // must outlive the machine
    NativeCode native = NativeCode::Marked; // where the platform allows it, else interpreted
    size_t memoryLimit = size_t(256) << 20; // an allocation beyond it fails as an error
    double callLimit = 0.0;                 // s a call from the engine may take; 0: no limit, and no cost for watching.
                                            // What its thread does for others while it waits is not the call's
                                            // (TaskSystem::GetHelpedNs)
    u32 seed = 1;                           // of math.random
    std::function<void(const Error&)> onError; // empty: into the log, a repeated error once in a while
};

struct VmStats
{
    size_t memoryBytes = 0;
    size_t peakMemoryBytes = 0;
    size_t nativeCodeBytes = 0;
    u32 nativeFunctions = 0;
    u32 functions = 0; // in all modules loaded so far
    u64 errors = 0;
    double collectMs = 0.0; // the last CollectGarbage
};

// What a function of a script took while a profile ran.
struct FunctionTime
{
    std::string module; // "@air/world"
    std::string name;   // empty: it has none, or it is the module's body
    int line = 0;       // where it begins
    double ownMs = 0.0; // in its own lines, with the engine's functions they call
    double allMs = 0.0; // with the script functions it calls
};

class Vm;

// Keeps a script's value alive: a function to call, a table to hand back. Every Ref must be gone before its machine.
class Ref
{
public:
    Ref() = default;
    Ref(Ref&& other) noexcept : mVm(std::exchange(other.mVm, nullptr)), mId(other.mId) {}
    Ref& operator=(Ref&& other) noexcept
    {
        std::swap(mVm, other.mVm);
        std::swap(mId, other.mId);
        return *this;
    }
    ~Ref() { Reset(); }

    bool IsValid() const { return mVm != nullptr; }
    void Reset();

private:
    friend class Vm;
    Ref(Vm& vm, int id) : mVm(&vm), mId(id) {}

    Vm* mVm = nullptr;
    int mId = 0;
};

class Vm
{
public:
    explicit Vm(const VmDesc& desc = {});
    ~Vm();
    Vm(const Vm&) = delete;
    Vm& operator=(const Vm&) = delete;

    // The object behind the parameters of type T& of bound functions. It must outlive its use; null takes it away. A
    // machine is there by itself, as Vm&.
    template <typename T> void Provide(T* service) { SetService(detail::kServiceIndex<T>, service); }
    template <typename T> T* Find() const { return static_cast<T*>(GetService(detail::kServiceIndex<T>)); }

    // Calls a script function. False: it failed, and the error has been reported.
    template <typename... Args> bool Call(const Ref& function, const Args&... args)
    {
        BeginCall(function);
        (Type<std::decay_t<const Args>>::Push(GetState(), args), ...);
        return EndCall(int(sizeof...(Args)), 0);
    }
    // The same for a function with a result. Empty: it failed, or returned something else (reported too).
    template <typename Result, typename... Args>
    std::optional<Result> Evaluate(const Ref& function, const Args&... args)
    {
        BeginCall(function);
        (Type<std::decay_t<const Args>>::Push(GetState(), args), ...);
        std::optional<Result> result;
        if (EndCall(int(sizeof...(Args)), 1))
        {
            Guard("its result", [&] { result.emplace(Type<Result>::Read(GetState(), -1)); });
            detail::Pop(GetState(), 1);
        }
        return result;
    }

    // Compiles and runs a piece of source, as a console does. The Ref holds its first result (nil without one); empty:
    // it failed.
    std::optional<Ref> Run(const std::string& name, const std::string& source);

    // A field of a table; an invalid Ref when it is nil or `table` is not a table.
    Ref GetField(const Ref& table, std::string_view name);
    // A value as one of C++. Empty: it is of another type, which is reported as a mistake in `what`.
    template <typename T> std::optional<T> Read(const Ref& value, std::string_view what)
    {
        std::optional<T> result;
        BeginCall(value); // only pushes it
        Guard(what, [&] { result.emplace(Type<T>::Read(GetState(), -1)); });
        detail::Pop(GetState(), 1);
        return result;
    }

    void Report(const Error& error);
    // The last error reported, until ClearError.
    const std::optional<Error>& GetError() const;
    void ClearError();
    // Whether the last call from the engine went beyond VmDesc::callLimit, also where a script caught the error, or the
    // time went into a function of the engine or into jobs.
    bool WasLate() const;

    // Starts math.random anew.
    void Seed(u32 seed);

    // Spends up to `budgetMs` on collecting garbage. Call it once a frame, where time is left: the less remains for the
    // collector to do while scripts allocate, the steadier they run.
    void CollectGarbage(double budgetMs);
    void CollectAllGarbage();
    VmStats GetStats() const;
    const VmDesc& GetDesc() const;

    // Watches which functions the time of the calls goes to, by samples; scripts run slower meanwhile. The end gives
    // the functions, the one with the most time of its own first. One the compiler put into its caller counts there.
    void StartProfile();
    std::vector<FunctionTime> StopProfile();

    // The machine itself, for the conversions of Type.h and the engine's own modules.
    lua_State* GetState() const;
    static Vm& Of(lua_State* lua);
    Ref TakeTop(lua_State* lua); // pops the value on top of a stack of this machine
    void Push(lua_State* lua, const Ref& ref) const;

    struct Impl;
    Impl& GetImpl() { return *mImpl; }

private:
    friend class Ref;

    void SetService(u32 index, void* service);
    void* GetService(u32 index) const;
    void BeginCall(const Ref& function);
    bool EndCall(int arguments, int results);
    // Runs a conversion outside a script's call; a failure is reported as one of `what`.
    void Guard(std::string_view what, const std::function<void()>& convert);
    void Release(int id);

    std::unique_ptr<Impl> mImpl;
};

inline void Ref::Reset()
{
    if (mVm)
    {
        std::exchange(mVm, nullptr)->Release(mId);
    }
}

// A value of any type, kept by the engine and given back unchanged.
template <> struct Type<Ref>
{
    static std::string Name() { return "any"; }
    static Ref Read(lua_State* lua, int index);
    static void Push(lua_State* lua, const Ref& value);
};

} // namespace air::script
