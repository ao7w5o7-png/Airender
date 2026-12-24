#include "air/script/Vm.h"

#include "Compile.h"
#include "VmImpl.h"

#include "air/core/Assert.h"
#include "air/core/Memory.h"
#include "air/core/Profiler.h"
#include "air/core/TaskSystem.h"
#include "air/script/Modules.h"

#include <Luau/CodeGen.h>

#include <algorithm>
#include <atomic>
#include <cstring>

namespace air::script
{

namespace
{

using Clock = std::chrono::steady_clock;

constexpr int kInterruptsPerCheck = 1000; // loops and calls between two looks at the clock

double Milliseconds(Clock::duration duration)
{
    return std::chrono::duration<double, std::milli>(duration).count();
}

void* Allocate(void* userData, void* pointer, size_t oldBytes, size_t newBytes)
{
    Vm::Impl& vm = *static_cast<Vm::Impl*>(userData);
    size_t& used = vm.stats.memoryBytes;
    if (newBytes == 0)
    {
        memory::Free(pointer);
        used -= oldBytes;
        return nullptr;
    }
    // Only a script's call can take a refusal: it ends as an error there. What the engine hands over between calls
    // (arguments, results) may go beyond the limit, and the next call that wants more pays for it.
    if (vm.depth > 0 && newBytes > oldBytes && used + (newBytes - oldBytes) > vm.desc.memoryLimit)
    {
        return nullptr; // "not enough memory" in the script
    }
    void* block = memory::Allocate(newBytes);
    if (!block)
    {
        return nullptr;
    }
    if (pointer)
    {
        std::memcpy(block, pointer, std::min(oldBytes, newBytes));
        memory::Free(pointer);
    }
    used += newBytes - oldBytes;
    vm.stats.peakMemoryBytes = std::max(vm.stats.peakMemoryBytes, used);
    return block;
}

// Called at every loop and call of a script while VmDesc::callLimit is set.
void Interrupt(lua_State* lua, int gc)
{
    Vm::Impl& vm = Vm::Of(lua).GetImpl();
    if (gc >= 0 || vm.depth == 0 || --vm.untilCheck > 0)
    {
        return;
    }
    if (!vm.IsOverdue())
    {
        vm.untilCheck = kInterruptsPerCheck;
        return;
    }
    vm.untilCheck = 0; // a script that catches the error gets the next one at once
    vm.late = true;
    lua_checkstack(lua, 4);
    luaL_error(lua, "the call took longer than %g s: is this an endless loop?", vm.desc.callLimit);
}

// Called there while a profile runs.
void InterruptProfiled(lua_State* lua, int gc)
{
    Vm::Impl& vm = Vm::Of(lua).GetImpl();
    if (gc >= 0 || vm.depth == 0)
    {
        return;
    }
    vm.profile->Stop(lua);
    if (vm.desc.callLimit > 0.0)
    {
        Interrupt(lua, gc);
    }
}

// A value in a trace, short.
std::string Describe(lua_State* lua, int index)
{
    switch (lua_type(lua, index))
    {
    case LUA_TNIL: return "nil";
    case LUA_TBOOLEAN: return lua_toboolean(lua, index) ? "true" : "false";
    case LUA_TNUMBER: return std::format("{:.6g}", lua_tonumber(lua, index));
    case LUA_TVECTOR:
    {
        const float* v = lua_tovector(lua, index);
        return std::format("({:.4g}, {:.4g}, {:.4g})", v[0], v[1], v[2]);
    }
    case LUA_TSTRING:
    {
        size_t length = 0;
        const char* text = lua_tolstring(lua, index, &length);
        return std::format("\"{}{}\"", std::string_view(text, std::min<size_t>(length, 32)), length > 32 ? "..." : "");
    }
    case LUA_TLIGHTUSERDATA:
    {
        const int tag = lua_lightuserdatatag(lua, index);
        const char* name = lua_getlightuserdataname(lua, tag);
        return std::format("{} {}", name ? name : "userdata",
                           reinterpret_cast<uintptr_t>(lua_tolightuserdatatagged(lua, index, tag)));
    }
    default: return luaL_typename(lua, index);
    }
}

// The handler of failing calls: runs where the error happened, before the stack unwinds.
int HandleError(lua_State* lua)
{
    Error& error = Vm::Of(lua).GetImpl().pending;
    size_t length = 0;
    const char* message = luaL_tolstring(lua, 1, &length);
    error.message.assign(message, length);
    error.trace = Trace(lua, 1);
    return 1;
}

int Print(lua_State* lua)
{
    std::string text;
    for (int i = 1, count = lua_gettop(lua); i <= count; ++i)
    {
        size_t length = 0;
        const char* value = luaL_tolstring(lua, i, &length);
        text += i > 1 ? " " : "";
        text.append(value, length);
        lua_pop(lua, 1);
    }
    lua_Debug caller{};
    if (lua_getinfo(lua, 1, "sl", &caller) && caller.currentline > 0)
    {
        text += std::format("  ({}:{})", caller.short_src, caller.currentline);
    }
    LogMessage(LogLevel::Info, "Script", text);
    return 0;
}

// The language's libraries without what reaches outside or changes the rules under running code.
void OpenLibraries(lua_State* lua)
{
    luaL_openlibs(lua);
    for (const char* name : {"os", "getfenv", "setfenv", "newproxy", "collectgarbage", "gcinfo", "loadstring"})
    {
        lua_pushnil(lua);
        lua_setglobal(lua, name);
    }
    lua_pushcfunction(lua, Print, "print");
    lua_setglobal(lua, "print");
    lua_pushcfunction(lua, Modules::Require, "require");
    lua_setglobal(lua, "require");
}

// The seed is the machine's: a script that sets it would change the numbers of all others. Returns the reference of the
// function that sets it.
int TakeSeeder(lua_State* lua)
{
    lua_getglobal(lua, "math");
    lua_getfield(lua, -1, "randomseed");
    const int seeder = lua_ref(lua, -1);
    lua_pop(lua, 1);
    lua_pushnil(lua);
    lua_setfield(lua, -2, "randomseed");
    lua_pop(lua, 1);
    return seeder;
}

// Pushes the table that holds a module's functions, made where it is missing.
void PushModuleTable(lua_State* lua, const std::string& name)
{
    const size_t dot = name.find('.');
    const std::string global = name.substr(0, dot);
    lua_getglobal(lua, global.c_str());
    if (!lua_istable(lua, -1))
    {
        lua_pop(lua, 1);
        lua_newtable(lua);
        lua_pushvalue(lua, -1);
        lua_setglobal(lua, global.c_str());
    }
    if (dot != std::string::npos)
    {
        lua_newtable(lua);
        lua_pushvalue(lua, -1);
        lua_setfield(lua, -3, name.c_str() + dot + 1);
        lua_remove(lua, -2);
    }
}

void OpenApi(lua_State* lua, const Api& api)
{
    for (const ApiType& type : api.GetTypes())
    {
        if (type.handleTag)
        {
            lua_setlightuserdataname(lua, type.handleTag, type.name.c_str());
        }
    }
    for (const ApiModule& module : api.GetModules())
    {
        PushModuleTable(lua, module.GetName());
        for (const ApiFunction& function : module.GetFunctions())
        {
            lua_pushcfunction(lua, function.call, function.fullName.c_str());
            lua_setfield(lua, -2, function.name.c_str());
        }
        for (const ApiConstant& constant : module.GetConstants())
        {
            lua_pushnumber(lua, constant.value);
            lua_setfield(lua, -2, constant.name.c_str());
        }
        lua_pop(lua, 1);
    }
    // luaL_sandbox makes the globals' own tables read-only, not the ones inside them.
    for (const ApiModule& module : api.GetModules())
    {
        if (const size_t dot = module.GetName().find('.'); dot != std::string::npos)
        {
            lua_getglobal(lua, module.GetName().substr(0, dot).c_str());
            lua_getfield(lua, -1, module.GetName().c_str() + dot + 1);
            lua_setreadonly(lua, -1, true);
            lua_pop(lua, 2);
        }
    }
}

} // namespace

std::string Trace(lua_State* lua, int level)
{
    constexpr int kLevels = 24;
    constexpr int kLevelsWithLocals = 3;
    constexpr int kLocals = 8;
    std::string trace;
    lua_Debug call{};
    for (int shown = 0; shown < kLevels && lua_getinfo(lua, level, "sln", &call); ++level, ++shown)
    {
        trace += trace.empty() ? "  " : "\n  ";
        const bool native = call.what && call.what[0] == 'C';
        trace += native ? std::string("engine") : std::format("{}:{}", call.short_src, call.currentline);
        trace += call.name ? std::format(" in {}", call.name) : native ? "" : " in the module's body";
        if (native || shown >= kLevelsWithLocals)
        {
            continue;
        }
        std::string locals;
        lua_checkstack(lua, 4);
        for (int i = 1; i <= kLocals; ++i)
        {
            const char* name = lua_getlocal(lua, level, i);
            if (!name)
            {
                break;
            }
            locals += std::format("{}{} = {}", locals.empty() ? "" : ", ", name, Describe(lua, -1));
            lua_pop(lua, 1);
        }
        trace += locals.empty() ? "" : " (" + locals + ")";
    }
    return trace;
}

bool Vm::Impl::Load(lua_State* lua, const std::string& chunkName, const std::string& bytecode)
{
    if (luau_load(lua, chunkName.c_str(), bytecode.data(), bytecode.size(), 0) != 0)
    {
        return false;
    }
    if (nativeCode)
    {
        Luau::CodeGen::CompilationOptions options;
        options.flags = desc.native == NativeCode::Marked ? unsigned(Luau::CodeGen::CodeGen_OnlyNativeModules)
                                                          : unsigned(Luau::CodeGen::CodeGen_ColdFunctions);
        Luau::CodeGen::CompilationStats compiled;
        // A function the generator cannot take stays interpreted.
        Luau::CodeGen::compile(lua, -1, options, &compiled);
        stats.nativeCodeBytes += compiled.nativeCodeSizeBytes;
        stats.nativeFunctions += compiled.functionsCompiled;
        stats.functions += compiled.functionsTotal;
    }
    return true;
}

bool Vm::Impl::Call(lua_State* lua, int arguments, int results)
{
    // The handler lies below the function.
    const int base = lua_gettop(lua) - arguments;
    lua_getref(lua, handler);
    lua_insert(lua, base);
    const bool outermost = depth++ == 0;
    if (outermost && desc.callLimit > 0.0)
    {
        deadline =
            Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(desc.callLimit));
        helpedNs = TaskSystem::GetHelpedNs();
        untilCheck = kInterruptsPerCheck;
        late = false;
    }
    if (outermost && profile)
    {
        profile->Enter();
    }
    pending = {};
    const int status = lua_pcall(lua, arguments, results, base);
    --depth;
    if (outermost && desc.callLimit > 0.0)
    {
        late = late || IsOverdue(); // no loop of a script: a job, or a function of the engine
    }
    if (outermost && profile)
    {
        profile->Leave();
    }
    lua_remove(lua, base);
    if (status == LUA_OK)
    {
        return true;
    }
    if (pending.message.empty()) // the handler itself had no memory left
    {
        const char* message = lua_tostring(lua, -1);
        pending.message = message ? message : "unknown error";
    }
    if (status == LUA_ERRMEM)
    {
        pending.message += std::format(": the machine's limit is {} MB", desc.memoryLimit >> 20);
    }
    lua_pop(lua, 1);
    return false;
}

bool Vm::Impl::IsOverdue() const
{
    const std::chrono::nanoseconds helped(TaskSystem::GetHelpedNs() - helpedNs);
    return Clock::now() - helped >= deadline;
}

Vm::Vm(const VmDesc& desc) : mImpl(std::make_unique<Impl>())
{
    Impl& vm = *mImpl;
    vm.desc = desc;
    lua_State* lua = lua_newstate(Allocate, &vm);
    AIR_CHECK(lua, "no memory for a script machine");
    vm.state = lua;
    lua_callbacks(lua)->userdata = this;
    Provide(this);
    if (desc.callLimit > 0.0)
    {
        lua_callbacks(lua)->interrupt = Interrupt;
    }
    if (desc.native != NativeCode::Off && Luau::CodeGen::isSupported())
    {
        Luau::CodeGen::create(lua);
        vm.nativeCode = true;
    }
    OpenLibraries(lua);
    vm.seeder = TakeSeeder(lua);
    Seed(desc.seed);
    if (desc.api)
    {
        OpenApi(lua, *desc.api);
    }
    lua_pushcfunction(lua, HandleError, "error handler");
    vm.handler = lua_ref(lua, -1);
    lua_pop(lua, 1);
    // The globals are read-only from here on, which also lets the machine resolve `air.physics.castRay` when it loads a
    // function and not at every call.
    luaL_sandbox(lua);
    vm.bytesAfterCollection = vm.stats.memoryBytes;
}

Vm::~Vm()
{
    AIR_CHECK(mImpl->refs == 0, "{} script::Ref outlive their machine", mImpl->refs);
    lua_close(mImpl->state);
}

Vm& Vm::Of(lua_State* lua)
{
    return *static_cast<Vm*>(lua_callbacks(lua)->userdata);
}

lua_State* Vm::GetState() const
{
    return mImpl->state;
}

const VmDesc& Vm::GetDesc() const
{
    return mImpl->desc;
}

bool Vm::WasLate() const
{
    return mImpl->late;
}

VmStats Vm::GetStats() const
{
    return mImpl->stats;
}

void Vm::StartProfile()
{
    AIR_CHECK(mImpl->depth == 0, "a profile starts between two calls of scripts");
    StopProfile();
    // An empty loop without the profile's stops and with them: what they cost, in ticks.
    constexpr int kStops = 400;
    const std::optional<Ref> loop = Run("profile", std::format("return function() for _ = 1, {} do end end", kStops));
    if (!loop)
    {
        return; // no memory: reported
    }
    const auto measure = [&]
    {
        u64 best = ~u64(0);
        for (int run = 0; run < 20; ++run)
        {
            const u64 start = Profile::Ticks();
            Call(*loop);
            best = std::min(best, Profile::Ticks() - start);
        }
        return double(best) / kStops;
    };
    const double without = measure();
    mImpl->profile = std::make_unique<Profile>(0.0);
    lua_callbacks(mImpl->state)->interrupt = InterruptProfiled;
    mImpl->profile = std::make_unique<Profile>(std::max(0.0, measure() - without));
}

std::vector<FunctionTime> Vm::StopProfile()
{
    AIR_CHECK(mImpl->depth == 0, "a profile stops between two calls of scripts");
    lua_callbacks(mImpl->state)->interrupt = mImpl->desc.callLimit > 0.0 ? Interrupt : nullptr;
    const std::unique_ptr<Profile> profile = std::move(mImpl->profile);
    return profile ? profile->GetFunctions() : std::vector<FunctionTime>();
}

void Vm::SetService(u32 index, void* service)
{
    AIR_CHECK(index < Impl::kMaxServices, "too many kinds of script services");
    mImpl->services[index] = service;
}

void* Vm::GetService(u32 index) const
{
    return index < Impl::kMaxServices ? mImpl->services[index] : nullptr;
}

Ref Vm::TakeTop(lua_State* lua)
{
    if (lua_isnil(lua, -1))
    {
        lua_pop(lua, 1);
        return {};
    }
    Ref ref(*this, lua_ref(lua, -1));
    lua_pop(lua, 1);
    ++mImpl->refs;
    return ref;
}

void Vm::Push(lua_State* lua, const Ref& ref) const
{
    AIR_CHECK(!ref.IsValid() || ref.mVm == this, "a script::Ref belongs to another machine");
    ref.IsValid() ? void(lua_getref(lua, ref.mId)) : lua_pushnil(lua);
}

void Vm::Release(int id)
{
    lua_unref(mImpl->state, id);
    --mImpl->refs;
}

void Vm::BeginCall(const Ref& function)
{
    lua_checkstack(mImpl->state, LUA_MINSTACK);
    Push(mImpl->state, function);
}

bool Vm::EndCall(int arguments, int results)
{
    if (mImpl->Call(mImpl->state, arguments, results))
    {
        return true;
    }
    Report(mImpl->pending);
    return false;
}

void Vm::Guard(std::string_view what, const std::function<void()>& convert)
{
    const int top = lua_gettop(mImpl->state);
    try
    {
        convert();
        return;
    }
    catch (const detail::Mismatch& mismatch)
    {
        Report({std::format("{}{}: {}", what, mismatch.path, mismatch.what()), {}});
    }
    catch (const Failure& failure)
    {
        Report({std::format("{}: {}", what, failure.what()), {}});
    }
    lua_settop(mImpl->state, top); // without the fields it was in the middle of
}

std::optional<Ref> Vm::Run(const std::string& name, const std::string& source)
{
    lua_State* lua = mImpl->state;
    const Compiled compiled = Compile("=" + name, source, {});
    if (!compiled.error.empty())
    {
        Report({compiled.error, {}});
        return std::nullopt;
    }
    if (!mImpl->Load(lua, "=" + name, compiled.bytecode))
    {
        Report({lua_tostring(lua, -1), {}});
        lua_pop(lua, 1);
        return std::nullopt;
    }
    if (!EndCall(0, 1))
    {
        return std::nullopt;
    }
    return TakeTop(lua);
}

Ref Vm::GetField(const Ref& table, std::string_view name)
{
    lua_State* lua = mImpl->state;
    lua_checkstack(lua, LUA_MINSTACK);
    Push(lua, table);
    if (!lua_istable(lua, -1))
    {
        lua_pop(lua, 1);
        return {};
    }
    detail::PushString(lua, name);
    lua_rawget(lua, -2);
    lua_remove(lua, -2);
    return TakeTop(lua);
}

void Vm::Report(const Error& error)
{
    Impl& vm = *mImpl;
    ++vm.stats.errors;
    vm.last = error;
    if (vm.desc.onError)
    {
        vm.desc.onError(error);
        return;
    }
    // An error in a step comes back at every step: the first, the tenth, the hundredth ... are worth a line.
    vm.repeats = error.message == vm.repeated ? vm.repeats + 1 : 1;
    vm.repeated = error.message;
    u64 power = vm.repeats;
    while (power % 10 == 0)
    {
        power /= 10;
    }
    if (power == 1)
    {
        AIR_LOG(Error, "Script", "{}{}{}{}", error.message,
                vm.repeats > 1 ? std::format(" ({} times)", vm.repeats) : std::string(),
                error.trace.empty() ? "" : "\n", vm.repeats > 1 ? std::string() : error.trace);
    }
}

const std::optional<Error>& Vm::GetError() const
{
    return mImpl->last;
}

void Vm::ClearError()
{
    mImpl->last.reset();
}

void Vm::Seed(u32 seed)
{
    lua_State* lua = mImpl->state;
    lua_checkstack(lua, LUA_MINSTACK);
    lua_getref(lua, mImpl->seeder);
    lua_pushinteger(lua, int(seed));
    lua_call(lua, 1, 0);
}

void Vm::CollectGarbage(double budgetMs)
{
    AIR_PROFILE_SCOPE("Script.CollectGarbage");
    constexpr int kStepKilobytes = 32;
    Impl& vm = *mImpl;
    lua_State* lua = vm.state;
    const Clock::time_point start = Clock::now();
    // A new cycle once the heap has grown by a quarter: long before the collector would start one by itself (at twice
    // the live data) and do its work in the middle of a step.
    if (lua_gc(lua, LUA_GCISPAUSED, 0) && vm.stats.memoryBytes < vm.bytesAfterCollection + vm.bytesAfterCollection / 4)
    {
        vm.stats.collectMs = 0.0;
        return;
    }
    do
    {
        if (lua_gc(lua, LUA_GCSTEP, kStepKilobytes)) // a cycle ended
        {
            vm.bytesAfterCollection = vm.stats.memoryBytes;
            break;
        }
    } while (Milliseconds(Clock::now() - start) < budgetMs);
    vm.stats.collectMs = Milliseconds(Clock::now() - start);
}

void Vm::CollectAllGarbage()
{
    lua_gc(mImpl->state, LUA_GCCOLLECT, 0);
    mImpl->bytesAfterCollection = mImpl->stats.memoryBytes;
}

Ref Type<Ref>::Read(lua_State* lua, int index)
{
    lua_pushvalue(lua, index);
    return Vm::Of(lua).TakeTop(lua);
}

void Type<Ref>::Push(lua_State* lua, const Ref& value)
{
    Vm::Of(lua).Push(lua, value);
}

namespace detail
{

u32 NextServiceIndex()
{
    static std::atomic<u32> next{0};
    return next.fetch_add(1, std::memory_order_relaxed);
}

} // namespace detail

} // namespace air::script
