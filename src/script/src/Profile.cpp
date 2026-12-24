#include "Profile.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <iterator>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <x86intrin.h>
#endif

namespace air::script
{

u64 Profile::Ticks()
{
#if defined(_M_X64) || defined(__x86_64__)
    return __rdtsc();
#elif defined(_M_ARM64)
    return u64(_ReadStatusReg(ARM64_CNTVCT));
#elif defined(__aarch64__)
    u64 ticks = 0;
    asm volatile("mrs %0, cntvct_el0" : "=r"(ticks));
    return ticks;
#else
    return u64(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

Profile::Profile(double stopCost) : mStopCost(stopCost)
{
    using Clock = std::chrono::steady_clock;
    const Clock::time_point start = Clock::now();
    const u64 ticks = Ticks();
    std::chrono::duration<double, std::milli> passed{};
    while (passed.count() < 0.2)
    {
        passed = Clock::now() - start;
    }
    mTicksPerMs = double(Ticks() - ticks) / passed.count();
}

// A coroutine stops in the call that resumes another one, and again when it goes on. So one that is not known yet was
// resumed by the last, and when a known one runs, those it resumed have given back or are gone.
void Profile::Switch(lua_State* lua)
{
    const auto known = std::ranges::find(mRunning, lua);
    if (known == mRunning.end())
    {
        mRunning.push_back(lua);
    }
    else
    {
        mRunning.erase(known + 1, mRunning.end());
    }
}

void Profile::Give(u64 spent)
{
    const double ms = std::max(0.0, double(spent) - double(mStops) * mStopCost) / mTicksPerMs;
    std::vector<const FunctionTime*> seen; // one that calls itself is there once
    lua_Debug call{};
    for (size_t i = mRunning.size(); i-- > 0;)
    {
        for (int level = 0; lua_getinfo(mRunning[i], level, "sn", &call); ++level)
        {
            if (call.what[0] == 'C')
            {
                continue; // an engine function that calls a script, or the one that resumes a coroutine
            }
            FunctionTime& function = mFunctions[std::format("{}:{}", call.short_src, call.linedefined)];
            if (function.module.empty())
            {
                function = {.module = call.short_src, .name = call.name ? call.name : "", .line = call.linedefined};
            }
            function.ownMs += seen.empty() ? ms : 0.0;
            if (std::ranges::find(seen, &function) == seen.end())
            {
                function.allMs += ms;
                seen.push_back(&function);
            }
        }
    }
    // Steps of a game are alike: looks as regular as they are would meet the same functions every time.
    mRandom = mRandom * 1664525 + 1013904223;
    mInterval = u64(0.02 * mTicksPerMs * (mRandom >> 16) / 65536.0);
    mStops = 0;
    mSpent = 0;
    mSince = Ticks(); // what this took is not the scripts'
}

std::vector<FunctionTime> Profile::GetFunctions() const
{
    std::vector<FunctionTime> functions;
    std::ranges::transform(mFunctions, std::back_inserter(functions), [](const auto& entry) { return entry.second; });
    std::ranges::stable_sort(functions, std::greater(), &FunctionTime::ownMs);
    return functions;
}

} // namespace air::script
