#pragma once

// Where scripts spend their time: Vm::StartProfile.

#include "air/script/Vm.h"

#include <lua.h>

#include <map>
#include <string>
#include <vector>

namespace air::script
{

// The machine stops at every call, every return and every turn of a loop, so what passed between two such stops was
// spent in one function. Each stop reads a clock; every 10 us or so one looks at the calls and gives them the time.
class Profile
{
public:
    // `stopCost`, in ticks, is taken off for each stop: a loop has many of them, a costly engine function none.
    explicit Profile(double stopCost);

    // The processor's own counter: a clock of the system would cost more than most of what is measured.
    static u64 Ticks();

    // The outermost call begins and ends: the time between two of them belongs to nobody.
    void Enter()
    {
        mRunning.clear();
        mSince = Ticks();
    }
    void Leave() { mSpent += Ticks() - mSince; }
    void Stop(lua_State* lua)
    {
        ++mStops;
        if (mRunning.empty() || mRunning.back() != lua)
        {
            Switch(lua);
        }
        if (const u64 spent = mSpent + Ticks() - mSince; spent > mInterval)
        {
            Give(spent);
        }
    }
    std::vector<FunctionTime> GetFunctions() const; // the most time of their own first

private:
    void Switch(lua_State* lua);
    void Give(u64 spent);

    std::map<std::string, FunctionTime> mFunctions; // by module and line
    std::vector<lua_State*> mRunning;               // the coroutine that runs, last, and those that wait for it
    double mTicksPerMs = 0.0;
    double mStopCost = 0.0;
    u64 mInterval = 0; // until the next look
    u32 mRandom = 1;
    u64 mSince = 0;
    u64 mSpent = 0; // before mSince, not given to a function yet
    u64 mStops = 0; // in that time
};

} // namespace air::script
