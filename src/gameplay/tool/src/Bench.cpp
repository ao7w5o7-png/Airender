#include "Bench.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <format>
#include <utility>
#include <vector>

namespace air::gameplay
{

namespace
{

using Clock = std::chrono::steady_clock;

constexpr int kRuns = 7; // the best of them counts: the others met other work on this machine

// main.luau returns a function for each of kCases: it does `count` of what its name says.
constexpr const char* kMain = R"(--!strict
local World = require("@air/world")
local sum = require("./sum")

type Mover = World.Entity & { position: vector, velocity: vector }
type State = { world: World.World, body: Body }

local kPart = 5000

local move: World.System = {
    name = "move",
    query = { "position", "velocity" },
    step = function(_, dt: number, movers: { Mover })
        for _, mover in movers do
            local velocity: vector = mover.velocity
            local position: vector = mover.position + velocity * dt
            if position.y < 0 then
                position = vector.create(position.x, -position.y, position.z)
                mover.velocity = vector.create(velocity.x, -velocity.y, velocity.z)
            end
            mover.position = position
        end
    end,
}

return {
    start = function(): State
        local world = World.new({ systems = { move } })
        for index = 1, 10000 do
            world:spawn({ position = vector.create(index, 1, 0), velocity = vector.create(0, -1, 0) })
        end
        return { world = world, body = air.physics.createBox(vector.one, { motion = "static" }) }
    end,
    ["move an entity in a system"] = function(state: State, count: number)
        for _ = 1, count // 10000 do
            state.world:step(1 / 60)
        end
    end,
    ["spawn and remove an entity"] = function(_: State, count: number)
        local world = World.new({ systems = { move } })
        for _ = 1, count do
            world:remove(world:spawn({ position = vector.zero, velocity = vector.zero }))
        end
    end,
    ["allocate a table of three fields"] = function(_: State, count: number)
        local last
        for index = 1, count do
            last = { x = index, y = index, z = index }
        end
        return last
    end,
    ["add up a square root"] = function(_: State, count: number)
        local total = 0
        for _ = 1, count // kPart do
            total += sum(kPart)
        end
        return total
    end,
    ["add up a square root, on all cores"] = function(_: State, count: number)
        local total = 0
        for _, part in air.jobs.map(sum, table.create(count // kPart, kPart)) do
            total += part
        end
        return total
    end,
    ["ask the engine for a body's position"] = function(state: State, count: number)
        local total = vector.zero
        for _ = 1, count do
            total += air.physics.position(state.body)
        end
        return total
    end,
    ["cast a ray"] = function(_: State, count: number)
        for _ = 1, count do
            assert(air.physics.castRay(vector.create(0, 5, 0), vector.create(0, -1, 0), 10))
        end
    end,
    nothing = function() end,
}
)";
constexpr const char* kSum = R"(--!strict
return function(count: number): number
    local total = 0
    for index = 1, count do
        total += math.sqrt(index)
    end
    return total
end
)";

constexpr const char* kCallScript = "call a script function from the engine";
constexpr std::pair<const char*, u32> kCases[] = {
    {"move an entity in a system", 100000},
    {"spawn and remove an entity", 10000},
    {"allocate a table of three fields", 200000},
    {"add up a square root", 1000000},
    {"add up a square root, on all cores", 20000000},
    {"ask the engine for a body's position", 200000},
    {"cast a ray", 20000},
    {kCallScript, 100000},
};

struct Mode
{
    const char* name;
    script::NativeCode native;
};
constexpr Mode kModes[] = {{"interpreted", script::NativeCode::Off}, {"native", script::NativeCode::All}};

double MillisecondsSince(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double At(const std::vector<double>& sorted, double part)
{
    return sorted[size_t(part * double(sorted.size() - 1))];
}

// Runs the game once more and says which functions its scripts spend their time in. It is a run of its own: watching
// costs time.
json::Value ProfileGame(const SessionDesc& desc, double seconds)
{
    constexpr size_t kShown = 12;
    Session session(desc);
    if (!session.Start())
    {
        return {};
    }
    script::Vm& vm = session.GetProgram().GetVm();
    vm.StartProfile();
    while (session.IsRunning() && session.GetTime() < seconds)
    {
        session.Step({});
        vm.CollectGarbage(0.5);
    }
    const std::vector<script::FunctionTime> functions = vm.StopProfile();
    double total = 1e-9; // ms: there may be nothing to divide
    for (const script::FunctionTime& function : functions)
    {
        total += function.ownMs;
    }
    json::Value report = json::Value::MakeArray();
    std::printf("\n%-12s %12s\n", "% of scripts", "with calls");
    for (const script::FunctionTime& function : functions)
    {
        json::Value entry;
        entry["module"] = function.module;
        entry["name"] = function.name;
        entry["line"] = function.line;
        entry["share"] = function.ownMs / total;
        entry["shareWithCalls"] = function.allMs / total;
        if (report.AsArray().size() < kShown)
        {
            std::printf("%-12.1f %12.1f  %s:%d %s\n", 100.0 * function.ownMs / total, 100.0 * function.allMs / total,
                        function.module.c_str(), function.line, function.name.c_str());
        }
        report.Push(std::move(entry));
    }
    return report;
}

} // namespace

json::Value BenchMachine(const script::Api& api)
{
    const auto scripts = std::make_shared<script::MemorySource>(
        std::map<std::string, std::string>{{"main.luau", kMain}, {"sum.luau", kSum}});
    json::Value report = json::Value::MakeObject();
    std::map<std::string, std::map<std::string, double>> nanoseconds;
    for (const Mode& mode : kModes)
    {
        Session session({.scripts = scripts, .api = &api, .native = mode.native});
        if (!session.Start())
        {
            return {};
        }
        script::Program& program = session.GetProgram();
        for (const auto& [name, count] : kCases)
        {
            double best = 1e30;
            for (int run = 0; run < kRuns; ++run)
            {
                const auto start = Clock::now();
                if (name == kCallScript)
                {
                    for (u32 i = 0; i < count; ++i)
                    {
                        program.Call("nothing");
                    }
                }
                else
                {
                    program.Call(name, count);
                }
                best = std::min(best, MillisecondsSince(start));
                program.GetVm().CollectAllGarbage();
            }
            nanoseconds[name][mode.name] = best * 1e6 / count;
            report["nanoseconds"][name][mode.name] = best * 1e6 / count;
        }
    }
    std::printf("%-40s %12s %12s\n", "ns each", kModes[0].name, kModes[1].name);
    for (const auto& [name, count] : kCases)
    {
        std::printf("%-40s %12.1f %12.1f\n", name, nanoseconds[name][kModes[0].name],
                    nanoseconds[name][kModes[1].name]);
    }
    return report;
}

json::Value BenchGame(const SessionDesc& given, double seconds)
{
    json::Value report = json::Value::MakeObject();
    std::printf("%-12s %12s %12s %12s %12s\n", "ms a step", "scripts", "the worst", "physics", "memory, MB");
    for (const Mode& mode : kModes)
    {
        SessionDesc desc = given;
        desc.native = mode.native;
        Session session(desc);
        if (!session.Start())
        {
            return {};
        }
        std::vector<double> scripts;
        double physics = 0.0;
        while (session.GetTime() < seconds)
        {
            session.Step({});
            if (!session.IsRunning()) // it took too long, and has said so
            {
                return {};
            }
            scripts.push_back(session.GetStats().scriptMs);
            physics += session.GetStats().physicsMs;
            session.GetProgram().GetVm().CollectGarbage(0.5);
        }
        std::sort(scripts.begin(), scripts.end());
        const double memory = double(session.GetProgram().GetVm().GetStats().peakMemoryBytes) / double(1 << 20);
        json::Value& entry = report[mode.name];
        entry["steps"] = u64(scripts.size());
        entry["scriptMs"] = At(scripts, 0.5);
        entry["scriptMsWorst"] = scripts.back();
        entry["physicsMs"] = physics / double(scripts.size());
        entry["memoryMegabytes"] = memory;
        std::printf("%-12s %12.4f %12.4f %12.4f %12.1f\n", mode.name, At(scripts, 0.5), scripts.back(),
                    physics / double(scripts.size()), memory);
    }
    report["functions"] = ProfileGame(given, seconds);
    return report;
}

} // namespace air::gameplay
