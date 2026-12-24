// air.testing: the engine's side of a game that a test plays (library/play.luau).

#include "Modules.h"

#include "air/gameplay/Bind.h"

namespace air::gameplay
{

namespace
{

Services& Testing(Services& services)
{
    if (!services.IsTesting())
    {
        script::Fail("air.testing is there for tests: in a game the engine makes the world and moves it on");
    }
    return services;
}

void Reset(Services& services, script::Vm& vm, const std::optional<StageSetup>& scene,
           const std::optional<Controls>& controls)
{
    const StageSetup setup = scene.value_or(StageSetup{});
    const Controls keys = controls.value_or(Controls{});
    std::string fault = Services::FindFault(setup);
    fault = fault.empty() ? Services::FindFault(keys) : fault;
    if (!fault.empty())
    {
        script::Fail("{}", fault);
    }
    fault = Testing(services).Reset(setup, keys, vm);
    if (!fault.empty())
    {
        script::Fail("{}", fault);
    }
}

void Begin(Services& services, const std::optional<std::map<std::string, Vec3>>& actions)
{
    Input& input = Testing(services).GetInput();
    Actions values(input.GetNames().size());
    for (const auto& [name, value] : actions.value_or(std::map<std::string, Vec3>()))
    {
        const int action = input.Find(name);
        if (action < 0)
        {
            script::Fail("no action is called \"{}\"", name);
        }
        values[action] = {value.x, value.y};
    }
    input.Step(values);
    services.BeginStep();
}

std::vector<Touch> Finish(Services& services)
{
    return Testing(services).EndStep();
}

} // namespace

void AddTestingModule(script::Api& api)
{
    api.Module("air.testing",
               "What @air/play is made of: a test's own world, moved on by the test. Every test starts in "
               "an empty one.")
        .Function<&Reset>("reset", "scene, controls", "A new, empty world, with nothing to be seen.")
        .Function<&Begin>("begin", "actions", "Begins a step in which the player does this and nothing else.")
        .Function<&Finish>("finish", "", "Moves the bodies on and ends the step. What touched in it.");
}

} // namespace air::gameplay
