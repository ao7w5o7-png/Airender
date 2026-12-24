#include "air/gameplay/Services.h"

#include "air/core/Log.h"
#include "air/core/TaskSystem.h"

#include <cmath>
#include <format>

namespace air::gameplay
{

namespace
{

physics::WorldDesc WorldOf(const ServicesDesc& desc, TaskSystem& tasks)
{
    physics::WorldDesc world = desc.physics;
    world.tasks = world.tasks ? world.tasks : &tasks;
    return world;
}

} // namespace

Services::Services(const ServicesDesc& desc)
    : mTasks(desc.tasks ? *desc.tasks : TaskSystem::Current()), mPhysics(WorldOf(desc, mTasks)), mLevel(desc.level),
      mTesting(desc.testing), mSounds(desc.assets, desc.mixer)
{
}

std::string Services::FindFault(const StageSetup& scene)
{
    constexpr u64 kMostThings = 1'000'000;
    u64 things = 0;
    for (const auto& [name, model] : scene.models)
    {
        things += model.count;
        if (model.shape.has_value() == !model.file.empty())
        {
            return std::format("scene.models.{}: a model has either a `shape` or a `file`", name);
        }
        if (!model.file.empty() && !script::IsInside(model.file))
        {
            return std::format("scene.models.{}: \"{}\" is no path below the assets' folder", name, model.file);
        }
    }
    if (things > kMostThings)
    {
        return std::format("scene.models: {} things at the same time, more than {}", things, kMostThings);
    }
    if (!scene.level.empty() && !script::IsInside(scene.level))
    {
        return std::format("scene.level: \"{}\" is no path below the assets' folder", scene.level);
    }
    for (const auto& [name, value] : scene.parameters)
    {
        if (!std::isfinite(value))
        {
            return std::format("scene.parameters: {} cannot be {}", name, value);
        }
    }
    return {};
}

std::string Services::FindFault(const Controls& controls)
{
    for (const auto& [name, control] : controls)
    {
        if (control.IsMouse() && control != Control{.mouse = control.mouse})
        {
            return std::format("controls.{}: the mouse makes an action of its own, without keys or a stick", name);
        }
    }
    return {};
}

std::string Services::Reset(const StageSetup& scene, const Controls& controls, script::Vm& vm)
{
    mBodies.reset();
    mWorld = std::make_unique<physics::World>(mPhysics);
    mBodies = std::make_unique<Bodies>(*mWorld);
    mStage.Reset(scene);
    mSounds.StopAll();
    mInput = {};
    mInput.Reset(controls);
    vm.Provide(this);
    vm.Provide(mWorld.get());
    vm.Provide(mBodies.get());
    vm.Provide(&mStage);
    vm.Provide(&mSounds);
    vm.Provide(&mInput);
    vm.Provide(&mTasks);
    if (!scene.solidLevel || scene.level.empty())
    {
        return {};
    }
    if (!mLevel)
    {
        AIR_LOG(Warning, "Game", "nothing here makes bodies of the level '{}': all fall through it", scene.level);
        return {};
    }
    return mLevel(scene, *mWorld);
}

void Services::Clear(script::Vm& vm)
{
    vm.Provide<Services>(nullptr);
    vm.Provide<physics::World>(nullptr);
    vm.Provide<Bodies>(nullptr);
    vm.Provide<Stage>(nullptr);
    vm.Provide<Sounds>(nullptr);
    vm.Provide<Input>(nullptr);
    vm.Provide<TaskSystem>(nullptr);
    mSounds.StopAll();
    mStage.Reset({});
    mBodies.reset();
    mWorld.reset();
}

void Services::BeginStep()
{
    mStage.BeginStep(*mWorld);
}

const std::vector<Touch>& Services::EndStep()
{
    mWorld->Step();
    mTouches.clear();
    for (const physics::Contact& contact : mWorld->Contacts())
    {
        if (contact.phase == physics::ContactPhase::Persisted ||
            !((contact.userDataA | contact.userDataB) & kTellsTouches))
        {
            continue;
        }
        const Touch touch{contact.a,
                          contact.b,
                          OwnerOf(contact.userDataA),
                          OwnerOf(contact.userDataB),
                          contact.phase == physics::ContactPhase::Began,
                          contact.point,
                          contact.normal,
                          contact.relativeVelocity,
                          contact.impulse,
                          contact.surfaceB};
        if (contact.userDataA & kTellsTouches)
        {
            mTouches.push_back(touch);
        }
        if (contact.userDataB & kTellsTouches)
        {
            mTouches.push_back({touch.otherBody, touch.body, touch.otherOwner, touch.owner, touch.began, touch.point,
                                touch.normal * -1.0f, touch.relativeVelocity * -1.0f, touch.impulse, contact.surfaceA});
        }
    }
    mStage.EndStep();
    mSounds.Step(*mWorld, physics::kStepSeconds);
    return mTouches;
}

std::function<std::shared_ptr<void>(script::Vm&)> PrepareTests(const ServicesDesc& desc)
{
    ServicesDesc testing = desc;
    testing.testing = true;
    testing.mixer = nullptr;
    return [testing](script::Vm& vm) -> std::shared_ptr<void>
    {
        auto services = std::make_shared<Services>(testing);
        services->Reset({}, {}, vm);
        return services;
    };
}

} // namespace air::gameplay
