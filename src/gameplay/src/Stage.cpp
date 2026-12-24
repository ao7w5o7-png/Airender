#include "air/gameplay/Stage.h"

#include <algorithm>
#include <numeric>
#include <utility>

namespace air::gameplay
{

namespace
{

// A visual's number: its place and how often that place has been used.
constexpr u32 kPlaceBits = 20;
constexpr u32 kPlaceMask = (1u << kPlaceBits) - 1u;

Vec3 Between(Vec3 a, Vec3 b, float t)
{
    return a + (b - a) * t;
}

} // namespace

void Stage::Reset(const StageSetup& setup)
{
    mSetup = setup;
    mPlaces.clear();
    u32 count = 0;
    for (const auto& [name, model] : mSetup.models)
    {
        mPlaces[name] = {.first = count, .count = model.count};
        count += model.count;
    }
    mFree.resize(count);
    std::iota(mFree.begin(), mFree.end(), 0u);
    std::vector<Thing> things(std::min(count, kPlaceMask));
    for (size_t i = 0; i < std::min(things.size(), mThings.size()); ++i)
    {
        things[i].generation = mThings[i].generation; // what was shown before stays stale
    }
    mThings = std::move(things);
    mShown = 0;
    mCameraBefore.reset();
    mCamera.reset();
    sky = mSetup.sky;
    labels.clear();
    parameters = mSetup.parameters;
}

const Stage::Thing* Stage::Find(VisualId visual) const
{
    const u32 place = visual.value & kPlaceMask;
    const bool found = place < mThings.size() && mThings[place].places &&
                       (mThings[place].generation & (~0u >> kPlaceBits)) == visual.value >> kPlaceBits;
    return found ? &mThings[place] : nullptr;
}

bool Stage::Show(std::string_view model, const Pose& pose, VisualId& visual)
{
    const auto found = mPlaces.find(model);
    if (found == mPlaces.end() || found->second.shown == found->second.count)
    {
        return false;
    }
    Places& places = found->second;
    const u32 place = mFree[places.first + places.shown++];
    const u32 generation = mThings[place].generation % (~0u >> kPlaceBits) + 1; // never 0, so no visual's number is
    mThings[place] = {.before = pose, .now = pose, .generation = generation, .jumps = ++mJumps, .places = &places};
    ++mShown;
    visual = {(generation << kPlaceBits) | place};
    return true;
}

void Stage::Hide(VisualId visual)
{
    if (Thing* thing = Find(visual))
    {
        Places& places = *std::exchange(thing->places, nullptr);
        mFree[places.first + --places.shown] = u32(thing - mThings.data());
        --mShown;
    }
}

void Stage::Place(VisualId visual, const Pose& pose, bool atOnce)
{
    if (Thing* thing = Find(visual))
    {
        thing->now = pose;
        thing->before = atOnce ? pose : thing->before;
        thing->jumps = atOnce ? ++mJumps : thing->jumps;
        thing->body = {};
    }
}

void Stage::SetScale(VisualId visual, float scale)
{
    if (Thing* thing = Find(visual))
    {
        thing->scale = scale;
    }
}

void Stage::Follow(VisualId visual, physics::BodyId body, const Pose& offset, const physics::World& world)
{
    Thing* thing = Find(visual);
    if (!thing)
    {
        return;
    }
    thing->offset = offset;
    if (thing->body != body)
    {
        thing->body = body;
        thing->bodyCounted = world.JumpCount(body);
        thing->jumps = ++mJumps;
    }
}

Pose Stage::GetPose(VisualId visual, const physics::World& world) const
{
    const Thing* thing = Find(visual);
    return !thing ? Pose{} : world.IsValid(thing->body) ? world.BodyPose(thing->body) * thing->offset : thing->now;
}

void Stage::SetCamera(Vec3 eye, Vec3 target, float fieldOfView, bool cut)
{
    cut = cut || !mCamera; // from wherever the level had it
    mCamera = {eye, target, fieldOfView};
    if (!mStepping || !mCameraBefore || cut)
    {
        mCameraBefore = mCamera;
    }
    mCuts += cut ? 1 : 0;
}

std::optional<Vec3> Stage::GetEye() const
{
    return mCamera ? std::optional(mCamera->eye) : std::nullopt;
}

std::optional<Vec3> Stage::GetTarget() const
{
    return mCamera ? std::optional(mCamera->target) : std::nullopt;
}

void Stage::BeginStep(const physics::World& world)
{
    mStepping = true;
    for (Thing& thing : mThings)
    {
        if (thing.places && world.IsValid(thing.body))
        {
            thing.now = world.BodyPose(thing.body) * thing.offset;
            const u32 counted = world.JumpCount(thing.body);
            thing.bodyJumps += counted - std::exchange(thing.bodyCounted, counted);
        }
        thing.before = thing.now;
    }
    mCameraBefore = mCamera;
}

void Stage::Capture(const physics::World& world, float alpha, Picture& picture) const
{
    picture.things.resize(mThings.size());
    for (size_t i = 0; i < mThings.size(); ++i)
    {
        const Thing& thing = mThings[i];
        Picture::Thing& out = picture.things[i];
        out.scale = thing.places ? thing.scale : 0.0f;
        if (!thing.places)
        {
            continue;
        }
        const bool follows = world.IsValid(thing.body);
        const u32 bodyJumps = thing.bodyJumps + (follows ? world.JumpCount(thing.body) - thing.bodyCounted : 0);
        out.jumps = (thing.jumps << 16) + (bodyJumps & 0xffffu);
        out.pose = follows
                       ? Interpolate(world.PreviousPose(thing.body), world.BodyPose(thing.body), alpha) * thing.offset
                       : Interpolate(thing.before, thing.now, alpha);
    }
    picture.hasCamera = mCamera.has_value();
    if (mCamera)
    {
        const Camera& before = mCameraBefore ? *mCameraBefore : *mCamera;
        picture.eye = Between(before.eye, mCamera->eye, alpha);
        picture.target = Between(before.target, mCamera->target, alpha);
        picture.fieldOfView = mCamera->fieldOfView;
        picture.cameraCuts = mCuts;
    }
    picture.sky = sky;
    // They seldom change, and copying them allocates.
    if (picture.labels != labels)
    {
        picture.labels = labels;
    }
    if (picture.parameters != parameters)
    {
        picture.parameters = parameters;
    }
}

} // namespace air::gameplay
