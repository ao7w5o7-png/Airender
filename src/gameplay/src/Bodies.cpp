#include "air/gameplay/Bodies.h"

#include <algorithm>

namespace air::gameplay
{

namespace
{

constexpr u32 kPlaceBits = 16;
constexpr u32 kPlaceMask = (1u << kPlaceBits) - 1u;

} // namespace

template <typename Make> physics::ShapeRef Bodies::Shape(const Key& key, Make&& make)
{
    const auto known = mShapes.find(key);
    return known != mShapes.end() ? known->second : mShapes.emplace(key, make()).first->second;
}

physics::ShapeRef Bodies::Box(physics::Vec3 size, physics::Surface surface)
{
    return Shape({0, size.x, size.y, size.z, surface},
                 [&]
                 {
                     // Edges are rounded by a part of the thinnest side at most.
                     const float rounding =
                         std::min(physics::kDefaultRounding, 0.1f * std::min({size.x, size.y, size.z}));
                     return physics::MakeBox(size * 0.5f, surface, rounding);
                 });
}

physics::ShapeRef Bodies::Sphere(float radius, physics::Surface surface)
{
    return Shape({1, radius, 0.0f, 0.0f, surface}, [&] { return physics::MakeSphere(radius, surface); });
}

physics::ShapeRef Bodies::Capsule(float height, float radius, physics::Surface surface)
{
    return Shape({2, height, radius, 0.0f, surface},
                 [&] { return physics::MakeCapsule(height * 0.5f - radius, radius, surface); });
}

physics::ShapeRef Bodies::Cylinder(float height, float radius, physics::Surface surface)
{
    return Shape({3, height, radius, 0.0f, surface},
                 [&]
                 {
                     const float rounding = std::min(physics::kDefaultRounding, 0.1f * std::min(height, radius));
                     return physics::MakeCylinder(height * 0.5f, radius, surface, rounding);
                 });
}

CharacterId Bodies::Add(const physics::CharacterDesc& desc)
{
    auto free = std::find_if(mPeople.begin(), mPeople.end(), [](const Person& person) { return !person.character; });
    if (free == mPeople.end())
    {
        free = mPeople.emplace(mPeople.end());
    }
    free->generation = free->generation % kPlaceMask + 1; // never 0
    free->character = std::make_unique<physics::Character>(mWorld, desc);
    return {(free->generation << kPlaceBits) | u32(free - mPeople.begin())};
}

void Bodies::Remove(CharacterId id)
{
    if (Find(id))
    {
        mPeople[id.value & kPlaceMask].character.reset();
    }
}

physics::Character* Bodies::Find(CharacterId id) const
{
    const u32 place = id.value & kPlaceMask;
    return place < mPeople.size() && mPeople[place].generation == id.value >> kPlaceBits
               ? mPeople[place].character.get()
               : nullptr;
}

} // namespace air::gameplay
