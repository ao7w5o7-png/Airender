#pragma once

// What scripts have in the physics world besides its bodies: the shapes they were made of, shared by size, and people.

#include "air/physics/Character.h"
#include "air/physics/World.h"

#include <map>
#include <memory>
#include <string_view>
#include <tuple>
#include <vector>

namespace air::gameplay
{

struct CharacterId
{
    u32 value = 0;
};

// A body's user data: the entity it belongs to, and whether it asked to hear of its touches.
inline constexpr u64 kTellsTouches = u64(1) << 63;
inline u32 OwnerOf(u64 userData)
{
    return u32(userData);
}

class Bodies
{
public:
    explicit Bodies(physics::World& world) : mWorld(world) {}

    physics::ShapeRef Box(physics::Vec3 size, physics::Surface surface);
    physics::ShapeRef Sphere(float radius, physics::Surface surface);
    physics::ShapeRef Capsule(float height, float radius, physics::Surface surface);
    physics::ShapeRef Cylinder(float height, float radius, physics::Surface surface);

    CharacterId Add(const physics::CharacterDesc& desc);
    void Remove(CharacterId id);
    physics::Character* Find(CharacterId id) const; // null once it was removed

private:
    using Key = std::tuple<int, float, float, float, physics::Surface>;
    template <typename Make> physics::ShapeRef Shape(const Key& key, Make&& make);

    struct Person
    {
        std::unique_ptr<physics::Character> character;
        u32 generation = 0;
    };

    physics::World& mWorld;
    std::map<Key, physics::ShapeRef> mShapes;
    std::vector<Person> mPeople;
};

} // namespace air::gameplay
