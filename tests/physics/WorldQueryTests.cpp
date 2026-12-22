#include "TestFramework.h"

#include "air/physics/World.h"

#include <cmath>
#include <vector>

using namespace air;
using namespace air::physics;

namespace
{
bool Near(float a, float b, float tolerance)
{
    return std::abs(a - b) <= tolerance;
}
bool Near(Vec3 a, Vec3 b, float tolerance)
{
    return Length(a - b) <= tolerance;
}

BodyId AddStatic(World& world, const ShapeRef& shape, Vec3 position, Layer layer = Layer::Static, u64 userData = 0)
{
    BodyDesc desc;
    desc.shape = shape;
    desc.pose.position = position;
    desc.motion = Motion::Static;
    desc.layer = layer;
    desc.userData = userData;
    return world.CreateBody(desc);
}
} // namespace

TEST(World_RaysMatchAnalyticAnswers)
{
    World world;
    const BodyId ball = AddStatic(world, MakeSphere(1.0f, Surface::Rock), {0.0f, 0.0f, 0.0f}, Layer::Static, 77);
    const BodyId slab = AddStatic(world, MakeBox({10.0f, 0.5f, 10.0f}, Surface::Gravel), {20.0f, -0.5f, 0.0f});
    Hit hit;
    // Down onto the unit sphere, 0.6 off its axis: it is met at height 0.8.
    EXPECT(world.CastRay({0.6f, 5.0f, 0.0f}, -kUp, 10.0f, {}, hit));
    EXPECT(hit.body == ball && hit.userData == 77 && hit.surface == Surface::Rock);
    EXPECT(Near(hit.distance, 4.2f, 1e-4f));
    EXPECT(Near(hit.point, {0.6f, 0.8f, 0.0f}, 1e-4f));
    EXPECT(Near(hit.normal, {0.6f, 0.8f, 0.0f}, 1e-4f));
    // At 45 degrees onto the slab's top: 3 m down is 3 sqrt(2) along the ray.
    const Vec3 slant = Normalize(Vec3{1.0f, -1.0f, 0.0f});
    EXPECT(world.CastRay({15.0f, 3.0f, 2.0f}, slant, 10.0f, {}, hit));
    EXPECT(hit.body == slab && hit.surface == Surface::Gravel);
    EXPECT(Near(hit.distance, 3.0f * std::sqrt(2.0f), 1e-4f));
    EXPECT(Near(hit.point, {18.0f, 0.0f, 2.0f}, 1e-4f) && Near(hit.normal, kUp, 1e-5f));
    // Too short, beside it, filtered out, ignored.
    EXPECT(!world.CastRay({0.6f, 5.0f, 0.0f}, -kUp, 4.1f, {}, hit));
    EXPECT(!world.CastRay({1.01f, 5.0f, 0.0f}, -kUp, 10.0f, {}, hit));
    EXPECT(!world.CastRay({0.6f, 5.0f, 0.0f}, -kUp, 10.0f, {MaskOf(Layer::Dynamic), {}}, hit));
    EXPECT(!world.CastRay({0.6f, 5.0f, 0.0f}, -kUp, 10.0f, {kSolidLayers, ball}, hit));
    // From inside a solid: at once.
    EXPECT(world.CastRay({0.0f, 0.2f, 0.0f}, kUp, 10.0f, {}, hit) && hit.body == ball && hit.distance == 0.0f);
}

TEST(World_AllHitsComeNearestFirst)
{
    World world;
    const ShapeRef wall = MakeBox({0.1f, 2.0f, 2.0f});
    const BodyId far = AddStatic(world, wall, {9.0f, 0.0f, 0.0f});
    const BodyId near = AddStatic(world, wall, {3.0f, 0.0f, 0.0f});
    const BodyId middle = AddStatic(world, wall, {6.0f, 0.0f, 0.0f}, Layer::Sensor);
    std::vector<Hit> hits;
    world.CastRayAll({0.0f, 0.0f, 0.0f}, kLeft, 20.0f, {kAllLayers, {}}, hits);
    EXPECT(hits.size() == 3);
    if (hits.size() == 3)
    {
        EXPECT(hits[0].body == near && Near(hits[0].distance, 2.9f, 1e-4f));
        EXPECT(hits[1].body == middle && Near(hits[1].distance, 5.9f, 1e-4f));
        EXPECT(hits[2].body == far && Near(hits[2].distance, 8.9f, 1e-4f));
        EXPECT(Near(hits[0].normal, -kLeft, 1e-5f));
    }
    // Sensors stop nothing by default.
    world.CastRayAll({0.0f, 0.0f, 0.0f}, kLeft, 20.0f, {}, hits);
    EXPECT(hits.size() == 2);
    const ShapeRef probe = MakeSphere(0.5f);
    world.CastShapeAll(probe, {}, kLeft, 20.0f, {kAllLayers, {}}, hits);
    EXPECT(hits.size() == 3);
    if (hits.size() == 3)
    {
        EXPECT(hits[0].body == near && Near(hits[0].distance, 2.4f, 2e-3f));
        EXPECT(hits[2].body == far && Near(hits[2].distance, 8.4f, 2e-3f));
    }
}

TEST(World_SweptShapesMatchAnalyticAnswers)
{
    World world;
    const BodyId ball = AddStatic(world, MakeSphere(1.0f, Surface::Rock), {0.0f, 0.0f, 0.0f});
    const BodyId wall = AddStatic(world, MakeBox({0.5f, 3.0f, 3.0f}, Surface::Wood), {24.5f, 0.0f, 0.0f});
    const BodyId floor = AddStatic(world, MakeBox({5.0f, 0.5f, 5.0f}, Surface::Sand), {-20.0f, -0.5f, 0.0f});
    Hit hit;
    // A sphere of 0.5 m down onto the unit sphere, 0.9 off its axis: the centres end 1.5 apart, 1.2 of it up.
    EXPECT(world.CastSphere({0.9f, 5.0f, 0.0f}, 0.5f, -kUp, 10.0f, {}, hit));
    EXPECT(hit.body == ball && hit.surface == Surface::Rock);
    EXPECT(Near(hit.distance, 3.8f, 2e-3f));
    EXPECT(Near(hit.point, {0.6f, 0.8f, 0.0f}, 3e-3f));
    EXPECT(Near(hit.normal, {0.6f, 0.8f, 0.0f}, 3e-3f));
    EXPECT(!world.CastSphere({1.6f, 5.0f, 0.0f}, 0.5f, -kUp, 10.0f, {}, hit));
    // A box against the wall whose near face is at x = 24.
    EXPECT(world.CastBox({{20.0f, 0.0f, 0.0f}, {}}, {0.5f, 0.5f, 0.5f}, kLeft, 10.0f, {}, hit));
    EXPECT(hit.body == wall && hit.surface == Surface::Wood);
    EXPECT(Near(hit.distance, 3.5f, 2e-3f) && Near(hit.normal, -kLeft, 1e-3f));
    // Turned by 45 degrees about y its corner leads: sqrt(0.5) ahead of the centre.
    EXPECT(world.CastBox({{20.0f, 0.0f, 0.0f}, FromHeading(0.785398f)}, {0.5f, 0.5f, 0.5f}, kLeft, 10.0f, {}, hit));
    EXPECT(Near(hit.distance, 4.0f - std::sqrt(0.5f), 2e-3f));
    // A standing capsule down onto the floor: its lowest point is 0.8 below its centre.
    EXPECT(world.CastCapsule({{-20.0f, 3.0f, 0.0f}, {}}, 0.5f, 0.3f, -kUp, 10.0f, {}, hit));
    EXPECT(hit.body == floor && hit.surface == Surface::Sand);
    EXPECT(Near(hit.distance, 2.2f, 2e-3f) && Near(hit.normal, kUp, 1e-3f) && Near(hit.point.y, 0.0f, 2e-3f));
    // Lying down (turned about z) it is only its radius deep.
    EXPECT(world.CastCapsule({{-20.0f, 3.0f, 0.0f}, FromAxisAngle(kForward, 1.570796f)}, 0.5f, 0.3f, -kUp, 10.0f, {},
                             hit));
    EXPECT(Near(hit.distance, 2.7f, 2e-3f));
    // Any shape, by its own frame: a compound of two boxes, the lower one reaching 1 m below its origin.
    const CompoundPart parts[2] = {{MakeBox({0.2f, 0.2f, 0.2f}), {{0.0f, 0.5f, 0.0f}, {}}},
                                   {MakeBox({0.2f, 0.2f, 0.2f}), {{0.0f, -0.8f, 0.0f}, {}}}};
    const ShapeRef compound = MakeCompound(parts);
    EXPECT(world.CastShape(compound, {{-20.0f, 3.0f, 0.0f}, {}}, -kUp, 10.0f, {}, hit));
    EXPECT(Near(hit.distance, 2.0f, 2e-3f));
    // In touch from the start: no distance.
    EXPECT(world.CastSphere({-20.0f, 0.2f, 0.0f}, 0.5f, -kUp, 10.0f, {}, hit) && hit.distance == 0.0f);
}

TEST(World_OverlapsNameWhatAVolumeTouches)
{
    World world;
    const ShapeRef crate = MakeBox({0.5f, 0.5f, 0.5f});
    const BodyId a = AddStatic(world, crate, {0.0f, 0.0f, 0.0f});
    const BodyId b = AddStatic(world, crate, {2.0f, 0.0f, 0.0f});
    const BodyId c = AddStatic(world, crate, {4.0f, 0.0f, 0.0f}, Layer::Sensor);
    AddStatic(world, crate, {0.0f, 5.0f, 0.0f});
    std::vector<BodyId> bodies;
    world.OverlapSphere({1.0f, 0.0f, 0.0f}, 0.6f, {}, bodies);
    EXPECT(bodies == (std::vector<BodyId>{a, b}));
    world.OverlapSphere({1.0f, 0.0f, 0.0f}, 0.4f, {}, bodies);
    EXPECT(bodies.empty());
    // The corner of a's cube is sqrt(0.75) from its centre: a sphere just out of reach of the faces' planes
    // but not of the cube is told apart from its bounding box.
    world.OverlapSphere({-1.0f, 1.0f, 1.0f}, 0.8f, {}, bodies);
    EXPECT(bodies.empty());
    world.OverlapSphere({-1.0f, 1.0f, 1.0f}, 0.9f, {}, bodies);
    EXPECT(bodies == (std::vector<BodyId>{a}));
    world.OverlapBox({{3.0f, 0.0f, 0.0f}, {}}, {0.6f, 0.1f, 0.1f}, {kAllLayers, {}}, bodies);
    EXPECT(bodies == (std::vector<BodyId>{b, c}));
    world.OverlapBox({{3.0f, 0.0f, 0.0f}, {}}, {0.6f, 0.1f, 0.1f}, {kAllLayers, b}, bodies);
    EXPECT(bodies == (std::vector<BodyId>{c}));
    world.OverlapCapsule({{1.0f, 0.0f, 0.0f}, FromAxisAngle(kForward, 1.570796f)}, 0.5f, 0.2f, {}, bodies);
    EXPECT(bodies == (std::vector<BodyId>{a, b}));
    world.OverlapShape(MakeCylinder(0.1f, 2.6f), {{2.0f, 0.0f, 0.0f}, {}}, {kAllLayers, {}}, bodies);
    EXPECT(bodies == (std::vector<BodyId>{a, b, c}));
    // A shape whose centre of mass is not its origin (two crates, 3 m apart) is placed by its origin all the same.
    const CompoundPart parts[2] = {{crate, {{0.0f, 0.0f, 0.0f}, {}}}, {crate, {{3.0f, 0.0f, 0.0f}, {}}}};
    const ShapeRef pair = MakeCompound(parts);
    world.OverlapShape(pair, {{0.9f, 0.0f, 0.0f}, {}}, {}, bodies); // one crate on a, the other past b
    EXPECT(bodies == (std::vector<BodyId>{a}));
    world.OverlapShape(pair, {{-1.3f, 0.0f, 0.0f}, {}}, {}, bodies); // one crate clear of a, the other on b
    EXPECT(bodies == (std::vector<BodyId>{b}));
    world.BodiesInBounds({-1.0f, -1.0f, -1.0f}, {2.1f, 1.0f, 1.0f}, {}, bodies);
    EXPECT(bodies == (std::vector<BodyId>{a, b}));
    world.BodiesInBounds({-1.0f, -1.0f, -1.0f}, {1.4f, 1.0f, 1.0f}, {}, bodies);
    EXPECT(bodies == (std::vector<BodyId>{a}));
}

TEST(World_AHitCarriesTheVelocityOfWhatWasHit)
{
    World world;
    BodyDesc desc;
    desc.shape = MakeBox({4.0f, 0.2f, 4.0f}, Surface::Metal);
    desc.motion = Motion::Kinematic;
    const BodyId turntable = world.CreateBody(desc);
    world.SetVelocity(turntable, {1.0f, 0.0f, 0.0f}, {0.0f, 0.5f, 0.0f});
    Hit hit;
    // 3 m ahead of the axis: v + w x r = (1, 0, 0) + (0, 0.5, 0) x (0, 0, 3) = (2.5, 0, 0).
    EXPECT(world.CastRay({0.0f, 5.0f, 3.0f}, -kUp, 10.0f, {}, hit));
    EXPECT(hit.body == turntable && Near(hit.velocity, {2.5f, 0.0f, 0.0f}, 1e-4f));
    EXPECT(Near(world.VelocityAt(turntable, {3.0f, 0.2f, 0.0f}), {1.0f, 0.0f, -1.5f}, 1e-4f));
}
