#include "TestFramework.h"

#include "air/physics/World.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

using namespace air;
using namespace air::physics;

namespace
{
constexpr float kPi = 3.14159265f;

bool Near(float a, float b, float tolerance)
{
    return std::abs(a - b) <= tolerance;
}
bool Near(Vec3 a, Vec3 b, float tolerance)
{
    return Length(a - b) <= tolerance;
}

BodyId AddStatic(World& world, const ShapeRef& shape, Vec3 position = {})
{
    BodyDesc desc;
    desc.shape = shape;
    desc.pose.position = position;
    desc.motion = Motion::Static;
    desc.layer = Layer::Static;
    return world.CreateBody(desc);
}

// The corners of a box, turned.
std::vector<Vec3> TurnedBox(Vec3 half, Quat turn)
{
    std::vector<Vec3> corners;
    for (int i = 0; i < 8; ++i)
    {
        corners.push_back(Rotate(turn, {i & 1 ? half.x : -half.x, i & 2 ? half.y : -half.y, i & 4 ? half.z : -half.z}));
    }
    return corners;
}

// A terrain-like surface with slopes up to about 45 degrees at 1 m spacing.
float Terrain(float x, float z)
{
    return 3.0f * std::sin(0.31f * x) + 2.0f * std::cos(0.23f * z) + 0.4f * std::sin(1.3f * x + 0.7f * z);
}
} // namespace

TEST(World_ShapesWeighWhatTheirVolumeSays)
{
    // A box 1 x 2 x 4 m of 500 kg/m^3: 4000 kg, I_x = m (b^2 + c^2) / 12.
    const MassProperties box = MassOf(MakeBox({0.5f, 1.0f, 2.0f}), 500.0f);
    EXPECT(Near(box.mass, 4000.0f, 4.0f));
    EXPECT(Near(box.inertia.x, 4000.0f * (4.0f + 16.0f) / 12.0f, 20.0f));
    EXPECT(Near(box.inertia.y, 4000.0f * (1.0f + 16.0f) / 12.0f, 20.0f));
    EXPECT(Near(box.inertia.z, 4000.0f * (1.0f + 4.0f) / 12.0f, 10.0f));
    EXPECT(Near(box.centreOfMass, {}, 1e-6f));
    // A sphere: 4/3 pi r^3, I = 2/5 m r^2.
    const MassProperties sphere = MassOf(MakeSphere(0.5f), 1000.0f);
    EXPECT(Near(sphere.mass, 4.0f / 3.0f * kPi * 125.0f, 0.5f));
    EXPECT(Near(sphere.inertia.x, 0.4f * sphere.mass * 0.25f, 0.1f));
    // A cylinder along y: pi r^2 h, I_y = m r^2 / 2, I_x = m (3 r^2 + h^2) / 12.
    const MassProperties cylinder = MassOf(MakeCylinder(1.0f, 0.5f), 1000.0f);
    const float cylinderMass = kPi * 0.25f * 2.0f * 1000.0f;
    EXPECT(Near(cylinder.mass, cylinderMass, 0.01f * cylinderMass));
    EXPECT(Near(cylinder.inertia.y, 0.5f * cylinderMass * 0.25f, 0.02f * 0.5f * cylinderMass * 0.25f));
    EXPECT(Near(cylinder.inertia.x, cylinderMass * (0.75f + 4.0f) / 12.0f, 0.02f * cylinderMass * 4.75f / 12.0f));
    // A capsule: the cylinder and the two halves of a sphere.
    const MassProperties capsule = MassOf(MakeCapsule(0.5f, 0.25f), 1000.0f);
    EXPECT(Near(capsule.mass, (kPi * 0.0625f * 1.0f + 4.0f / 3.0f * kPi * 0.015625f) * 1000.0f, 3.0f));
    // The hull of a box's corners is the box.
    const Vec3 corners[8] = {{-0.5f, -1.0f, -2.0f}, {0.5f, -1.0f, -2.0f}, {-0.5f, 1.0f, -2.0f}, {0.5f, 1.0f, -2.0f},
                             {-0.5f, -1.0f, 2.0f},  {0.5f, -1.0f, 2.0f},  {-0.5f, 1.0f, 2.0f},  {0.5f, 1.0f, 2.0f}};
    const MassProperties hull = MassOf(MakeConvexHull(corners), 500.0f);
    EXPECT(Near(hull.mass, 4000.0f, 4.0f) && Near(hull.inertia.x, box.inertia.x, 20.0f));
    // Points in one plane, however it lies, are no hull.
    const Vec3 flat[5] = {{0.1f, 0.2f, 0.3f}, {1.1f, 0.5f, 0.9f}, {0.7f, 1.2f, 0.65f}, {1.7f, 1.5f, 1.25f}, {}};
    EXPECT(!MakeConvexHull(std::span(flat, 4)) && !MakeConvexHull(std::span(flat, 3)) && MakeConvexHull(flat));
    // A long bar is no plane, nor is a sheet of steel: 12 m x 1 cm x 1 cm, 2 m x 1 cm x 1 m.
    for (const Vec3 half : {Vec3{6.0f, 0.005f, 0.005f}, Vec3{1.0f, 0.005f, 0.5f}})
    {
        const MassProperties thin = MassOf(MakeConvexHull(TurnedBox(half, {}), Surface::Metal, 0.0f), 7850.0f);
        EXPECT(Near(thin.mass / (half.x * half.y * half.z * 8.0f * 7850.0f), 1.0f, 0.01f));
    }
    // Two boxes as one: the centre of mass between them by their masses, the inertia about it.
    const CompoundPart parts[2] = {{MakeBox({0.5f, 0.5f, 0.5f}), {{0.0f, 0.0f, 0.0f}, {}}},
                                   {MakeBox({0.5f, 0.5f, 1.5f}), {{0.0f, 2.0f, 0.0f}, {}}}};
    const MassProperties compound = MassOf(MakeCompound(parts), 1000.0f);
    EXPECT(Near(compound.mass, 4000.0f, 4.0f));
    EXPECT(Near(compound.centreOfMass, {0.0f, 1.5f, 0.0f}, 1e-3f));
    // A body takes the density, a mass, or a mass and an inertia.
    World world;
    BodyDesc desc;
    desc.shape = MakeBox({0.5f, 1.0f, 2.0f});
    desc.density = 500.0f;
    EXPECT(Near(world.State(world.CreateBody(desc)).mass, 4000.0f, 4.0f));
    desc.mass = 1000.0f;
    const BodyState scaled = world.State(world.CreateBody(desc));
    EXPECT(Near(scaled.mass, 1000.0f, 0.01f) && Near(scaled.inertia.x, box.inertia.x / 4.0f, 5.0f));
    desc.inertia = {700.0f, 800.0f, 300.0f};
    const BodyState given = world.State(world.CreateBody(desc));
    EXPECT(Near(given.inertia, {700.0f, 800.0f, 300.0f}, 0.01f));
    // The centre of mass moved to where the desc says: the state is about it.
    desc.hasCentreOfMass = true;
    desc.centreOfMass = {0.0f, -0.4f, 0.3f};
    desc.pose = {{10.0f, 5.0f, 0.0f}, FromHeading(0.5f * kPi)};
    const BodyId moved = world.CreateBody(desc);
    EXPECT(Near(world.CentreOfMass(moved), {0.0f, -0.4f, 0.3f}, 1e-5f));
    EXPECT(Near(world.State(moved).position, {10.3f, 4.6f, 0.0f}, 1e-4f)); // +z turned onto +x
    EXPECT(Near(world.BodyPose(moved).position, {10.0f, 5.0f, 0.0f}, 1e-5f));
    // No volume, no dynamics.
    const Vec3 triangle[3] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}};
    const u32 indices[3] = {0, 1, 2};
    BodyDesc sheet;
    sheet.shape = MakeMesh({.vertices = triangle, .indices = indices});
    EXPECT(bool(sheet.shape) && MassOf(sheet.shape, 1000.0f).mass == 0.0f);
    EXPECT(!world.CreateBody(sheet).IsValid());
    sheet.motion = Motion::Static;
    EXPECT(world.CreateBody(sheet).IsValid());
}

TEST(World_AMeshHasASurfacePerTriangleAndOneSolidSide)
{
    // Two triangles in the plane y = 0, the first tarmac, the second grass; solid from above.
    const Vec3 vertices[4] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 2.0f}, {2.0f, 0.0f, 2.0f}, {2.0f, 0.0f, 0.0f}};
    const u32 indices[6] = {0, 1, 2, 0, 2, 3};
    const Surface surfaces[2] = {Surface::Tarmac, Surface::Grass};
    MeshDesc desc;
    desc.vertices = vertices;
    desc.indices = indices;
    desc.triangleSurfaces = surfaces;
    const ShapeRef oneSided = MakeMesh(desc);
    desc.twoSided = true;
    const ShapeRef twoSided = MakeMesh(desc);
    World world;
    AddStatic(world, oneSided);
    AddStatic(world, twoSided, {10.0f, 0.0f, 0.0f});
    Hit hit;
    EXPECT(world.CastRay({0.5f, 1.0f, 1.5f}, -kUp, 5.0f, {}, hit) && hit.surface == Surface::Tarmac);
    EXPECT(Near(hit.distance, 1.0f, 1e-5f) && Near(hit.normal, kUp, 1e-5f));
    EXPECT(world.CastRay({1.5f, 1.0f, 0.5f}, -kUp, 5.0f, {}, hit) && hit.surface == Surface::Grass);
    // From behind it is not there; a two-sided sheet is.
    EXPECT(!world.CastRay({0.5f, -1.0f, 1.5f}, kUp, 5.0f, {}, hit));
    EXPECT(world.CastRay({10.5f, -1.0f, 1.5f}, kUp, 5.0f, {}, hit) && hit.surface == Surface::Tarmac);
    EXPECT(Near(hit.normal, -kUp, 1e-5f));
    // A ball dropped on each rests on it, and names the surface in its contact.
    for (const float x : {0.5f, 10.5f})
    {
        BodyDesc ball;
        ball.shape = MakeSphere(0.2f, Surface::Metal);
        ball.pose.position = {x, 1.0f, 1.5f};
        const BodyId id = world.CreateBody(ball);
        Surface under = Surface::Count;
        for (int i = 0; i < 120; ++i)
        {
            world.Step();
            for (const Contact& contact : world.Contacts())
            {
                if (contact.b == id && contact.phase == ContactPhase::Began)
                {
                    under = contact.surfaceA;
                }
            }
        }
        EXPECT(under == Surface::Tarmac);
        EXPECT(Near(world.BodyPose(id).position.y, 0.2f, 0.01f));
    }
    // Scaled and placed, the same mesh serves elsewhere: twice as large, turned a quarter about y, 5 m up.
    const ShapeRef placed =
        MakeTransformed(MakeScaled(oneSided, {2.0f, 1.0f, 2.0f}), {{0.0f, 5.0f, 0.0f}, FromHeading(0.5f * kPi)});
    Vec3 min, max;
    BoundsOf(placed, min, max);
    EXPECT(Near(min, {0.0f, 5.0f, -4.0f}, 1e-3f) && Near(max, {4.0f, 5.0f, 0.0f}, 1e-3f));
    std::vector<Vec3> triangles;
    TrianglesOf(oneSided, triangles);
    EXPECT(triangles.size() == 6);
    TrianglesOf(twoSided, triangles);
    EXPECT(triangles.size() == 12);
    TrianglesOf(MakeBox({1.0f, 1.0f, 1.0f}), triangles);
    EXPECT(triangles.size() == 36);
}

// The library itself would leave out every triangle of this plate but the two of its rim.
TEST(World_AFinelyModelledMeshIsSolid)
{
    constexpr u32 kCells = 100;
    constexpr float kCell = 4e-4f; // m
    std::vector<Vec3> vertices = {{-1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.04f}, {0.0f, 0.0f, 0.04f}, {0.0f, 0.0f, 0.0f}};
    std::vector<u32> indices = {0, 1, 2, 0, 2, 3};
    for (u32 j = 0; j <= kCells; ++j)
    {
        for (u32 i = 0; i <= kCells; ++i)
        {
            vertices.push_back({float(i) * kCell, 0.0f, float(j) * kCell});
            if (i < kCells && j < kCells)
            {
                const u32 a = u32(vertices.size()) - 1, b = a + kCells + 1;
                indices.insert(indices.end(), {a, b, b + 1, a, b + 1, a + 1});
            }
        }
    }
    const ShapeRef plate = MakeMesh({.vertices = vertices, .indices = indices, .surface = Surface::Metal});
    World world;
    AddStatic(world, plate);
    AddStatic(world, MakeScaled(plate, {2.0f, 1.0f, 2.0f}), {10.0f, 0.0f, 0.0f});
    AddStatic(world, LoadShape(SaveShape(plate)), {20.0f, 0.0f, 0.0f});
    int missed = 0;
    for (int i = 0; i < 300; ++i)
    {
        const int row = i / 10 % 10, standing = i / 100;
        const float x = 0.039f * float(i % 10) / 9.0f + 5e-4f, z = 0.039f * float(row) / 9.0f + 5e-4f;
        Hit hit;
        const bool met = world.CastRay({10.0f * float(standing) + x, 1.0f, z}, -kUp, 2.0f, {}, hit);
        missed += met && Near(hit.distance, 1.0f, 1e-5f) && hit.surface == Surface::Metal ? 0 : 1;
    }
    EXPECT(missed == 0);
    BodyDesc ball;
    ball.shape = MakeSphere(0.05f);
    ball.pose.position = {0.02f, 0.1f, 0.02f};
    const BodyId id = world.CreateBody(ball);
    for (int i = 0; i < 120; ++i)
    {
        world.Step();
    }
    EXPECT(Near(world.BodyPose(id).position.y, 0.05f, 1e-3f));
}

TEST(World_AHeightFieldFollowsItsHeights)
{
    constexpr u32 kSize = 65;
    std::vector<float> heights(kSize * kSize);
    std::vector<Surface> surfaces((kSize - 1) * (kSize - 1));
    for (u32 j = 0; j < kSize; ++j)
    {
        for (u32 i = 0; i < kSize; ++i)
        {
            heights[j * kSize + i] = Terrain(float(i), float(j));
        }
    }
    for (u32 j = 0; j + 1 < kSize; ++j)
    {
        for (u32 i = 0; i + 1 < kSize; ++i)
        {
            surfaces[j * (kSize - 1) + i] = i < 32 ? Surface::Grass : Surface::Rock;
        }
    }
    // A hole of 2 x 2 cells around sample (10, 10).
    heights[10 * kSize + 10] = kNoHeight;
    HeightFieldDesc desc;
    desc.size = kSize;
    desc.spacing = 1.0f;
    desc.heights = heights;
    desc.cellSurfaces = surfaces;
    const ShapeRef field = MakeHeightField(desc);
    EXPECT(bool(field));
    World world;
    AddStatic(world, field, {100.0f, 20.0f, -50.0f});
    // At every sample a ray from above lands on the given height; how far off is the field's own precision.
    float worst = 0.0f;
    int missed = 0;
    for (u32 j = 1; j + 1 < kSize; j += 3)
    {
        for (u32 i = 1; i + 1 < kSize; i += 3)
        {
            if (std::abs(int(i) - 10) <= 1 && std::abs(int(j) - 10) <= 1)
            {
                continue;
            }
            Hit hit;
            if (!world.CastRay({100.0f + float(i), 60.0f, -50.0f + float(j)}, -kUp, 100.0f, {}, hit))
            {
                ++missed;
                continue;
            }
            worst = std::max(worst, std::abs(hit.point.y - (20.0f + heights[j * kSize + i])));
        }
    }
    EXPECT(missed == 0);
    std::printf("  height field: worst error at a sample %.2f mm (slopes to 45 degrees, 1 m spacing)\n",
                worst * 1000.0f);
    EXPECT(worst < 0.01f);
    Hit hit;
    EXPECT(world.CastRay({100.0f + 20.3f, 60.0f, -50.0f + 20.6f}, -kUp, 100.0f, {}, hit) &&
           hit.surface == Surface::Grass);
    EXPECT(world.CastRay({100.0f + 40.3f, 60.0f, -50.0f + 20.6f}, -kUp, 100.0f, {}, hit) &&
           hit.surface == Surface::Rock);
    EXPECT(hit.normal.y > 0.5f);
    // Through the hole, and not from below.
    EXPECT(!world.CastRay({100.0f + 10.4f, 60.0f, -50.0f + 10.4f}, -kUp, 100.0f, {}, hit));
    EXPECT(!world.CastRay({100.0f + 20.3f, 0.0f, -50.0f + 20.6f}, kUp, 100.0f, {}, hit));
    // Too small to be one, or the wrong count of heights: no shape.
    desc.size = 3;
    EXPECT(!MakeHeightField(desc));
}

TEST(World_AHeightFieldOfOneSurfaceIsMadeOfIt)
{
    const std::vector<float> heights(5 * 5, 0.0f);
    HeightFieldDesc desc;
    desc.size = 5;
    desc.heights = heights;
    for (const Surface surface : {Surface::Grass, Surface::Rock})
    {
        desc.surface = surface;
        World world;
        AddStatic(world, MakeHeightField(desc), {0.0f, 0.0f, 0.0f});
        Hit hit;
        EXPECT(world.CastRay({2.3f, 1.0f, 2.6f}, -kUp, 2.0f, {}, hit) && hit.surface == surface);
    }
}

TEST(World_ACookedShapeSurvivesItsBytes)
{
    const Vec3 vertices[4] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.5f, 2.0f}, {2.0f, 0.0f, 2.0f}, {2.0f, 0.3f, 0.0f}};
    const u32 indices[6] = {0, 1, 2, 0, 2, 3};
    const Surface surfaces[2] = {Surface::Wood, Surface::Mud};
    MeshDesc desc;
    desc.vertices = vertices;
    desc.indices = indices;
    desc.triangleSurfaces = surfaces;
    const ShapeRef mesh = MakeMesh(desc);
    // A mesh inside a scale inside a compound with a box: children and surfaces travel with it.
    const CompoundPart parts[2] = {{MakeScaled(mesh, {1.5f, 1.0f, 1.5f}), {{0.0f, 1.0f, 0.0f}, {}}},
                                   {MakeBox({0.2f, 0.2f, 0.2f}, Surface::Metal), {{5.0f, 0.0f, 0.0f}, {}}}};
    const ShapeRef original = MakeCompound(parts);
    const std::vector<u8> bytes = SaveShape(original);
    EXPECT(bytes.size() > 100);
    const ShapeRef loaded = LoadShape(bytes);
    EXPECT(bool(loaded));
    // The same world twice, once with each: every answer agrees in every bit.
    World first, second;
    AddStatic(first, original);
    AddStatic(second, loaded);
    for (const Vec3 from : {Vec3{0.7f, 5.0f, 2.1f}, Vec3{2.2f, 5.0f, 0.8f}, Vec3{5.0f, 5.0f, 0.0f}})
    {
        Hit a, b;
        EXPECT(first.CastRay(from, -kUp, 10.0f, {}, a));
        EXPECT(second.CastRay(from, -kUp, 10.0f, {}, b));
        EXPECT(a.distance == b.distance && a.surface == b.surface && a.normal == b.normal);
    }
    Hit hit;
    EXPECT(second.CastRay({0.7f, 5.0f, 2.1f}, -kUp, 10.0f, {}, hit) && hit.surface == Surface::Wood);
    EXPECT(second.CastRay({2.2f, 5.0f, 0.8f}, -kUp, 10.0f, {}, hit) && hit.surface == Surface::Mud);
    EXPECT(second.CastRay({5.0f, 5.0f, 0.0f}, -kUp, 10.0f, {}, hit) && hit.surface == Surface::Metal);
    EXPECT(SaveShape(loaded) == bytes);
    // Bytes that are not a shape of this build: cook again.
    std::vector<u8> broken = bytes;
    broken[5] ^= 0x40;
    EXPECT(!LoadShape(broken));
    broken = bytes;
    broken[7] = 1; // our own way to cook, as it was when it lost small triangles
    EXPECT(!LoadShape(broken));
    EXPECT(!LoadShape(std::span<const u8>(bytes.data(), bytes.size() / 2)));
    EXPECT(!LoadShape({}));
}

// A spear is as easy to roll however it was modelled: along an axis, or across all of them, where the moment about its
// own length is a small part of numbers that are rounded.
TEST(World_LopsidedBodiesHaveTheirOwnMoments)
{
    const Quat across = Normalize(Quat{0.3f, -0.5f, 0.2f, 0.7f});
    for (const Vec3 half : {Vec3{0.5f, 1.0f, 2.0f}, Vec3{0.015f, 1.5f, 0.015f}, Vec3{5.0f, 0.01f, 0.01f}})
    {
        const MassProperties box = MassOf(MakeConvexHull(TurnedBox(half, {}), Surface::Wood, 0.0f), 700.0f);
        const MassProperties turned = MassOf(MakeConvexHull(TurnedBox(half, across), Surface::Wood, 0.0f), 700.0f);
        std::array<float, 3> moments{box.inertia.x, box.inertia.y, box.inertia.z};
        std::ranges::sort(moments, std::greater());
        std::printf("  %g %g %g of a box, %g %g %g turned\n", moments[0], moments[1], moments[2], turned.inertia.x,
                    turned.inertia.y, turned.inertia.z);
        EXPECT(Near(turned.inertia.x / moments[0], 1.0f, 1e-3f) && Near(turned.inertia.y / moments[1], 1.0f, 1e-3f));
        EXPECT(Near(turned.inertia.z / moments[2], 1.0f, 0.05f));
        // The axis of the smallest is the longest side's.
        const Vec3 longest = half.x > half.y && half.x > half.z ? Vec3{1.0f, 0.0f, 0.0f}
                             : half.y > half.z                  ? Vec3{0.0f, 1.0f, 0.0f}
                                                                : Vec3{0.0f, 0.0f, 1.0f};
        const Vec3 axis = Rotate(turned.inertiaFrame, {0.0f, 0.0f, 1.0f});
        EXPECT(Near(std::abs(Dot(axis, Rotate(across, longest))), 1.0f, 1e-4f));
        // A push about that axis turns the body by what the moment says.
        WorldDesc space;
        space.gravity = {};
        World world(space);
        const BodyId body = world.CreateBody({.shape = MakeConvexHull(TurnedBox(half, across), Surface::Wood, 0.0f),
                                              .density = 700.0f,
                                              .angularDamping = 0.0f});
        world.AddAngularImpulse(body, axis * moments[2]);
        const Vec3 spin = world.State(body).angularVelocity;
        EXPECT(Near(Dot(spin, axis), 1.0f, 0.05f) && Near(Length(spin), 1.0f, 0.05f));
    }
}

// The library takes moments of less than 1e-6 kg m^2 for a mistake.
TEST(World_SmallBodiesHaveTheirOwnMoments)
{
    WorldDesc space;
    space.gravity = {};
    World world(space);
    for (const ShapeRef& shape : {MakeSphere(0.01f), MakeBox({0.005f, 0.005f, 0.005f}), MakeSphere(0.002f)})
    {
        const Vec3 moments = MassOf(shape, 1000.0f).inertia;
        const BodyId body = world.CreateBody({.shape = shape, .density = 1000.0f, .angularDamping = 0.0f});
        world.AddAngularImpulse(body, {0.0f, 3.0f * moments.y, 0.0f});
        EXPECT(moments.y < 1e-6f && Near(world.State(body).angularVelocity, {0.0f, 3.0f, 0.0f}, 0.01f));
    }
    // A marble that is thrown along the floor slides at first, then it rolls, with five sevenths of its speed.
    World room;
    room.CreateBody({.shape = MakeBox({5.0f, 0.5f, 5.0f}),
                     .pose = {{0.0f, -0.5f, 0.0f}, {}},
                     .motion = Motion::Static,
                     .layer = Layer::Static});
    const BodyId marble = room.CreateBody({.shape = MakeSphere(0.01f),
                                           .pose = {{0.0f, 0.01f, 0.0f}, {}},
                                           .velocity = {0.5f, 0.0f, 0.0f},
                                           .linearDamping = 0.0f,
                                           .angularDamping = 0.0f});
    for (int i = 0; i < 30; ++i)
    {
        room.Step();
    }
    const BodyState state = room.State(marble);
    std::printf("  the marble rolls at %g m/s, turning at %g rad/s\n", state.velocity.x, state.angularVelocity.z);
    EXPECT(Near(state.velocity.x, 0.5f * 5.0f / 7.0f, 0.02f) &&
           Near(state.angularVelocity.z * -0.01f, state.velocity.x, 0.02f));
}

TEST(World_NeedlesThatLieAcrossTheAxesTurn)
{
    // The moment about its own length is a hundred-millionth of the others: less than what 32 bits round off those.
    const Vec3 along = Normalize(Vec3{1.0f, 0.7f, -0.4f});
    const Vec3 side = Normalize(Cross(along, kUp)), up = Cross(side, along);
    std::vector<Vec3> points;
    for (int i = 0; i < 8; ++i)
    {
        points.push_back(along * (i & 1 ? 50.0f : -50.0f) + side * (i & 2 ? 0.01f : -0.01f) +
                         up * (i & 4 ? 0.01f : -0.01f));
    }
    const ShapeRef needle = MakeConvexHull(points, Surface::Metal, 0.0f);
    EXPECT(needle);
    const float mass = 100.0f * 0.02f * 0.02f * 1000.0f;
    const MassProperties properties = MassOf(needle, 1000.0f);
    EXPECT(Near(properties.mass, mass, 0.01f * mass));
    EXPECT(Near(properties.inertia.x, mass * 10000.0f / 12.0f, 0.02f * mass * 10000.0f / 12.0f));
    EXPECT(properties.inertia.z > 0.0f && properties.inertia.z < 1e-5f * properties.inertia.x);
    World world;
    BodyDesc desc;
    desc.shape = needle;
    desc.angularVelocity = along * 5.0f + up;
    const BodyId body = world.CreateBody(desc);
    EXPECT(world.IsValid(body));
    for (int i = 0; i < 120; ++i)
    {
        world.Step();
    }
    const BodyState state = world.State(body);
    EXPECT(std::isfinite(Length(state.velocity)) && Length(state.angularVelocity) < 10.0f);
    // Refused is what weighs nothing, and what is beyond the numbers a body moves by.
    std::string error;
    desc.density = 0.0f;
    EXPECT(!world.CreateBody(desc, &error).IsValid() && error.find("its mass is 0 kg") != std::string::npos);
    desc.density = 1000.0f;
    desc.shape = MakeBox({50000.0f, 50000.0f, 50000.0f});
    EXPECT(!world.CreateBody(desc, &error).IsValid() && error.find("its mass is 1e+18 kg") != std::string::npos);
    desc.mass = 1e12f;
    EXPECT(!world.CreateBody(desc, &error).IsValid() && error.find("its moment of inertia") != std::string::npos);
    desc.motion = Motion::Static;
    EXPECT(world.CreateBody(desc, &error).IsValid());
}
