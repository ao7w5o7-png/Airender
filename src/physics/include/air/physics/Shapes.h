#pragma once

// Collision shapes. A shape is immutable once made and shared by reference: one mesh shape serves every
// instance of its mesh, one box every crate. Making a shape is the costly part (a mesh builds its tree, a
// hull its faces) and may run on any task; a shape made on one thread may be used by bodies from another.
//
// A shape lives in its own frame: metres, y up, the axes of Math.h. Capsules and cylinders stand along y.
// A body's pose places that frame in the world; its centre of mass is wherever the shape's mass puts it.

#include "air/core/Types.h"
#include "air/physics/Dynamics.h"
#include "air/physics/Math.h"

#include <span>
#include <vector>

namespace air::physics
{

namespace detail
{
struct ShapeAccess;
}

// A counted reference to a shape; empty by default. Copying is cheap and thread-safe.
class ShapeRef
{
public:
    ShapeRef() = default;
    ShapeRef(const ShapeRef& other);
    ShapeRef(ShapeRef&& other) noexcept : mShape(other.mShape) { other.mShape = nullptr; }
    ShapeRef& operator=(const ShapeRef& other);
    ShapeRef& operator=(ShapeRef&& other) noexcept;
    ~ShapeRef();

    explicit operator bool() const { return mShape != nullptr; }
    bool operator==(const ShapeRef& other) const { return mShape == other.mShape; }

private:
    friend struct detail::ShapeAccess;
    const void* mShape = nullptr; // the library's shape, counted by it
};

// Mass, where it sits and how it resists turning.
struct MassProperties
{
    float mass = 0.0f; // kg
    Vec3 centreOfMass; // in the shape's frame, m
    Vec3 inertia;      // principal moments about the centre of mass, kg m^2
    // The principal axes in the shape's frame: the shape's own axes (identity) for every shape that is
    // symmetric about them, so that `inertia` is then what BodyDesc::inertia takes.
    Quat inertiaFrame;
};

// Convex shapes are made slightly rounded: the solver works on a core shrunk by `rounding` (m) and adds it
// back, which is faster and steadier than sharp edges. The outside dimensions stay what is given.
inline constexpr float kDefaultRounding = 0.02f;

ShapeRef MakeBox(Vec3 halfExtents, Surface surface = Surface::Concrete, float rounding = kDefaultRounding);
ShapeRef MakeSphere(float radius, Surface surface = Surface::Concrete);
// The cylinder between the two half spheres is 2 * halfHeight long: the whole capsule 2 * (halfHeight + radius).
ShapeRef MakeCapsule(float halfHeight, float radius, Surface surface = Surface::Concrete);
ShapeRef MakeCylinder(float halfHeight, float radius, Surface surface = Surface::Concrete,
                      float rounding = kDefaultRounding);
// The convex hull of the points (at least 4, not in one plane), right to a millimetre. Empty on failure.
ShapeRef MakeConvexHull(std::span<const Vec3> points, Surface surface = Surface::Concrete,
                        float rounding = kDefaultRounding);

struct CompoundPart
{
    ShapeRef shape;
    Pose pose; // of the part's frame in the compound's
};
// Several shapes moving as one (a chassis and its cabin). Parts keep their surfaces.
ShapeRef MakeCompound(std::span<const CompoundPart> parts);

// A shape placed in another frame, or scaled along its axes (a mirrored or stretched instance of a mesh; a
// sphere and a capsule take uniform scales only). The inner shape is shared, not copied.
ShapeRef MakeTransformed(const ShapeRef& shape, const Pose& pose);
ShapeRef MakeScaled(const ShapeRef& shape, Vec3 scale);

// A triangle mesh for static and kinematic bodies (a dynamic body needs a convex or compound shape: a mesh
// has no volume). A triangle is solid on the side Cross(v1 - v0, v2 - v0) points to, as the renderer's are;
// what comes from behind passes through it. Triangles with sides below a millimetre are left out where they make up
// less than a thousandth of the surface: a finely modelled cup is solid, the smallest details of a big mesh are not.
struct MeshDesc
{
    std::span<const Vec3> vertices;
    std::span<const u32> indices; // three per triangle
    // One surface per triangle, or empty for `surface` everywhere.
    std::span<const Surface> triangleSurfaces;
    Surface surface = Surface::Concrete;
    // Both sides are solid (sheets drawn two-sided: fences, signs, awnings).
    bool twoSided = false;
};
ShapeRef MakeMesh(const MeshDesc& desc);

// A square height field for static bodies: `size` x `size` heights, `spacing` metres apart, sample (i, j) at
// (i * spacing, heights[j * size + i], j * spacing) in the shape's frame. Collides from above.
struct HeightFieldDesc
{
    u32 size = 0;                   // samples a side
    float spacing = 1.0f;           // m
    std::span<const float> heights; // size * size, m; kNoHeight leaves a hole
    // One surface per cell, (size - 1) * (size - 1), cell (i, j) at [j * (size - 1) + i]; or empty.
    std::span<const Surface> cellSurfaces;
    Surface surface = Surface::Grass;
};
inline constexpr float kNoHeight = 3.402823466e+38f;
ShapeRef MakeHeightField(const HeightFieldDesc& desc);

// The shape's mass properties at a density (kg/m^3). Meshes and height fields have none (zero mass).
MassProperties MassOf(const ShapeRef& shape, float density);
// The shape's bounds in its own frame.
void BoundsOf(const ShapeRef& shape, Vec3& min, Vec3& max);

// A shape as bytes, for a cache of cooked meshes and hulls; LoadShape returns an empty reference for bytes
// it does not understand (another library version: cook again).
std::vector<u8> SaveShape(const ShapeRef& shape);
ShapeRef LoadShape(std::span<const u8> bytes);

// The triangles of a shape's surface in its own frame, three vertices each: for an export of the collision
// world and a debug overlay. Curved shapes come as the library tessellates them.
void TrianglesOf(const ShapeRef& shape, std::vector<Vec3>& vertices);
// Restrict traversal to a world-space box, returning triangles in world coordinates.
void TrianglesOf(const ShapeRef& shape, const Pose& pose, Vec3 min, Vec3 max, std::vector<Vec3>& vertices);

} // namespace air::physics
