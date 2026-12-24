#include "Shapes.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace air::stage
{

namespace
{

using hlsl::float3;
using physics::Vec3;

// A point of the outline that is turned about the y axis. `out` is a part of the box's half width, `y` metres; the
// normal is that of a round shape before the box stretches it.
struct Point
{
    float out = 0.0f, y = 0.0f;
    float normalOut = 0.0f, normalUp = 0.0f;
};

// How many sides look round: flat sides that leave the circle by at most 2 mm, in quarters so that the shape reaches
// the sides of its box.
u32 SidesOf(float radius)
{
    constexpr float kError = 0.002f; // m
    const float turn = radius > kError ? std::acos(1.0f - kError / radius) : 1.0f;
    const u32 sides = u32(std::ceil(std::numbers::pi_v<float> / turn));
    return std::clamp((sides + 3) / 4 * 4, 16u, 64u);
}

// Half a turn from the top of a ball of height 2 * `height` around `y`, or a part of it.
void AddArc(std::vector<Point>& outline, float y, float height, float from, float to, u32 steps)
{
    for (u32 i = 0; i <= steps; ++i)
    {
        const float angle = std::numbers::pi_v<float> * (from + (to - from) * float(i) / float(steps));
        const float out = std::sin(angle), up = std::cos(angle);
        outline.push_back({out, y + up * height, out, up});
    }
}

renderer::Mesh Turn(std::string name, const std::vector<Point>& outline, Vec3 half, u32 sides)
{
    renderer::Mesh mesh;
    mesh.name = std::move(name);
    const float height = outline.front().y - outline.back().y;
    for (const Point& point : outline)
    {
        for (u32 side = 0; side <= sides; ++side)
        {
            const float angle = 2.0f * std::numbers::pi_v<float> * float(side) / float(sides);
            const float x = std::cos(angle), z = -std::sin(angle);
            const float3 normal(point.normalOut * x / half.x, point.normalUp, point.normalOut * z / half.z);
            mesh.vertices.push_back({float3(point.out * x * half.x, point.y, point.out * z * half.z),
                                     float(side) / float(sides), hlsl::normalize(normal),
                                     (outline.front().y - point.y) / height});
        }
    }
    for (u32 ring = 0; ring + 1 < u32(outline.size()); ++ring)
    {
        const Point& upper = outline[ring];
        const Point& lower = outline[ring + 1];
        const bool edge = upper.out == lower.out && upper.y == lower.y; // the same ring with another normal
        for (u32 side = 0; side < sides && !edge; ++side)
        {
            const u32 a = ring * (sides + 1) + side;
            const u32 b = a + sides + 1;
            if (upper.out > 0.0f)
            {
                mesh.indices.insert(mesh.indices.end(), {a, b, a + 1});
            }
            if (lower.out > 0.0f)
            {
                mesh.indices.insert(mesh.indices.end(), {a + 1, b, b + 1});
            }
        }
    }
    return mesh;
}

} // namespace

renderer::Mesh MakeShape(std::string name, gameplay::Shape shape, physics::Vec3 size)
{
    const auto halfOf = [](float side) { return 0.5f * std::max(side, 0.001f); };
    const Vec3 half{halfOf(size.x), halfOf(size.y), halfOf(size.z)};
    if (shape == gameplay::Shape::Box)
    {
        return renderer::MakeBox(std::move(name), {half.x, half.y, half.z});
    }
    const u32 sides = SidesOf(std::max(half.x, half.z));
    std::vector<Point> outline;
    if (shape == gameplay::Shape::Cylinder)
    {
        outline = {{0.0f, half.y, 0.0f, 1.0f},  {1.0f, half.y, 0.0f, 1.0f},   {1.0f, half.y, 1.0f, 0.0f},
                   {1.0f, -half.y, 1.0f, 0.0f}, {1.0f, -half.y, 0.0f, -1.0f}, {0.0f, -half.y, 0.0f, -1.0f}};
    }
    else
    {
        // A capsule's caps are as high as it is wide, and a sphere is a capsule of caps alone.
        const float cap = shape == gameplay::Shape::Capsule ? std::min(0.5f * (half.x + half.z), half.y) : half.y;
        AddArc(outline, half.y - cap, cap, 0.0f, 0.5f, sides / 4);
        AddArc(outline, cap - half.y, cap, 0.5f, 1.0f, sides / 4);
        for (Point& point : outline)
        {
            point.normalUp /= cap;
        }
    }
    return Turn(std::move(name), outline, half, sides);
}

} // namespace air::stage
