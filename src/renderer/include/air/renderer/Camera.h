#pragma once

// The camera, its exposure, and positions in a large world.

#include "air/core/Types.h"
#include "air/renderer/shader/HlslCompat.h"

namespace air::renderer
{

using float3 = hlsl::float3;

// Pinhole camera with a physical exposure. yaw = 0, pitch = 0 looks down -z; +y is up.
struct Camera
{
    float3 position = {0.0f, 1.0f, 4.0f};
    float yaw = 0.0f;   // radians, around +y
    float pitch = 0.0f; // radians, positive looks up
    float verticalFov = 0.6911f;
    // Exposure value at ISO 100 (EV100 = log2(N^2 / t) for f-number N and shutter time t seconds).
    // Bright daylight is ~15, an office ~7.
    float ev100 = 8.0f;
    // Another number than in the frame before: it did not move here, and nothing of that frame is seen in this one
    // (slots::kHistoryReset).
    u32 cuts = 0;

    float3 Forward() const;
    float3 Right() const;
    float3 Up() const;
    bool operator==(const Camera&) const = default;
};

// Face `face` (0 .. 5: +x, -x, +y, -y, +z, -z) of a cube of views around `position` (slots::kAuxView): 90 degrees,
// for a square image.
Camera AuxViewCamera(float3 position, u32 face);

// Scale from radiance (nits) to the exposed linear value where 1.0 is the sensor's saturation:
// 1 / (1.2 * 2^EV100) (saturation-based sensitivity, Lagarde & de Rousiers 2014).
float ExposureScale(float ev100);

// A position in metres, in double precision (docs/architecture.md §8.29): 50 km from the origin a float keeps 4 mm, a
// double far below a micrometre.
struct WorldPosition
{
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    WorldPosition operator+(const WorldPosition& o) const { return {x + o.x, y + o.y, z + o.z}; }
    WorldPosition operator-(const WorldPosition& o) const { return {x - o.x, y - o.y, z - o.z}; }
    WorldPosition operator+(float3 v) const { return {x + double(v.x), y + double(v.y), z + double(v.z)}; }
    // Rounded to floats: a difference of nearby positions (an offset from the render origin) keeps its precision.
    float3 ToFloat() const { return {float(x), float(y), float(z)}; }
    bool operator==(const WorldPosition&) const = default;
};

// Moves a camera kept from an earlier frame to this frame's render origin (GpuScene::origin) and remembers the origin
// in `kept`: its position stays where it was in the world.
inline void FollowOrigin(Camera& camera, WorldPosition& kept, const WorldPosition& origin)
{
    if (!(kept == origin))
    {
        const WorldPosition p = kept + camera.position - origin;
        camera.position = p.ToFloat();
        kept = origin;
    }
}

} // namespace air::renderer
