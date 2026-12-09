#pragma once

// The wind near the ground (docs/architecture.md §8.28): what blows a scene's leaves about (Dynamics.h). A mean wind
// whose speed grows with the height above the ground, gusts that drift with it and eddies; the field itself is
// shader/WindField.hlsli, evaluated alike on the GPU and the CPU, its data shader/WindShared.h.

#include "air/core/Types.h"
#include "air/renderer/shader/WindShared.h"

namespace air::renderer
{

struct Wind
{
    float speed = 0.0f;      // m/s, the mean at 2 m above the ground (0: calm)
    float heading = 0.0f;    // where it blows to, in degrees from +x towards +z (as Clouds::windHeading)
    float gustiness = 0.5f;  // the gusts' spread of the speed, relative to the mean
    float turbulence = 0.3f; // the eddies' speeds, relative to the gusting mean
    float gustSize = 25.0f;  // metres: the gusts' wavelength
    float eddySize = 4.0f;   // metres: the largest eddies' wavelength (the smallest are a tenth of it)
    u32 seed = 1;
    bool operator==(const Wind&) const = default;
};

// The wind's motion over time: how far the mean wind has carried the air (metres along x and z) and how far its speed
// has gone (metres), which the modes' phases follow (their patterns drift with the air and churn as it goes, and a
// change of the wind never makes them jump). Kept in double precision: hours of it lose nothing.
struct WindClock
{
    double driftX = 0.0;
    double driftZ = 0.0;
    double travel = 0.0;
    void Advance(const Wind& wind, double seconds);
};

// The field of `wind` at the moment `clock` says.
gpu::WindData MakeWindData(const Wind& wind, const WindClock& clock);

// The field where the render origin has moved by (x, y, z) metres since the scene was made (docs/architecture.md
// §8.29): its modes' phases take the move, so that the GPU, which evaluates it at positions relative to the origin,
// sees the same air in the same places of the world (cos(k . (p + moved) + phase)).
void PlaceWind(gpu::WindData& wind, double movedX, double movedY, double movedZ);

} // namespace air::renderer
