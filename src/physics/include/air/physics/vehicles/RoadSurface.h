#pragma once

// What a road vehicle's tyres find on each Surface: how much of their dry-tarmac friction it gives, how
// stiffly it answers slip, what it costs to roll over and how uneven it is.

#include "air/physics/Dynamics.h"

namespace air::physics::road
{

struct SurfaceProperties
{
    float grip = 1.0f;                // peak friction relative to dry tarmac
    float slidingGrip = 1.0f;         // a sliding tyre's share of that peak, relative to the tyre's own on dry
                                      // tarmac: above one where a locked wheel ploughs loose ground up
    float stiffness = 1.0f;           // slip stiffness relative to tarmac: a loose layer shears before the tread
    float rollingResistance = 0.011f; // N of drag per N of load for a car tyre at walking pace
    float roughness = 0.0f;           // RMS height of the unevenness a wheel rolls over, m
    float roughnessLength = 1.0f;     // its dominant wavelength, m
};

const SurfaceProperties& PropertiesOf(Surface surface);
const char* NameOf(Surface surface);

// The height of a surface's unevenness at a place, m: zero mean, the same wherever and whenever it is
// asked, so the rear wheels meet what the front wheels met.
float RoughnessAt(Surface surface, float x, float z);

} // namespace air::physics::road
