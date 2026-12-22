#include "air/physics/vehicles/RoadSurface.h"

#include <cmath>

namespace air::physics::road
{
namespace
{
// Friction: peak and sliding coefficients of road adhesion by surface (J. Y. Wong, Theory of Ground
// Vehicles, 4th ed., table 1.2, after Taborek), taken relative to dry asphalt (0.85 peak, 0.75 sliding in
// that table; a tyre set-up carries its own dry figure). Wet asphalt 0.5 to 0.7 and 0.45 to 0.6, gravel
// 0.6 and 0.55, dry earth 0.68 and 0.65, wet earth 0.55 and 0.4 to 0.5, hard-packed snow 0.2 and 0.15.
// Grass, sand, wood and steel are not in that table: dry turf near 0.35 to 0.4, loose sand 0.3, planed dry
// planks 0.6 to 0.7, chequer plate 0.55 to 0.65 (rubber on these: engineering handbooks' ranges for
// tyres, low end). The table's sliding figures are for a paved road's film of grit; on a loose bed a
// locked wheel digs in and builds a wedge, which is why a car without anti-lock brakes stops shorter on
// gravel and sand: the sliding share there is above one, and the stiffness low, so that the force still
// rises where the tyre slides.
//
// Rolling resistance: coefficients for car tyres by surface (Bosch Automotive Handbook, "Motor-vehicle
// dynamics": concrete and asphalt 0.011 to 0.013, rolled gravel 0.02, tarmacadam 0.025, unpaved road
// 0.05, field 0.1 to 0.35; T. D. Gillespie, Fundamentals of Vehicle Dynamics, table 4.1: sand 0.3 for
// passenger cars). Tarmac here is a current low-resistance tyre's 0.010.
//
// Roughness: RMS heights after the road classes of ISO 8608 (class A to B asphalt: a few millimetres
// over wavelengths of metres) and the grain of each loose surface; they shake the suspension and the
// wheel loads, nothing else.
constexpr SurfaceProperties kSurfaces[size_t(Surface::Count)] = {
    /* Tarmac    */ {1.00f, 1.00f, 1.00f, 0.010f, 0.0015f, 3.0f},
    /* WetTarmac */ {0.72f, 0.90f, 1.00f, 0.011f, 0.0015f, 3.0f},
    /* Concrete  */ {0.95f, 1.00f, 1.00f, 0.011f, 0.0020f, 4.0f},
    /* Gravel    */ {0.62f, 1.25f, 0.30f, 0.020f, 0.0080f, 0.6f},
    /* Dirt      */ {0.68f, 1.10f, 0.55f, 0.050f, 0.0120f, 1.2f},
    /* Grass     */ {0.40f, 1.00f, 0.50f, 0.080f, 0.0200f, 1.5f},
    /* Sand      */ {0.32f, 1.35f, 0.20f, 0.250f, 0.0150f, 2.0f},
    /* Wood      */ {0.70f, 0.95f, 0.90f, 0.015f, 0.0030f, 0.15f},
    /* Metal     */ {0.60f, 0.90f, 1.00f, 0.012f, 0.0020f, 0.5f},
    /* Rock      */ {0.85f, 1.00f, 1.00f, 0.020f, 0.0250f, 1.0f},
    /* Mud       */ {0.30f, 1.20f, 0.25f, 0.120f, 0.0200f, 1.5f},
    /* Snow      */ {0.24f, 1.05f, 0.50f, 0.035f, 0.0100f, 2.5f},
};

constexpr const char* kNames[size_t(Surface::Count)] = {"tarmac", "wet tarmac", "concrete", "gravel", "dirt", "grass",
                                                        "sand",   "wood",       "metal",    "rock",   "mud",  "snow"};

// A lattice value in -1 to 1 from integer coordinates: integer arithmetic only, so every platform makes
// the same road.
float Lattice(i32 x, i32 z, u32 seed)
{
    u32 h = u32(x) * 0x9E3779B1u ^ (u32(z) * 0x85EBCA77u + seed * 0xC2B2AE3Du);
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return float(h >> 8) * (2.0f / 16777215.0f) - 1.0f;
}

// Smoothly interpolated lattice noise with unit spacing.
float ValueNoise(float x, float z, u32 seed)
{
    const float fx = std::floor(x), fz = std::floor(z);
    const i32 ix = i32(fx), iz = i32(fz);
    const float tx = x - fx, tz = z - fz;
    const float sx = tx * tx * (3.0f - 2.0f * tx), sz = tz * tz * (3.0f - 2.0f * tz);
    const float a = Lattice(ix, iz, seed), b = Lattice(ix + 1, iz, seed);
    const float c = Lattice(ix, iz + 1, seed), d = Lattice(ix + 1, iz + 1, seed);
    return (a + (b - a) * sx) * (1.0f - sz) + (c + (d - c) * sx) * sz;
}
} // namespace

const SurfaceProperties& PropertiesOf(Surface surface)
{
    return kSurfaces[size_t(surface) < size_t(Surface::Count) ? size_t(surface) : 0];
}

const char* NameOf(Surface surface)
{
    return kNames[size_t(surface) < size_t(Surface::Count) ? size_t(surface) : 0];
}

float RoughnessAt(Surface surface, float x, float z)
{
    const SurfaceProperties& properties = PropertiesOf(surface);
    if (properties.roughness <= 0.0f)
    {
        return 0.0f;
    }
    // Two octaves: the dominant wavelength and a third of it at a third of the height. The lattice's
    // spacing is half a wavelength; 2.26 brings the sum's RMS to one (measured: RoadSurface tests).
    const float scale = 2.0f / properties.roughnessLength;
    const float coarse = ValueNoise(x * scale, z * scale, u32(surface) * 2u + 1u);
    const float fine = ValueNoise(x * scale * 3.1f + 17.0f, z * scale * 3.1f - 5.0f, u32(surface) * 2u + 2u);
    return properties.roughness * 2.26f * (coarse * 0.9f + fine * 0.3f);
}

} // namespace air::physics::road
