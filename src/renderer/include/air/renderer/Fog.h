#pragma once

// Fog (docs/architecture.md §8.38): media in the air between the surfaces that scatter and absorb light, so that the
// sun's light shows in shafts where the scene shadows it (god rays) and lamps glow in cones. A scene's fog is a
// height fog over all of it (a layer of a density that falls off above a height, patchy, drifting with the wind),
// local fog volumes (boxes and ellipsoids: a bank in a hollow, mist over a pond); beside them it shows the particles'
// gas volumes, whose density a simulation moves (Particles.h ParticleGas). All of them are media of shader/FogShared.h,
// which the path tracer tracks when it accumulates (the reference: every scattering order, every light, exact) and
// lights in froxels in real time.

#include "air/core/Types.h"
#include "air/renderer/shader/FogShared.h"
#include "air/renderer/shader/HlslCompat.h"

#include <span>
#include <vector>

namespace air::renderer
{

struct ParticleGas;

// Fog over the whole scene: its density per metre is `density` at `height` and below, and falls off by e every
// `falloff` metres above it.
struct FogLayer
{
    bool enabled = false;
    float density = 0.01f;    // extinction per metre at `height` and below (visibility about 3 / density metres)
    float height = 0.0f;      // metres (world y)
    float falloff = 25.0f;    // metres
    float albedo = 0.95f;     // single scattering
    float anisotropy = 0.6f;  // Henyey-Greenstein g: > 0 scatters forwards (bright towards the sun)
    float noise = 0.5f;       // 0 - 1: how much the density varies, between 1 - noise and 1 + noise times
    float noiseScale = 40.0f; // metres: the size of its patches

    bool operator==(const FogLayer&) const = default;
};

enum class FogShape : u8
{
    Box,
    Ellipsoid,
};

// A bank of fog: a box or an ellipsoid of `size` (metres along its own x, y, z), centred on `position`, turned by
// `yaw` degrees about the vertical; its density fades in over `edge` metres from its surface.
struct FogVolume
{
    bool enabled = true;
    FogShape shape = FogShape::Box;
    hlsl::float3 position = {0.0f, 0.0f, 0.0f};
    hlsl::float3 size = {20.0f, 4.0f, 20.0f};
    float yaw = 0.0f;
    float density = 0.1f; // extinction per metre inside
    float edge = 2.0f;    // metres
    float albedo = 0.95f;
    float anisotropy = 0.5f;
    float noise = 0.5f;
    float noiseScale = 6.0f;

    bool operator==(const FogVolume&) const = default;
};

struct Fog
{
    FogLayer layer;
    std::vector<FogVolume> volumes;
    // How fast the media's noise drifts with the scene's wind (Dynamics::wind), times its velocity.
    float drift = 1.0f;

    bool Any() const
    {
        if (layer.enabled && layer.density > 0.0f)
        {
            return true;
        }
        for (const FogVolume& v : volumes)
        {
            if (v.enabled && v.density > 0.0f)
            {
                return true;
            }
        }
        return false;
    }
    bool operator==(const Fog&) const = default;
};

// The media of the fog (shader/FogShared.h) in the table's order, positions less (originX, originY, originZ) (the
// render origin): the layer, the enabled volumes, then the boxes of the enabled gases (their `texture` kInvalidIndex:
// the caller gives them their densities' grid), at most gpu::kMaxFogMedia. The CPU reference, which simulates no gas,
// passes none.
std::vector<gpu::FogMedium> MakeFogMedia(const Fog& fog, std::span<const ParticleGas> gases, double originX,
                                         double originY, double originZ);

// The gas each kFogGrid medium of MakeFogMedia came from (its index in `gases`), in their order.
std::vector<u32> FogMediaGases(const Fog& fog, std::span<const ParticleGas> gases);

} // namespace air::renderer
