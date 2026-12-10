// Water's optical properties (Water.h).

#include "air/renderer/Water.h"

#include <cmath>
#include <utility>

namespace air::renderer
{

WaterMedium MakeWaterMedium(WaterKind kind)
{
    // Fitted as Water.h describes; per metre, linear sRGB.
    switch (kind)
    {
    case WaterKind::Clear: return {{0.3250f, 0.0508f, 0.0029f}, {0.0181f, 0.0221f, 0.0298f}, 0.735f};
    case WaterKind::Sea: return {{0.3250f, 0.0530f, 0.0252f}, {0.0524f, 0.0624f, 0.0797f}, 0.845f};
    case WaterKind::Coastal: return {{0.3108f, 0.0823f, 0.2076f}, {0.4435f, 0.5050f, 0.6016f}, 0.909f};
    case WaterKind::Murky: return {{0.2925f, 0.2634f, 1.1524f}, {1.8547f, 2.0099f, 2.2391f}, 0.916f};
    }
    return {};
}

bool WaterKindFromName(std::string_view name, WaterKind& kind)
{
    constexpr std::pair<std::string_view, WaterKind> kNames[] = {{"clear", WaterKind::Clear},
                                                                 {"sea", WaterKind::Sea},
                                                                 {"coastal", WaterKind::Coastal},
                                                                 {"murky", WaterKind::Murky}};
    for (const auto& [n, k] : kNames)
    {
        if (name == n)
        {
            kind = k;
            return true;
        }
    }
    return false;
}

namespace
{

// The share of Henyey-Greenstein's scattering into the backward hemisphere.
float BackwardShare(float g)
{
    return std::abs(g) < 1e-3f ? 0.5f : (1.0f - g) / (2.0f * g) * ((1.0f + g) / std::sqrt(1.0f + g * g) - 1.0f);
}

} // namespace

float3 WaterBodyColor(const WaterMedium& medium)
{
    const float backward = BackwardShare(medium.anisotropy);
    auto reflectance = [&](float absorption, float scattering)
    {
        const float bb = backward * scattering;
        return absorption + bb > 0.0f ? 0.54f * 0.33f * bb / (absorption + bb) : 0.0f;
    };
    return {reflectance(medium.absorption.x, medium.scattering.x),
            reflectance(medium.absorption.y, medium.scattering.y),
            reflectance(medium.absorption.z, medium.scattering.z)};
}

float3 WaterBodyColor(const WaterMedium& medium, float depth, float3 floor)
{
    const float backward = BackwardShare(medium.anisotropy);
    auto reflectance = [&](float absorption, float scattering, float albedo)
    {
        const float bb = backward * scattering;
        const float deep = absorption + bb > 0.0f ? 0.33f * bb / (absorption + bb) : 0.0f;
        const float below = deep + (albedo - deep) * std::exp(-2.0f * 1.2f * (absorption + bb) * depth);
        return 0.54f * below / (1.0f - 0.46f * below);
    };
    return {reflectance(medium.absorption.x, medium.scattering.x, floor.x),
            reflectance(medium.absorption.y, medium.scattering.y, floor.y),
            reflectance(medium.absorption.z, medium.scattering.z, floor.z)};
}

Material MakeWaterMaterial(std::string name, const WaterMedium& medium, float roughness, float foam)
{
    Material m;
    m.name = std::move(name);
    m.baseColor = WaterBodyColor(medium);
    m.roughness = roughness;
    m.water = true;
    m.waterIor = 1.33f;
    m.waterAbsorption = medium.absorption;
    m.waterScattering = medium.scattering;
    m.waterAnisotropy = medium.anisotropy;
    m.foam = foam;
    return m;
}

} // namespace air::renderer
