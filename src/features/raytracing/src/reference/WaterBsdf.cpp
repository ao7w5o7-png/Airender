// Compiles air/renderer/shader/Water.hlsli (and the Bsdf.hlsli it builds on) as C++.

#include "air/features/raytracing/WaterBsdf.h"

#include "air/renderer/shader/HlslCompat.h"

#include <cmath>

namespace air::pt
{
namespace water_shader
{

using namespace air::hlsl;

float BsdfLutLoad(uint index);

#include "air/renderer/shader/Water.hlsli"

float BsdfLutLoad(uint index)
{
    return GetBsdfLut()[index];
}

} // namespace water_shader

namespace
{

water_shader::WaterSurface ToShader(const WaterBsdf& water)
{
    water_shader::WaterSurface w;
    w.ior = water.ior;
    w.alpha = water_shader::RoughnessToAlpha(water.roughness);
    w.foam = water.foam;
    w.foamColor = water_shader::float3(water.foamColor[0], water.foamColor[1], water.foamColor[2]);
    return w;
}

water_shader::float3 ToShader(const Direction& d)
{
    return water_shader::float3(d[0], d[1], d[2]);
}

Rgb ToRgb(water_shader::float3 c)
{
    return {c.x, c.y, c.z};
}

} // namespace

BsdfValue EvaluateWater(const WaterBsdf& water, const Direction& wo, const Direction& wi)
{
    const water_shader::BsdfEval e = water_shader::EvaluateWater(ToShader(water), ToShader(wo), ToShader(wi));
    return {ToRgb(e.fCos), e.pdf};
}

namespace
{

BsdfDraw ToDraw(const water_shader::BsdfSample& s)
{
    BsdfDraw draw;
    draw.wi = {s.wi.x, s.wi.y, s.wi.z};
    draw.weight = ToRgb(s.weight);
    draw.pdf = s.pdf;
    draw.valid = s.valid;
    return draw;
}

} // namespace

BsdfDraw SampleWater(const WaterBsdf& water, const Direction& wo, float uLobe, float u0, float u1)
{
    return ToDraw(water_shader::SampleWater(ToShader(water), ToShader(wo), uLobe, water_shader::float2(u0, u1)));
}

BsdfDraw SampleWaterSide(const WaterBsdf& water, const Direction& wo, float uLobe, float u0, float u1, bool sameSide)
{
    return ToDraw(
        water_shader::SampleWaterSide(ToShader(water), ToShader(wo), uLobe, water_shader::float2(u0, u1), sameSide));
}

float WaterSidePdf(const WaterBsdf& water, const Direction& wo, const Direction& wi, bool sameSide)
{
    return water_shader::WaterSidePdf(ToShader(water), ToShader(wo), ToShader(wi), sameSide);
}

WaterMirrorFacets EvaluateWaterFacets(float mu, float variance, float ior)
{
    const water_shader::float2 facets = water_shader::WaterFacets(mu, variance, ior);
    return {facets.x, facets.y};
}

WaterFlight SampleWaterFlight(const Rgb& absorption, const Rgb& scattering, float tMax, float u)
{
    water_shader::WaterMedium m;
    m.absorption = water_shader::float3(absorption[0], absorption[1], absorption[2]);
    m.scattering = water_shader::float3(scattering[0], scattering[1], scattering[2]);
    m.anisotropy = 0.0f;
    WaterFlight flight;
    water_shader::float3 weight;
    flight.scattered = water_shader::WaterFreeFlight(m, tMax, u, flight.distance, weight);
    flight.weight = ToRgb(weight);
    return flight;
}

Direction RefractSunIntoWater(const Direction& toSun, float ior, float* factor)
{
    float f = 0.0f;
    const water_shader::float3 d =
        water_shader::WaterRefractedLight(ToShader(toSun), water_shader::float3(0.0f, 1.0f, 0.0f), ior, f);
    *factor = f;
    return {d.x, d.y, d.z};
}

} // namespace air::pt
