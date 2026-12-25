// Water (docs/architecture.md §8.37): a rough dielectric interface between the air and a medium that absorbs and
// scatters, with foam as a diffuse layer over the interface. Shared by HLSL and C++: the path tracer's water kernels
// and the CPU reference render with it, Water.cpp hands it to the tests.
//
// The interface is the clear coat's rough dielectric (Bsdf.hlsli EvaluateInterface, InterfacePdf, SampleInterface:
// Walter et al. 2007 as pbrt-v4 has it, GGX sampled by visible normals, exact Fresnel) at the water's index. Its local
// frame's z points out of the water, to the side the surface's triangles wind towards; wo.z < 0 is a view from inside,
// where total internal reflection closes everything outside Snell's window. Light is carried as radiance: crossing
// into the water it gains eta^2, leaving it loses as much (pbrt-v4's TransportMode::Radiance).
//
// Foam covers a share c of the surface: f = (1 - c) f_interface + c f_foam, f_foam a diffuse layer of albedo A (the
// foam's colour). From above it reflects A / pi and lets (1 - A) / pi through into the water; from below it lets
// (1 - A) / (pi eta^2) through into the air and reflects the rest back down, (1 - (1 - A) / eta^2) / pi: like the
// interface, it traps most of the light that reaches it from the water. Both parts conserve energy and are
// reciprocal across the interface (Veach 1997: f(wi -> wo) / eta_o^2 = f(wo -> wi) / eta_i^2, eta the index on each
// direction's side), so a white furnace keeps its equilibrium: radiance L in the air, eta^2 L in the water.
//
// The medium has absorption and scattering coefficients per colour channel (1/m; renderer/Water.h's presets, fitted
// to pure water's absorption spectrum and to particles' scattering) and Henyey-Greenstein's g. Free flights through
// it are sampled with one coefficient for all channels (WaterMajorant), the channels' differences carried by the
// weights, which never grow along a flight.
#ifndef AIR_PT_WATER_HLSLI
#define AIR_PT_WATER_HLSLI

#include "air/renderer/shader/Bsdf.hlsli"

// A water surface's BSDF at a point.
struct WaterSurface
{
    float ior;        // of the water relative to the air above it
    float alpha;      // the interface's GGX alpha
    float foam;       // the share foam covers, 0..1
    float3 foamColor; // the foam's albedo
};

// The water behind a surface.
struct WaterMedium
{
    float3 absorption; // 1/m
    float3 scattering; // 1/m
    float anisotropy;  // Henyey-Greenstein g of the scattering
};

AIR_CONST uint kWaterLobes = kInterfaceReflection | kInterfaceTransmission;

// --- Surface -------------------------------------------------------------------------------------

// The share of the light reaching the foam from wo's side that it reflects: what its samples choose the side by.
float WaterFoamReflection(WaterSurface w, bool above)
{
    float3 reflected = above ? w.foamColor : 1.0f - (1.0f - w.foamColor) / (w.ior * w.ior);
    return clamp(Luminance(reflected), 0.05f, 0.95f);
}

// f_foam(wo, wi), light arriving from wi and leaving towards wo, without the cosine.
float3 WaterFoamF(WaterSurface w, float3 wo, float3 wi)
{
    float3 through = (1.0f - w.foamColor) * kInvPi;
    float inverse = 1.0f / (w.ior * w.ior);
    if (wo.z > 0.0f)
    {
        return wi.z > 0.0f ? w.foamColor * kInvPi : through * inverse;
    }
    return wi.z > 0.0f ? through : (1.0f - (1.0f - w.foamColor) * inverse) * kInvPi;
}

// The solid angle pdf of SampleWater drawing wi.
float WaterPdf(WaterSurface w, float3 wo, float3 wi)
{
    float pdf = 0.0f;
    if (w.foam < 1.0f)
    {
        pdf = (1.0f - w.foam) * InterfacePdf(wo, wi, w.alpha, w.ior, kWaterLobes);
    }
    if (w.foam > 0.0f)
    {
        float reflect = WaterFoamReflection(w, wo.z > 0.0f);
        pdf += w.foam * (wo.z * wi.z > 0.0f ? reflect : 1.0f - reflect) * abs(wi.z) * kInvPi;
    }
    return pdf;
}

// f(wo, wi) |cos(theta_i)| on either side, the foam's part as the diffuse one, and the pdf of SampleWater.
BsdfEval EvaluateWater(WaterSurface w, float3 wo, float3 wi)
{
    BsdfEval e;
    float cosI = abs(wi.z);
    e.fCosDiffuse = float3(0.0f, 0.0f, 0.0f);
    if (w.foam > 0.0f)
    {
        e.fCosDiffuse = WaterFoamF(w, wo, wi) * (w.foam * cosI);
    }
    float f = 0.0f;
    if (w.foam < 1.0f)
    {
        f = EvaluateInterface(wo, wi, w.alpha, w.ior, true) * ((1.0f - w.foam) * cosI);
    }
    e.fCos = e.fCosDiffuse + float3(f, f, f);
    e.pdf = WaterPdf(w, wo, wi);
    return e;
}

// The foam with probability c (the side by how much it reflects), else the interface's reflection or transmission
// by the Fresnel reflectance of the visible normal drawn; weighed by the mixture's pdf.
BsdfSample SampleWater(WaterSurface w, float3 wo, float uLobe, float2 u)
{
    float3 wi;
    if (uLobe < w.foam)
    {
        bool above = wo.z > 0.0f;
        bool reflect = uLobe < w.foam * WaterFoamReflection(w, above);
        float3 h = SampleCosineHemisphere(u);
        wi = above == reflect ? h : -h;
    }
    else
    {
        float uInterface = min((uLobe - w.foam) / (1.0f - w.foam), 0.99999994f);
        InterfaceSample s = SampleInterface(wo, w.alpha, w.ior, uInterface, u, kWaterLobes, true);
        if (!s.valid)
        {
            return InvalidBsdfSample();
        }
        wi = s.wi;
    }
    return MakeBsdfSample(wi, EvaluateWater(w, wo, wi));
}

// SampleWater restricted to one side of the surface (sameSide: wo's, the reflections; else across it): the real-time
// path takes the light across a water surface the camera sees and leaves its reflection to a second path
// (Integrator.hlsli kFlagWaterSplit), which takes away the noise of choosing one by its Fresnel reflectance. The foam
// is drawn by its estimated share of the side's light, the interface's estimated by the Fresnel reflectance at the
// macro normal; the interface's sample is its lobe's alone (its weight carries the Fresnel term).
float WaterSideFoamProbability(WaterSurface w, float3 wo, bool sameSide)
{
    if (w.foam <= 0.0f || w.foam >= 1.0f)
    {
        return w.foam;
    }
    float r = WaterFoamReflection(w, wo.z > 0.0f);
    float foam = w.foam * (sameSide ? r : 1.0f - r);
    float fresnel = FrDielectric(wo.z, w.ior);
    float dielectric = (1.0f - w.foam) * (sameSide ? fresnel : 1.0f - fresnel);
    return foam / max(foam + dielectric, 1e-12f);
}

// Share of radiance on the deterministic mirror ray. The uncovered interface transmits the
// remaining 1 - foam - reflected, while the covered area returns foam * foamColor diffusely.
float WaterMirrorShare(WaterSurface w, float cosO)
{
    return (1.0f - w.foam) * FrDielectric(cosO, w.ior);
}

// What rippled water mirrors towards an eye that sees its averaged surface at the cosine `mu`, the slopes averaged
// away a Gaussian of `variance` over both axes. x: the share of the light the interface returns; y: how far the facet
// that stands for that light leans towards the eye, as a slope. Every facet counts by the area it shows the eye, for the
// lean by the light it returns too. A grazing sight sees the facets that face it: they mirror the sky well above the
// horizon, and return less of it than level water.
float2 WaterFacets(float mu, float variance, float ior)
{
    const uint kSlopes = 8u; // a midpoint rule over those it sees, up to 3 deviations: the share within 2%
    mu = max(mu, 1e-3f);
    float run = sqrt(saturate(1.0f - mu * mu));
    float deviation = sqrt(0.5f * variance);
    float first = max(-mu / max(run * deviation, 1e-6f), -3.0f);
    float width = (3.0f - first) / float(kSlopes);
    float seen = 0.0f;
    float light = 0.0f;
    float lean = 0.0f;
    for (uint i = 0u; i < kSlopes; ++i)
    {
        float x = first + (float(i) + 0.5f) * width;
        float slope = x * deviation;
        float area = exp(-0.5f * x * x) * (mu + run * slope);
        float returned = area * FrDielectric((mu + run * slope) / sqrt(1.0f + slope * slope), ior);
        seen += area;
        light += returned;
        lean += returned * slope;
    }
    return float2(light / seen, lean / light);
}

// The normal `up` leaning towards wo by `slope`.
float3 WaterLeaningNormal(float3 up, float3 wo, float slope)
{
    float3 along = wo - up * dot(wo, up);
    return normalize(up + along * (slope / max(length(along), 1e-3f)));
}

// The solid angle pdf of SampleWaterSide drawing wi.
float WaterSidePdf(WaterSurface w, float3 wo, float3 wi, bool sameSide)
{
    if ((wo.z * wi.z > 0.0f) != sameSide)
    {
        return 0.0f;
    }
    float foam = WaterSideFoamProbability(w, wo, sameSide);
    float pdf = foam * abs(wi.z) * kInvPi;
    if (foam < 1.0f)
    {
        uint lobe = sameSide ? kInterfaceReflection : kInterfaceTransmission;
        pdf += (1.0f - foam) * InterfacePdf(wo, wi, w.alpha, w.ior, lobe);
    }
    return pdf;
}

BsdfSample SampleWaterSide(WaterSurface w, float3 wo, float uLobe, float2 u, bool sameSide)
{
    float3 wi;
    if (uLobe < WaterSideFoamProbability(w, wo, sameSide))
    {
        float3 h = SampleCosineHemisphere(u);
        wi = (wo.z > 0.0f) == sameSide ? h : -h;
    }
    else
    {
        uint lobe = sameSide ? kInterfaceReflection : kInterfaceTransmission;
        InterfaceSample s = SampleInterface(wo, w.alpha, w.ior, 0.0f, u, lobe, true);
        if (!s.valid)
        {
            return InvalidBsdfSample();
        }
        wi = s.wi;
    }
    BsdfEval e = EvaluateWater(w, wo, wi);
    e.pdf = WaterSidePdf(w, wo, wi, sameSide);
    return MakeBsdfSample(wi, e);
}

// --- Medium --------------------------------------------------------------------------------------

// The coefficient free flights are drawn with: at most any channel's extinction, so that a flight's weights never
// grow, and at most the strongest scattering (water that does not scatter: no flight ends inside).
float WaterMajorant(WaterMedium m)
{
    float3 extinction = m.absorption + m.scattering;
    return min(min(extinction.x, min(extinction.y, extinction.z)), MaxComponent(m.scattering));
}

// A free flight from a point in the water along a segment of length tMax (1e30: without end): true and its length
// t where it scatters before tMax, false where it passes. The path's throughput is multiplied by `weight`: the
// medium's density of scattering there (sigma_s e^(-sigma_t t)) or of passing (e^(-sigma_t tMax)), each over the
// probability of drawing it.
bool WaterFreeFlight(WaterMedium m, float tMax, float u, AIR_OUT(float) t, AIR_OUT(float3) weight)
{
    float3 extinction = m.absorption + m.scattering;
    float sigma = WaterMajorant(m);
    t = sigma > 0.0f ? -log(1.0f - u) / sigma : 1e30f;
    if (t < tMax)
    {
        weight = m.scattering * exp((float3(sigma, sigma, sigma) - extinction) * t) / sigma;
        return true;
    }
    t = tMax;
    weight = exp((float3(sigma, sigma, sigma) - extinction) * tMax);
    return false;
}

// What a straight segment of `distance` through the water lets through.
float3 WaterTransmittance(WaterMedium m, float distance)
{
    return exp(-(m.absorption + m.scattering) * distance);
}

// The direction towards a distant light (the sun) seen from inside water whose surface faces `up`: `toLight`
// refracted into it. `factor`: what the light's radiance times its solid angle becomes there, the Fresnel
// transmittance times cos(theta_air) / cos(theta_water): the light's disc shrinks and its radiance grows by eta^2
// (the radiance theorem) in the ratio that keeps the beam's power, which reaches a horizontal floor as it reached the
// surface. 0 when the light is below the surface's horizon.
float3 WaterRefractedLight(float3 toLight, float3 up, float ior, AIR_OUT(float) factor)
{
    factor = 0.0f;
    float cosAir = dot(toLight, up);
    float etap;
    float3 refracted;
    if (cosAir <= 0.0f || !RefractInterface(toLight, up, ior, etap, refracted))
    {
        return toLight;
    }
    float3 d = -refracted;
    float cosWater = dot(d, up);
    factor = (1.0f - FrDielectric(cosAir, ior)) * cosAir / max(cosWater, 1e-6f);
    return d;
}

#endif
