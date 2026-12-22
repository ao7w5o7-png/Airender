#ifndef AIR_PT_PANE_OPTICS
#define AIR_PT_PANE_OPTICS
// Both faces of a planar slab, with one-way RGB attenuation a. Sum every internal round trip.
// The two interfaces cancel the angular deflection of the transmitted ray.
struct PaneOptics
{
    float3 reflection;
    float3 transmission;
};

PaneOptics PaneCoefficients(float ior, float cosine, float3 tint)
{
    float r = ior == 1.0f ? 0.0f : FrDielectric(cosine, ior);
    float3 a = saturate(tint);
    float3 one = float3(1.0f, 1.0f, 1.0f);
    float3 denominator = max(one - r * r * a * a, one * 1e-7f);
    PaneOptics pane;
    pane.transmission = (1.0f - r) * (1.0f - r) * a / denominator;
    pane.reflection = r * (one + a * pane.transmission);
    return pane;
}

#endif
