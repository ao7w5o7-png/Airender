// The sea's facets as a ray sees them (docs/architecture.md §8.36), shared by C++ and HLSL: microfacet theory's visible
// normals of the waves' slopes. The sea is triangles that show the waves down to their spacing, shading normals that
// show them down to a footprint (the finest when accumulating) and a lobe for the rest. A ray meets a triangle by its
// visible area, as the waves it shows mask one another, but a point of it by its area: the shading normals there are
// the waves' as they lie about the triangle, not as the ray sees them. Of those, the ones facing away hide behind the
// waves in front (masking) and the ones facing the ray show more. OceanFacetWeight turns the one into the other for
// Gaussian slopes about the triangle with Smith's masking (Beckmann's distribution of their variance): its mean over the
// triangle's points is 1 (Ocean_SeaFacetsWeighTheirVisibleShare), so that the facets weigh as seen but the light the
// triangle sends stays its own.
#ifndef AIR_RENDERER_OCEAN_FACETS_HLSLI
#define AIR_RENDERER_OCEAN_FACETS_HLSLI

#include "air/renderer/shader/HlslCompat.h"

// Smith's Lambda for Gaussian slopes of variance `variance` over both axes (Beckmann's distribution, alpha^2 =
// variance) towards a direction whose cosine to their mean normal is `cosTheta` (> 0): Walter et al. 2007's fit.
AIR_INLINE float OceanSmithLambda(float cosTheta, float variance)
{
    float sinTheta = sqrt(max(1.0f - cosTheta * cosTheta, 0.0f));
    if (!(variance > 0.0f) || !(sinTheta > 0.0f))
    {
        return 0.0f;
    }
    float a = cosTheta / (sqrt(variance) * sinTheta);
    return a < 1.6f ? (1.0f - 1.259f * a + 0.396f * a * a) / (3.535f * a + 2.181f * a * a) : 0.0f;
}

// The weight of the facet a ray met at a point of a triangle of the sea: wo the direction towards where the ray came
// from, ng the triangle's normal (on wo's side), m the shading normal; `unresolved` the variance of the slopes the
// triangle does not show, `lobe` the part of it the shading normal leaves to its lobe (0 for the finest normals). The
// facet counts by its visible area, times what of its lobe's facets face wo; a shading normal facing away keeps what of
// its lobe still faces wo (nothing without a lobe).
AIR_INLINE float OceanFacetWeight(float3 wo, float3 ng, float3 m, float unresolved, float lobe)
{
    float cosG = dot(wo, ng);
    if (!(cosG > 0.0f))
    {
        return 1.0f; // (a ray along the triangle: as it lies)
    }
    float cosM = dot(wo, m);
    float seen = cosM > 0.0f ? cosM * (1.0f + OceanSmithLambda(cosM, lobe)) : -cosM * OceanSmithLambda(-cosM, lobe);
    return seen / ((1.0f + OceanSmithLambda(cosG, unresolved)) * cosG * max(dot(m, ng), 1e-3f));
}

#endif
