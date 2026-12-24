// How a pixel takes a texel's resampled GI (IndirectResolve.hlsl, docs/architecture.md §8.35): the geometry a sample's
// weight counts, and the two bounds that keep one texel's sample from outshining the light it stands for.
// Shared by HLSL and C++ (HlslCompat.h).
#ifndef AIR_PT_RESOLVE_WEIGHT_HLSLI
#define AIR_PT_RESOLVE_WEIGHT_HLSLI

// A texel's sample whose point lies nearer to the texel's surface than kNearReach times the farthest texel's distance
// from the pixel is light from the same direction at the pixel, one twice as far light from the same point.
AIR_CONST float kNearReach = 2.0f;
// The most a sample counts at the pixel, over what its geometry makes of it at the texel's own surface.
AIR_CONST float kMaxGain = 4.0f;
// The most HorizonGain makes up for: a texel's normal 60 degrees off its surface's, the widest that counts as alike
// (kNormalThreshold) before a level one.
AIR_CONST float kMaxHorizonGain = 4.0f / 3.0f;

// The density of a cosine draw from a surface (p, n) at a sample's point (x2, n2), but for 1 / pi: the surface's cosine
// towards it, its cosine back, over the squared distance. 0 where either faces away.
float SampleGeometry(float3 p, float3 n, float3 x2, float3 n2)
{
    float3 toX2 = x2 - p;
    float d2 = max(dot(toX2, toX2), 1e-12f);
    float3 wi = toX2 * rsqrt(d2);
    return max(dot(n, wi), 0.0f) * max(-dot(n2, wi), 0.0f) / d2;
}

// How much of a sample `distance` from its texel's surface the pixel reconnects to its point (the rest it takes along
// the texel's own direction): 0 in the near field, where the texels' spacing changes the direction and the distance
// more than the light. reach: the farthest texel's distance from the pixel.
float FarShare(float distance, float reach)
{
    return reach > 0.0f ? saturate(distance / (kNearReach * reach) - 1.0f) : 1.0f;
}

// What bounds a reconnected sample: its geometry at the pixel (`here`) over the texel's own (`own`), whose inverse its
// W holds. A point the texel saw edge-on, seen whole from the pixel, would else shine by their ratio, without a limit.
float GainBound(float here, float own)
{
    return here > kMaxGain * own ? kMaxGain * own / here : 1.0f;
}

// What a texel's sample counts at the pixel, whose `count` texels' samples add up to the light there: x along the
// direction the texel found it in, an even share of the texels'; y reconnected to its point (`farShare`, FarShare), by
// the balance heuristic over the texels' densities there (`own` the texel's, `all` their sum), bounded by the pixel's
// own (`here`; 0: not bounded).
float2 ResolveShares(float farShare, uint count, float own, float all, float here)
{
    return float2((1.0f - farShare) / float(count), all > 0.0f ? farShare * own / all * GainBound(here, own) : 0.0f);
}

// The direction `wi` seen from a surface of normal `from`, at one of normal `to`: turned as the smallest turn that
// takes the one normal to the other.
float3 TurnDirection(float3 wi, float3 from, float3 to)
{
    float3 both = from + to;
    return wi - both * (dot(both, wi) / max(1.0f + dot(from, to), 1e-3f)) + to * (2.0f * dot(from, wi));
}

// What makes up for the directions a texel's surface hid from its rays: of the cosine lobe about a shading normal, the
// geometric surface leaves (1 + cos) / 2, cos between the two normals. `pixel`: the pixel's cosine, whose own surface
// cuts the turned directions again; `texel`: the texel's.
float HorizonGain(float pixel, float texel)
{
    return clamp((1.0f + pixel) / max(1.0f + texel, 1e-3f), 1.0f, kMaxHorizonGain);
}

#endif
