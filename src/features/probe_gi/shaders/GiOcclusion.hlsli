// Probe GI: what the geometry near a pixel leaves of its light (ProbeGiShared.h, kGiOcclusion). The screen probes are
// a tile of pixels apart and the light the pixels take from them is smooth: the folds of a curtain, a relief, the
// foot of a wall were lit as the open surface beside them (sponza's irradiance had a sixth of the path tracer's
// local contrast). The depth buffer within GiFrame::occlusionRadius pixels (a tile: what the probes do not
// resolve) tells how much of a pixel's hemisphere is free: a horizon search along slices through the view vector
// (Jimenez et al. 2016), each sample a slab between its surface and GiFrame::occlusionThickness behind it, the
// sectors of the slice they hide kept as bits (Therrien et al. 2023: what is thin hides only its own sectors, and
// light passes behind it), the sectors of equal weight in the slice's integral (the cosine around the normal times
// the sine of the angle from the view vector).
//   Pixels: one slice a frame per 2 x 2 of them (its top left pixel's), its direction and its samples' offset from a
//   4 x 4 pattern turned every frame, blended into the texel's visibility over frames (GiOcclusion.hlsl) and kept with
//   its view depth; a pixel takes the four around it that lie at its depth (FilteredVisibility). (A slice per pixel
//   and the 4 x 4 around: the pass 0.065 ms and the composite 0.03 ms more at 836 x 623 on an RTX 5070, against
//   0.02 and 0.01 so.)
//   Probes: their own pixel's (ProbeVisibility, taken when their harmonics are made: ProbeSh.hlsl), so that a
//   probe's light divided by it and multiplied by its pixel's again is the probe's. (Slices of their own, 4 or 8 at
//   the probe, cost the placement 0.02 ms: their reads wait for the surface's normal.)
// The light the occluders reflect themselves comes back by the albedo (MultiBounce).
#ifndef AIR_PROBE_GI_OCCLUSION_HLSLI
#define AIR_PROBE_GI_OCCLUSION_HLSLI

#include "GiCommon.hlsli"

static const uint kOcclusionSectors = 32u;
static const uint kOcclusionSteps = 4u;        // depth samples per side of a slice
static const float kOcclusionFar = 1.5f;       // of the radius in metres: farther samples are not the near field
static const float kOcclusionSkyDepth = 65000.0f;
// The least a probe's light is divided by (a probe in a crack would otherwise light its tile many times over).
static const float kLeastVisibility = 0.25f;

// The view space position (x right, y up, z along the view axis) of the sample of pixel `pixel` at view depth z.
float3 ViewPosition(GiFrame f, float2 pixel, float z)
{
    float2 size = float2(f.width, f.height);
    float2 ndc = float2((pixel.x + 0.5f + f.jitter.x) / size.x * 2.0f - 1.0f,
                        1.0f - (pixel.y + 0.5f + f.jitter.y) / size.y * 2.0f);
    return float3(ndc.x * f.camera.position.w * f.camera.forward.w, ndc.y * f.camera.position.w, 1.0f) * z;
}

float3 ViewDirection(GiFrame f, float3 world)
{
    return float3(dot(world, f.camera.right.xyz), dot(world, f.camera.up.xyz), dot(world, f.camera.forward.xyz));
}

float3 WorldDirection(GiFrame f, float3 view)
{
    return f.camera.right.xyz * view.x + f.camera.up.xyz * view.y + f.camera.forward.xyz * view.z;
}

// The view depths of a pixel's four neighbours (left, right, above, below; 0 off the image), for ViewSurfaceNormal.
float4 NeighbourDepths(GiFrame f, Texture2D<float> depth, int2 pixel)
{
    int2 last = int2(f.width, f.height) - 1;
    return float4(pixel.x > 0 ? depth.Load(int3(pixel - int2(1, 0), 0)) : 0.0f,
                  pixel.x < last.x ? depth.Load(int3(pixel + int2(1, 0), 0)) : 0.0f,
                  pixel.y > 0 ? depth.Load(int3(pixel - int2(0, 1), 0)) : 0.0f,
                  pixel.y < last.y ? depth.Load(int3(pixel + int2(0, 1), 0)) : 0.0f);
}

// The view space normal of the surface the depth buffer shows at a pixel (view space position p, view depth z),
// as ProbeFit.hlsli's SurfaceNormal: from the neighbour nearer in depth on each axis (`neighbours`: the view depths
// left, right, above and below; 0 where there is none), `shading` (view space) where that leans more than 60
// degrees from it. Without the neighbours' world positions, and their depths read with the pixel's own: read after
// it, they were a third of the occlusion's pass. (Across both neighbours of an axis where both lie on the
// pixel's surface, or the shading normal wherever the two sides give different normals, so that the normal does
// not go from one face of a rounded edge to the other with the frame's jitter: the displayed frame flickered more,
// sponza's pixels that deviate by more than 2 of 255 over 96 frames 0.85% -> 1.04%.)
float3 ViewSurfaceNormal(GiFrame f, float2 pixel, float3 p, float z, float4 neighbours, float3 shading)
{
    float4 apart = select(and(neighbours > 0.0f, neighbours < 65000.0f), abs(neighbours - z), 1e30f);
    bool left = apart.x <= apart.y;
    bool above = apart.z <= apart.w;
    if (min(apart.x, apart.y) >= 1e30f || min(apart.z, apart.w) >= 1e30f)
    {
        return shading;
    }
    float3 dx = left ? p - ViewPosition(f, pixel - float2(1.0f, 0.0f), neighbours.x)
                     : ViewPosition(f, pixel + float2(1.0f, 0.0f), neighbours.y) - p;
    float3 dy = above ? p - ViewPosition(f, pixel - float2(0.0f, 1.0f), neighbours.z)
                      : ViewPosition(f, pixel + float2(0.0f, 1.0f), neighbours.w) - p;
    float3 n = cross(dx, dy);
    if (dot(n, n) <= 1e-20f)
    {
        return shading;
    }
    n = normalize(n);
    n = dot(n, p) > 0.0f ? -n : n; // towards the camera
    return dot(n, shading) < 0.5f ? shading : n;
}

// acos within 7e-5 radians (Abramowitz and Stegun 4.4.45).
float FastAcos(float x)
{
    float a = abs(x);
    float r = sqrt(1.0f - a) * (1.5707288f + a * (-0.2121144f + a * (0.0742610f - 0.0187293f * a)));
    return x < 0.0f ? kPi - r : r;
}

// The integral from 0 to theta of cos(t - gamma) |sin t|: a slice's measure up to the angle theta from the view
// vector, gamma the angle of the normal projected into the slice (Jimenez et al. 2016).
float SliceIntegral(float theta, float gamma, float cosGamma, float sinGamma)
{
    float arc = 0.25f * (-cos(2.0f * theta - gamma) + cosGamma + 2.0f * theta * sinGamma);
    return theta < 0.0f ? -arc : arc;
}

struct SliceVisibility
{
    float visible; // the share of the slice's measure nothing hides
    float weight;  // the slice's measure: its share of the hemisphere's light
};

// The depth buffer along a slice: kOcclusionSteps pixels each way from `pixel` along screen direction `direction` (a
// unit vector, y down), denser near the pixel, where the contact is; `offset` in [0, 1) moves them. Read apart from
// the slice's sum (OcclusionSlice), so that a pass issues them before it knows the pixel's surface: its reads then
// go out together (the pass waits for its longest chain of reads).
struct SliceSamples
{
    int2 pixels[2u * kOcclusionSteps];
    float depths[2u * kOcclusionSteps]; // 0: none (the pixel itself, off the image)
};

SliceSamples LoadSlice(GiFrame f, Texture2D<float> depth, int2 pixel, float2 direction, float offset)
{
    SliceSamples samples;
    int2 last = int2(f.width, f.height) - 1;
    [unroll] for (uint i = 0u; i < 2u * kOcclusionSteps; ++i)
    {
        float s = i < kOcclusionSteps ? 1.0f : -1.0f;
        float t = (float(i % kOcclusionSteps) + offset) / float(kOcclusionSteps);
        int2 q = pixel + int2(round(direction * (s * f.occlusionRadius * t * t)));
        bool none = all(q == pixel) || any(q < 0) || any(q > last);
        samples.pixels[i] = q;
        samples.depths[i] = none ? 0.0f : depth.Load(int3(clamp(q, int2(0, 0), last), 0));
    }
    return samples;
}

// One slice of the hemisphere around view space normal n at view space point p: the plane through the view vector
// and screen direction `direction`, with the depths LoadSlice read along it.
SliceVisibility OcclusionSlice(GiFrame f, SliceSamples samples, float3 p, float3 n, float2 direction)
{
    SliceVisibility result;
    result.visible = 1.0f;
    result.weight = 0.0f;
    float3 v = normalize(-p);
    float3 d = float3(direction.x, -direction.y, 0.0f);
    float3 axis = normalize(cross(d, v));
    float3 ortho = d - v * dot(d, v);
    float3 projected = n - axis * dot(n, axis);
    float projectedLength = length(projected);
    if (projectedLength < 1e-4f)
    {
        return result;
    }
    float cosGamma = saturate(dot(projected, v) / projectedLength);
    float side = dot(ortho, projected) < 0.0f ? -1.0f : 1.0f;
    float sinGamma = side * sqrt(saturate(1.0f - cosGamma * cosGamma));
    float gamma = side * FastAcos(cosGamma);
    // The slice: the angles within a quarter turn of the normal's.
    float lo = gamma - 0.5f * kPi;
    float hi = gamma + 0.5f * kPi;
    float integralLo = SliceIntegral(lo, gamma, cosGamma, sinGamma);
    float total = cosGamma + gamma * sinGamma; // SliceIntegral(hi) - SliceIntegral(lo)
    float scale = float(kOcclusionSectors) / max(total, 1e-4f);
    float metres = f.occlusionRadius * PixelFootprint(f, p.z);
    float far2 = kOcclusionFar * kOcclusionFar * metres * metres;
    float thickness = f.occlusionThickness * metres;
    uint mask = 0u;
    [unroll] for (uint i = 0u; i < 2u * kOcclusionSteps; ++i)
    {
        float s = i < kOcclusionSteps ? 1.0f : -1.0f;
        float z = samples.depths[i];
        if (!(z < kOcclusionSkyDepth) || z <= 0.0f)
        {
            continue;
        }
        float3 front = ViewPosition(f, float2(samples.pixels[i]), z) - p;
        float front2 = dot(front, front);
        if (front2 > far2)
        {
            continue;
        }
        // The slab between the sample's surface and `thickness` behind it (away from the camera).
        float3 back = front - v * thickness;
        float a = s * FastAcos(clamp(dot(front, v) * rsqrt(max(front2, 1e-12f)), -1.0f, 1.0f));
        float b = s * FastAcos(clamp(dot(back, v) * rsqrt(max(dot(back, back), 1e-12f)), -1.0f, 1.0f));
        float from = clamp(min(a, b), lo, hi);
        float to = clamp(max(a, b), lo, hi);
        float first = round((SliceIntegral(from, gamma, cosGamma, sinGamma) - integralLo) * scale);
        float end = round((SliceIntegral(to, gamma, cosGamma, sinGamma) - integralLo) * scale);
        uint begin = uint(clamp(first, 0.0f, float(kOcclusionSectors)));
        uint count = uint(clamp(end, 0.0f, float(kOcclusionSectors))) - begin;
        mask |= count >= kOcclusionSectors ? 0xFFFFFFFFu : (((1u << count) - 1u) << begin);
    }
    result.visible = 1.0f - float(countbits(mask)) / float(kOcclusionSectors);
    result.weight = projectedLength * total;
    return result;
}

// The light a surface of albedo `albedo` keeps under visibility `visibility`, with what its surroundings reflect
// into the hidden part: they are taken to be lit as the surface is and of its albedo, the series of their bounces
// summed. A white surface among white ones then keeps all of it, as it must (the white furnace: the fitted
// polynomial of Jimenez et al. 2016 keeps 0.9 at half the visibility there, and left its creases 10% dark; at
// albedos of 0.3 to 0.7 the two agree within 2%).
float3 MultiBounce(float visibility, float3 albedo)
{
    return visibility / (1.0f - albedo * (1.0f - visibility));
}

// The size of the occlusion's texture (GiOcclusion.hlsl): a texel per 2 x 2 pixels, its top left one's slice.
uint2 OcclusionSize(GiFrame f)
{
    return (uint2(f.width, f.height) + 1u) / 2u;
}

// The 2 x 2 texels of the occlusion around a pixel: their slices' visibility, the view depths they were taken at
// and their bilinear weights (read apart from the filter, so that a pass can issue them before it knows the
// pixel's depth).
struct VisibilityTexels
{
    float4 visible;
    float4 depths;
    float4 bilinear;
};

VisibilityTexels LoadVisibility(GiFrame f, Texture2D<float2> occlusion, uint2 pixel)
{
    float2 at = (float2(pixel) - 0.5f) * 0.5f;
    float2 base = floor(at);
    float2 w1 = at - base;
    float2 uv = (base + 1.0f) / float2(OcclusionSize(f)); // the corner the four share
    VisibilityTexels t;
    t.visible = occlusion.GatherRed(gPointClamp, uv);
    t.depths = occlusion.GatherGreen(gPointClamp, uv);
    // Gather's order: (0, 1), (1, 1), (1, 0), (0, 0).
    t.bilinear = float4((1.0f - w1.x) * w1.y, w1.x * w1.y, w1.x * (1.0f - w1.y), (1.0f - w1.x) * (1.0f - w1.y));
    return t;
}

// A pixel's visibility: the slices of the 2 x 2 texels around it that lie at its depth z, by their distance;
// `weight`: how much of them did. Where none does, the texels' that hold any surface (nothing is hidden only where
// all four show the sky): taken as open there, a pixel in a crevice whose four texels' samples had all moved to
// the surface beside it, as the frame's jitter does on some of its phases, flashed with all of the crevice's light.
float FilteredVisibility(GiFrame f, VisibilityTexels t, float z, out float weight)
{
    float tolerance = 0.02f * z + 4.0f * PixelFootprint(f, z);
    float4 surface = t.bilinear * step(0.0f, t.depths);
    float4 w = surface * saturate(1.0f - abs(t.depths - z) / tolerance);
    weight = dot(w, float4(1.0f, 1.0f, 1.0f, 1.0f));
    if (weight > 1e-4f)
    {
        return dot(t.visible, w) / weight;
    }
    float any = dot(surface, float4(1.0f, 1.0f, 1.0f, 1.0f));
    return any > 1e-4f ? dot(t.visible, surface) / any : 1.0f;
}

float FilteredVisibility(GiFrame f, VisibilityTexels t, float z)
{
    float weight;
    return FilteredVisibility(f, t, z, weight);
}

float FilteredVisibility(GiFrame f, Texture2D<float2> occlusion, uint2 pixel, float z)
{
    return FilteredVisibility(f, LoadVisibility(f, occlusion, pixel), z);
}

// What the surroundings of a probe's pixel leave of its light: the pixel's own estimate, with what they reflect
// themselves (`albedo`: all the surface there reflects, its diffuse and its specular lobe), so that the probe's
// light divided by it and multiplied by the pixel's again is the probe's.
float3 ProbeVisibility(GiFrame f, Texture2D<float2> occlusion, uint2 pixel, float z, float3 albedo)
{
    float visibility = FilteredVisibility(f, occlusion, pixel, z);
    return max(MultiBounce(visibility, saturate(albedo)), kLeastVisibility);
}

#endif
