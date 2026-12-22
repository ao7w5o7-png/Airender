// The ocean on the GPU (docs/architecture.md §8.36), shared by C++ and HLSL: the wave spectrum's cascades, the inverse
// FFTs that make their fields every frame, the foam, the mips, and the surface's vertices made from them.
//
// A cascade is a square tile of `tile` metres, periodic, sampled at resolution x resolution points (the FFT's grid:
// point (x, z) at (x, z) * tile / resolution). Its modes are the wave vectors k = 2 pi / tile * (sx, sz), sx and sz in
// [-resolution / 2, resolution / 2) stored at (sx mod resolution, sz mod resolution); each cascade holds the waves of a
// band of |k| of its own (renderer::Ocean), so that the cascades' sum counts every wave once.
//
// The fields of a cascade (renderer::Ocean names them), as two RGBA32F Texture2DArrays with a slice per cascade and
// mips (box filtered, wrapping), and an RGBA16F one:
//   displacement  Dx, Dy, Dz, Jxz   the horizontal (choppy) and vertical displacement of the surface point that
//                                    rests at (x, z), and d Dx / dz (= d Dz / dx)
//   derivatives   hx, hz, Jxx, Jzz  the slopes d Dy / dx, d Dy / dz, and d Dx / dx, d Dz / dz
//   shading       hx^2, hz^2, hx hz, foam   the slopes' second moments (their mips give the slopes' variance over a
//                                    footprint) and the foam the folding crests leave, accumulated over frames
// The surface point resting at p (horizontal) lies at (p.x + Dx, level + Dy, p.z + Dz); its tangents are
// (1 + Jxx, hx, Jxz) along x and (Jxz, hz, 1 + Jzz) along z, so that its normal is OceanNormal's and the area it
// covers is the Jacobian (1 + Jxx)(1 + Jzz) - Jxz^2, which folding crests drive below zero.
#ifndef AIR_RENDERER_OCEAN_SHARED_H
#define AIR_RENDERER_OCEAN_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
#include <cstddef>

namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kOceanMaxCascades = 4u;
AIR_CONST uint kOceanMinResolution = 16u;
AIR_CONST uint kOceanMaxResolution = 512u;
AIR_CONST uint kOceanPairs = 4u;        // complex signals per cascade: two real fields each
AIR_CONST uint kOceanFftThreads = 256u; // a group's threads (OceanFft.hlsl): kOceanMaxResolution / 2
// The columns a group of OceanFft.hlsl transforms, as a shift: four (their values of a row fill a 32-byte sector), two
// at the largest resolution (its groupshared memory holds two pairs of that many columns).
AIR_INLINE uint OceanFftColumnShift(uint log2Resolution)
{
    return log2Resolution >= 9u ? 1u : 2u;
}
AIR_CONST float kOceanRepeat = 4096.0f; // seconds: the waves' frequencies are multiples of 2 pi / kOceanRepeat
AIR_CONST float kOceanTwoPi = 6.28318530717958647f;
// InstanceData::flags of the sea's instance, with kInstanceTerrain (TerrainShared.h: its triangles are the terrain's
// templates over a vertex pool): the vertices' grid points and the shading's fields are the sea's (OceanHeader).
AIR_CONST uint kInstanceOcean = 16u;

// The modes' buffer (ByteAddressBuffer, written once per spectrum): per cascade and point (x fastest), a float4 of the
// amplitudes h0(k) (xy) and conj(h0(-k)) (zw), then from OceanSpectrumConstants::frequencyOffset a float each: the
// mode's angular frequency in multiples of 2 pi / kOceanRepeat (an integer).
// The spectra (RWByteAddressBuffer, every frame): per cascade, pair and point (x fastest) a float2.
AIR_INLINE uint OceanSpectrumIndex(uint resolution, uint cascade, uint pair, uint x, uint z)
{
    return ((cascade * kOceanPairs + pair) * resolution + z) * resolution + x;
}

// The packed complex spectra of a mode at time t (OceanSpectrum.hlsl, and renderer::Ocean on the CPU): the height's
// h(k, t) = h0(k) e^(-i w t) + conj(h0(-k)) e^(i w t) (a wave travelling along k, and its conjugate partner), then the
// spectra of the pairs (Dx + i Dz), (Dy + i Jxz), (hx + i hz), (Jxx + i Jzz): the inverse transform of a + i b is the
// field a in its real part and b in its imaginary part. `sine` and `cosine` are those of the phase w t (OceanCycles).
struct OceanModeSpectra
{
    float2 pair[kOceanPairs];
};

// The phase w t of a mode of frequency `frequency` (in multiples of 2 pi / kOceanRepeat) in turns, frac(frequency *
// frac(t / kOceanRepeat)), from frac(t / kOceanRepeat) = timeHigh + timeLow (renderer::Ocean::TimeParts: timeHigh a
// multiple of 1/256, so that frequency * timeHigh is exact): about 1e-5 turns of error at any time, the same on the GPU
// and the CPU.
AIR_INLINE float OceanCycles(float frequency, float timeHigh, float timeLow)
{
    return frac(frac(frequency * timeHigh) + frequency * timeLow);
}

// Component i of a per-cascade vector.
AIR_INLINE float OceanComponent(float4 v, uint i)
{
    return i == 0u ? v.x : (i == 1u ? v.y : (i == 2u ? v.z : v.w));
}

AIR_INLINE float2 OceanComplexMul(float2 a, float2 b)
{
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

AIR_INLINE OceanModeSpectra OceanModeAt(float4 h0, float kx, float kz, float sine, float cosine, float choppiness)
{
    // h0 e^(-i w t) + conj(h0(-k)) e^(i w t)
    float2 h = float2(h0.x * cosine + h0.y * sine + (h0.z * cosine - h0.w * sine),
                      h0.y * cosine - h0.x * sine + (h0.w * cosine + h0.z * sine));
    float k = sqrt(kx * kx + kz * kz);
    float inverse = k > 0.0f ? 1.0f / k : 0.0f;
    float kxn = kx * inverse;
    float kzn = kz * inverse;
    OceanModeSpectra s;
    // Dx + i Dz = i lambda k / |k| h: the displacement towards the crests (Gerstner's, sharpening them).
    s.pair[0] = OceanComplexMul(h, float2(-choppiness * kzn, choppiness * kxn));
    // Dy + i Jxz, Jxz = d Dx / dz = -lambda kx kz / |k| h.
    s.pair[1] = OceanComplexMul(h, float2(1.0f, -choppiness * kx * kzn));
    // hx + i hz = i k h.
    s.pair[2] = OceanComplexMul(h, float2(-kz, kx));
    // Jxx + i Jzz = -lambda (kx^2 + i kz^2) / |k| h.
    s.pair[3] = OceanComplexMul(h, float2(-choppiness * kx * kxn, -choppiness * kz * kzn));
    return s;
}

// A radix-2 butterfly of the inverse FFT (decimation in time, inputs in bit-reversed order): a + w b and a - w b.
AIR_INLINE void OceanButterfly(AIR_INOUT(float2) a, AIR_INOUT(float2) b, float2 w)
{
    float2 t = OceanComplexMul(b, w);
    b = float2(a.x - t.x, a.y - t.y);
    a = float2(a.x + t.x, a.y + t.y);
}

// The surface's normal from the summed fields (not normalised; y = the Jacobian, kept above a floor where crests fold).
AIR_INLINE float3 OceanNormal(float hx, float hz, float jxx, float jzz, float jxz)
{
    float jacobian = (1.0f + jxx) * (1.0f + jzz) - jxz * jxz;
    float3 n = float3(hz * jxz - hx * (1.0f + jzz), max(jacobian, 0.05f), hx * jxz - hz * (1.0f + jxx));
    return n;
}

AIR_INLINE float OceanJacobian(float jxx, float jzz, float jxz)
{
    return (1.0f + jxx) * (1.0f + jzz) - jxz * jxz;
}

// The foam of a texel after `dt` seconds: what it held decays (`decay` = exp(-dt / its lifetime)) and the crests whose
// Jacobian falls below `threshold` add to it in proportion, at `rate` per second.
AIR_INLINE float OceanFoam(float previous, float jacobian, float decay, float threshold, float rate, float dt)
{
    float made = max(threshold - jacobian, 0.0f) * rate * dt;
    return min(previous * decay + made, 1.0f);
}

// OceanSpectrum.hlsl: a thread per mode, groups of 8 x 8 over the grid, z = cascade.
struct OceanSpectrumConstants
{
    uint modes;   // ByteAddressBuffer: the modes (above)
    uint spectra; // RWByteAddressBuffer: the spectra (OceanSpectrumIndex)
    uint resolution;
    uint frequencyOffset; // bytes: where the modes' frequencies start
    float4 dk;            // 2 pi / tile, per cascade (radians per metre)
    float timeHigh;       // frac(t / kOceanRepeat) in two parts (OceanCycles)
    float timeLow;
    float choppiness;
    uint cascades;
};

// OceanFft.hlsl: one group per row (`columns` 0, in place in the spectra) or column (1: written as the fields' mip 0)
// of a cascade (group (index, cascade)), all pairs at once.
struct OceanFftConstants
{
    uint spectra;  // RWByteAddressBuffer
    uint twiddles; // ByteAddressBuffer: float2 e^(2 pi i t / resolution) for t < resolution / 2
    uint resolution;
    uint log2Resolution;
    uint columns;
    uint displacement; // RWTexture2DArray<float4>, mip 0 (columns)
    uint derivatives;  // RWTexture2DArray<float4>, mip 0 (columns)
    uint pad0;
};

// OceanFoam.hlsl: a thread per texel of mip 0 (z = cascade): the foam and the slopes' moments.
struct OceanFoamConstants
{
    uint displacement; // RWTexture2DArray<float4>, mip 0
    uint derivatives;
    uint shading; // RWTexture2DArray<float4> (RGBA16F), mip 0: read and written
    uint resolution;
    float4 threshold; // per cascade (renderer::Ocean::FoamThreshold)
    float4 rate;      // per cascade: OceanSettings::foamRate over the cascade's Jacobian spread (Ocean::FoamGain)
    float dt;
    float decay;
    uint restart; // 1: the texels held no foam before (the first frame, other waves)
    uint pad0;
};

// OceanMips.hlsl: mip `level` + 1 of the three arrays from mip `level` (2 x 2 texels' mean), a thread per texel of the
// smaller one (z = cascade).
struct OceanMipConstants
{
    uint source0; // RWTexture2DArray<float4> of mip `level`: displacement, derivatives, shading
    uint source1;
    uint source2;
    uint size; // of mip `level` + 1, a side
    uint destination0;
    uint destination1;
    uint destination2;
    uint pad0;
};

// OceanCheck.hlsl (renderer::CheckOcean): mip `mip` of every cascade of a field read into `output` in the CPU twin's
// layout (float4s: cascade * cascadeTexels + mipOffset + y * size + x), a thread per texel (z = cascade).
struct OceanCheckConstants
{
    uint field;  // Texture2DArray<float4>
    uint output; // RWByteAddressBuffer
    uint resolution;
    uint mip;
    uint cascadeTexels;
    uint mipOffset;
    uint pad0;
    uint pad1;
};

// --- Shallow water ------------------------------------------------------------------------------------------------
// Over a seabed (a terrain under the sea) the waves feel the bottom: in water shallower than about half their length
// they slow down and grow (shoaling), their orbits flatten (the horizontal motion grows against the vertical: steeper,
// choppier crests), and where they grow too high for the depth they break, which limits the significant height to
// about half the depth in the surf zone. The cascades are made for one depth (OceanWaves::depth, deep by default);
// each vertex and each shaded point scales every cascade's fields by factors of its own depth, from the depth map:
// the seabed's depth below the sea level (metres; negative on land) around the camera, two levels of
// kOceanDepthResolution^2 texels (R32F, Texture2DArray), level 1's texels kOceanDepthRatio times level 0's, baked from
// the terrain's height pages (OceanDepth.hlsl). A level gives way to the next over its last kOceanDepthBlend texels;
// beyond level 1 the depth is unknown and the cascades unchanged.
AIR_CONST uint kOceanDepthResolution = 512u;
AIR_CONST float kOceanDepthRatio = 8.0f;
AIR_CONST float kOceanDepthBlend = 32.0f;
AIR_CONST uint kOceanNoDepth = 0xFFFFFFFFu;
AIR_CONST float kOceanGravity = 9.81f;
AIR_CONST float kOceanMaxChop = 2.5f; // the most the horizontal motion grows against the vertical

struct OceanShallowConstants
{
    float4 depthOrigin;   // levels 0 (xy) and 1 (zw): their texel (0, 0)'s corner (x, z), relative to the anchor
    float4 cascadeOmega;  // per cascade: its waves' mean angular frequency (radians per second, by their energy)
    float4 cascadeSigma;  // per cascade: its heights' standard deviation (metres)
    uint depthMap;        // Texture2DArray<float> (OceanDepth.hlsl); kOceanNoDepth: no seabed, deep water everywhere
    float depthTexel;     // level 0's texel (metres)
    float referenceDepth; // the depth the cascades were made for (metres; 0: deep)
    float breaking;       // the highest significant wave height per metre of depth (the surf zone's, 0.5)
    float4 shelter;       // centre relative to anchor (xz), unit offshore vector divided by reach. Zero disables it.
};

// The shoaling coefficient sqrt(cg_deep / cg) of waves of angular frequency `omega` over `depth` metres (1 in deep
// water, 0.91 at its least, growing in shallow water) and coth(k d), what their horizontal motion grows by against the
// vertical: k d from the dispersion relation w^2 = g k tanh(k d) by Fenton and McKee's explicit approximation.
AIR_INLINE float OceanShoaling(float omega, float depth, AIR_OUT(float) cothKd)
{
    float k0d = max(omega * omega * (1.0f / kOceanGravity) * depth, 1e-4f);
    float t = min(pow(k0d, 0.75f), 20.0f);
    float e = exp(-2.0f * t);
    float ratio = 1.0f / pow((1.0f - e) / (1.0f + e), 2.0f / 3.0f); // k / k0: k d = k0 d coth((k0 d)^(3/4))^(2/3)
    float kd = min(k0d * ratio, 20.0f);
    float e2 = exp(-2.0f * kd);
    float n = 0.5f * (1.0f + 4.0f * kd * e2 / (1.0f - e2 * e2)); // cg / c: (1 + 2 k d / sinh(2 k d)) / 2
    cothKd = (1.0f + e2) / (1.0f - e2);
    return sqrt(ratio / (2.0f * n));
}

// What water `depth` metres deep does to the cascades, `known` the share of it the depth map gives (0: none, the
// cascades as they are): per cascade the factor of its vertical fields (Dy, hx, hz) and of its horizontal ones (Dx, Dz,
// Jxx, Jzz, Jxz), and how near the waves are to breaking (their significant height over the depth's limit: 1 and more
// in the surf zone).
AIR_INLINE void OceanShallowFactors(OceanShallowConstants s, uint cascades, float depth, float known,
                                    AIR_OUT(float4) vertical, AIR_OUT(float4) horizontal, AIR_OUT(float) surf)
{
    vertical = float4(1.0f, 1.0f, 1.0f, 1.0f);
    horizontal = float4(1.0f, 1.0f, 1.0f, 1.0f);
    surf = 0.0f;
    if (known <= 0.0f)
    {
        return;
    }
    float d = max(depth, 0.0f);
    float shoal[kOceanMaxCascades] = {1.0f, 1.0f, 1.0f, 1.0f};
    float chop[kOceanMaxCascades] = {1.0f, 1.0f, 1.0f, 1.0f};
    float variance = 0.0f;
    for (uint c = 0u; c < cascades; ++c)
    {
        float omega = OceanComponent(s.cascadeOmega, c);
        float cothReference = 1.0f;
        float reference = s.referenceDepth > 0.0f ? OceanShoaling(omega, s.referenceDepth, cothReference) : 1.0f;
        float coth = 1.0f;
        shoal[c] = OceanShoaling(omega, max(d, 1e-3f), coth) / reference;
        chop[c] = min(coth / cothReference, kOceanMaxChop);
        float sigma = OceanComponent(s.cascadeSigma, c) * shoal[c];
        variance += sigma * sigma;
    }
    float height = 4.0f * sqrt(variance);
    float limit = s.breaking * d;
    float cap = height > limit ? limit / height : 1.0f;
    surf = height / max(limit, 1e-3f) * known;
    float v[kOceanMaxCascades] = {1.0f, 1.0f, 1.0f, 1.0f};
    float h[kOceanMaxCascades] = {1.0f, 1.0f, 1.0f, 1.0f};
    for (uint i = 0u; i < cascades; ++i)
    {
        v[i] = 1.0f + (shoal[i] * cap - 1.0f) * known;
        h[i] = 1.0f + (shoal[i] * cap * chop[i] - 1.0f) * known;
    }
    vertical = float4(v[0], v[1], v[2], v[3]);
    horizontal = float4(h[0], h[1], h[2], h[3]);
}

// The depth cap describes oscillations of a permanently wet column. Applying it right up to the beach pins the
// waterline to mean sea level. Let the longest band carry a sheet across that contour. Its available head follows
// the offshore RMS height up to 30 cm. The bed hides the sheet wherever its instantaneous level falls below ground.
AIR_INLINE float OceanRunupHead(OceanShallowConstants s)
{
    return min(0.30f, s.cascadeSigma.x);
}

AIR_INLINE float OceanRamp(float t)
{
    float u = saturate(t);
    return u * u * (3.0f - 2.0f * u);
}

// A sheltered basin has little local fetch. Short wind waves lose more energy
// than long swell. The smooth falloff preserves the outer sea and leaves the
// wake alone. Use the same factors for vertices, shading and floating bodies.
AIR_INLINE float OceanShelter(float4 basin, float x, float z)
{
    if (basin.z == 0.0f && basin.w == 0.0f)
        return 0.0f;
    float dx = x - basin.x;
    float dz = z - basin.y;
    float offshore = dx * basin.z + dz * basin.w;
    float along = (dz * basin.z - dx * basin.w) * 0.36f;
    float t = saturate(1.0f - offshore * offshore - along * along);
    return t * t * (3.0f - 2.0f * t);
}

AIR_INLINE float OceanLocalFactors(OceanShallowConstants s, uint cascades, float x, float z, float depth, float known,
                                   AIR_OUT(float4) vertical, AIR_OUT(float4) horizontal, AIR_OUT(float) surf)
{
    OceanShallowFactors(s, cascades, depth, known, vertical, horizontal, surf);
    float calm = OceanShelter(s.shelter, x, z);
    float head = OceanRunupHead(s);
    if (known > 0.0f && head > 0.001f && depth > -head && depth < 4.0f * head)
    {
        // Keep a third of the head as RMS at the mean shoreline. Blend back to the shoaling solution offshore,
        // including the horizontal orbit that compresses the face of an incoming wave. No extra clock or phase.
        float d = depth / head;
        float sheet = known * (1.0f - calm) * OceanRamp(1.0f + d) * OceanRamp(1.0f - 0.25f * d);
        float transfer = head / (3.0f * s.cascadeSigma.x);
        vertical.x = lerp(vertical.x, transfer, sheet);
        horizontal.x = lerp(horizontal.x, kOceanMaxChop * transfer, sheet);
    }
    float4 gain = float4(1.0f, 1.0f, 1.0f, 1.0f) - float4(0.15f, 0.43f, 0.69f, 0.79f) * calm;
    vertical = vertical * gain;
    horizontal = horizontal * gain;
    surf *= gain.x;
    return calm;
}

// Velocity at a submerged point in a terrain column. A rising sheet runs up the beach, a falling one drains.
// Differentiate depth + elevation = 0 along the moving contact line. Regularise the inverse grade on flat beds
// and bound this estimate by the local shallow-water wave speed. Preserve the alongshore orbital velocity.
AIR_INLINE float3 OceanColumnFlow(float3 flow, float column, float aboveBed, float2 depthSlope, float known)
{
    if (known <= 0.0f || column >= 2.0f)
        return flow;
    float wet = max(column, 0.0f);
    float slope2 = dot(depthSlope, depthSlope);
    float across = (flow.y + flow.x * depthSlope.x + flow.z * depthSlope.y) / (slope2 + 0.0016f);
    float speed2 = kOceanGravity * max(wet, 0.01f);
    across *= sqrt(speed2 / (speed2 + slope2 * across * across)) * OceanRamp(1.0f - wet / 0.45f);
    // A logarithmic boundary layer over a millimetre of bed roughness and no vertical motion at the bed.
    float h = clamp(aboveBed, 0.0f, wet);
    float drag = log(1.0f + 1000.0f * h) / log(1.0f + 1000.0f * max(wet, 0.001f));
    float3 local = float3((flow.x - across * depthSlope.x) * drag, flow.y * h / max(wet, 0.001f),
                          (flow.z - across * depthSlope.y) * drag);
    return flow + (local - flow) * (known * OceanRamp(2.0f - column));
}

// Dynamics samples the surface and the body in the same anchor frame. Only a fully mapped bed
// can rule out water. Blend the velocity back to the offshore value at the edge of the map.
AIR_INLINE bool OceanBodyFlow(float y, float seaLevel, float height, float advance, float depth, float2 depthSlope,
                              float known, AIR_INOUT(float3) flow)
{
    if (known > 0.0f)
    {
        float column = depth + (height - seaLevel) + advance;
        if (known >= 1.0f && column <= 0.0f)
            return false;
        flow = OceanColumnFlow(flow, column, (y - seaLevel) + depth, depthSlope, known);
    }
    return true;
}

// How much of a depth level's texel coordinate (u, v) (texel centres at integers) lies inside it, away from its edge.
AIR_INLINE float OceanDepthCover(float u, float v)
{
    float last = float(kOceanDepthResolution) - 1.0f;
    return saturate(min(min(u, v), min(last - u, last - v)) / kOceanDepthBlend);
}

// Where (x, z) (metres from the anchor) falls in level `level` of the depth map: the first of the 2 x 2 texels around
// it (x0, z0) and its bilinear weights (tu, tv); returns how much of the level covers it (OceanDepthCover). The depth
// there is the levels' (OceanDepthMix).
AIR_INLINE float OceanDepthPlace(OceanShallowConstants s, uint level, float x, float z, AIR_OUT(uint) x0,
                                 AIR_OUT(uint) z0, AIR_OUT(float) tu, AIR_OUT(float) tv)
{
    float texel = level == 0u ? s.depthTexel : s.depthTexel * kOceanDepthRatio;
    float inverse = 1.0f / texel; // exact: a power of two
    float u = (x - (level == 0u ? s.depthOrigin.x : s.depthOrigin.z)) * inverse - 0.5f;
    float v = (z - (level == 0u ? s.depthOrigin.y : s.depthOrigin.w)) * inverse - 0.5f;
    float last = float(kOceanDepthResolution) - 2.0f;
    float fu = clamp(floor(u), 0.0f, last);
    float fv = clamp(floor(v), 0.0f, last);
    tu = u - fu;
    tv = v - fv;
    x0 = uint(fu);
    z0 = uint(fv);
    return OceanDepthCover(u, v);
}

AIR_INLINE float OceanBilerp(float a, float b, float c, float d, float tu, float tv)
{
    float bottom = a + (b - a) * tu;
    float top = c + (d - c) * tu;
    return bottom + (top - bottom) * tv;
}

// Derivative of OceanBilerp in metres of depth per horizontal metre, towards deeper water.
AIR_INLINE float2 OceanDepthGradient(float a, float b, float c, float d, float tu, float tv, float texel)
{
    return float2(lerp(b - a, d - c, tv), lerp(c - a, d - b, tu)) / texel;
}

// The depth bake (OceanDepth.hlsl): a thread per texel, groups of 8 x 8, z = level.
struct OceanDepthConstants
{
    uint depth;     // RWTexture2DArray<float>
    uint info;      // ByteAddressBuffer: the terrain's info buffer (TerrainHeader)
    uint pages;     // ByteAddressBuffer: its height pages
    uint pageTable; // StructuredBuffer<uint>
    float4 origin;  // levels 0 (xy) and 1 (zw): their texel (0, 0)'s corner in the terrain's coordinates
    float texel;    // level 0's texel (metres)
    float heightBase;
    float heightStep;
    float seaLevel; // in the terrain's heights
    uint levels;    // bitmask: the levels to bake
    float unknown;  // the depth where no height page is resident (the cascades' own depth: their factors 1)
    uint pad0;
    uint pad1;
};

// --- The surface (OceanVertices.hlsl, OceanSurface.hlsli) ---------------------------------------------------------
// A node of the surface's quadtree at level l: kTerrainGrid quads of spacing0 * 2^l metres a side, one cluster made
// from the terrain's templates (TerrainShared.h: the same vertex pool layout, info buffer and slot words), its vertices
// the grid points displaced by the cascades. A vertex reads the cascades at the mip of its filter level: the coarsest
// level of the cut's nodes it belongs to (its node's inside, a stitched side's coarser neighbour's on that side, the
// corners' from the cut), so that the nodes sharing it make it alike, bit for bit. A cascade whose mip would pass the
// 1 x 1 one (the tile's mean: nothing) is left out: coarse nodes read only the long cascades, and from flatLevel on
// none (the nodes there are flat and made once: renderer::OceanSurface::FlatLevel).
struct OceanSurfaceConstants
{
    float4 texelOffsetX; // per cascade: the vertices' anchor's place in the tile, in texels of mip 0 ([0, resolution))
    float4 texelOffsetZ;
    float4 texelScale; // texels of mip 0 per metre (resolution / tile)
    float4 mipBias;    // log2(spacing0 * texelScale): a vertex of filter level l reads mip l + mipBias
    uint resolution;
    uint cascades;
    uint mips;          // log2(resolution) + 1
    float spacing0;     // the finest level's spacing (metres, a power of two)
    uint flatLevel;     // vertices of this filter level and coarser read no cascade
    float seaLevel;     // the mean surface's height
    float breakerPhase; // radians, bounded by the simulation clock; optical wash only
    float groupPhase;
};

// A node's corners' filter levels above its own (0 - 2: across a corner the cut's levels differ by two at most),
// kOceanCornerBits each, corners (0, 0), (8, 0), (0, 8), (8, 8) of its grid from the low bits.
AIR_CONST uint kOceanCornerBits = 2u;

// A node whose vertices to make (OceanVertices.hlsl).
struct OceanVertexJob
{
    uint slot;
    uint level;
    float originX; // its vertex (0, 0), relative to the vertices' anchor (exact: a multiple of its spacing)
    float originZ;
    uint mask;    // its stitched sides (kTerrainStitch*)
    uint corners; // kOceanCornerBits per corner
    uint child;   // its place in its parent: (x & 1) | (z & 1) << 1 (OceanSurfaceVertex's geomorph)
    uint pad0;
};

// The levels' geomorph (OceanSurfaceVertex): a vertex of filter level L moves towards level L + 1's surface (to its
// displacement at level L + 1, or to the middle of the two level L + 1 grid points beside it on its triangles) as the
// camera's distance to its grid point grows from start to end. The end is where its node's parent becomes fine enough
// for the cut (QuadtreeCut: the parent's error times the view's errorScale) and the start where its own node does,
// a node's diameter on: a node splits, and its children merge, as they look alike. The levels below the flat ones.
AIR_CONST uint kOceanMorphLevels = 16u;
struct OceanMorph
{
    float3 camera;                   // relative to the vertices' anchor
    uint levels;                     // the levels that morph (0: none)
    float2 range[kOceanMorphLevels]; // level L's (start, end), metres
};

// OceanVertices.hlsl: a group per job, a thread per vertex.
struct OceanVertexConstants
{
    uint
        info; // ByteAddressBuffer: the sea's info buffer (OceanHeader: the surface's and the shallow water's constants)
    uint jobs; // ByteAddressBuffer (upload memory) of OceanVertexJob from byte jobOffset, OceanMorph at morphOffset
    uint jobOffset;
    uint jobCount;
    uint vertices;     // RWByteAddressBuffer: the vertex pool (TerrainVertex, kTerrainNodeVertices per slot)
    uint displacement; // Texture2DArray<float4>, every mip
    uint derivatives;
    uint depth; // Texture2DArray<float>: the depth map (the header's), or kOceanNoDepth
    uint morphOffset;
    uint pad0;
    uint pad1;
    uint pad2;
};

// The info buffer of the sea's instance (InstanceData::indexBuffer; TerrainShared.h's layout: this header, the
// templates' triangles, a word per slot, a sphere per slot): its first 64 bytes are TerrainHeader's (flags with
// kTerrainPlainMaterial: no virtual texture; boundsOffset at kTerrainBoundsField), then what the shading reads.
struct OceanHeader
{
    uint terrain[8]; // Wake track when enabled, in place of the terrain virtual texture and origin.
    float4 plainMaterial;
    uint mips;
    uint quads;
    uint flags;        // kTerrainPlainMaterial
    uint boundsOffset; // the slots' spheres (centre, radius) in the info buffer, relative to the vertices' anchor
    OceanSurfaceConstants surface;
    uint displacement; // Texture2DArray<float4> of the cascades, every mip (OceanFft.hlsl, OceanMips.hlsl)
    uint derivatives;
    uint shading;              // Texture2DArray<float4>: slopes' second moments and foam (OceanFoam.hlsl)
    uint previousDisplacement; // the frame before's displacement (motion vectors)
    OceanShallowConstants shallow;
};

// Keep the commonly loaded header unchanged. Read this optional tail only inside the analytic-coast branch.
AIR_CONST uint kOceanCoastOffset = 256u;
struct OceanCoastConstants
{
    uint parameters; // ByteAddressBuffer of CoastParameters
    uint offset;
};

struct OceanSceneHeader
{
    OceanHeader ocean;
    OceanCoastConstants coast;
};

#ifdef __cplusplus
static_assert(sizeof(OceanModeSpectra) == 32);
static_assert(sizeof(OceanSpectrumConstants) == 48);
static_assert(sizeof(OceanFftConstants) == 32);
static_assert(sizeof(OceanFoamConstants) == 64);
static_assert(sizeof(OceanMipConstants) == 32);
static_assert(sizeof(OceanCheckConstants) == 32);
static_assert(kOceanFftThreads * 2 == kOceanMaxResolution);
static_assert(sizeof(OceanSurfaceConstants) == 96);
static_assert(sizeof(OceanVertexJob) == 32);
static_assert(sizeof(OceanVertexConstants) == 48);
static_assert(sizeof(OceanMorph) == 16 + 8 * kOceanMorphLevels);
static_assert(sizeof(OceanShallowConstants) == 80);
static_assert(sizeof(OceanDepthConstants) == 64);
static_assert(sizeof(OceanHeader) == 256 && offsetof(OceanHeader, flags) == 56 &&
              offsetof(OceanHeader, boundsOffset) == 60);
static_assert(offsetof(OceanHeader, surface) == 64);
static_assert(sizeof(OceanCoastConstants) == 8);
static_assert(sizeof(OceanSceneHeader) == 264 && offsetof(OceanSceneHeader, ocean) == 0 &&
              offsetof(OceanSceneHeader, coast) == kOceanCoastOffset);
} // namespace air::gpu
#endif

#endif
