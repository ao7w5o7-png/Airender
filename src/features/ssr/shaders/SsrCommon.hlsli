// Screen-space reflections: helpers of every pass (SsrShared.h).
#ifndef AIR_SSR_COMMON_HLSLI
#define AIR_SSR_COMMON_HLSLI

#include "SsrShared.h"

[[vk::push_constant]] ConstantBuffer<SsrConstants> g : register(b0);

static const float kPi = 3.14159265f;
static const float kInvPi = 0.31830989f;
static const float kMirrorRoughness = 0.05f; // below: the mirror direction, and no rays of neighbours reused

SsrFrame LoadFrame()
{
    ByteAddressBuffer buffer = ResourceDescriptorHeap[g.frameData];
    return buffer.Load<SsrFrame>(g.frameOffset);
}

// PCG hash (Jarzynski & Olano 2020).
uint Pcg(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float Rand(inout uint seed)
{
    seed = Pcg(seed);
    return float(seed >> 8) * (1.0f / 16777216.0f);
}

float2 Rand2(inout uint seed)
{
    float x = Rand(seed);
    float y = Rand(seed);
    return float2(x, y);
}

float Luminance(float3 c)
{
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

struct Basis
{
    float3 t;
    float3 b;
    float3 n;
};

// Orthonormal basis around n (Duff et al. 2017).
Basis MakeBasis(float3 n)
{
    float s = n.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float b = n.x * n.y * a;
    Basis f;
    f.t = float3(1.0f + s * n.x * n.x * a, s * b, -s * n.x);
    f.b = float3(b, s + n.y * n.y * a, -n.y);
    f.n = n;
    return f;
}

float3 ToWorld(Basis f, float3 v)
{
    return f.t * v.x + f.b * v.y + f.n * v.z;
}

float3 ToLocal(Basis f, float3 v)
{
    return float3(dot(v, f.t), dot(v, f.b), dot(v, f.n));
}

float2 OctWrap(float2 v)
{
    return (1.0f - abs(v.yx)) * select(v.xy >= 0.0f, 1.0f, -1.0f);
}

uint PackDirection(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = n.z >= 0.0f ? n.xy : OctWrap(n.xy);
    uint2 q = uint2(saturate(p * 0.5f + 0.5f) * 65535.0f + 0.5f);
    return q.x | (q.y << 16);
}

float3 UnpackDirection(uint v)
{
    float2 p = float2(v & 0xFFFFu, v >> 16) / 65535.0f * 2.0f - 1.0f;
    float3 n = float3(p, 1.0f - abs(p.x) - abs(p.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0.0f, -t, t);
    return normalize(n);
}

// --- Camera ----------------------------------------------------------------------------------------

float3 CameraRay(SsrCamera c, float2 pixel, float2 size)
{
    float ndcX = pixel.x / size.x * 2.0f - 1.0f;
    float ndcY = 1.0f - pixel.y / size.y * 2.0f;
    float tanHalf = c.position.w;
    float aspect = c.forward.w;
    return normalize(c.forward.xyz + c.right.xyz * (ndcX * tanHalf * aspect) + c.up.xyz * (ndcY * tanHalf));
}

// Pixel position of a world point, and its view depth in .z (<= 0: behind the camera).
float3 CameraProject(SsrCamera c, float3 p, float2 size)
{
    float3 d = p - c.position.xyz;
    float z = dot(d, c.forward.xyz);
    float zc = max(z, 1e-6f);
    float tanHalf = c.position.w;
    float aspect = c.forward.w;
    float ndcX = dot(d, c.right.xyz) / (zc * tanHalf * aspect);
    float ndcY = dot(d, c.up.xyz) / (zc * tanHalf);
    return float3((ndcX + 1.0f) * 0.5f * size.x, (1.0f - ndcY) * 0.5f * size.y, z);
}

// The world position of a pixel's sample from its view depth (slots::kViewDepth), with the frame's jitter.
float3 PixelPosition(SsrFrame f, uint2 pixel, float viewDepth, out float3 direction)
{
    float2 size = float2(f.width, f.height);
    direction = CameraRay(f.camera, float2(pixel) + 0.5f + f.jitter, size);
    return f.camera.position.xyz + direction * (viewDepth / max(dot(direction, f.camera.forward.xyz), 1e-6f));
}

// Metres a pixel spans at view depth z.
float PixelFootprint(SsrFrame f, float z)
{
    return 2.0f * f.camera.position.w * z / float(f.height);
}

bool IsSurface(float z)
{
    return z > 0.0f && z < kSsrSkyDepth;
}

// --- GGX -------------------------------------------------------------------------------------------

float Alpha(float roughness)
{
    return max(roughness * roughness, 1e-4f);
}

// The share of a pixel's specular light the rays give (the rest the fallback's).
float TracedWeight(SsrFrame f, float roughness)
{
    return saturate((f.maxRoughness - roughness) / max(f.roughnessFade, 1e-3f));
}

// Visible normal sampling of GGX with spherical caps (Dupuy and Benyoub 2023). wo.z > 0.
float3 SampleGgxVndf(float3 wo, float alpha, float2 u)
{
    float3 woStd = normalize(float3(wo.x * alpha, wo.y * alpha, wo.z));
    float phi = 2.0f * kPi * u.x;
    float z = (1.0f - u.y) * (1.0f + woStd.z) - woStd.z;
    float sinTheta = sqrt(saturate(1.0f - z * z));
    float3 hStd = float3(sinTheta * cos(phi), sinTheta * sin(phi), z) + woStd;
    return normalize(float3(hStd.x * alpha, hStd.y * alpha, max(hStd.z, 1e-6f)));
}

float GgxD(float3 h, float alpha)
{
    float a2 = alpha * alpha;
    float d = h.z * h.z * (a2 - 1.0f) + 1.0f;
    return a2 / (kPi * d * d);
}

float GgxG1(float3 w, float alpha)
{
    float t2 = max(1.0f - w.z * w.z, 0.0f) / max(w.z * w.z, 1e-8f);
    return 2.0f / (1.0f + sqrt(1.0f + alpha * alpha * t2));
}

// The density of wi = reflect(-wo, h) for h drawn by SampleGgxVndf (solid angle measure, local frame).
float GgxVndfReflectionPdf(float3 wo, float3 wi, float alpha)
{
    float3 h = normalize(wo + wi);
    return GgxG1(wo, alpha) * GgxD(h, alpha) / (4.0f * max(wo.z, 1e-6f));
}

// The pixel a half resolution texel traces this frame (one of its 2 x 2, in turn).
uint2 TracedPixel(uint2 texel, uint frame)
{
    static const uint2 kOrder[4] = {uint2(0, 0), uint2(1, 1), uint2(1, 0), uint2(0, 1)};
    return texel * 2u + kOrder[(frame + texel.x * 3u + texel.y * 5u) & 3u];
}

// The fallback where no ray hits: the GI's diffuse irradiance / pi at the pixel (nits), else none. The GI may
// keep it at a lower resolution than the frame's (its texel over the pixel, then).
float3 Fallback(SsrFrame f, uint2 pixel)
{
    if (g.irradiance == 0xFFFFFFFFu)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    Texture2D<float4> irradiance = ResourceDescriptorHeap[g.irradiance];
    uint2 size;
    irradiance.GetDimensions(size.x, size.y);
    uint2 texel = min(pixel * size / uint2(f.width, f.height), size - 1u);
    return irradiance.Load(int3(texel, 0)).xyz * (f.irradianceScale * kInvPi);
}

#endif
