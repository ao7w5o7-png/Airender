// The hybrid's indirect passes' pixels (HybridIndirectShared.h, docs/architecture.md §8.35): which pixel a texel of
// the GI's traced image stands for, and a pixel's point from its view depth. Needs PathTracerShared.h (FrameData) and
// Camera.hlsli before.
#ifndef AIR_PT_INDIRECT_PIXELS_HLSLI
#define AIR_PT_INDIRECT_PIXELS_HLSLI

// The pixel a texel of the GI's traced image stands for this frame: at rate 1 its own; at rate 2 one of the texel's
// two pixels side by side, which of them by frame and by a hash of the texel (a regular checkerboard showed through
// DLSS as streaks); at rate 4 one of its 2 x 2 in turn, neighbours out of step.
uint2 TracedPixel(uint2 texel, uint rate, uint frame, uint width, uint height)
{
    uint2 pixel = texel;
    if (rate == 2u)
    {
        uint h = texel.x * 0x8DA6B343u ^ texel.y * 0xD8163841u;
        h ^= h >> 15;
        h *= 0x2C1B3C6Du;
        h ^= h >> 12;
        pixel = uint2(texel.x * 2u + ((frame + (h >> 7)) & 1u), texel.y);
    }
    else if (rate == 4u)
    {
        static const uint2 kOrder[4] = {uint2(0, 0), uint2(1, 1), uint2(1, 0), uint2(0, 1)};
        pixel = texel * 2u + kOrder[(frame + texel.x * 3u + texel.y * 5u) & 3u];
    }
    return min(pixel, uint2(width - 1u, height - 1u));
}

// The texel of the traced image whose block holds a pixel.
uint2 TracedTexel(uint2 pixel, uint rate)
{
    return rate == 2u ? uint2(pixel.x / 2u, pixel.y) : (rate == 4u ? pixel / 2u : pixel);
}

// The world position of a pixel's sample from its view depth, along the frame's jittered camera ray.
float3 PixelPosition(FrameData f, uint2 pixel, float viewDepth)
{
    float3 direction = CameraRayDirection(f.camera, float2(pixel) + 0.5f + f.jitter, float2(f.width, f.height));
    return f.camera.position.xyz + direction * (viewDepth / max(dot(direction, f.camera.forward.xyz), 1e-6f));
}

// A traced pixel's unit normal and lobes (1: diffuse, 2: specular, as IndirectUpsample.hlsl reads them) as a float a
// texture keeps exactly: octahedral, 11 bits a coordinate, 1 + lobes * 2^22 + x * 2048 + y <= 2^24 (0: none).
float IndirectPackSurface(float3 n, uint lobes)
{
    float2 o = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z < 0.0f)
    {
        float2 s = float2(o.x >= 0.0f ? 1.0f : -1.0f, o.y >= 0.0f ? 1.0f : -1.0f);
        o = (1.0f - abs(o.yx)) * s;
    }
    uint2 u = uint2(round(saturate(o * 0.5f + 0.5f) * 2047.0f));
    return float(1u + (lobes << 22) + u.x * 2048u + u.y);
}

float3 IndirectUnpackNormal(float packed)
{
    uint v = uint(packed) - 1u;
    float2 o = float2(float((v >> 11) & 2047u), float(v & 2047u)) * (2.0f / 2047.0f) - 1.0f;
    float3 n = float3(o, 1.0f - abs(o.x) - abs(o.y));
    if (n.z < 0.0f)
    {
        float2 s = float2(o.x >= 0.0f ? 1.0f : -1.0f, o.y >= 0.0f ? 1.0f : -1.0f);
        n.xy = (1.0f - abs(o.yx)) * s;
    }
    return normalize(n);
}

uint IndirectUnpackLobes(float packed)
{
    return (uint(packed) - 1u) >> 22;
}

#endif
