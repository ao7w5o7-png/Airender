// The sun's virtual shadow maps for what has no surface: a particle of smoke, a snowflake. Apart from
// VirtualShadowSample.hlsli, which is in every kernel of the path tracer. Needs RasterShadows.hlsli as that does.
#ifndef AIR_PT_VIRTUAL_SHADOW_BALL_HLSLI
#define AIR_PT_VIRTUAL_SHADOW_BALL_HLSLI

#include "air/renderer/shader/VirtualShadowReceivers.hlsli"
#include "air/renderer/shader/VirtualShadowSample.hlsli"

// How much of the sun a ball `radius` metres around p sees, `viewDepth` metres before the camera (a particle, a puff of
// smoke): the share of eight points in it that nothing stands before, all in its upper half, as one that lies on the
// ground reaches into it. From the level it asked for (VirtualShadowMarkParticles.hlsl, VsmBallLevel) or the next coarser
// one with its pages; kSunShadowUncovered where none has them. `turn`: how far its points are turned around it, radians.
float VirtualShadowBall(uint buffer, uint offset, float3 p, float radius, float viewDepth, float turn)
{
    VirtualShadowData d = VsmLookupData(buffer, offset);
    ByteAddressBuffer state = ResourceDescriptorHeap[d.state];
    uint level = VsmBallLevel(d, radius, viewDepth);
    VsmBlock block = (VsmBlock)0;
    VsmLookup at = (VsmLookup)0;
    bool found = false;
    for (uint step = 0u; step < kVsmMaxLevels && level < d.levels; ++step, ++level)
    {
        VirtualShadowLevel window = VsmLookupLevel(buffer, offset, level);
        at = VsmLookupAt(d, window, level, p, float3(0.0f, 0.0f, 0.0f));
        if (VsmLoadBlock(d, state, window, level, at.texel, p, block))
        {
            found = true;
            break;
        }
    }
    if (!found)
    {
        return kSunShadowUncovered;
    }
    Texture2D<float> atlas = ResourceDescriptorHeap[d.atlas];
    float bias = (1.5f * at.size + block.error) * d.up.w; // (as a surface's lookup)
    float2 turned = float2(cos(turn), sin(turn));
    float lit = 0.0f;
    [unroll]
    for (uint i = 0u; i < 8u; ++i)
    {
        float up = (float(i) + 0.5f) / 8.0f;
        float2 around = sqrt(1.0f - up * up) * float2(cos(2.39996323f * float(i)), sin(2.39996323f * float(i)));
        float3 q = float3(around.x * turned.x - around.y * turned.y, up, around.x * turned.y + around.y * turned.x) *
                   (radius * 0.7f * sqrt((float((i * 5u) & 7u) + 0.5f) / 8.0f));
        float2 texels = float2(dot(q, d.right.xyz), dot(q, d.up.xyz)) / at.size;
        lit += VsmTap(atlas, d, block, at.texel, texels, at.depth + dot(q, d.toSun.xyz) * d.up.w + bias,
                      float2(0.0f, 0.0f));
    }
    return lit / 8.0f;
}

#endif
