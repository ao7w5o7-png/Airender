#ifndef AIR_PT_PACK_UNIT_HLSLI
#define AIR_PT_PACK_UNIT_HLSLI

// A unit vector in 32 bits: octahedral (Cigolle et al. 2014), 16 bits a coordinate.
uint IndirectPackUnit(float3 n)
{
    float2 o = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z < 0.0f)
    {
        o = (1.0f - abs(o.yx)) * select(o >= 0.0f, 1.0f, -1.0f);
    }
    uint2 u = uint2(round(saturate(o * 0.5f + 0.5f) * 65535.0f));
    return u.x | (u.y << 16);
}

float3 IndirectUnpackUnit(uint packed)
{
    float2 o = float2(float(packed & 0xFFFFu), float(packed >> 16)) * (2.0f / 65535.0f) - 1.0f;
    float3 n = float3(o, 1.0f - abs(o.x) - abs(o.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0.0f, -t, t);
    return normalize(n);
}

#endif
