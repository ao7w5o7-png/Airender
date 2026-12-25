// Particles.Noise (ParticleDrawShared.h), once: two volumes that repeat. A dispatch per mip, each texel the mean of what
// it covers.
// `noise`, of the flames: r and g: billows (round heaps with creases between them) of four and of eight cells across,
// finer ones on them; b and a: two smooth fields.
// `folds`, of the puffs of smoke: a: such billows, bent by smooth fields so that they curl; rgb: how they rise towards
// x, y and z, over a stretch as long as the light needs to be taken by a fold (kFoldReach).
#include "ParticleDrawShared.h"

[[vk::push_constant]] ConstantBuffer<ParticleDrawConstants> g : register(b0);

uint3 HashCell(uint3 v)
{
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

float3 RandomCell(int3 cell, uint cells, uint salt)
{
    uint3 at = uint3((cell + int(cells)) % int(cells));
    return float3(HashCell(at + uint3(salt, salt * 7u, salt * 13u)) >> 8u) * (1.0f / 16777216.0f);
}

// 1 at the middle of a heap, 0 in the creases between them.
float Heaps(float3 p, uint cells, uint salt)
{
    float3 at = p * float(cells);
    int3 cell = int3(floor(at));
    float nearest = 1.0f;
    for (int z = -1; z <= 1; ++z)
    {
        for (int y = -1; y <= 1; ++y)
        {
            for (int x = -1; x <= 1; ++x)
            {
                int3 c = cell + int3(x, y, z);
                float3 to = float3(c) + RandomCell(c, cells, salt) - at;
                nearest = min(nearest, dot(to, to));
            }
        }
    }
    return 1.0f - saturate(sqrt(nearest));
}

// Gradient noise, about -1 to 1.
float Smooth(float3 p, uint cells, uint salt)
{
    float3 at = p * float(cells);
    int3 cell = int3(floor(at));
    float3 f = at - float3(cell);
    float3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float sum = 0.0f;
    for (uint i = 0u; i < 8u; ++i)
    {
        int3 corner = int3(i & 1u, (i >> 1u) & 1u, i >> 2u);
        float3 gradient = normalize(RandomCell(cell + corner, cells, salt) * 2.0f - 1.0f + 1e-4f);
        float3 w = lerp(1.0f - u, u, float3(corner));
        sum += w.x * w.y * w.z * dot(gradient, f - float3(corner));
    }
    return sum * 1.5f;
}

float4 Folds(float3 p)
{
    float4 v;
    v.r = Heaps(p, 4u, 1u) * 0.6f + Heaps(p, 8u, 2u) * 0.27f + Heaps(p, 16u, 3u) * 0.13f;
    v.g = Heaps(p, 8u, 4u) * 0.62f + Heaps(p, 16u, 5u) * 0.38f;
    v.b = 0.5f + 0.5f * (Smooth(p, 4u, 6u) + 0.5f * Smooth(p, 8u, 7u)) / 1.5f;
    v.a = 0.5f + 0.5f * (Smooth(p, 4u, 8u) + 0.5f * Smooth(p, 8u, 9u)) / 1.5f;
    return saturate(v);
}

float Curled(float3 p)
{
    float2 bend = float2(Smooth(p, 2u, 6u) + 0.5f * Smooth(p, 4u, 7u), Smooth(p, 2u, 8u) + 0.5f * Smooth(p, 4u, 9u));
    bend *= 0.12f;
    p += float3(bend.x, bend.y, bend.x - bend.y);
    float broad = Heaps(p, 4u, 1u) * 0.6f + Heaps(p, 8u, 2u) * 0.27f + Heaps(p, 16u, 3u) * 0.13f;
    float fine = Heaps(p, 8u, 4u) * 0.62f + Heaps(p, 16u, 5u) * 0.38f;
    return broad * 0.7f + fine * 0.3f;
}

float4 CurledFolds(float3 p)
{
    const float reach = 0.5f * kFoldReach;
    float3 rise;
    rise.x = Curled(p + float3(reach, 0.0f, 0.0f)) - Curled(p - float3(reach, 0.0f, 0.0f));
    rise.y = Curled(p + float3(0.0f, reach, 0.0f)) - Curled(p - float3(0.0f, reach, 0.0f));
    rise.z = Curled(p + float3(0.0f, 0.0f, reach)) - Curled(p - float3(0.0f, 0.0f, reach));
    return saturate(float4(0.5f + rise * (0.5f / kFoldRise), Curled(p)));
}

[numthreads(4, 4, 4)]
void Main(uint3 id : SV_DispatchThreadID)
{
    uint side = 1u << g.mip;
    float4 sum = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 curled = float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint z = 0u; z < side; ++z)
    {
        for (uint y = 0u; y < side; ++y)
        {
            for (uint x = 0u; x < side; ++x)
            {
                float3 p = (float3(id * side + uint3(x, y, z)) + 0.5f) / float(kPuffNoise);
                sum += Folds(p);
                curled += CurledFolds(p);
            }
        }
    }
    RWTexture3D<float4> noise = ResourceDescriptorHeap[g.noise];
    noise[id] = sum / float(side * side * side);
    RWTexture3D<float4> folds = ResourceDescriptorHeap[g.folds];
    folds[id] = curled / float(side * side * side);
}
