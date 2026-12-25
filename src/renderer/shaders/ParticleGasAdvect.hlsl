// A gas volume's advection (ParticleGasStep.hlsl has the step's other passes): the flow, density and heat carried back
// along the flow, then what acts on them. A shader of its own: it needs many registers, which would slow the others.
#include "ParticleGasGrid.hlsli"
#include "air/renderer/shader/DynamicsShared.h"
#include "air/renderer/shader/ParticleStep.hlsli"

// The two feet stand for vertical legs. Balls sweep spheres. Use the portion of each path
// traversed in this substep, including for a frame that needed several simulation steps.
void Stir(GasFrame f, float3 p, inout float3 v, out float displaced)
{
    displaced = 0.0f;
    if (f.colliderCount == 0u)
        return;
    StructuredBuffer<Collider> colliders = ResourceDescriptorHeap[g.colliders];
    for (uint i = 0; i < f.colliderCount; ++i)
    {
        Collider body = colliders[i];
        if (body.radius <= 0.0f)
            continue;
        bool foot = i < kWalkerFeet;
        float leg = foot ? kGasLegLength : 0.0f;
        float radius = foot ? max(kGasLegRadius, body.radius) : body.radius;
        float3 travel = f.dt * body.velocity;
        float3 start = 0.5f * (body.a + body.b) - (g.secondsAgo + f.dt) * body.velocity;
        float3 offset = p - start;
        float reach = radius + 1.6f * f.cellSize;
        float3 extent = float3(0.0f, leg, 0.0f);
        [branch]
        if (any(abs(offset - 0.5f * (travel + extent)) > reach + 0.5f * (abs(travel) + extent)))
            continue;
        float3 delta = GasSweep(offset, travel, leg);
        float d = length(delta);
        float w = 1.0f - smoothstep(radius * 0.56f, reach, d);
        // Carry the core with the body. The leading shoulder pushes outwards and
        // the trailing shear rolls up in the vorticity pass. Resting feet only resist flow.
        float3 n = delta / max(d, 0.35f * f.cellSize);
        float speed = length(body.velocity);
        float3 push = n * (1.6f * max(dot(n, body.velocity), 0.0f) * (1.0f - w));
        float coupling = 1.0f - exp(-f.dt * (18.0f + 3.0f * speed / reach) * w * w);
        v = lerp(v, body.velocity + push, coupling);
        displaced = max(displaced, saturate(length(travel) / reach) * w * w);
    }
}

// What the gas holds, for the CPU (kGasCounts).
void Count(GasFrame f, float2 scalars, float speed)
{
    RWByteAddressBuffer counts = ResourceDescriptorHeap[g.counts];
    uint density = uint(WaveActiveSum(scalars.x) * f.countUnits + 0.5f);
    int heat = int(round(WaveActiveSum(scalars.y) * (f.countUnits / kGasHeatUnits)));
    uint densest = asuint(WaveActiveMax(scalars.x));
    uint fastest = asuint(WaveActiveMax(speed));
    if (WaveIsFirstLane())
    {
        counts.InterlockedAdd(f.countOffset, density);
        counts.InterlockedAdd(f.countOffset + 4u, asuint(heat));
        counts.InterlockedMax(f.countOffset + 8u, densest); // (the bits of numbers from 0 on ascend as they do)
        counts.InterlockedMax(f.countOffset + 12u, fastest);
    }
}

// Density and heat between the cells with their curvature (Catmull-Rom, its seven strongest taps), within what the eight
// cells around hold: a linear lookup wears fine smoke away step by step.
float2 SharpScalars(Texture3D<float2> scalars, float3 at, float3 cells)
{
    float3 middle = floor(at - 0.5f) + 0.5f;
    float3 f = at - middle;
    float3 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    float3 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    float3 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    float3 w3 = f * f * (-0.5f + 0.5f * f);
    float3 w12 = w1 + w2;
    float3 t0 = (middle - 1.0f) / cells;
    float3 t3 = (middle + 2.0f) / cells;
    float3 t12 = (middle + w2 / w12) / cells;
    float3 low = w0 * float3(w12.y * w12.z, w12.x * w12.z, w12.x * w12.y);
    float3 high = w3 * float3(w12.y * w12.z, w12.x * w12.z, w12.x * w12.y);
    float centre = w12.x * w12.y * w12.z;
    float2 sum = centre * scalars.SampleLevel(gLinearClamp, t12, 0.0f);
    sum += low.x * scalars.SampleLevel(gLinearClamp, float3(t0.x, t12.y, t12.z), 0.0f);
    sum += high.x * scalars.SampleLevel(gLinearClamp, float3(t3.x, t12.y, t12.z), 0.0f);
    sum += low.y * scalars.SampleLevel(gLinearClamp, float3(t12.x, t0.y, t12.z), 0.0f);
    sum += high.y * scalars.SampleLevel(gLinearClamp, float3(t12.x, t3.y, t12.z), 0.0f);
    sum += low.z * scalars.SampleLevel(gLinearClamp, float3(t12.x, t12.y, t0.z), 0.0f);
    sum += high.z * scalars.SampleLevel(gLinearClamp, float3(t12.x, t12.y, t3.z), 0.0f);
    sum /= centre + dot(low + high, 1.0f);
    float2 least = 1e30f;
    float2 most = -1e30f;
    for (uint i = 0; i < 8; ++i)
    {
        int3 cell = clamp(int3(middle) + int3(i & 1u, (i >> 1u) & 1u, i >> 2u), 0, int3(cells) - 1);
        float2 v = scalars.Load(int4(cell, 0));
        least = min(least, v);
        most = max(most, v);
    }
    return clamp(sum, least, most);
}

[numthreads(kGasGroup, kGasGroup, kGasGroup)]
void Main(uint3 id : SV_DispatchThreadID)
{
    GasFrame f = LoadFrame();
    if (id.x >= f.cellsX || id.y >= f.cellsY || id.z >= f.cellsZ)
    {
        return;
    }
    float3 cells = float3(f.cellsX, f.cellsY, f.cellsZ);
    float h = f.cellSize;
    bool solid = Solid(int3(id), f);
    RWTexture3D<float4> velocityOut = ResourceDescriptorHeap[g.velocityOut];
    RWTexture3D<float2> scalarOut = ResourceDescriptorHeap[g.scalarOut];
    if (solid)
    {
        velocityOut[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        scalarOut[id] = float2(0.0f, 0.0f);
        if (g.densityOut != 0xffffffffu)
        {
            RWTexture3D<float> density = ResourceDescriptorHeap[g.densityOut];
            density[id] = 0.0f;
        }
        return; // (it counts nothing)
    }
    Texture3D<float4> velocityIn = ResourceDescriptorHeap[g.velocityIn];
    Texture3D<float2> scalarIn = ResourceDescriptorHeap[g.scalarIn];
    float3 x = float3(id) + 0.5f;
    float3 v = velocityIn[id].xyz;
    float3 back = x - v * (f.dt / h);
    float3 vel;
    float2 s;
    if (back.y < 0.0f || (all(back >= 0.0f) && all(back <= cells)))
    {
        float3 uvw = back / cells;
        vel = velocityIn.SampleLevel(gLinearClamp, uvw, 0.0f).xyz;
        s = SharpScalars(scalarIn, back, cells);
    }
    else
    {
        vel = f.wind; // clean air comes in with the wind
        s = float2(0.0f, 0.0f);
    }
    s.x *= exp(-f.dissipation * f.dt);
    s.y *= exp(-f.cooling * f.dt);
    vel.y += f.dt * (f.buoyancy * s.y - f.weight * s.x);
    vel = lerp(vel, f.wind, 1.0f - exp(-f.windDrag * f.dt));
    if (g.fed != 0xffffffffu)
    {
        ByteAddressBuffer fed = ResourceDescriptorHeap[g.fed];
        uint at = f.fedOffset + (id.x + f.cellsX * (id.y + f.cellsY * id.z)) * (kGasFed * 4u);
        float3 amounts = float3(asint(fed.Load3(at))) / kGasFedUnits;
        float3 motion = float3(asint(fed.Load3(at + 12u))) / kGasFedMotionUnits;
        TakeInGas(amounts.x, amounts.y, amounts.z, motion, f.fedShare, s, vel);
    }
    float displaced;
    Stir(f, f.corner + x * h, vel, displaced);
    s *= 1.0f - 0.68f * displaced;
    if (g.densityOut != 0xffffffffu)
    {
        RWTexture3D<float> density = ResourceDescriptorHeap[g.densityOut];
        density[id] = saturate(s.x);
    }
    velocityOut[id] = float4(vel, 0.0f);
    uint seed = ParticleHash(f.seed ^ asuint(g.secondsAgo)) ^ (id.x + f.cellsX * (id.y + f.cellsY * id.z));
    s = float2(GasKept(max(s.x, 0.0f), ParticleRandom(seed, 0u)), GasKept(s.y, ParticleRandom(seed, 1u)));
    scalarOut[id] = s;
    if (g.counts != 0xffffffffu)
    {
        Count(f, s, length(vel - f.wind));
    }
}
