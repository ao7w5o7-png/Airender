// A gas volume's step (ParticleGasShared.h, ParticleGasScene, docs/architecture.md §8.39): one pass of it per dispatch,
// a thread per cell; ParticleGasAdvect.hlsl is the advection.
// Collocated cells (velocity, density, heat at their centres), the scheme of Stam's stable fluids as real-time
// smoke usually runs it: semi-Lagrangian advection, buoyancy, drag towards the wind, what the particles brought
// (ParticleGasFeed.hlsl) and bodies as forces, vorticity confinement (Fedkiw, Stam and Jensen 2001), and a projection
// onto a divergence-free velocity by red-black SOR on the pressure's Poisson equation, warm-started from the last
// step's pressure.
// Boundaries: the box's floor and the cells under the ground (the terrain's, per column) are walls (no flow through
// them, the pressure's normal derivative 0); its sides and top are open (the pressure 0 outside, the flow leaves
// freely, the air that comes in is clean and moves with the wind).

#include "ParticleGasGrid.hlsli"

// Value noise in [0, 1] over cells (`scale` cells a period), for the initial layer's patches.
float InitHash(int3 c)
{
    uint h = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u;
    h = (h ^ 61u) ^ (h >> 16u);
    h *= 9u;
    h ^= h >> 4u;
    h *= 0x27d4eb2du;
    h ^= h >> 15u;
    return float(h & 0xffffu) / 65535.0f;
}

float InitNoise(float3 p)
{
    int3 i = int3(floor(p));
    float3 t = p - floor(p);
    t = t * t * (3.0f - 2.0f * t);
    float x00 = lerp(InitHash(i), InitHash(i + int3(1, 0, 0)), t.x);
    float x10 = lerp(InitHash(i + int3(0, 1, 0)), InitHash(i + int3(1, 1, 0)), t.x);
    float x01 = lerp(InitHash(i + int3(0, 0, 1)), InitHash(i + int3(1, 0, 1)), t.x);
    float x11 = lerp(InitHash(i + int3(0, 1, 1)), InitHash(i + int3(1, 1, 1)), t.x);
    return lerp(lerp(x00, x10, t.y), lerp(x01, x11, t.y), t.z);
}

float PressureAt(int3 c, float centre, GasFrame f)
{
    if (Solid(c, f))
    {
        return centre; // no flow through a wall
    }
    if (Outside(c, f))
    {
        return 0.0f; // the open air
    }
    Texture3D<float> pressure = ResourceDescriptorHeap[g.pressure];
    return pressure[c];
}

[numthreads(kGasGroup, kGasGroup, kGasGroup)]
void Main(uint3 id : SV_DispatchThreadID)
{
    GasFrame f = LoadFrame();
    if (g.mode == kGasPressure)
        id.x = 2u * id.x + ((id.y ^ id.z ^ g.colour) & 1u);
    if (id.x >= f.cellsX || id.y >= f.cellsY || id.z >= f.cellsZ)
    {
        return;
    }
    int3 c = int3(id);
    if (g.mode == kGasClear)
    {
        RWByteAddressBuffer fed = ResourceDescriptorHeap[g.fed];
        uint at = f.fedOffset + (id.x + f.cellsX * (id.y + f.cellsY * id.z)) * (kGasFed * 4u);
        fed.Store3(at, uint3(0u, 0u, 0u));
        fed.Store3(at + 12u, uint3(0u, 0u, 0u));
        return;
    }
    if (g.mode == kGasPressure)
    {
        // Each dispatch reads only the other colour. Out-of-bounds D3D texture loads
        // return zero (open air), as do wall cells. The diagonal accounts for walls.
        RWTexture3D<float> pressure = ResourceDescriptorHeap[g.pressure];
        Texture3D<float2> divergence = ResourceDescriptorHeap[g.divergence];
        float2 equation = divergence[id];
        float sum = pressure[c + int3(1, 0, 0)] + pressure[c - int3(1, 0, 0)] +
                    pressure[c + int3(0, 1, 0)] + pressure[c - int3(0, 1, 0)] +
                    pressure[c + int3(0, 0, 1)] + pressure[c - int3(0, 0, 1)];
        pressure[id] = GasRelax(pressure[id], sum, equation.x, equation.y);
        return;
    }
    float3 cells = float3(f.cellsX, f.cellsY, f.cellsZ);
    float h = f.cellSize;
    bool solid = Solid(c, f);

    if (g.mode == kGasInit)
    {
        RWTexture3D<float4> velocity = ResourceDescriptorHeap[g.velocityOut];
        RWTexture3D<float2> scalars = ResourceDescriptorHeap[g.scalarOut];
        RWTexture3D<float> pressure = ResourceDescriptorHeap[g.pressure];
        RWTexture3D<float> density = ResourceDescriptorHeap[g.densityOut];
        // The initial layer: over the ground in its column, a third of the box deep on average (at most 1.2 m: a
        // taller box leaves room for what rises, not a deeper layer), its top rolling over
        // patches some 8 m across and fading over a metre, its density varying in patches of 3 m (a layer of uniform
        // fog showed nothing of how the wind and the bodies moved it).
        float initial = 0.0f;
        if (!solid && f.initialDensity > 0.0f)
        {
            Texture2D<float> ground = ResourceDescriptorHeap[g.ground];
            float floorCells = max(ground[id.xz], 0.0f);
            float3 metres = (float3(id) + 0.5f) * h;
            float mean = min(cells.y / 3.0f, 1.2f / h);
            float depth = mean * (0.6f + 0.8f * InitNoise(float3(metres.x, 17.0f, metres.z) / 8.0f));
            float above = float(id.y) + 0.5f - floorCells;
            float top = saturate((depth - above) * h / 1.0f + 0.5f);
            float patches = 0.45f + 1.1f * InitNoise(metres / 3.0f + 5.0f);
            initial = saturate(f.initialDensity * top * patches);
        }
        velocity[id] = float4(solid ? float3(0.0f, 0.0f, 0.0f) : f.wind * f.initialWind, 0.0f);
        scalars[id] = float2(initial, 0.0f);
        pressure[id] = 0.0f;
        density[id] = initial;
        return;
    }
    if (g.mode == kGasCurl)
    {
        RWTexture3D<float4> curl = ResourceDescriptorHeap[g.curl];
        float3 dx = VelocityAt(c + int3(1, 0, 0), f) - VelocityAt(c - int3(1, 0, 0), f);
        float3 dy = VelocityAt(c + int3(0, 1, 0), f) - VelocityAt(c - int3(0, 1, 0), f);
        float3 dz = VelocityAt(c + int3(0, 0, 1), f) - VelocityAt(c - int3(0, 0, 1), f);
        float3 w = float3(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x) / (2.0f * h);
        curl[id] = float4(w, length(w));
        return;
    }
    if (g.mode == kGasConfine)
    {
        RWTexture3D<float4> velocityOut = ResourceDescriptorHeap[g.velocityOut];
        float3 v = VelocityAt(c, f);
        if (!solid)
        {
            Texture3D<float4> curl = ResourceDescriptorHeap[g.curl];
            int3 hi = int3(f.cellsX, f.cellsY, f.cellsZ) - 1;
            float wx0 = curl[clamp(c - int3(1, 0, 0), int3(0, 0, 0), hi)].w;
            float wx1 = curl[clamp(c + int3(1, 0, 0), int3(0, 0, 0), hi)].w;
            float wy0 = curl[clamp(c - int3(0, 1, 0), int3(0, 0, 0), hi)].w;
            float wy1 = curl[clamp(c + int3(0, 1, 0), int3(0, 0, 0), hi)].w;
            float wz0 = curl[clamp(c - int3(0, 0, 1), int3(0, 0, 0), hi)].w;
            float wz1 = curl[clamp(c + int3(0, 0, 1), int3(0, 0, 0), hi)].w;
            float3 eta = float3(wx1 - wx0, wy1 - wy0, wz1 - wz0);
            float len = length(eta);
            if (len > 1e-6f)
            {
                float3 n = eta / len;
                float3 w = curl[c].xyz;
                v += f.dt * f.vorticity * h * cross(n, w);
            }
        }
        velocityOut[id] = float4(v, 0.0f);
        return;
    }
    if (g.mode == kGasDivergence)
    {
        RWTexture3D<float2> divergence = ResourceDescriptorHeap[g.divergence];
        float d = (VelocityAt(c + int3(1, 0, 0), f).x - VelocityAt(c - int3(1, 0, 0), f).x +
                   VelocityAt(c + int3(0, 1, 0), f).y - VelocityAt(c - int3(0, 1, 0), f).y +
                   VelocityAt(c + int3(0, 0, 1), f).z - VelocityAt(c - int3(0, 0, 1), f).z) /
                  (2.0f * h);
        // An open cell's upper neighbour cannot be below the terrain in its column.
        float diagonal = 6.0f - float(Solid(c + int3(1, 0, 0), f)) - float(Solid(c - int3(1, 0, 0), f)) -
                         float(Solid(c - int3(0, 1, 0), f)) - float(Solid(c + int3(0, 0, 1), f)) -
                         float(Solid(c - int3(0, 0, 1), f));
        divergence[id] = solid ? float2(0.0f, 0.0f) : float2(h * h * d, rcp(diagonal));
        return;
    }
    if (g.mode == kGasProject)
    {
        RWTexture3D<float4> velocityOut = ResourceDescriptorHeap[g.velocityOut];
        if (solid)
        {
            velocityOut[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }
        Texture3D<float> pressure = ResourceDescriptorHeap[g.pressure];
        float centre = pressure[id];
        float3 gradient = float3(PressureAt(c + int3(1, 0, 0), centre, f) - PressureAt(c - int3(1, 0, 0), centre, f),
                                 PressureAt(c + int3(0, 1, 0), centre, f) - PressureAt(c - int3(0, 1, 0), centre, f),
                                 PressureAt(c + int3(0, 0, 1), centre, f) - PressureAt(c - int3(0, 0, 1), centre, f)) /
                          (2.0f * h);
        velocityOut[id] = float4(VelocityAt(c, f) - gradient, 0.0f);
        return;
    }
}
