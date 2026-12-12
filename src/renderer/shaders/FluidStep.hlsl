// A fluid's step (FluidShared.h, FluidScene, docs/architecture.md §8.39): one pass of it per dispatch, a thread per cell.
// Collocated cells (velocity, density, heat at their centres), the scheme of Stam's stable fluids as real-time
// smoke usually runs it: semi-Lagrangian advection with trilinear lookups, buoyancy, drag towards the wind, sources and
// bodies as forces, vorticity confinement (Fedkiw, Stam and Jensen 2001), and a projection onto a divergence-free
// velocity by Jacobi iterations of the pressure's Poisson equation, warm-started from the last step's pressure.
// Boundaries: the box's floor and the cells under the ground (the terrain's, per column) are walls (no flow through
// them, the pressure's normal derivative 0); its sides and top are open (the pressure 0 outside, the flow leaves
// freely, the air that comes in is clean and moves with the wind).

#include "air/renderer/shader/DynamicsShared.h"
#include "air/renderer/shader/FluidShared.h"

[[vk::push_constant]] ConstantBuffer<FluidConstants> g : register(b0);

SamplerState gLinearClamp : register(s0);

FluidFrame LoadFrame()
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.frameData];
    return data.Load<FluidFrame>(g.frameOffset);
}

// A wall: under the box's floor, or under the ground in its column.
bool Solid(int3 c, FluidFrame f)
{
    if (c.y < 0)
    {
        return true;
    }
    if (c.x < 0 || c.z < 0 || c.x >= int(f.cellsX) || c.z >= int(f.cellsZ))
    {
        return false;
    }
    Texture2D<float> ground = ResourceDescriptorHeap[g.floor];
    return float(c.y) + 0.5f < ground[uint2(c.xz)];
}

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

bool Outside(int3 c, FluidFrame f)
{
    return any(c < 0) || c.x >= int(f.cellsX) || c.y >= int(f.cellsY) || c.z >= int(f.cellsZ);
}

float3 VelocityAt(int3 c, FluidFrame f)
{
    Texture3D<float4> velocity = ResourceDescriptorHeap[g.velocityIn];
    if (Solid(c, f))
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    if (Outside(c, f))
    {
        return velocity[clamp(c, int3(0, 0, 0), int3(f.cellsX, f.cellsY, f.cellsZ) - 1)].xyz; // flows out freely
    }
    return velocity[c].xyz;
}

float PressureAt(int3 c, float centre, FluidFrame f)
{
    if (Solid(c, f))
    {
        return centre; // no flow through a wall
    }
    if (Outside(c, f))
    {
        return 0.0f; // the open air
    }
    Texture3D<float> pressure = ResourceDescriptorHeap[g.pressureIn];
    return pressure[c];
}

float SegmentDistance(float3 p, float3 a, float3 b)
{
    float3 ab = b - a;
    float t = saturate(dot(p - a, ab) / max(dot(ab, ab), 1e-8f));
    return length(p - (a + ab * t));
}

[numthreads(kFluidGroup, kFluidGroup, kFluidGroup)]
void Main(uint3 id : SV_DispatchThreadID)
{
    FluidFrame f = LoadFrame();
    if (id.x >= f.cellsX || id.y >= f.cellsY || id.z >= f.cellsZ)
    {
        return;
    }
    int3 c = int3(id);
    float3 cells = float3(f.cellsX, f.cellsY, f.cellsZ);
    float h = f.cellSize;
    bool solid = Solid(c, f);

    if (g.mode == kFluidInit)
    {
        RWTexture3D<float4> velocity = ResourceDescriptorHeap[g.velocityOut];
        RWTexture3D<float2> scalars = ResourceDescriptorHeap[g.scalarOut];
        RWTexture3D<float> pressure = ResourceDescriptorHeap[g.pressureOut];
        RWTexture3D<float> density = ResourceDescriptorHeap[g.densityOut];
        // The initial layer: over the ground in its column, a third of the box deep on average (at most 1.2 m: a
        // taller box leaves room for what rises, not a deeper layer), its top rolling over
        // patches some 8 m across and fading over a metre, its density varying in patches of 3 m (a layer of uniform
        // fog showed nothing of how the wind and the bodies moved it).
        float initial = 0.0f;
        if (!solid && f.initialDensity > 0.0f)
        {
            Texture2D<float> ground = ResourceDescriptorHeap[g.floor];
            float floorCells = max(ground[id.xz], 0.0f);
            float3 metres = (float3(id) + 0.5f) * h;
            float mean = min(cells.y / 3.0f, 1.2f / h);
            float depth = mean * (0.6f + 0.8f * InitNoise(float3(metres.x, 17.0f, metres.z) / 8.0f));
            float above = float(id.y) + 0.5f - floorCells;
            float top = saturate((depth - above) * h / 1.0f + 0.5f);
            float patches = 0.45f + 1.1f * InitNoise(metres / 3.0f + 5.0f);
            initial = saturate(f.initialDensity * top * patches);
        }
        velocity[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        scalars[id] = float2(initial, 0.0f);
        pressure[id] = 0.0f;
        density[id] = initial;
        return;
    }
    if (g.mode == kFluidAdvect)
    {
        RWTexture3D<float4> velocityOut = ResourceDescriptorHeap[g.velocityOut];
        RWTexture3D<float2> scalarOut = ResourceDescriptorHeap[g.scalarOut];
        if (solid)
        {
            velocityOut[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            scalarOut[id] = float2(0.0f, 0.0f);
            return;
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
            s = scalarIn.SampleLevel(gLinearClamp, uvw, 0.0f);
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
        for (uint i = 0u; i < f.sourceCount; ++i)
        {
            FluidSourceData src = f.sources[i];
            float d = length(x - src.position) / max(src.radius, 1e-3f);
            if (d < 1.0f)
            {
                float w = (1.0f - d * d) * (1.0f - d * d);
                s.x = min(1.0f, s.x + src.rate * f.dt * w);
                s.y += src.temperature * f.dt * w;
                vel = lerp(vel, src.velocity, saturate(8.0f * f.dt) * w);
            }
        }
        if (f.colliderCount > 0u)
        {
            // A body sweeps the fluid along: within its surface the flow takes its velocity, and a cell beyond. The
            // walker's feet (colliders 0 and 1, a few centimetres, smaller than a cell) stand for its legs here: a
            // capsule from the foot up to the hip that moves with it (the swinging leg pushes the fog, the planted one
            // holds it).
            StructuredBuffer<Collider> colliders = ResourceDescriptorHeap[g.colliders];
            float3 p = f.corner + x * h;
            for (uint b = 0u; b < f.colliderCount; ++b)
            {
                Collider body = colliders[b];
                if (body.radius <= 0.0f)
                {
                    continue;
                }
                if (b < kWalkerFeet)
                {
                    float3 foot = 0.5f * (body.a + body.b);
                    body.a = foot;
                    body.b = foot + float3(0.0f, kFluidLegLength, 0.0f);
                    body.radius = max(body.radius, kFluidLegRadius);
                }
                float d = SegmentDistance(p, body.a, body.b) - body.radius;
                float w = saturate(1.0f - d / h);
                vel = lerp(vel, body.velocity, w);
            }
        }
        velocityOut[id] = float4(vel, 0.0f);
        scalarOut[id] = max(s, float2(0.0f, 0.0f));
        return;
    }
    if (g.mode == kFluidCurl)
    {
        RWTexture3D<float4> curl = ResourceDescriptorHeap[g.curl];
        float3 dx = VelocityAt(c + int3(1, 0, 0), f) - VelocityAt(c - int3(1, 0, 0), f);
        float3 dy = VelocityAt(c + int3(0, 1, 0), f) - VelocityAt(c - int3(0, 1, 0), f);
        float3 dz = VelocityAt(c + int3(0, 0, 1), f) - VelocityAt(c - int3(0, 0, 1), f);
        float3 w = float3(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x) / (2.0f * h);
        curl[id] = float4(w, length(w));
        return;
    }
    if (g.mode == kFluidConfine)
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
    if (g.mode == kFluidDivergence)
    {
        RWTexture3D<float> divergence = ResourceDescriptorHeap[g.divergence];
        float d = (VelocityAt(c + int3(1, 0, 0), f).x - VelocityAt(c - int3(1, 0, 0), f).x +
                   VelocityAt(c + int3(0, 1, 0), f).y - VelocityAt(c - int3(0, 1, 0), f).y +
                   VelocityAt(c + int3(0, 0, 1), f).z - VelocityAt(c - int3(0, 0, 1), f).z) /
                  (2.0f * h);
        divergence[id] = solid ? 0.0f : d;
        return;
    }
    if (g.mode == kFluidJacobi)
    {
        RWTexture3D<float> pressureOut = ResourceDescriptorHeap[g.pressureOut];
        if (solid)
        {
            pressureOut[id] = 0.0f;
            return;
        }
        Texture3D<float> pressure = ResourceDescriptorHeap[g.pressureIn];
        Texture3D<float> divergence = ResourceDescriptorHeap[g.divergence];
        float centre = pressure[id];
        float sum = PressureAt(c + int3(1, 0, 0), centre, f) + PressureAt(c - int3(1, 0, 0), centre, f) +
                    PressureAt(c + int3(0, 1, 0), centre, f) + PressureAt(c - int3(0, 1, 0), centre, f) +
                    PressureAt(c + int3(0, 0, 1), centre, f) + PressureAt(c - int3(0, 0, 1), centre, f);
        pressureOut[id] = (sum - h * h * divergence[id]) / 6.0f;
        return;
    }
    if (g.mode == kFluidProject)
    {
        RWTexture3D<float4> velocityOut = ResourceDescriptorHeap[g.velocityOut];
        if (solid)
        {
            velocityOut[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }
        Texture3D<float> pressure = ResourceDescriptorHeap[g.pressureIn];
        float centre = pressure[id];
        float3 gradient = float3(PressureAt(c + int3(1, 0, 0), centre, f) - PressureAt(c - int3(1, 0, 0), centre, f),
                                 PressureAt(c + int3(0, 1, 0), centre, f) - PressureAt(c - int3(0, 1, 0), centre, f),
                                 PressureAt(c + int3(0, 0, 1), centre, f) - PressureAt(c - int3(0, 0, 1), centre, f)) /
                          (2.0f * h);
        velocityOut[id] = float4(VelocityAt(c, f) - gradient, 0.0f);
        return;
    }
    if (g.mode == kFluidOutput)
    {
        Texture3D<float2> scalars = ResourceDescriptorHeap[g.scalarIn];
        RWTexture3D<float> density = ResourceDescriptorHeap[g.densityOut];
        density[id] = solid ? 0.0f : saturate(scalars[id].x);
    }
}
