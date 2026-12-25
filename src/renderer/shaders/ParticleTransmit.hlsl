// The particles' shadows (ParticleShadeShared.h), second pass: a thread per column of cells, from the sun's side down: how
// much of the particles, and how much of the gas volumes (ParticleGasScene), lies between each cell's middle and the
// sun. It leaves the cells empty for the next frame.
#include "air/renderer/shader/ParticleAccess.hlsli"
#include "air/renderer/shader/ParticleShadeDeposit.hlsli"

[[vk::push_constant]] ConstantBuffer<ParticleShadeConstants> g : register(b0);
SamplerState gLinearClamp : register(s0);

static float gGas[kParticleShadeSlices]; // the optical depth of the gases in the column's cells

// The share of the smoke at a place that this level holds: what the finer ones that reach there leave it.
float LevelShare(ParticleShadeData s, uint level, float3 axes)
{
    float rest = 1.0f;
    float share = 0.0f;
    for (uint i = 0u; i <= level; ++i)
    {
        share = ParticleShadeShare(i, 0.0f, ParticleShadeInside(s, i, axes), rest);
        rest -= share;
    }
    return share;
}

// Adds what of a gas lies along a line through the column's cells, from `bottom` towards the sun, times `weight`.
void AddGas(ParticleShadeData s, uint level, ParticleGasData gas, float3 bottom, float weight)
{
    float3 size = float3(gas.cellsX, gas.cellsY, gas.cellsZ) * gas.cell;
    float3 from = bottom - gas.corner;
    float3 sun = select(abs(s.sun) < 1e-5f, 1e-5f, s.sun);
    float3 a = -from / sun;
    float3 b = (size - from) / sun;
    float3 near = min(a, b);
    float3 far = max(a, b);
    float deep = ParticleShadeCell(s, level) * kParticleShadeDeep;
    float enters = max(max(near.x, near.y), max(near.z, 0.0f));
    float leaves = min(min(far.x, far.y), min(far.z, deep * float(kParticleShadeSlices)));
    if (enters >= leaves)
    {
        return;
    }
    Texture3D<float> density = ResourceDescriptorHeap[gas.density];
    uint last = min(uint(leaves / deep), kParticleShadeSlices - 1u);
    for (uint i = uint(enters / deep); i <= last; ++i)
    {
        float low = max(enters, float(i) * deep);
        float high = min(leaves, float(i + 1u) * deep);
        float share = LevelShare(s, level, ParticleShadeAxes(s, bottom + s.sun * (0.5f * (low + high))));
        if (share <= 0.0f || high <= low)
        {
            continue;
        }
        uint samples = uint(clamp(ceil((high - low) / (2.0f * gas.cell)), 1.0f, 4.0f));
        float sum = 0.0f;
        for (uint k = 0u; k < samples; ++k)
        {
            float3 at = from + s.sun * lerp(low, high, (float(k) + 0.5f) / float(samples));
            sum += density.SampleLevel(gLinearClamp, at / size, 0.0f);
        }
        gGas[i] += sum / float(samples) * (high - low) * gas.shade * share * weight;
    }
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    ParticleTableData t;
    t.buffer = g.frameData;
    t.offset = g.frameOffset;
    ParticleFrame f = ParticleLoadFrame(t);
    ByteAddressBuffer data = ResourceDescriptorHeap[g.shade];
    ParticleShadeData s = data.Load<ParticleShadeData>(0u);
    for (uint slice = 0u; slice < kParticleShadeSlices; ++slice)
    {
        gGas[slice] = 0.0f;
    }
    float cell = ParticleShadeCell(s, id.z);
    float4 centre = s.centre[id.z];
    uint lines = id.z == 0u ? 1u : 2u; // each way: wide cells, whose middle alone would miss what passes beside it
    for (uint k = 0u; k < f.gasCount; ++k)
    {
        ParticleGasData gas = ParticleLoadGas(t, f, k);
        if (gas.density == kParticleNone || gas.shade <= 0.0f)
        {
            continue;
        }
        for (uint n = 0u; n < lines * lines; ++n)
        {
            float2 across = float2(id.xy) + (float2(n % lines, n / lines) + 0.5f) / float(lines);
            across = centre.xy + (across - 0.5f * float(kParticleShadeCells)) * cell;
            float low = centre.z - 0.5f * float(kParticleShadeSlices) * cell * kParticleShadeDeep;
            AddGas(s, id.z, gas, s.right * across.x + s.up * across.y + s.sun * low, 1.0f / float(lines * lines));
        }
    }

    RWStructuredBuffer<uint> cells = ResourceDescriptorHeap[g.cells];
    RWTexture3D<float2> depths = ResourceDescriptorHeap[g.depths];
    float2 above = float2(0.0f, 0.0f);
    for (uint i = 0u; i < kParticleShadeSlices; ++i)
    {
        uint3 at = uint3(id.xy, kParticleShadeSlices - 1u - i);
        uint index = ParticleShadeIndex(id.z, at.x, at.y, at.z);
        uint value = cells[index];
        float2 here = float2(float(value) * (1.0f / kParticleShadeOne), gGas[at.z]);
        depths[uint3(at.xy, id.z * kParticleShadeSlices + at.z)] = above + 0.5f * here;
        above += here;
        if (value != 0u)
        {
            cells[index] = 0u;
        }
    }
}
