// The ocean's inverse FFTs (docs/architecture.md §8.36): a group per row (in place in the spectra) or per few adjacent
// columns (into the fields' mip 0) of a cascade, in groupshared memory: the signals loaded in bit-reversed order, then
// log2(resolution) radix-2 butterfly stages (OceanButterfly) with the CPU's twiddles, so that
// renderer::Ocean::InverseFft computes the same in the same order. A row's group transforms its four complex pairs at
// once. A columns' group (OceanFftColumnShift: four columns, whose values of a row fill a 32-byte sector, where one
// column's loads used an eighth of each) transforms two pairs of each column at a time, and unpacks them into the
// fields: the displacement (Dx, Dy, Dz, Jxz), then the derivatives (hx, hz, Jxx, Jzz).

#include "air/renderer/shader/OceanShared.h"

[[vk::push_constant]] ConstantBuffer<OceanFftConstants> g : register(b0);

// Signals of `resolution` points one after another: a row's four pairs, or two pairs of a group's columns.
groupshared float2 gSignal[kOceanPairs * kOceanMaxResolution];

// The butterfly stages of `signals` signals of n = 2^bits points in gSignal.
void Transform(uint signals, uint n, uint bits, uint thread, ByteAddressBuffer twiddles)
{
    uint butterflies = n / 2u; // a signal's per stage
    for (uint s = 0u; s < bits; ++s)
    {
        uint span = 1u << s;
        for (uint j = thread; j < signals * butterflies; j += kOceanFftThreads)
        {
            uint k = j & (butterflies - 1u);
            uint o = k & (span - 1u);
            uint i0 = (j >> (bits - 1u)) * n + ((k >> s) << (s + 1u)) + o;
            float2 w = asfloat(twiddles.Load2((o << (bits - 1u - s)) * 8u));
            float2 a = gSignal[i0];
            float2 b = gSignal[i0 + span];
            OceanButterfly(a, b, w);
            gSignal[i0] = a;
            gSignal[i0 + span] = b;
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

[numthreads(kOceanFftThreads, 1, 1)]
void Main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint n = g.resolution;
    uint bits = g.log2Resolution;
    uint cascade = group.y;
    RWByteAddressBuffer spectra = ResourceDescriptorHeap[g.spectra];
    ByteAddressBuffer twiddles = ResourceDescriptorHeap[g.twiddles];
    if (g.columns == 0u)
    {
        // The row z = group.x, its four pairs.
        for (uint i = thread.x; i < n; i += kOceanFftThreads)
        {
            uint r = reversebits(i) >> (32u - bits);
            [unroll]
            for (uint p = 0u; p < kOceanPairs; ++p)
            {
                gSignal[p * n + r] = asfloat(spectra.Load2(OceanSpectrumIndex(n, cascade, p, i, group.x) * 8u));
            }
        }
        GroupMemoryBarrierWithGroupSync();
        Transform(kOceanPairs, n, bits, thread.x, twiddles);
        for (uint i = thread.x; i < n; i += kOceanFftThreads)
        {
            [unroll]
            for (uint p = 0u; p < kOceanPairs; ++p)
            {
                spectra.Store2(OceanSpectrumIndex(n, cascade, p, i, group.x) * 8u, asuint(gSignal[p * n + i]));
            }
        }
        return;
    }
    // The columns x0 .. x0 + width - 1: point e of a part is column x0 + (e mod width) at row e / width.
    uint shift = OceanFftColumnShift(bits);
    uint width = 1u << shift;
    uint x0 = group.x << shift;
    RWTexture2DArray<float4> displacement = ResourceDescriptorHeap[g.displacement];
    RWTexture2DArray<float4> derivatives = ResourceDescriptorHeap[g.derivatives];
    for (uint part = 0u; part < 2u; ++part)
    {
        for (uint e = thread.x; e < (n << shift); e += kOceanFftThreads)
        {
            uint c = e & (width - 1u);
            uint i = e >> shift;
            uint r = reversebits(i) >> (32u - bits);
            [unroll]
            for (uint q = 0u; q < 2u; ++q)
            {
                uint at = OceanSpectrumIndex(n, cascade, 2u * part + q, x0 + c, i);
                gSignal[(q * width + c) * n + r] = asfloat(spectra.Load2(at * 8u));
            }
        }
        GroupMemoryBarrierWithGroupSync();
        Transform(2u * width, n, bits, thread.x, twiddles);
        for (uint e = thread.x; e < (n << shift); e += kOceanFftThreads)
        {
            uint c = e & (width - 1u);
            uint i = e >> shift;
            float2 a = gSignal[c * n + i];
            float2 b = gSignal[(width + c) * n + i];
            uint3 at = uint3(x0 + c, i, cascade);
            if (part == 0u)
            {
                displacement[at] = float4(a.x, b.x, a.y, b.y);
            }
            else
            {
                derivatives[at] = float4(a.x, a.y, b.x, b.y);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
