// The ocean's spectra at the frame's time (docs/architecture.md §8.36): a thread per mode of every cascade, its height
// h(k, t) from its amplitudes and frequency, and the packed spectra of its fields (OceanModeAt), for the inverse FFTs
// (OceanFft.hlsl). renderer::Ocean::Evaluate computes the same on the CPU.

#include "air/renderer/shader/OceanShared.h"

[[vk::push_constant]] ConstantBuffer<OceanSpectrumConstants> g : register(b0);

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    uint n = g.resolution;
    uint x = id.x;
    uint z = id.y;
    uint cascade = id.z;
    if (x >= n || z >= n || cascade >= g.cascades)
    {
        return;
    }
    ByteAddressBuffer modes = ResourceDescriptorHeap[g.modes];
    RWByteAddressBuffer spectra = ResourceDescriptorHeap[g.spectra];
    uint mode = (cascade * n + z) * n + x;
    float4 h0 = asfloat(modes.Load4(mode * 16u));
    float frequency = asfloat(modes.Load(g.frequencyOffset + mode * 4u));
    float angle = OceanCycles(frequency, g.timeHigh, g.timeLow) * kOceanTwoPi;
    float sine;
    float cosine;
    sincos(angle, sine, cosine);
    float dk = g.dk[cascade];
    int sx = x < n / 2u ? int(x) : int(x) - int(n);
    int sz = z < n / 2u ? int(z) : int(z) - int(n);
    OceanModeSpectra s = OceanModeAt(h0, float(sx) * dk, float(sz) * dk, sine, cosine, g.choppiness);
    [unroll]
    for (uint p = 0u; p < kOceanPairs; ++p)
    {
        spectra.Store2(OceanSpectrumIndex(n, cascade, p, x, z) * 8u, asuint(s.pair[p]));
    }
}
