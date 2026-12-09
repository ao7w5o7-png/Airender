// One group per cell of the bilateral grid: the histogram of the cell's log2 luminance is added to the frame's
// (eye adaptation; pixels without light left out), and the cell's column of the grid written (local exposure):
// per slice of half a stop, the fraction of the cell's pixels in it and their mean log luminance, as
// (weight * log luminance, weight).

#include "Exposure.hlsli"

// Fixed point of a pixel's position within its slice of the grid ([0, 1)): the sums of a cell of 135 x 135
// pixels (an 8K image's) still fit in 32 bits.
static const float kFixedPoint = 65536.0f;

groupshared uint sHistogram[kHistogramBins];
groupshared uint sSliceCount[kGridDepth];
groupshared uint sSliceSum[kGridDepth];

[numthreads(8, 8, 1)]
void Main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID, uint index : SV_GroupIndex)
{
    for (uint i = index; i < kHistogramBins; i += 64u)
    {
        sHistogram[i] = 0u;
    }
    if (index < kGridDepth)
    {
        sSliceCount[index] = 0u;
        sSliceSum[index] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    Texture2D<float4> image = ResourceDescriptorHeap[g.image];
    const uint2 origin = group.xy * g.cellSize;
    const uint2 end = min(origin + g.cellSize, uint2(g.width, g.height));
    for (uint y = origin.y + thread.y; y < end.y; y += 8u)
    {
        for (uint x = origin.x + thread.x; x < end.x; x += 8u)
        {
            float logLuminance;
            if (!LogLuminance(image[uint2(x, y)].rgb, logLuminance))
            {
                continue;
            }
            const float position = LogPosition(logLuminance);
            if (Metered(logLuminance))
            {
                InterlockedAdd(sHistogram[min(uint(position * kHistogramBins), kHistogramBins - 1u)], 1u);
            }
            const float z = position * kGridDepth;
            const uint slice = min(uint(z), kGridDepth - 1u);
            InterlockedAdd(sSliceCount[slice], 1u);
            InterlockedAdd(sSliceSum[slice], uint(saturate(z - float(slice)) * (kFixedPoint - 1.0f)));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    RWByteAddressBuffer histogram = ResourceDescriptorHeap[g.histogram];
    for (uint i = index; i < kHistogramBins; i += 64u)
    {
        if (sHistogram[i] != 0u)
        {
            histogram.InterlockedAdd(i * 4u, sHistogram[i]);
        }
    }
    if ((g.flags & kFlagLocal) != 0u && index < kGridDepth)
    {
        RWTexture3D<float2> grid = ResourceDescriptorHeap[g.gridOutput];
        const uint count = sSliceCount[index];
        // Weighed by the cell's whole area: cells the image's edge cuts count for the pixels they hold.
        const float weight = float(count) / float(g.cellSize * g.cellSize);
        const float z = float(index) + (count > 0u ? float(sSliceSum[index]) / (kFixedPoint * float(count)) : 0.5f);
        const float logLuminance = kLogMin + z * (kLogMax - kLogMin) / float(kGridDepth);
        grid[uint3(group.xy, index)] = float2(weight * logLuminance, weight);
    }
}
