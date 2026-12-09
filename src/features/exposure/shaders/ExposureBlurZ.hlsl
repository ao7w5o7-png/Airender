// Smooths the bilateral grid along log luminance: a Gaussian of edgeStops (standard deviation) over the slices,
// kGridBlurRadius of them on either side. Pixels closer in luminance than about that share their region's
// smoothed luminance; an edge between regions several times as far apart keeps each side to its own.

#include "Exposure.hlsli"

[numthreads(4, 4, 4)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.gridWidth || id.y >= g.gridHeight || id.z >= kGridDepth)
    {
        return;
    }
    Texture3D<float2> input = ResourceDescriptorHeap[g.gridInput];
    RWTexture3D<float2> output = ResourceDescriptorHeap[g.gridOutput];
    const float sigma = max(g.edgeStops * float(kGridDepth) / (kLogMax - kLogMin), 0.25f); // in slices
    const float falloff = -0.5f / (sigma * sigma);
    float2 sum = float2(0.0f, 0.0f);
    float total = 0.0f;
    for (int dz = -int(kGridBlurRadius); dz <= int(kGridBlurRadius); ++dz)
    {
        const float w = exp(falloff * float(dz * dz));
        total += w;
        const int z = int(id.z) + dz;
        if (z >= 0 && z < int(kGridDepth))
        {
            sum += w * input[uint3(id.xy, uint(z))];
        }
    }
    output[id] = sum / total;
}
