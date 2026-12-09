// Smooths the bilateral grid over the image: a 5 x 5 binomial filter of the cells in every slice (a standard
// deviation of one cell). Cells beyond the image's edge hold nothing (weight 0), so the smoothed luminance
// near the edges averages the cells there are.

#include "Exposure.hlsli"

static const float kBinomial[5] = {1.0f, 4.0f, 6.0f, 4.0f, 1.0f};

[numthreads(4, 4, 4)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.gridWidth || id.y >= g.gridHeight || id.z >= kGridDepth)
    {
        return;
    }
    Texture3D<float2> input = ResourceDescriptorHeap[g.gridInput];
    RWTexture3D<float2> output = ResourceDescriptorHeap[g.gridOutput];
    float2 sum = float2(0.0f, 0.0f);
    for (int dy = -2; dy <= 2; ++dy)
    {
        const int y = int(id.y) + dy;
        if (y < 0 || y >= int(g.gridHeight))
        {
            continue;
        }
        for (int dx = -2; dx <= 2; ++dx)
        {
            const int x = int(id.x) + dx;
            if (x < 0 || x >= int(g.gridWidth))
            {
                continue;
            }
            sum += kBinomial[dx + 2] * kBinomial[dy + 2] * input[uint3(x, y, id.z)];
        }
    }
    output[id] = sum / 256.0f;
}
