// Two numbers in [0, 1) for a texel of an image in a frame, spread evenly over its neighbours and over the frames
// (docs/architecture.md §8.35): the R2 sequence (Roberts 2018) along a Hilbert curve through tiles of 64 x 64 texels,
// each frame 288 numbers further on. A filter that averages a texel's neighbourhood and its last frames, as a
// denoiser does, then averages an even set of samples where independent ones leave clumps and gaps.
// Shared by HLSL and C++ (HlslCompat.h).
#ifndef AIR_PT_TEXEL_SEQUENCE_HLSLI
#define AIR_PT_TEXEL_SEQUENCE_HLSLI

// A texel's place on the Hilbert curve through its tile of 64 x 64: neighbours on the curve are neighbours in the tile.
uint HilbertIndex(uint column, uint row)
{
    uint x = column & 63u;
    uint y = row & 63u;
    uint index = 0u;
    for (uint side = 32u; side > 0u; side >>= 1u)
    {
        uint right = (x & side) != 0u ? 1u : 0u;
        uint upper = (y & side) != 0u ? 1u : 0u;
        index += side * side * ((3u * right) ^ upper);
        if (upper == 0u)
        {
            // The quadrant's curve is turned: its axes swapped, and mirrored in the right one.
            uint swapped = right != 0u ? 63u - x : x;
            x = right != 0u ? 63u - y : y;
            y = swapped;
        }
    }
    return index;
}

float2 TexelSequence(uint column, uint row, uint frame)
{
    // The sequence's steps, 0.7548776662 and 0.5698402910, as fractions of 2^32: the product wraps exactly.
    uint n = HilbertIndex(column, row) + frame * 288u;
    return float2(float((n * 3242174889u) >> 8), float((n * 2447445414u) >> 8)) * (1.0f / 16777216.0f);
}

#endif
