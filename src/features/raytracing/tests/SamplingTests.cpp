// The kernels' random numbers (Sampling.hlsli), run on the shader source itself.

#include "TestFramework.h"

#include "air/renderer/shader/HlslCompat.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace
{

namespace sampling
{
using namespace air::hlsl;
// NOLINTBEGIN(readability-identifier-naming)
#include "air/renderer/shader/Sampling.hlsli"
// NOLINTEND(readability-identifier-naming)
} // namespace sampling

} // namespace

// Rand steps its state as PCG32 does: by the LCG, whose one cycle holds every 32-bit state, its number the PCG hash of
// the state it stepped from. From the seed of the white furnace's non-finite pixel (ocean, pixel 213, 135, frame 196),
// whose numbers came back after 21 when the state was the hash of the previous one, no state repeats in 2^16 draws.
TEST(Sampling_RandomNumbersFollowOneCycle)
{
    const uint32_t start = 0xe578933cu;
    uint32_t hashed = start;
    int cycle = 0;
    do
    {
        hashed = sampling::Pcg(hashed);
        ++cycle;
    } while (hashed != start && cycle < 64);
    EXPECT(cycle == 21);

    uint32_t seed = start;
    bool stepsByTheLcg = true;
    bool drawsTheHash = true;
    std::vector<uint32_t> states;
    states.reserve(1u << 16);
    for (uint32_t i = 0; i < (1u << 16); ++i)
    {
        const uint32_t before = seed;
        const float u = sampling::Rand(seed);
        stepsByTheLcg = stepsByTheLcg && seed == before * 747796405u + 2891336453u;
        drawsTheHash = drawsTheHash && u == float(sampling::Pcg(before) >> 8) * (1.0f / 16777216.0f);
        states.push_back(seed);
    }
    EXPECT(stepsByTheLcg);
    EXPECT(drawsTheHash);
    std::sort(states.begin(), states.end());
    EXPECT(std::adjacent_find(states.begin(), states.end()) == states.end());
    EXPECT(!std::binary_search(states.begin(), states.end(), start));
}
