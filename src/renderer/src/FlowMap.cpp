#include "air/renderer/FlowMap.h"

#include "air/core/Assert.h"
#include "air/renderer/Transfer.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace air::renderer
{

gpu::FlowTexel MakeFlowTexel(hlsl::float2 velocity, float depth, float waves, float foam)
{
    const auto unorm8 = [](float v) { return u32(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)); };
    gpu::FlowTexel texel;
    texel.velocity = u32(FloatToHalf(velocity.x)) | u32(FloatToHalf(velocity.y)) << 16;
    texel.state =
        u32(FloatToHalf(std::max(depth, 0.0f))) | unorm8(waves / gpu::kFlowMaxWaves) << 16 | unorm8(foam) << 24;
    return texel;
}

std::vector<u32> FlowMapWords(const FlowMap& map)
{
    AIR_CHECK(map.width >= 2 && map.height >= 2 && map.cell > 0.0f &&
                  map.texels.size() == size_t(map.width) * map.height,
              "flow map '{}': {} texels for {} x {}", map.name, map.texels.size(), map.width, map.height);
    gpu::FlowHeader header{};
    header.origin = map.origin;
    header.cell = map.cell;
    header.width = map.width;
    header.height = map.height;
    std::vector<u32> words((sizeof(header) + map.texels.size() * sizeof(gpu::FlowTexel)) / sizeof(u32));
    std::memcpy(words.data(), &header, sizeof(header));
    std::memcpy(words.data() + sizeof(header) / sizeof(u32), map.texels.data(),
                map.texels.size() * sizeof(gpu::FlowTexel));
    return words;
}

} // namespace air::renderer
