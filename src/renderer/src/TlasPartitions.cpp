#include "air/renderer/TlasPartitions.h"

#include "air/core/Assert.h"
#include "air/rhi/RHITypes.h"

#include <algorithm>

namespace air::renderer
{

namespace
{

hlsl::float3 Centre(const InstanceBounds& b)
{
    return (b.min + b.max) * 0.5f;
}

float& Component(hlsl::float3& v, u32 axis)
{
    return axis == 0 ? v.x : axis == 1 ? v.y : v.z;
}
float Component(const hlsl::float3& v, u32 axis)
{
    return axis == 0 ? v.x : axis == 1 ? v.y : v.z;
}

} // namespace

InstanceBounds VertexBounds(std::span<const gpu::Vertex> vertices)
{
    InstanceBounds box;
    if (!vertices.empty())
    {
        box = {vertices[0].position, vertices[0].position};
    }
    for (const gpu::Vertex& v : vertices)
    {
        box.min = hlsl::min(box.min, v.position);
        box.max = hlsl::max(box.max, v.position);
    }
    return box;
}

InstanceBounds TransformBounds(const InstanceBounds& object, const float (&m)[3][4])
{
    InstanceBounds world;
    for (u32 row = 0; row < 3; ++row)
    {
        // Each output axis gathers, per input axis, the corner that makes it least and most.
        float lo = m[row][3];
        float hi = m[row][3];
        const float mins[3] = {object.min.x, object.min.y, object.min.z};
        const float maxs[3] = {object.max.x, object.max.y, object.max.z};
        for (u32 axis = 0; axis < 3; ++axis)
        {
            const float a = m[row][axis] * mins[axis];
            const float b = m[row][axis] * maxs[axis];
            lo += std::min(a, b);
            hi += std::max(a, b);
        }
        Component(world.min, row) = lo;
        Component(world.max, row) = hi;
    }
    return world;
}

TlasPartitions PartitionInstances(std::span<const InstanceBounds> bounds, std::span<const u8> global, u32 perPartition)
{
    AIR_CHECK(perPartition > 0, "PartitionInstances: perPartition must be positive");
    AIR_CHECK(global.empty() || global.size() == bounds.size(), "PartitionInstances: {} global flags for {} instances",
              global.size(), bounds.size());
    const u32 n = u32(bounds.size());
    TlasPartitions result;
    result.partitionOf.assign(n, rhi::kPtlasGlobalPartition);
    std::vector<u32> rest;
    rest.reserve(n);
    for (u32 i = 0; i < n; ++i)
    {
        if (!global.empty() && global[i] != 0)
        {
            ++result.globalCount; // stays in the global partition
        }
        else
        {
            rest.push_back(i);
        }
    }
    // Median splits of the rest, depth first: [begin, end) ranges of `rest`.
    struct Range
    {
        u32 begin;
        u32 end;
    };
    std::vector<Range> stack;
    if (!rest.empty())
    {
        stack.push_back({0, u32(rest.size())});
    }
    while (!stack.empty())
    {
        const Range r = stack.back();
        stack.pop_back();
        const u32 count = r.end - r.begin;
        if (count <= perPartition)
        {
            for (u32 k = r.begin; k < r.end; ++k)
            {
                result.partitionOf[rest[k]] = result.partitionCount;
            }
            result.maxPerPartition = std::max(result.maxPerPartition, count);
            ++result.partitionCount;
            continue;
        }
        InstanceBounds box{Centre(bounds[rest[r.begin]]), Centre(bounds[rest[r.begin]])};
        for (u32 k = r.begin; k < r.end; ++k)
        {
            box.min = hlsl::min(box.min, Centre(bounds[rest[k]]));
            box.max = hlsl::max(box.max, Centre(bounds[rest[k]]));
        }
        const hlsl::float3 d = box.max - box.min;
        const u32 axis = d.x >= d.y && d.x >= d.z ? 0 : d.y >= d.z ? 1 : 2;
        const u32 mid = r.begin + count / 2;
        std::nth_element(rest.begin() + r.begin, rest.begin() + mid, rest.begin() + r.end, [&](u32 a, u32 b)
                         { return Component(Centre(bounds[a]), axis) < Component(Centre(bounds[b]), axis); });
        stack.push_back({mid, r.end});
        stack.push_back({r.begin, mid});
    }
    return result;
}

} // namespace air::renderer
