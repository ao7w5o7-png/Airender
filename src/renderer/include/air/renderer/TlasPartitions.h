#pragma once

// How a partitioned TLAS (rhi::PartitionedTlasDesc) groups a scene's instances (docs/architecture.md §8.22): a build
// changes only the partitions whose instances changed, and a ray visits the partitions whose bounds it meets, so a
// partition should be compact. What moves anywhere (thrown balls) goes to the global partition, where each instance
// stands alone in the top level. (Zorah traced slower with its largest instances there too, and with partitions split
// by the surface area heuristic.)

#include "air/core/Types.h"
#include "air/renderer/shader/SceneShared.h"

#include <span>
#include <vector>

namespace air::renderer
{

struct InstanceBounds
{
    hlsl::float3 min{};
    hlsl::float3 max{};
};

struct TlasPartitions
{
    std::vector<u32> partitionOf; // per instance: its partition, or rhi::kPtlasGlobalPartition
    u32 partitionCount = 0;
    u32 maxPerPartition = 0; // the most instances any partition holds
    u32 globalCount = 0;
};

// Splits the instances at the median of their bounds' centres along the longest axis of their spread, again and again,
// until each part holds at most `perPartition`. `global`, if not empty, marks the instances that go to the global
// partition instead.
TlasPartitions PartitionInstances(std::span<const InstanceBounds> bounds, std::span<const u8> global,
                                  u32 perPartition = 256);

// The box around a mesh's vertices in object space (a point without any).
InstanceBounds VertexBounds(std::span<const gpu::Vertex> vertices);

// An object-space box after a row-major 3x4 object-to-world transform: the box of its eight corners.
InstanceBounds TransformBounds(const InstanceBounds& object, const float (&transform)[3][4]);

} // namespace air::renderer
