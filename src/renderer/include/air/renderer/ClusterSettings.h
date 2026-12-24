#pragma once

// The clustered meshes' settings and statistics (docs/architecture.md §8.22).

#include "air/core/Types.h"

#include <string>

namespace air::renderer
{

// How clustered meshes are drawn and streamed (docs/architecture.md §8.22).
struct ClusterSettings
{
    // The error a level of detail may show, in pixels of the render height (FrameContext::renderHeight, below
    // the output's under an upscaler) at the distance from the camera, in the view; outside it (what rays leaving
    // the view see: reflections, shadows, indirect light) offscreenLodScale times that. Both grow alike when the
    // pools cannot hold the cut (ClusterStats::lodScale).
    float lodPixels = 1.0f;
    float offscreenLodScale = 4.0f;
    // The same for shadow casters drawn into shadow maps (slots::kClusterShadowDrawList), in pixels of the output
    // height and never finer than the camera's cut: a coarser cut, whose error the maps' lookups add to their bias.
    float shadowLodPixels = 4.0f;
    // While the camera moves, a group too coarse for the view is streamed in only where its error exceeds motionLod
    // times how far the camera's motion of a frame carries its surface across the view (its translation across the
    // directions to it, its rotation times its distance; the fastest of the last few frames): detail moving faster is
    // not seen, and the streaming keeps up. What is resident is still drawn at the set error. 0: off.
    float motionLod = 0.125f;
    // The world error (metres) of the geometry the dynamics' bodies rest on, wherever they are (the cells around them,
    // BuildDetailGrid), whatever the camera sees; grows with the others when the pools cannot hold the cut. 0: off.
    float detailError = 0.05f;
    // Video memory of the resident groups' vertices and triangles, and of their cluster acceleration structures
    // (about as much). 0: from the video memory budget the OS gives the process (ClusterPoolBytes).
    u64 geometryBytes = 0;
    u64 clasBytes = 0;
    // Video memory of the instances' cluster BLAS kept from frame to frame (ClusterBlasPool): an instance without room
    // there is built every frame in an arena. 0: as much as that arena takes (a BLAS of each instance over maxSelected
    // clusters in all).
    u64 blasBytes = 0;
    // A partitioned TLAS (rhi::PartitionedTlasDesc): every frame changes the instances whose TLAS instance or BLAS
    // changed, in place, rather than building the TLAS anew. Applies when the scene is made. Off: it builds faster but
    // traces slower, which cost Zorah more than it saved (docs/architecture.md §8.22).
    bool partitionedTlas = false;
    // A TLAS the GPU builds anew in the frames something in it changed (clustered meshes, the dynamics' bodies, a
    // terrain; not partitioned): a frame whose instances are the last build's (none came, went or was hidden: only
    // their transforms and BLAS changed) refits that build's tree instead, at most tlasRefits frames in a row (a refit
    // keeps the tree, whose boxes grow as things move apart; 32 refits cost no measurable tracing time in the moving
    // test scenes, docs/architecture.md §8.22). 0: built anew every time. Applies when the scene is made.
    u32 tlasRefits = 32;
    // Levels of detail of a whole mesh that its instances share (ChooseSharedLevels): an instance for which one is fine
    // enough takes its BLAS, without a traversal or a BLAS of its own. Per mesh of several instances, at most
    // sharedLevels finer than its coarsest groups (0: none), each of at most sharedTriangles and of
    // sharedTrianglesPerInstance per instance of the mesh: their groups stay resident, and what a mesh of few instances
    // keeps should not outweigh the BLAS it saves. Applies when the scene is made.
    u32 sharedLevels = 4;
    u32 sharedTriangles = 8192;
    u32 sharedTrianglesPerInstance = 1024;
    u32 maxSlots = 1u << 21;               // resident clusters
    u32 maxSelected = 1u << 21;            // clusters a frame's level of detail may pick
    u32 maxQueue = 1u << 21;               // traversal work per step
    u64 streamBytesPerFrame = 64ull << 20; // groups' geometry uploaded per frame (not read by the FileReader)
    u32 readsPerFrame = 4096;              // groups whose reading starts per frame
    // How groups come out of a cache file (docs/architecture.md §8.33): Auto reads them with the device's
    // rhi::FileReader (D3D12: DirectStorage, which decompresses them on the GPU) straight into the geometry pool where
    // there is one, else tasks copy them out of the mapped file (decompressing them) into the frame's upload memory;
    // Off always the latter; On takes the Null backend's reader too (tests). Applies when the scene is made.
    enum class FileReads : u8
    {
        Auto,
        Off,
        On,
    };
    FileReads fileReads = FileReads::Auto;
    // Reads every frame's cluster BLAS arguments back and checks each instance's clusters against its mesh's
    // resident ones (errors in the log; slow).
    bool validate = false;
    bool operator==(const ClusterSettings&) const = default;
};

struct ClusterStats
{
    u32 groups = 0; // of the scene
    u32 residentGroups = 0;
    u32 residentClusters = 0;
    u64 residentTriangles = 0;
    u64 geometryBytesUsed = 0;
    u64 clasBytesUsed = 0;
    u32 loading = 0;   // groups being read, uploaded or sized
    u32 reading = 0;   // ...of which being read from the source
    u32 uploading = 0; // ...read, waiting for their upload
    u32 sizing = 0;    // ...uploaded, waiting for their CLAS sizes
    u32 building = 0;  // ...sized, waiting for their CLAS builds
    u32 requested = 0; // needed and not resident (the last feedback)
    u32 loadedThisFrame = 0;
    u32 evictedThisFrame = 0;
    u64 uploadedBytesThisFrame = 0; // groups' geometry put into the pool: uploads, or reads straight into it
    // How groups are read (ClusterSettings::fileReads); this frame's bytes read from the source (compressed where it
    // holds them so) and the CPU time streaming took (the reads' tasks copying and decompressing, the frame thread's
    // copies into upload memory or its requests to the reader).
    enum class Reads : u8
    {
        Memory,     // the geometry is in memory
        MappedFile, // tasks copy groups out of the mapped cache file, a Copy pass puts them into the pool
        FileReader, // the device's rhi::FileReader reads them straight into the pool
    };
    Reads reads = Reads::Memory;
    u64 readBytesThisFrame = 0;
    float streamCpuMilliseconds = 0.0f;
    // The groups made resident this frame: the mean time and frames from the start of their loads (the frame that
    // started reading them) to their CLAS builds. Over the scene's life: such loads, the sums of their latencies, the
    // longest, and the bytes read and put into the pool.
    float latencyMilliseconds = 0.0f;
    float latencyFrames = 0.0f;
    u64 loads = 0;
    double latencyMillisecondsSum = 0.0;
    double latencyFramesSum = 0.0;
    float latencyMillisecondsMax = 0.0f;
    u64 readBytes = 0;
    u64 streamedBytes = 0;
    double streamCpuMillisecondsSum = 0.0;
    // Whether this frame built the cluster BLAS and the TLAS, or kept the last ones: a cut that cannot have
    // changed (the same view, no group loaded or evicted) is not built again. Whether its TLAS build refit the last
    // build's tree (ClusterSettings::tlasRefits).
    bool builtThisFrame = false;
    bool tlasRefit = false;
    // The last feedback's cluster BLAS: traversed instances whose picks changed and were built again (in their blocks
    // or in the frame's arena), of them those in the arena (no block that holds them yet), those whose BLAS an
    // earlier frame built was kept, and the clusters built again. The blocks' pool: its size and what it holds.
    u32 blasRebuilt = 0;
    u32 blasArena = 0;
    u32 blasKept = 0;
    u32 blasRebuiltClusters = 0;
    u64 blasPoolBytes = 0;
    u64 blasPoolUsed = 0;
    // The partitioned TLAS (ClusterSettings::partitionedTlas; 0 partitions: a TLAS built anew): its partitions and the
    // instances of its global partition, and a frame's operations (read back a few frames late): instances written
    // (all of them in the first build) and BLAS addresses updated.
    u32 tlasPartitions = 0;
    u32 tlasGlobalInstances = 0;
    u32 tlasWrites = 0;
    u32 tlasUpdates = 0;
    // The last feedback (a few frames old): clusters picked, instances traversed (the others drew their
    // coarse BLAS), tree nodes visited, and whether a list ran out of room.
    u32 selectedClusters = 0;
    u32 traversedInstances = 0;
    u32 nodesVisited = 0;
    bool overflow = false;
    bool coarseReady = false; // every coarsest group resident, the coarse BLAS built
    // Shared levels of detail (ClusterSettings::sharedLevels): how many, the geometry of the groups they keep resident
    // beyond the coarsest, whether their BLAS are built, and the last build's instances that took one.
    u32 sharedLevels = 0;
    u64 sharedGeometryBytes = 0;
    bool sharedReady = false;
    u32 sharedInstances = 0;
    u64 validationErrors = 0; // ClusterSettings::validate: clusters in the wrong BLAS, so far
    // The memory-driven level of detail: how many times lodPixels (and shadowLodPixels) the cut's error is
    // so that its groups fit the pools and its clusters the selection (1: as set), and the share of the fullest pool
    // the groups the last feedback needed would take at the scale that frame used (or of maxSelected its picks).
    float lodScale = 1.0f;
    float neededFill = 0.0f;
    float cutAngle = 0.0f; // the camera's (ClusterLodAngles::view), with that scale and SceneDesc::clusterLodScale
    // While the camera moves (ClusterSettings::motionLod): the errors below which the streaming's requests leave
    // groups out, from its translation (metres, across its direction) and from its rotation (pixels of the render
    // height); 0 for a still camera.
    float motionError = 0.0f;
    float motionPixels = 0.0f;
};

// The pools' sizes for a video memory budget (rhi::MemoryBudget::budgetBytes; 0: unknown): 45% of it split evenly
// between the geometry and the CLAS pools, 2 - 6 GiB in all; without a budget 1.75 and 2 GiB. A set size stays.
struct ClusterPoolSizes
{
    u64 geometryBytes = 0;
    u64 clasBytes = 0;
};
ClusterPoolSizes ClusterPoolBytes(const ClusterSettings& settings, u64 budgetBytes);

// The cuts' errors as the angles they may subtend at the camera (a world error over its distance, radians): the
// camera's lodPixels of the render height, the shadow maps' shadowLodPixels of the output height but never less
// than the camera's, both times the memory-driven scale (ClusterStats::lodScale).
struct ClusterLodAngles
{
    float view = 0.0f;
    float shadow = 0.0f;
};
ClusterLodAngles ClusterErrorAngles(const ClusterSettings& settings, float lodScale, float verticalFov,
                                    u32 renderHeight, u32 outputHeight);

// The memory-driven level of detail's next scale (ClusterStats::lodScale) from the current one, given a
// feedback: the scale its frame used and the share of the fullest pool its needed groups would take. Above
// 0.9 it grows (at most 1.25 times a frame) to the scale that would fill 0.8, the bytes going as 1 / scale^2,
// and holds off shrinking for 60 frames (`holdUntil`, updated); below 0.65 it shrinks to that scale by at
// most 2% a frame, never below 1.
float NextClusterLodScale(float scale, float usedScale, double fill, u64 frame, u64& holdUntil);

} // namespace air::renderer
