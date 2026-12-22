#pragma once

// Backend-neutral RHI vocabulary: enums, handles and resource descriptions.
// The same descriptions feed the D3D12, Vulkan and Null backends.

#include "air/core/HandlePool.h"
#include "air/core/Types.h"

#include <span>
#include <string>
#include <vector>

namespace air::rhi
{

enum class Backend : u8
{
    Null,
    D3D12,
    Vulkan
};

enum class QueueType : u8
{
    Graphics,
    Compute,
    Copy,
    Count
};
const char* ToString(QueueType queue);

enum class Format : u16
{
    Unknown,
    R8_UNORM,
    RG8_UNORM,
    RGBA8_UNORM,
    RGBA8_SRGB,
    BGRA8_UNORM,
    R16_FLOAT,
    RG16_FLOAT,
    RGBA16_FLOAT,
    R32_FLOAT,
    RG32_FLOAT,
    RGB32_FLOAT,
    RGBA32_FLOAT,
    R32_UINT,
    RG32_UINT,
    RGBA32_UINT,
    R11G11B10_FLOAT,
    R10G10B10A2_UNORM,
    D32_FLOAT,
    D24_UNORM_S8_UINT,
    R8_UINT, // appended: the values above keep their numbers
    R16_UINT,
};

u32 FormatBytesPerPixel(Format format);
bool IsDepthFormat(Format format);
const char* ToString(Format format);
// Row pitch of a texture <-> buffer copy: rows are padded to 256 bytes (the D3D12 requirement).
u32 TextureCopyRowPitch(Format format, u32 width);

// Where a resource lives. Backends map these onto D3D12 heap types / Vulkan memory types.
enum class MemoryLocation : u8
{
    DeviceLocal,     // VRAM, GPU only (D3D12 DEFAULT, VK DEVICE_LOCAL)
    Upload,          // CPU write -> GPU read, write-combined (D3D12 UPLOAD, VK HOST_VISIBLE|COHERENT)
    Readback,        // GPU write -> CPU read, cached (D3D12 READBACK, VK HOST_VISIBLE|CACHED)
    DeviceLocalHost, // VRAM visible to the CPU (ReBAR / D3D12 GPU_UPLOAD); falls back to Upload
    Count
};
const char* ToString(MemoryLocation location);

enum class BufferUsage : u32
{
    None = 0,
    Vertex = 1 << 0,
    Index = 1 << 1,
    Constant = 1 << 2,
    ShaderResource = 1 << 3,
    UnorderedAccess = 1 << 4,
    Indirect = 1 << 5,
    CopySrc = 1 << 6,
    CopyDst = 1 << 7,
    AccelStructStorage = 1 << 8,    // backing memory of a BLAS/TLAS
    AccelStructBuildInput = 1 << 9, // vertex/index/instance data read by a build
    ShaderTable = 1 << 10,
    // Written only on the copy queue (renderer::UploadQueue), then only read: never a UAV or a copy
    // destination on another queue. Lets a backend pack a small buffer into a buffer it shares with
    // others, where a resource of its own would take a whole 64 KiB placement.
    Immutable = 1 << 11,
};
AIR_ENUM_FLAGS(BufferUsage)

enum class TextureUsage : u32
{
    None = 0,
    ShaderResource = 1 << 0,
    UnorderedAccess = 1 << 1,
    RenderTarget = 1 << 2,
    DepthStencil = 1 << 3,
    CopySrc = 1 << 4,
    CopyDst = 1 << 5,
    Present = 1 << 6,
};
AIR_ENUM_FLAGS(TextureUsage)

// Resource access state as a bit set. Barriers are expressed as
// (before access -> after access); backends translate to D3D12 enhanced barriers / VK sync2.
enum class Access : u32
{
    None = 0, // undefined contents (fresh / aliased transient resource)
    CopySrc = 1 << 0,
    CopyDst = 1 << 1,
    VertexOrIndex = 1 << 2,
    Constant = 1 << 3,
    SRVGraphics = 1 << 4,
    SRVCompute = 1 << 5,
    UAVGraphics = 1 << 6,
    UAVCompute = 1 << 7,
    RenderTarget = 1 << 8,
    DepthRead = 1 << 9,
    DepthWrite = 1 << 10,
    IndirectArgs = 1 << 11,
    AccelStructRead = 1 << 12,
    AccelStructWrite = 1 << 13,
    Present = 1 << 14,
    HostRead = 1 << 15,

    ReadOnlyMask = CopySrc | VertexOrIndex | Constant | SRVGraphics | SRVCompute | DepthRead | IndirectArgs |
                   AccelStructRead | Present | HostRead,
    WritableMask = CopyDst | UAVGraphics | UAVCompute | RenderTarget | DepthWrite | AccelStructWrite,
    UAVMask = UAVGraphics | UAVCompute,
};
AIR_ENUM_FLAGS(Access)
std::string ToString(Access access);

inline bool IsWriteAccess(Access access)
{
    return Any(access & Access::WritableMask);
}

// Whether a queue can use (and transition to and from) an access state. The graphics queue supports
// every state; the compute queue lacks the graphics-only ones (render targets, depth, vertex input,
// pixel-shader reads, present); the copy queue only copies.
inline bool IsAccessLegalOnQueue(Access access, QueueType queue)
{
    constexpr Access kCompute = Access::CopySrc | Access::CopyDst | Access::Constant | Access::SRVCompute |
                                Access::UAVCompute | Access::IndirectArgs | Access::AccelStructRead |
                                Access::AccelStructWrite;
    constexpr Access kCopy = Access::CopySrc | Access::CopyDst;
    const u32 allowed = queue == QueueType::Graphics ? ~0u : queue == QueueType::Compute ? u32(kCompute) : u32(kCopy);
    return (u32(access) & ~allowed) == 0;
}

// ---------------------------------------------------------------------------
// Handles
// ---------------------------------------------------------------------------
struct BufferTag;
struct TextureTag;
struct PipelineTag;
struct AccelStructTag;
struct HeapTag;
using BufferHandle = Handle<BufferTag>;
using TextureHandle = Handle<TextureTag>;
using PipelineHandle = Handle<PipelineTag>;
using AccelStructHandle = Handle<AccelStructTag>;
using HeapHandle = Handle<HeapTag>; // placed-resource heap (RDG transient memory)

// Index into the global bindless descriptor heap (SM 6.6 ResourceDescriptorHeap / VK descriptor indexing).
using BindlessIndex = u32;
constexpr BindlessIndex kInvalidBindless = ~0u;

// ---------------------------------------------------------------------------
// Descriptions
// ---------------------------------------------------------------------------
struct BufferDesc
{
    u64 size = 0;
    u32 stride = 0; // > 0: structured buffer element size
    BufferUsage usage = BufferUsage::None;
    MemoryLocation memory = MemoryLocation::DeviceLocal;
    std::string debugName;
};

enum class TextureDimension : u8
{
    Tex2D,
    Tex3D,
    TexCube
};

struct TextureDesc
{
    TextureDimension dimension = TextureDimension::Tex2D;
    Format format = Format::Unknown;
    u32 width = 1;
    u32 height = 1;
    u32 depthOrArraySize = 1;
    u32 mipLevels = 1;
    u32 sampleCount = 1;
    TextureUsage usage = TextureUsage::None;
    float clearColor[4] = {0, 0, 0, 0};
    std::string debugName;
};

// Size/alignment a resource needs when placed in a heap.
struct AllocationInfo
{
    u64 size = 0;
    u64 alignment = 0;
};

// Opacity micromaps (DXR 1.2, DeviceCaps::opacityMicromaps): per triangle of a cut out geometry, the opacity of each
// of its 4^level micro-triangles (the OC1 formats: 1 or 2 bits per micro-triangle along the space-filling curve the
// API defines, the first in the lowest bits of the first byte), so that traversal skips the transparent ones and
// takes the opaque ones without a candidate: only the unknown ones reach the alpha test. An array of micromaps is
// built like an acceleration structure (Device::CreateOpacityMicromapArray, CommandList::BuildOpacityMicromapArray)
// and linked to a BLAS geometry by an index per triangle (RayTracingGeometryTriangles::opacityMicromaps).
enum class OpacityMicromapFormat : u16
{
    TwoState = 1,  // transparent, opaque
    FourState = 2, // transparent, opaque, unknown-transparent, unknown-opaque
};
// The micro-triangle states of the four-state format.
inline constexpr u32 kOpacityMicromapTransparent = 0;
inline constexpr u32 kOpacityMicromapOpaque = 1;
inline constexpr u32 kOpacityMicromapUnknownTransparent = 2;
inline constexpr u32 kOpacityMicromapUnknownOpaque = 3;
// Indices a triangle may take instead of a micromap's: all of it in one state.
inline constexpr i32 kOpacityMicromapFullyTransparent = -1;
inline constexpr i32 kOpacityMicromapFullyOpaque = -2;
inline constexpr i32 kOpacityMicromapFullyUnknownTransparent = -3;
inline constexpr i32 kOpacityMicromapFullyUnknownOpaque = -4;
inline constexpr u32 kOpacityMicromapMaxLevel = 12;

// One micromap of an array (D3D12_RAYTRACING_OPACITY_MICROMAP_DESC).
struct OpacityMicromapDesc
{
    u32 byteOffset = 0; // of its states in OpacityMicromapArrayDesc::data
    u16 level = 0;      // 4^level micro-triangles
    u16 format = u16(OpacityMicromapFormat::FourState);
};
static_assert(sizeof(OpacityMicromapDesc) == 8);

// How many micromaps of an array have a level and format (the API's histogram).
struct OpacityMicromapUsage
{
    u32 count = 0;
    u32 level = 0;
    OpacityMicromapFormat format = OpacityMicromapFormat::FourState;
};

struct OpacityMicromapArrayDesc
{
    BufferHandle data;  // the micromaps' states (BufferUsage::AccelStructBuildInput)
    u64 dataBytes = 0;  // of `data` they take
    BufferHandle descs; // OpacityMicromapDesc per micromap (BufferUsage::AccelStructBuildInput)
    u32 count = 0;      // micromaps
    std::vector<OpacityMicromapUsage> usage;
    std::string debugName;
};

// Acceleration structures (hardware ray tracing).
struct RayTracingGeometryTriangles
{
    BufferHandle vertexBuffer;
    u64 vertexOffset = 0;
    u32 vertexCount = 0;
    u32 vertexStride = 12;
    Format vertexFormat = Format::RGB32_FLOAT;
    BufferHandle indexBuffer; // 32-bit indices
    u64 indexOffset = 0;
    u32 indexCount = 0;
    bool opaque = true;
    // Its opacity micromaps (DeviceCaps::opacityMicromaps): an array built before the BLAS, which must outlive the
    // BLAS, and per triangle a 32-bit index into it or a kOpacityMicromapFully* index. The micromaps then decide each
    // triangle's opacity in place of `opaque`, where the instances force neither (TlasInstance::forceNonOpaque false:
    // forcing them non-opaque makes the opaque micro-triangles candidates again).
    AccelStructHandle opacityMicromaps;
    BufferHandle opacityMicromapIndices;
    u64 opacityMicromapIndexOffset = 0;
};

struct BlasDesc
{
    std::vector<RayTracingGeometryTriangles> geometries;
    bool allowUpdate = false;
    bool preferFastTrace = true; // offline path tracing wants fast trace over fast build
    std::string debugName;
};

// One independent BLAS operation. A refit preserves topology and updates the existing tree in place.
inline constexpr u64 kBlasScratchAlignment = 256;
struct BlasBuild
{
    AccelStructHandle blas;
    u64 scratchOffset = 0;
    bool refit = false; // requires BlasDesc::allowUpdate and a previous build of this BLAS
};

struct TlasInstance
{
    float transform[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}; // row-major 3x4
    u32 instanceId = 0;                                                 // InstanceID() in shaders, 24 bits
    u32 mask = 0xFF;
    u32 hitGroupOffset = 0;
    // true: every triangle is opaque (no any-hit, no candidates in ray queries); false: every
    // triangle is a candidate the shader decides on (alpha cutouts).
    bool opaque = true;
    // With opaque false, false forces nothing: the BLAS's opacity micromaps (RayTracingGeometryTriangles) then take
    // the opaque micro-triangles without a candidate and skip the transparent ones.
    bool forceNonOpaque = true;
    AccelStructHandle blas;
};

struct TlasDesc
{
    u32 maxInstances = 0;
    bool allowUpdate = true; // builds may refit it (CommandList::BuildTlasFromBuffer's `refit`)
    std::string debugName;
};

// A TLAS instance as the GPU writes it for CommandList::BuildTlasFromBuffer: D3D12_RAYTRACING_INSTANCE_DESC
// (and VkAccelerationStructureInstanceKHR): a row-major 3x4 transform, then InstanceID (24 bits) | mask << 24,
// hit group offset (24 bits) | flags << 24, the BLAS's GPU address.
inline constexpr u32 kTlasInstanceBytes = 64;
inline constexpr u32 kTlasInstanceFlagCullDisable = 0x1;
inline constexpr u32 kTlasInstanceFlagForceOpaque = 0x4;
inline constexpr u32 kTlasInstanceFlagForceNonOpaque = 0x8;

// A partitioned TLAS (DeviceCaps::clusteredGeometry: DXR's PTLAS), a TLAS that persists from build to build. Its
// instances lie in partitions (a structure each, over its instances) or in the global partition (each instance on
// its own in the top level: for few, large or moving instances). A build applies operations the GPU wrote, in place,
// and builds again only the partitions they touched and the top level over the partitions. Instances never written
// are inactive; one written with a null BLAS is disabled. The operations, in the D3D12 layouts:
//   PtlasOp (24 bytes):         the type (kPtlasOp*), the argument count, the arguments' GPU address and stride
//                               (0: their size); one per type and build, in any order
//   WriteInstance (104 bytes):  a row-major 3x4 transform, InstanceID (32 bits), mask (8 bits), hit group offset (24
//                               bits), flags (kTlasInstanceFlag*, kPtlasInstanceFlagExplicitBounds), the BLAS's GPU
//                               address, the instance's index (below maxInstances) and partition (below
//                               partitionCount, or kPtlasGlobalPartition), its world-space bounds (min xyz, max xyz)
//   UpdateInstance (16 bytes):  the instance's index, hit group offset, the BLAS's GPU address
// An instance takes at most one argument per build. A BLAS that changed needs an update of its instances, also where
// it stays at its address (a cluster BLAS built again over other clusters). Without explicit bounds the update refits
// the instance's partition, and only instances last written with a BLAS take one; with them (which every BLAS the
// instance takes must stay within) it changes the BLAS alone, and may give one to an instance written without.
struct PartitionedTlasDesc
{
    u32 maxInstances = 0;
    u32 partitionCount = 0;
    u32 maxInstancesPerPartition = 0;
    u32 maxGlobalInstances = 0;
    bool fastTrace = true; // else fast build
    std::string debugName;
};
inline constexpr u32 kPtlasOpBytes = 24;
inline constexpr u32 kPtlasWriteInstanceBytes = 104;
inline constexpr u32 kPtlasUpdateInstanceBytes = 16;
inline constexpr u32 kPtlasOpWriteInstance = 0;
inline constexpr u32 kPtlasOpUpdateInstance = 1;
inline constexpr u32 kPtlasGlobalPartition = 0xFFFFFFFFu;
inline constexpr u32 kPtlasInstanceFlagExplicitBounds = 0x40;

// Clustered geometry (DeviceCaps::clusteredGeometry; DXR's cluster level acceleration structures):
// acceleration structures of clusters of at most 256 triangles and 256 vertices (a CLAS each), and
// cluster BLAS made of CLAS, which take far less time to build than a BLAS of the same triangles. Every
// operation runs on the GPU from arguments in buffers, in the D3D12 layouts:
//   BuildClas:          D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS (80 bytes): ClusterID, flags,
//                       triangle and vertex counts, geometry index | flags, strides, then the vertex and
//                       index buffers' GPU addresses (Device::GetGpuAddress)
//   BuildBlasFromClas:  D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS (16 bytes): CLAS count, stride, the
//                       GPU address of an array of CLAS addresses
// Cluster templates hold a cluster's triangles without its positions: built once from the triangles' indices,
// then made into CLAS from any vertices in a fraction of a BuildClas's time (a grid of heights, say):
//   BuildClusterTemplates:       D3D12_RTAS_OPERATION_BUILD_CLUSTER_TEMPLATES_FROM_TRIANGLES_ARGS (96 bytes): a
//                                BuildClas argument whose vertex buffer may be 0 (positions only hint where the
//                                instances' will lie), then the GPU address of a box every instance's positions
//                                lie in (0: none) and 8 bytes of 0
//   InstantiateClusterTemplates: D3D12_RTAS_OPERATION_INSTANTIATE_CLUSTER_TEMPLATES_ARGS (32 bytes): an offset
//                                added to the template's geometry index (int) and one to its ClusterID, the
//                                template's GPU address, then the vertices' GPU address and stride (8 bytes)
// Results are placed by the device in one buffer (ImplicitDestinations: each result's address is written
// to `addresses`), at the addresses the caller gives (ExplicitDestinations, read from `addresses`), or not
// built at all (GetSizes: each result's size is written to `sizes`, for explicit placement).
enum class ClusterOpType : u8
{
    BuildClas,
    BuildBlasFromClas,
    BuildClusterTemplates,
    InstantiateClusterTemplates,
};

inline const char* ClusterOpName(ClusterOpType type)
{
    switch (type)
    {
    case ClusterOpType::BuildClas: return "BuildClas";
    case ClusterOpType::BuildBlasFromClas: return "BuildBlasFromClas";
    case ClusterOpType::BuildClusterTemplates: return "BuildClusterTemplates";
    case ClusterOpType::InstantiateClusterTemplates: return "InstantiateClusterTemplates";
    }
    return "?";
}

enum class ClusterOpMode : u8
{
    ImplicitDestinations,
    ExplicitDestinations,
    GetSizes,
};

// What an operation may do at most: sizes are queried for these limits and the operation must stay
// within them.
struct ClusterOpLimits
{
    ClusterOpType type = ClusterOpType::BuildClas;
    ClusterOpMode mode = ClusterOpMode::ImplicitDestinations;
    u32 maxArgs = 0;
    // BuildClas, BuildClusterTemplates and InstantiateClusterTemplates (float3 positions, uint8 indices):
    u32 maxTrianglesPerCluster = 0;
    u32 maxVerticesPerCluster = 0;
    u32 maxTotalTriangles = 0;
    u32 maxTotalVertices = 0;
    u32 maxGeometryIndex = 0;
    u32 minPositionTruncateBits = 0; // the fewest low mantissa bits any argument truncates
    // BuildBlasFromClas:
    u32 maxTotalClas = 0;
    u32 maxClasPerBlas = 0;
    bool fastTrace = true; // else fast build
    // Opacity micromaps (DeviceCaps::opacityMicromaps): BuildClas arguments may link them (an array and an index per
    // triangle, 32 bits, the kOpacityMicromapFully* special indices among them; an argument without an array links
    // none), and the operations on such CLAS (BuildBlasFromClas) set it too.
    bool opacityMicromaps = false;
};

struct ClusterOpSizes
{
    u64 resultBytes = 0; // ImplicitDestinations: the whole batch; ExplicitDestinations: one result
    u64 scratchBytes = 0;
};

// A range of a buffer: from `offset`, elements `stride` bytes apart (0: their natural size).
struct BufferSpan
{
    BufferHandle buffer;
    u64 offset = 0;
    u32 stride = 0;
};

// One batch. The buffers' states (a render graph pass declares them so): `args` and `argCount`
// SRVCompute; `result` AccelStructWrite (BufferUsage::AccelStructStorage, alignment 128 for CLAS, 256 for
// BLAS, 32 for templates); `addresses` UAVCompute (implicit) or SRVCompute (explicit); `sizes` and `scratch`
// UAVCompute. What the arguments point at (vertices, indices, CLAS, templates) is read as SRVCompute, CLAS and
// templates as AccelStructRead. The operations of one call may run in any order: they must not share scratch memory.
struct ClusterOperation
{
    ClusterOpLimits limits;
    BufferSpan args;
    BufferSpan argCount; // optional: a u32 on the GPU, the number of arguments (at most limits.maxArgs)
    BufferSpan result;   // ImplicitDestinations only
    BufferSpan addresses;
    BufferSpan sizes; // optional, but for GetSizes
    BufferSpan scratch;
};

// D3D12 layouts of the argument structs (rhi::ClusterOperation::args).
inline constexpr u32 kClusterBuildArgsBytes = 80;
inline constexpr u32 kBlasFromClasArgsBytes = 16;
inline constexpr u32 kClusterTemplateArgsBytes = 96;
inline constexpr u32 kInstantiateTemplateArgsBytes = 32;
inline constexpr u32 kClasAlignment = 128;
inline constexpr u32 kClusterBlasAlignment = 256;
inline constexpr u32 kClusterTemplateAlignment = 32;

// An operation's argument size: the natural stride of ClusterOperation::args.
inline u32 ClusterOpArgsBytes(ClusterOpType type)
{
    switch (type)
    {
    case ClusterOpType::BuildClas: return kClusterBuildArgsBytes;
    case ClusterOpType::BuildBlasFromClas: return kBlasFromClasArgsBytes;
    case ClusterOpType::BuildClusterTemplates: return kClusterTemplateArgsBytes;
    case ClusterOpType::InstantiateClusterTemplates: return kInstantiateTemplateArgsBytes;
    }
    return 0;
}

// The template operations' arguments as the CPU writes them, in the D3D12 layouts above.
struct ClusterTemplateArgs
{
    u32 clusterId = 0;
    u32 clusterFlags = 0;
    u16 triangleCount = 0;
    u16 vertexCount = 0;           // the distinct vertex indices its triangles use
    u32 geometryIndexAndFlags = 0; // kClusterGeometryOpaque | the geometry index
    u32 opacityMicromapBase = 0;
    u16 vertexStride = 0;
    u16 indexStride = 0; // uint8 indices: 1 (or 0)
    u16 opacityMicromapIndexStride = 0;
    u16 geometryIndexStride = 0;
    u16 positionTruncateBits = 0;
    u16 reserved = 0;
    u64 vertexBuffer = 0; // positions as a hint, or 0
    u64 indexBuffer = 0;
    u64 geometryIndexArray = 0;
    u64 geometryIndexIndexBuffer = 0;
    u64 opacityMicromapArray = 0;
    u64 opacityMicromapIndexBuffer = 0;
    u64 boundsLimit = 0; // the box (6 floats, alignment 32) every instance's positions lie in, or 0
    u32 compressedHeader = 0;
    u32 compressedReserved = 0;
};
static_assert(sizeof(ClusterTemplateArgs) == kClusterTemplateArgsBytes);

struct InstantiateTemplateArgs
{
    i32 geometryIndexOffset = 0;
    u32 clusterIdOffset = 0;
    u64 clusterTemplate = 0; // the template's GPU address
    u64 vertexBuffer = 0;    // float3 positions, the template's vertex indices into them
    u64 vertexStride = 0;    // 0: 12
};
static_assert(sizeof(InstantiateTemplateArgs) == kInstantiateTemplateArgsBytes);
// BuildClas argument flags (the top byte of the geometry index word).
inline constexpr u32 kClusterGeometryOpaque = 0x80000000u;

// Shaders are compiled offline by DXC to DXIL (D3D12) and SPIR-V (Vulkan) from the same HLSL.
struct ShaderBlob
{
    std::vector<u8> bytecode;
    std::string entryPoint;
    std::string assetKey; // feature/Stem.stage.dxil, empty for a shader without a replayable asset
};

struct ComputePipelineDesc
{
    ShaderBlob shader;
    u32 pushConstantBytes = 0; // root constants / push constants, max 128
    std::string debugName;
};

struct RayTracingHitGroup
{
    std::string name;
    std::string closestHit;
    std::string anyHit;
};

struct RayTracingPipelineDesc
{
    ShaderBlob library; // one DXIL/SPIR-V library holding all entry points
    std::string rayGen;
    std::vector<std::string> missShaders;
    std::vector<RayTracingHitGroup> hitGroups;
    u32 maxPayloadBytes = 32;
    u32 maxAttributeBytes = 8;
    u32 maxRecursionDepth = 1; // path tracer loops in raygen; keep recursion at 1
    u32 pushConstantBytes = 0;
    std::string debugName;
};

enum class CullMode : u8
{
    None,
    Back,
    Front
};

enum class CompareOp : u8
{
    Never,
    Less,
    LessEqual,
    Equal,
    GreaterEqual,
    Greater,
    Always
};

// A raster pipeline: a vertex shader that pulls its vertices itself (there is no input layout: shaders read
// buffers by their bindless indices, SV_VertexID / SV_InstanceID say which), or a mesh shader
// (DeviceCaps::meshShaders) with an optional amplification shader before it; then a pixel shader, or none
// for depth alone. Every stage reads the root constants of PushConstants, as compute pipelines do.
struct GraphicsPipelineDesc
{
    ShaderBlob vertex;
    ShaderBlob amplification;
    ShaderBlob mesh;
    ShaderBlob pixel;
    std::vector<Format> colorFormats; // at most 8
    Format depthFormat = Format::Unknown;
    CompareOp depthCompare = CompareOp::GreaterEqual; // reversed depth: 1 at the near plane, 0 far away
    bool depthWrite = true;
    CullMode cull = CullMode::None;
    bool frontCounterClockwise = true;
    bool depthClip = true; // false: fragments beyond the near and far planes are clamped (shadow maps)
    i32 depthBias = 0;
    float depthBiasSlope = 0.0f;
    float depthBiasClamp = 0.0f;
    u32 pushConstantBytes = 0;
    std::string debugName;
};

// The targets of a raster pass (CommandList::BeginRendering): render targets in Access::RenderTarget and a
// depth target in Access::DepthWrite or DepthRead.
struct RenderingDesc
{
    static constexpr u32 kMaxColors = 8;
    TextureHandle colors[kMaxColors] = {};
    u32 colorCount = 0;
    const float* clearColor = nullptr; // every render target cleared to it; nullptr keeps them
    TextureHandle depth;
    u32 depthLayer = 0;         // the slice of a 2D array depth target (e.g. one per shadow cascade)
    bool depthReadOnly = false; // tested, not written: in Access::DepthRead
    bool clearDepth = false;
    float depthClear = 0.0f;
    // Viewport and scissor; 0: the first target's size.
    u32 width = 0;
    u32 height = 0;
};

// ---------------------------------------------------------------------------
// Barriers
// ---------------------------------------------------------------------------
struct Barrier
{
    enum class Type : u8
    {
        Buffer,
        Texture,
        AccelStruct,
        Aliasing
    };
    Type type = Type::Texture;
    BufferHandle buffer;
    TextureHandle texture;
    AccelStructHandle accelStruct;
    Access before = Access::None;
    Access after = Access::None;
    bool discard = false; // contents may be discarded (first use of a transient resource)

    static Barrier Tex(TextureHandle t, Access before, Access after, bool discard = false)
    {
        Barrier b;
        b.type = Type::Texture;
        b.texture = t;
        b.before = before;
        b.after = after;
        b.discard = discard;
        return b;
    }
    static Barrier Buf(BufferHandle buf, Access before, Access after)
    {
        Barrier b;
        b.type = Type::Buffer;
        b.buffer = buf;
        b.before = before;
        b.after = after;
        return b;
    }
};

// Matrices of Shader Model 6.10 linear algebra (DeviceCaps::linearAlgebra). The optimal layouts are
// the device's own, for matrix x vector products and for accumulating outer products;
// CommandList::ConvertMatrices translates between them and the plain ones.
enum class MatrixLayout : u8
{
    RowMajor,
    ColumnMajor,
    MulOptimal,
    OuterProductOptimal,
};

enum class MatrixType : u8
{
    Float16,
    Float32,
};

// One rows x columns matrix copied from `src` to `dst` in another layout and/or type. Strides (bytes
// between rows, or columns) apply to the row and column major layouts and are 0 for the optimal
// ones. The source must be in Access::SRVCompute, the destination in Access::UAVCompute; offsets are
// 128-byte aligned.
struct MatrixConversion
{
    u32 rows = 0;
    u32 columns = 0;
    BufferHandle src;
    u64 srcOffset = 0;
    MatrixLayout srcLayout = MatrixLayout::RowMajor;
    MatrixType srcType = MatrixType::Float32;
    u32 srcStride = 0;
    BufferHandle dst;
    u64 dstOffset = 0;
    MatrixLayout dstLayout = MatrixLayout::MulOptimal;
    MatrixType dstType = MatrixType::Float16;
    u32 dstStride = 0;
};

const char* ToString(MatrixLayout layout);

// Size of a matrix in a row / column major layout (stride 0: packed); the optimal layouts are
// device-specific (Device::GetMatrixSize).
inline u64 PackedMatrixSize(u32 rows, u32 columns, MatrixType type, MatrixLayout layout, u32 stride = 0)
{
    const u64 element = type == MatrixType::Float16 ? 2 : 4;
    if (stride != 0 && (layout == MatrixLayout::RowMajor || layout == MatrixLayout::ColumnMajor))
    {
        return u64(stride) * (layout == MatrixLayout::RowMajor ? rows : columns);
    }
    return u64(rows) * columns * element;
}

struct DeviceCaps
{
    bool rayTracing = false; // DXR 1.1 / VK_KHR_ray_tracing_pipeline + ray_query
    bool meshShaders = false;
    bool bindless = false;  // SM 6.6 dynamic resources / descriptor indexing
    bool rebar = false;     // DeviceLocalHost memory available
    u32 shaderModel = 0;    // highest supported, 0x66 = 6.6
    u32 rayTracingTier = 0; // 10 = DXR 1.0, 11 = 1.1, 12 = 1.2
    // DXR 1.2 shader execution reordering (SM 6.9 HitObject + MaybeReorderThread) is available and
    // the hardware actually reorders (elsewhere the calls are legal no-ops).
    bool shaderExecutionReordering = false;
    // Shader Model 6.10 linear algebra at thread scope (dx/linalg.h, the successor of cooperative
    // vectors): float16 matrix x vector products, transposed too, and float16 outer products
    // accumulated into float32 matrices in memory, on the GPU's matrix units. Needs the preview
    // Agility SDK (AIR_D3D12_PREVIEW), DeviceDesc::experimentalShaderModels and driver support.
    bool linearAlgebra = false;
    // Clustered geometry (ClusterOperation, CommandList::ExecuteClusterOperations): cluster level
    // acceleration structures and cluster BLAS. D3D12: the preview Agility SDK's DXR clustered geometry
    // (AIR_D3D12_PREVIEW, DeviceDesc::experimentalShaderModels, a driver that supports it). Every ray
    // query and ray tracing pipeline may meet clustered BLAS where this is set; a hit's GeometryIndex()
    // is the CLAS's geometry index there.
    bool clusteredGeometry = false;
    // Opacity micromaps (DXR 1.2, OpacityMicromapArrayDesc; DeviceDesc::opacityMicromaps): ray queries and ray tracing
    // pipelines then allow them everywhere.
    bool opacityMicromaps = false;
    // GPU crash dumps (D3D12 DirectX dump files, DeviceDesc::crashDumps): the OS writes one when the
    // device fails; the driver adds its own data at tier 1 (only at a cost) or 2 (also at no cost), at
    // tier 0 the dump holds the runtime's data only.
    bool crashDumps = false;
    u32 crashDumpDriverTier = 0;
    u64 dedicatedVideoMemory = 0;
    std::string adapterName;
};

} // namespace air::rhi
