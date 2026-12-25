// The particles drawn as sprites (docs/architecture.md §8.44), shared by C++ and HLSL (see HlslCompat.h). Their passes,
// after the frame was denoised and upscaled, at the output's resolution:
//   Particles.Clear      empties the tiles' lists; the pictures the emitters' materials wear
//   Particles.TileDepth  how far the scene reaches in each tile: what lies behind all of it is left out
//   Particles.Count      only where there may be more than are drawn at once: how many of them the camera sees
//   Particles.Project    the living particles the camera sees, as splats, how many each tile gets and what they cost
//   Particles.Light      which of them are drawn, where they cost too much; the sun, the sky, the scene's lights and
//                        the fog at each
//   Particles.Lists      a stretch of one list for each tile; the tiles that have something to draw
//   Particles.Bin        the splats into their tiles' stretches
//   Particles.Sort       per tile: its splats sorted by where they begin, in chunks; which of the next passes it needs
//   Particles.Soft       the puffs of smoke and the wide soft discs, looked through from the nodes of a grid
//   Particles.Plain      every pixel front to back through the others (ParticleBlend.hlsli) up to the surface it shows,
//   Particles.Rich       with the nodes' smoke between them: tiles with discs and streaks only, and those with
//                        pictures, spray or flames
// A splat goes to tiles of the size that suits it, so that it is in few of them and a pixel looks through few that miss
// it: 16, 64 or 256 pixels on a side; the pixels of a 16-pixel tile take the lists of the three it lies in.
#ifndef AIR_PARTICLES_DRAW_SHARED_H
#define AIR_PARTICLES_DRAW_SHARED_H

#include "air/renderer/shader/HlslCompat.h"
#include "air/renderer/shader/SkyShared.h"

#ifdef __cplusplus
namespace air::particles::gpu
{
using namespace air::hlsl;
using air::gpu::SkyData;
#endif

AIR_CONST uint kSplatTile = 16u;      // pixels: the smallest tiles
AIR_CONST uint kSplatLevels = 3u;     // each level's tiles 4 times as wide as the one before
AIR_CONST uint kSplatSorted = 512u;   // splats a tile sorts at once; more take several rounds,
AIR_CONST uint kSortRounds = 16u;     // at most so many for either kind
AIR_CONST uint kSplatBlock = 4u;      // pixels: a tile's blocks, which know which of its splats touch them,
AIR_CONST uint kSplatBlocks = 4u;     // so many to its side
AIR_CONST float kPuffFrom = 6.0f;     // pixels: a puff of a smaller radius is drawn as a disc (Particles.Light)
AIR_CONST float kDiscFrom = 10.0f;    // pixels: discs of a larger one are looked at from the nodes
AIR_CONST uint kSplatLights = 16u;    // light groups a particle weighs (the brightest at the camera)
AIR_CONST uint kPuffNoise = 64u;      // the folds' noise: texels on a side,
AIR_CONST uint kPuffNoiseMips = 4u;   // and its levels: from the last one on it is all but its mean
AIR_CONST float kFolds = 0.42f;       // periods of it across a puff's radius
AIR_CONST float kFoldReach = 0.0756f; // periods of it: the stretch the folds' rise is taken over,
AIR_CONST float kFoldRise = 0.6f;     // the most of it the texture holds

// A particle as the camera sees it. Its colours are exposed and packed (PackColour).
struct ParticleSplat
{
    float2 centre;   // pixels of the output: its middle
    float front;     // metres along the view: where it begins
    float thickness; // and how far it reaches from there
    float radius;    // pixels, across its axis
    float opacity;   // optical depth through its middle
    uint axis;       // half2: pixels from its middle to the middle of its end (0: round)
    uint turn;       // half: radians about the view; half: the share of its life gone by (Image: which picture of its
                     // flipbook, and how far on to the next)
    uint slot;       // in the pool
    uint emitter;
    uint seed;
    uint glow; // what it gives off whatever its depth: its own light, the fog's in front of it, all light of a look
               // that is not lit through its depth
    // Lit through its depth (Smoke, Image), times its albedo:
    uint sun;        // the sun's irradiance
    uint sunWeights; // half2: the shares of the three exponentials it falls off with inside (PuffSun),
    uint sunRest;    // half; and the third's
    uint up;         // from the upper half of the directions around it,
    uint down;       // from the lower half,
    uint lights;     // from the scene's lights, which lie
    uint lightsFrom; // on the whole this way (PackDirection; its length: how much from one side)
    uint kind; // low byte: kParticle*, how it looks; kSplatBurns; kSplatSpread; high half: half, its detail (the depth
               // of a puff's folds, how much of a drop is drawn out into a strand)
};
AIR_CONST uint kSplatBurns = 0x100u;  // it gives off light of its own: a puff's comes from its heaps
AIR_CONST uint kSplatSpread = 0xE00u; // a random number of its own, by which those that begin in one place are told
AIR_CONST uint kSplatSpreadAt = 9u;   // apart (Particles.Sort): its lowest bit

// What the rays of a slot's particle have found so far, kept from frame to frame. Its colours are in nits and packed
// (PackColour).
struct SplatLight
{
    uint up;     // the mean radiance of the upper half of the directions around it
    uint down;   // and of the lower
    uint lights; // what the scene's lights send the camera through it
    uint state;  // bits 0-7: the share of the sun it sees; 8-15: the frames it has looked for; 16-31: whose it is
};

// The picture an emitter's splats wear (Image).
struct SplatPicture
{
    uint colour;  // Texture2D<float4>, a: opacity; kInvalidIndex: none
    uint surface; // and its normals (xy)
    uint columns; // a flipbook's
    uint rows;
};

// A tile's stretch of the list. (Behind the last one is an entry in whose `count` Particles.Sort counts the words of
// the tiles' chunks.)
struct ParticleTile
{
    uint count;
    uint first;
    uint filled;
    uint depth; // the farthest surface in it (metres along the view, as bits)
};

// The nodes the soft splats (puffs of smoke, wide soft discs) are looked at from, in place of every pixel: on a tile's
// edges and every kNodeStep pixels between them, or wider apart. What the soft splats send to the eye and let through
// is noted behind all of them, and at depths near which something else lies. The notes behind all of them come first,
// kNodes a tile; then those at the depths, kDepthNotes a tile. Every tile has its own room, whatever the others need,
// or some of a frame full of smoke and snow would be coarser than those beside them.
AIR_CONST uint kNodeStep = 2u;
AIR_CONST uint kNodeCells = 8u; // of a tile's side, at most
AIR_CONST uint kNodes = 81u;
AIR_CONST uint kNodeDepths = 10u; // at most
AIR_CONST uint kDepthNotes = 250u;
AIR_CONST uint kNoDepth = 0xFFFFu;

// The cells between the nodes that note the depths, of a tile with so many `cells` to its side: all nodes do where
// there is room for that, or every second one along either side.
AIR_INLINE uint DepthCells(uint cells, uint depths)
{
    return (cells + 1u) * (cells + 1u) * depths <= kDepthNotes ? cells : cells / 2u;
}

// A tile with something to draw, sorted, in the order of `occupied`. Its splats, by where they begin, lie in chunks:
// how many (low half) and how many soft ones among them, which come first (high half); where the next chunk is; the
// splats' numbers; for every block of the tile's pixels a bit per splat: whether it touches it. Where there is no room
// for a chunk, the tile keeps its nearest ones of either kind in a place of its own before all chunks.
struct SortedTile
{
    uint soft;       // the first chunk with soft splats (kNoChunk: none)
    uint fine;       // the first with others
    uint counts;     // how many soft ones (low half) and others it has
    uint cells;      // of its side between nodes
    float first;     // where its soft splats begin
    float last;      // and end
    uint depthCells; // DepthCells
    uint depthCount;
    uint depths[5]; // the depths (kDepthsPerOctave), rising, two to a word, kNoDepth behind the last
};
AIR_CONST uint kNoChunk = 0xFFFFFFFFu;
AIR_CONST uint kChunkHead = 2u;           // words
AIR_CONST uint kSplatsKept = 64u;         // of either kind
AIR_CONST uint kChunkKept = 98u;          // words: a chunk of that many
AIR_CONST float kDepthsPerOctave = 64.0f; // from a 16th of a metre on: a hundredth of the depth each

// ParticleDrawFrame::flags
AIR_CONST uint kDrawHistory = 1u; // the last frame's light of a particle may be kept
AIR_CONST uint kDrawTrace = 2u;   // the scene's surfaces shade the particles (ray tracing)
AIR_CONST uint kDrawFog = 4u;     // fogVolume is there
AIR_CONST uint kDrawKept = 8u;    // the guides are an earlier frame's: they say nothing new about the edges

struct ParticleDrawFrame
{
    float4 position; // the camera's; w = tan(verticalFov / 2)
    float4 forward;  // w = aspect (width / height)
    float4 right;    // w = pixels of the output a metre at a metre's distance covers
    float4 up;
    float4 cameraVelocity; // m/s (w: seconds of the frame)

    uint width; // the output's
    uint height;
    uint depthWidth; // the guides'
    uint depthHeight;

    float2 jitter;  // of the guides' samples, their pixels
    float exposure; // the frame's values are radiance times this
    uint flags;     // kDraw*

    uint tilesX[kSplatLevels]; // per level
    uint tileCount;            // of all of them
    uint tilesY[kSplatLevels];
    uint splatCapacity;
    uint firstTile[kSplatLevels];
    uint listCapacity;

    uint tables; // ByteAddressBuffer: the scene's particles (ParticleFrame) at tablesOffset
    uint tablesOffset;
    uint firstRun;
    uint runCount;

    uint groups;
    uint frame;
    uint tlas;
    uint instances; // StructuredBuffer<InstanceData>

    uint materials;   // StructuredBuffer<MaterialData>
    uint textureSets; // StructuredBuffer<TextureSetData>
    uint skyTable;    // StructuredBuffer<float>
    uint lightCount;  // of the LightGroup entries behind this frame

    uint fogSlices; // the fog's froxels (slots::kFogVolume): their slices, and where they lie
    float fogNear;
    float fogRatio;
    float fogFar;

    float2 fogScale; // from the output's pixels to its texture coordinates
    float groundAlbedo;
    uint lightBudget; // splats that may trace rays in a frame

    uint view;  // 0 the particles; 1 how many a pixel goes through; 2 the tiles
    uint shade; // the particles' own shadows (ParticleView::shade)
    uint sortedCapacity;
    uint costShift; // of CrowdCosts

    float edgeSamples; // so many samples `edges` keep in mind
    float shadeShare;  // ParticleView::shadeShare
    uint sunShadows;   // ByteAddressBuffer: the sun's shadow maps (slots::kSunShadowData); kInvalidIndex: none
    uint sunShadowOffset;

    uint clouds; // ByteAddressBuffer: the clouds with their maps (slots::kCloudData); kInvalidIndex: none
    uint cloudOffset;
    float entryBudget; // entries of the smallest tiles for all splats (ParticleCrowd.hlsli: MostCost)
    float faintBudget; // and for those of the faint ones, on top of what they cost (FaintShare)

    SkyData sky;
};

// Behind the frame: a bit per emitter, set for those that are thinned out where there are more particles than are drawn
// at once. Behind these its lights.
AIR_CONST uint kCrowdWords = 32u;

struct ParticleDrawConstants
{
    uint frameData; // ByteAddressBuffer: the ParticleDrawFrame, what lies behind it
    uint mip;       // Noise: of the volume. Project: 1 where it only counts those the camera sees (SeenShare)
    uint states;    // StructuredBuffer<ParticleState>
    uint splats;    // RWStructuredBuffer<ParticleSplat> (StructuredBuffer from Bin on)
    uint tiles;     // RWStructuredBuffer<ParticleTile>
    uint list;      // RWStructuredBuffer<uint> (StructuredBuffer in Sort)
    uint occupied; // RWStructuredBuffer<uint>: the smallest tiles with something to draw (StructuredBuffer after Lists)
    uint counters; // RWByteAddressBuffer: kCounter*, and the indirect dispatches' sizes (ByteAddressBuffer after Lists)
    uint pictures; // RWStructuredBuffer<SplatPicture> per emitter (StructuredBuffer after Clear)
    uint viewDepth;   // Texture2D<float>
    uint output;      // RWTexture2D<float4> (Texture2D in Light)
    uint noise;       // Texture3D<float4> (RWTexture3D in Noise): the flames',
    uint folds;       // and the puffs'
    uint light;       // RWStructuredBuffer<SplatLight>, one per slot
    uint fogVolume;   // Texture3D<float4>
    uint sorted;      // RWStructuredBuffer<uint>: the tiles' chunks (StructuredBuffer after Sort)
    uint sortedTiles; // RWStructuredBuffer<SortedTile> (likewise)
    uint notes;       // RWStructuredBuffer<uint2>, half4: the light the soft splats send from in front of a depth and
                      // the share of that behind it they let through (StructuredBuffer in Plain and Rich)
    uint stages;      // RWByteAddressBuffer: kStage* (ByteAddressBuffer after Sort)
    uint motion;      // Texture2D<float2>: slots::kMotionVectors (kInvalidIndex: nothing moved)
    uint edges; // RWTexture2D<float2>: of a pixel at an edge how much the nearer surface fills, 1 to 255 (0: it is
                // at none), and from how many samples that is known
    uint edgesBefore; // Texture2D<float2>: the last frame's (kInvalidIndex: there are none)
};

// The passes that look through the sorted tiles, each through those that need it: per stage the size of its indirect
// dispatch and the number of its tiles, then per stage their places in `occupied`.
AIR_CONST uint kStageSoft = 0u;
AIR_CONST uint kStagePlain = 1u;
AIR_CONST uint kStageRich = 2u;
AIR_CONST uint kStages = 3u;
AIR_CONST uint kStageWords = 4u;

// The counters' words.
AIR_CONST uint kCounterSplats = 0u;    // splats projected
AIR_CONST uint kCounterListed = 1u;    // entries of the tiles' lists
AIR_CONST uint kCounterFaint = 2u;     // the smallest tiles the faint ones touch, in units of 1 << costShift
AIR_CONST uint kCounterTiles = 3u;     // the tiles drawn
AIR_CONST uint kCounterSplatArgs = 4u; // three words: a group per 64 splats
AIR_CONST uint kCounterSeen = 7u;      // where there may be too many: the crowds' particles the camera sees (SeenShare)
AIR_CONST uint kCounterTileArgs = 8u;  // three words: a group per tile, kParticleGroupsWide a row
AIR_CONST uint kCounterOthers = 11u;   // and those of the other emitters, which are all drawn
AIR_CONST uint kCounterCosts = 12u;    // CrowdCosts
AIR_CONST uint kCounterWords = 48u;

#ifdef __cplusplus
static_assert(sizeof(ParticleSplat) == 80);
static_assert(sizeof(ParticleTile) == 16);
static_assert(sizeof(SplatLight) == 16);
static_assert(sizeof(SplatPicture) == 16);
static_assert(sizeof(SortedTile) == 52);
static_assert(kNodeCells * kNodeStep == kSplatTile && kNodes == (kNodeCells + 1) * (kNodeCells + 1));
static_assert((kNodeCells / 2 + 1) * (kNodeCells / 2 + 1) * kNodeDepths <= kDepthNotes && kNodeDepths <= 10);
static_assert(kSplatBlocks * kSplatBlock == kSplatTile);
static_assert(kChunkKept == kChunkHead + kSplatsKept + kSplatBlocks * kSplatBlocks * kSplatsKept / 32);
static_assert(sizeof(ParticleDrawConstants) <= 128, "push constants are limited to 128 bytes");
} // namespace air::particles::gpu
#endif

#endif
