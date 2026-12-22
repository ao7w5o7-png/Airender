#pragma once

// Cards that stand in for a plant's fine geometry at a distance (docs/architecture.md §8.42): over the triangles of a
// twig's template (or of a whole plant), a tree of oriented boxes, split until a box is no larger than the error the
// level of detail allows; in each leaf box three cards, one across each of its axes through its centre (a box flat
// along an axis keeps only the card across it). A card is a quad of two triangles whose opacity micromap
// (gpu::OpacityMicroTriangleIndex's curve) is opaque where the box's geometry covers the card seen along its normal, so
// that traversal takes the card where the geometry is and passes through it elsewhere, without an any-hit shader.
//
// A triangle of the geometry counts on a card in proportion to how much it faces it: with weight |n.a| (n its normal, a
// the card's axis) over the sum of n.a^2 of its box's cards, at most 1. A ray through a box crosses on average one of
// its three cards (each card k a share |d.a_k| A_k / P(d) of the parallel rays d over the box's outline P, the shares
// summing to 1), so a triangle at full weight on all three would count Sum |d.a_k| times, half as much again on average
// over directions; at these weights a triangle counts |n.a_k| |d.a_k| summed, on average over directions what it hides
// itself (half its area), and exactly so when it faces a card.
//
// What a hit there shows is not the card's: each fragment of a card triangle (4^(level - fragmentLevel)
// micro-triangles) that covers any geometry holds two records (gpu::PlantCardRecord), what is nearest the card's front
// side and nearest its back side under the fragment: the shading normal in the card's frame, the texture coordinates
// and the material. Records are sparse: a triangle's fragment mask says which fragments have them, and a fragment's
// pair lies at its triangle's first plus the number of fragments before it in the mask.
//
// A leaf box with few triangles keeps them (keptTriangles): its cards' micromaps and records would cost more than its
// triangles.

#include "air/core/Types.h"
#include "air/renderer/shader/ForestShared.h"
#include "air/renderer/shader/HlslCompat.h"

#include <functional>
#include <span>
#include <vector>

namespace air::renderer
{

struct PlantCardSettings
{
    float boxSize = 0.4f;   // a leaf box's largest extent, at most (metres in the source's space)
    u32 level = 5;          // of the micromaps: 4^level micro-triangles a card triangle (at most 8)
    u32 fragmentLevel = 3;  // 4^fragmentLevel fragments a card triangle, a record pair each (at most level, and 6)
    u32 keepTriangles = 23; // a leaf box of at most this many triangles keeps them
    float flatCards = 0.1f; // a box's card of less than this share of its largest card's area is left out
};

// Geometry to make cards of: triangles with smooth normals, texture coordinates and a material each (small numbers;
// empty: all 0).
struct PlantCardSource
{
    std::span<const hlsl::float3> positions;
    std::span<const hlsl::float3> normals;
    std::span<const hlsl::float2> uvs;
    std::span<const u32> indices;
    std::span<const u8> materials; // per triangle
};

struct PlantCards
{
    // The card triangles' corners (three each, a card's two: c0 c1 c2 and c0 c2 c3, c0 - c1 along the card's u and
    // c0 - c3 along its v), and their frame's normal (u x v).
    std::vector<hlsl::float3> positions;
    // Per card triangle: its micromap's and its fragments' levels; its micromap's states, a bit per micro-triangle (1:
    // opaque) in curve order, (4^level + 31) / 32 words from opacityOffsets; its fragment mask, (4^fragmentLevel + 31)
    // / 32 words from maskOffsets; its first record pair.
    std::vector<u8> levels;
    std::vector<u8> fragmentLevels;
    std::vector<u32> opacityOffsets;
    std::vector<u32> opacity;
    std::vector<u32> maskOffsets;
    std::vector<u32> masks;
    std::vector<u32> recordBase;
    std::vector<gpu::PlantCardRecord> records; // pairs: front, back
    // The source's triangles kept as they are.
    std::vector<u32> keptTriangles;
    u32 boxes = 0; // leaf boxes with cards

    u32 Triangles() const { return u32(positions.size() / 3); }
    bool Opaque(u32 triangle, u32 microTriangle) const
    {
        return ((opacity[opacityOffsets[triangle] + microTriangle / 32u] >> (microTriangle % 32u)) & 1u) != 0u;
    }
};

PlantCards MakePlantCards(const PlantCardSource& source, const PlantCardSettings& settings = {});

// A triangle: its corners, their smooth normals and texture coordinates, its material.
using PlantTriangleSink = std::function<void(const hlsl::float3* positions, const hlsl::float3* normals,
                                             const hlsl::float2* uvs, u32 material)>;

// How a plant's stand-in cards lie in its box: across its three axes, or upright through its vertical axis, 60 degrees
// apart (no card across the vertical: seen from the side, as distant plants are, one lying across the middle of the
// crown shaded the upright ones below it in a band).
enum class PlantBoundsCards : u8
{
    Axes,
    Upright,
};

// Three cards through the centre of a box (lo, hi), of every triangle that `forEachTriangle` hands its sink (a whole
// plant's, never all in memory at once): a plant's stand-in at a distance.
PlantCards MakePlantBoundsCards(hlsl::float3 lo, hlsl::float3 hi, const PlantCardSettings& settings,
                                const std::function<void(const PlantTriangleSink&)>& forEachTriangle,
                                PlantBoundsCards layout = PlantBoundsCards::Axes);

// Appends `from`'s card triangles (and their records) to `to`: the first of them is then `to`'s triangle Triangles()
// before. Kept triangles are the caller's.
void AppendPlantCards(PlantCards& to, const PlantCards& from);

// The table the GPU reads (gpu::PlantCardLookup).
std::vector<u32> PlantCardTableWords(const PlantCards& cards);

} // namespace air::renderer
