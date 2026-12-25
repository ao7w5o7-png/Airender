// Who reads the hybrid frame's virtual shadow maps, and what a lookup misses beside them (docs/architecture.md §8.34),
// shared by the marks (VirtualShadowMark.hlsl), the lookups (VirtualShadowLight.hlsl, GrassLight.hlsl) and the tests, so
// that a receiver reads the pages it marked. Not in VirtualShadowPages.hlsli: that is in every kernel.
#ifndef AIR_PT_VIRTUAL_SHADOW_RECEIVERS_HLSLI
#define AIR_PT_VIRTUAL_SHADOW_RECEIVERS_HLSLI

#include "air/renderer/shader/VirtualShadowPages.hlsli"

#ifdef __cplusplus
namespace air::pt::gpu
{
#endif

// VirtualShadowConstants::flags, beside kVsmFlagChanges (1): whose pixels need no pages.
AIR_CONST uint kVsmFlagSkipGrass = 2u;  // the raster grass's: rays find its sun
AIR_CONST uint kVsmFlagSkipOthers = 4u; // all but the raster grass's

AIR_INLINE bool VsmReceives(uint flags, bool grass)
{
    return (flags & (grass ? kVsmFlagSkipGrass : kVsmFlagSkipOthers)) == 0u;
}

// The view depth (metres) whose footprint a receiver reads the maps with. The raster grass takes twice its own: shadows
// on it are soft and broken up by it, and texels twice as wide take a quarter of the pages.
AIR_INLINE float VsmReceiverDepth(float viewDepth, bool grass)
{
    return grass ? 2.0f * viewDepth : viewDepth;
}

// The level read for a receiver without a surface, a ball of `radius` metres `viewDepth` metres before the camera: a
// particle (VirtualShadowBall). Its texels are as wide as four pixels there or a quarter of it: what shades it is soft as
// it is itself, and it is seen among many.
AIR_CONST float kVsmBallPixels = 4.0f;
AIR_CONST float kVsmBallPart = 0.25f;

AIR_INLINE uint VsmBallLevel(VirtualShadowData d, float radius, float viewDepth)
{
    return VsmFootprintLevel(max(kVsmBallPart * radius, kVsmBallPixels * viewDepth * d.anchor.w), d.right.w,
                             d.cameraRight.w, d.levels);
}

// The march through the frame's depth for the casters a lookup misses beside a surface.
struct VsmBand
{
    float reach;     // metres along the sun's direction
    float thickness; // metres a surface of the frame is taken to be deep behind what the camera sees of it
    float rise;      // metres a surface of the frame lies above the receiver's plane at least, to be another
};

AIR_CONST float kVsmBandLowestSun = 0.1f; // the sun's cosine to a surface below which the march grows no longer
AIR_CONST float kVsmBandThickness = 0.1f; // metres
AIR_CONST float kVsmBandPixels = 2.0f;    // or so many pixels' footprints, where they are more
AIR_CONST float kVsmBandGrazing = 0.35f;  // the view's cosine to a surface below which its depth grows no longer
AIR_CONST float kVsmBandRise = 0.25f;     // pixels' footprints

// `distance` from the camera, `cosSun` and `cosView` between the surface's normal and the sun and the eye. The lookup keeps casters off a surface
// by its bias: a texel and a half of the level it searches for blockers and how far the casters' cut and the camera's may
// lie apart (twice this frame's: a page kept from when the camera was farther away was rendered with a coarser cut, and
// one level serves distances within a factor of 2). It also starts a texel and a half off the surface, where a low sun's
// light passes over a step (a roof's tiles) whose shade is long. What the maps saw farther away than that they know
// better: a surface counts as deep as the bias only where that is little, or a tree in front of a wall in the sun,
// hundreds of metres away, would shade it by its outline in the picture.
AIR_INLINE VsmBand VsmLookupBand(VirtualShadowData d, float distance, float cosSun, float cosView, float viewDepth)
{
    float footprint = viewDepth * d.anchor.w;
    uint fine = VsmFootprintLevel(footprint, d.right.w, d.cameraRight.w, d.levels);
    float texels = 1.5f * VsmTexel(d.right.w, max(d.searchLevel, fine));
    float apart = 2.0f * d.casterError * distance;
    VsmBand band;
    // A caster lower than the lookup's start lies up to texels / cosSun away, one the bias passes over texels more than
    // the start is nearer to the sun.
    band.reach = texels * max(1.0f / max(cosSun, kVsmBandLowestSun), 1.0f + cosSun) + apart;
    // Along the view: what lies on the surface is met at the surface's slant.
    band.thickness = (footprint + min(texels + apart, max(kVsmBandThickness, kVsmBandPixels * footprint))) /
                     max(cosView, kVsmBandGrazing);
    band.rise = kVsmBandRise * footprint;
    return band;
}

// Whether what the camera sees `front` metres in front of a point of the march, `height` metres above the receiver's
// plane, stops the sun there. The height keeps the receiver itself out, whose texels' centres lie beside the march; a
// start off the surface did so too, but by a pixel: over a roof's tiles, which are no higher.
AIR_INLINE bool VsmBandStops(VsmBand band, float front, float height)
{
    return height > band.rise && front > 0.0f && front < band.thickness;
}

#ifdef __cplusplus
} // namespace air::pt::gpu
#endif

#endif
