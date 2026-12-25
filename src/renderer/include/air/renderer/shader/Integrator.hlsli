// Unidirectional path tracer with next event estimation and multiple importance sampling.
// Shared by the GPU ray generation shader and the CPU reference renderer (ReferenceRenderer.cpp),
// so the two produce the same estimator and can be compared image to image.
//
// The including code defines, before including this file:
//   HitInfo       TraceClosest(float3 origin, float3 direction, uint bounce)
//   bool          TraceVisible(float3 origin, float3 direction, float tMax)
//   float         SunVisibility(float3 origin, float3 direction, float3 normal, uint bounce)
//                                                     the part of the sun's disc a surface vertex sees (a
//                                                     shadow ray; or the shadow maps of a rasterized first
//                                                     surface, PathTracerKernel.hlsli)
//   bool          WavesHideSun(float3 origin, float3 direction)
//                                                     whether a wave hides the sun from a point on the water, where
//                                                     no other ray here finds the sea (OceanField.hlsli)
//   InstanceData  LoadInstance(uint instance)
//   uint          LoadInstanceLight(uint instance)   first light-list entry, kInvalidIndex if none
//   void          LoadTriangle(InstanceData instance, uint primitive, out Vertex v0, out Vertex v1, out Vertex v2,
//                              out uint material)   a hit's triangle (HitInfo::primitive, ClusterHitPrimitive)
//                                                   and its material: a mesh's or a clustered mesh's
//   void          LoadHitTriangle(InstanceData instance, HitInfo hit, float3 direction, out Vertex v0, out Vertex v1,
//                                 out Vertex v2, out uint material, out float2 barycentrics)
//                                                   LoadTriangle for the hit of a ray along `direction`, and the
//                                                   barycentrics in it (a hit on the sea's fields has neither)
//   MaterialData  LoadMaterial(uint material)
//   TextureSetData LoadTextureSet(uint table, uint set)  a material's textures (IntegratorParams::textureSets)
//   float4        MaterialTextureSample(uint texture, float2 uv)  one of them, bilinear, repeating
//   LightTriangle LoadLight(uint light)
//   LightTreeNode LoadLightNode(uint node)
//   float         BsdfLutLoad(uint index)
//   float3        SkyTableLoad(uint texel)            the sky radiance table (SkyLookup.hlsli)
//   float4        AerialInscatterSample(SkyData sky, float3 uvw), AerialTransmittanceSample(...),
//                 AerialMultipleSample(...)          the aerial perspective tables (SkyLookup.hlsli; defining
//                                                     AIR_SKY_AERIAL_PARTS before it is included)
//   FogMedium     LoadFogMedium(uint table, uint index)  the fog's media (FogShared.h, IntegratorParams::fogTable)
//   float         FogGridSample(FogMedium m, float3 uvw) a gas's density over its box (FogLookup.hlsli)
//   float         CloudBaseSample(CloudData c, float3 uvw), CloudDetailSample(...),
//   float         CloudMajorantLoad(CloudData c, uint cell)   the clouds (CloudLookup.hlsli)
//   float         CloudShadowSample(CloudData c, float2 uv), float4 CloudSkySample(CloudData c, float2 uv)
//                                                     the real-time clouds' maps (CloudMaps.hlsli)
//   float         ParticleSunTransmittance(uint shade, float3 p)  the sun's light the scene's particles let through to
//                                                     p (IntegratorParams::particleShade; AIR_PT_PARTICLE_SHADE)
//   VolumeData    LoadVolume(uint table, uint index)  the scene's volumes (IntegratorParams::volumeTable)
//   float         VolumeDensitySample(VolumeData v, float3 uvw), VolumeMajorantLoad(VolumeData v, uint cell)
//                                                     a volume's voxels (VolumeLookup.hlsli)
// and, compiled with AIR_PT_VOLUME_SHADOWS (the real-time volumes' kernels, VolumeMarchShared.h):
//   float         VolumeSunShadow(float3 p), VolumeGroupShadow(uint group, float3 p, float3 lightPoint)
//                                                     what the volumes let through of the sun's / a light
//                                                     group's light at p (their moment shadow maps; from
//                                                     lightPoint on the group's emitter)
// and, compiled with AIR_PT_PROBE (their probes' kernel):
//   bool          VolumeExplicitGroup(uint group)     the ray march lights the volumes with this group
// HitInfo, CameraData and the kFlag* constants come from RaytracerShared.h.
//
// Estimator: emitted radiance is gathered at path vertices 1 .. maxBounces + 1 (vertex 1 is the
// first hit). Every vertex below the limit samples one emissive triangle and the BSDF; both
// strategies are weighted with the power heuristic. The first lightTreeBounces vertices choose the
// triangle with the light tree (power, distance and orientation as seen from the vertex: far fewer
// wasted samples among many lights, but a walk of ~log2(lights) dependent loads); deeper vertices,
// whose light reaches the image after a bounce, choose by power alone in O(1). The sky (a table, or
// uniform) is only reached by BSDF sampling; the sun's disc is a light of its own, sampled at every
// vertex and weighed against BSDF samples that reach it, like the triangles. Russian roulette
// starts after the third bounce and is unbiased.
// Rays that leave the geometry cross the clouds (CloudLookup.hlsli) on their way to the sky: a random
// walk through them gathers the light they scatter (EscapeRadiance), and the sun's light reaching a
// surface is dimmed by their transmittance. A ray that meets a surface meets them first only where it
// reaches above their base (a camera above it, mountains reaching into the layer). A walk through
// them ignores the surfaces: light it scatters around a mountain within a cloud passes through it.
// Volumes among the surfaces (VolumeLookup.hlsli: smoke, clouds from files) are crossed by every
// ray: delta tracking may stop a ray inside one, where the path scatters (Henyey-Greenstein) with
// next event estimation of the lights and the sun weighed against phase sampling, like at a surface;
// NEE from surfaces and from inside them multiplies the light by their transmittance (ratio
// tracking). Volumes may overlap: each is tracked on its own, the nearest collision wins (the first
// collision in a sum of media is the nearest of each medium's first collision, and the medium it is
// in is the one that scattered), and transmittances multiply. Scattering events are path vertices
// too, but they do not count as bounces: a path takes up to volumeEvents of them on top of its
// maxBounces surfaces (a walk through a bright medium needs hundreds), and Russian roulette only ends
// a walk once its throughput is low, as in the clouds. Compiled only with AIR_PT_VOLUME
// (PathTracerVolume.hlsl, the CPU reference); ReSTIR stays off while the scene has volumes
// (RaytracerPlan.cpp).
// The air (aerial perspective, SkyLookup.hlsli) dims and adds to what a camera ray sees on its
// surface (AddAerialPerspective, applied by the caller) and what any ray sees on the clouds; the sky
// table includes it already. Segments between surfaces of the scene, metres to hundreds of metres
// long, are taken as clear.
// With kFlagReSTIR the direct light from emissive triangles at the first surface is left out
// entirely: ReSTIR DI (ReSTIRDI.hlsli) estimates it.
// Water (AIR_PT_WATER: PathTracerWater.hlsl, PathTracerGiWater.hlsl, the CPU reference; Water.hlsli,
// WaterTransport.hlsli; docs/architecture.md §8.37): a water surface is a rough dielectric interface over a medium
// that absorbs and scatters. The path keeps the water it is in (`medium`: the camera's from
// IntegratorParams::waterCamera, then that of each surface it passes into); segments in water are dimmed or end in
// a scattering event (a vertex, counted like the volumes' events), and vertices in water take the light through
// WaterTransport.hlsli's straight lines. Pixels whose first vertex is water, and all of them while the camera is in
// water, are the path's alone (PathSample::water): ReSTIR and an external GI leave them. With kFlagWaterSplit the
// camera's water surface sends the path on through it and leaves its reflection to a second path
// (PathSample::branch, TracePathFrom), which takes the Fresnel noise of choosing one away.
#ifndef AIR_PT_INTEGRATOR_HLSLI
#define AIR_PT_INTEGRATOR_HLSLI

#include "air/renderer/shader/Bsdf.hlsli"
#include "air/renderer/shader/Camera.hlsli"
#include "air/renderer/shader/Sampling.hlsli"
#include "air/renderer/shader/CloudLookup.hlsli"
#include "air/renderer/shader/CloudMaps.hlsli"
#include "air/renderer/shader/OceanFacets.hlsli"
#include "air/renderer/shader/Ripples.hlsli"
#include "air/renderer/shader/SkyLookup.hlsli"
#include "air/renderer/shader/TerrainShared.h"
#include "air/renderer/shader/VolumeLookup.hlsli"
#include "air/renderer/shader/Flow.hlsli"
#include "air/renderer/shader/PlantCards.hlsli"

// ReSTIR GI's candidate recording (kFlagReSTIRGI) is compiled only where it is used (PathTracerGi.hlsl):
// its state halves the speed of the plain kernel through register pressure.
#ifndef AIR_PT_RESTIR_GI
#define AIR_PT_RESTIR_GI 0
#endif
// The scene's volume likewise (PathTracerVolume.hlsl): tracking it, even past a volume that is not
// there, costs the plain kernel about 5%.
#ifndef AIR_PT_VOLUME
#define AIR_PT_VOLUME 0
#endif
// The real-time volumes (PathTracerVolumeShadows.hlsl, docs/architecture.md §8.13): the volumes are
// not tracked, a ray march renders them over the surfaces (VolumeMarch.hlsli), and the light reaching
// a surface through them comes from their moment shadow maps.
#ifndef AIR_PT_VOLUME_SHADOWS
#define AIR_PT_VOLUME_SHADOWS 0
#endif
// The shadows the scene's particles cast on the sun's light (PathTracerParticles.hlsl, docs/architecture.md §8.44)
// likewise: asking for them, even where there are none, costs the plain kernel 7% and the water's 6%. The kernels for
// volumes have them too, water's for whole paths (PathTracerWater.hlsl), and the hybrid frame's passes but for water.
// The others' text is the one without particles, to the last parameter and variable: a parameter nobody read and a
// factor that was always 1 gave their programs another order, and what the driver made of the sea's took 15% longer.
#ifndef AIR_PT_PARTICLE_SHADE
#define AIR_PT_PARTICLE_SHADE (AIR_PT_VOLUME || AIR_PT_VOLUME_SHADOWS)
#endif
// Their probes (VolumeProbes.hlsl, with AIR_PT_VOLUME): paths with kFlagProbe gather the light that
// arrives at a point in a volume through the volumes, except what the march adds itself: the sunlight
// and the light of its light groups that reach the point without scattering on the way.
#ifndef AIR_PT_PROBE
#define AIR_PT_PROBE 0
#endif
// Subsurface scattering (Subsurface.hlsli, the AIR_PT_LAYERED kernels): without it a material with a
// subsurface radius is the plain dielectric its light leaves as if where it entered.
#ifndef AIR_PT_SUBSURFACE
#define AIR_PT_SUBSURFACE 0
#endif
// Water (Water.hlsli): compiled only into the kernels of scenes with water. Elsewhere a water material is the
// dielectric its MaterialData describes (its body colour under a glossy reflection).
#ifndef AIR_PT_WATER
#define AIR_PT_WATER 0
#endif

#include "air/renderer/shader/FogLookup.hlsli"

struct IntegratorParams
{
    SkyData sky;      // the sky's radiance (a table or uniform) and the sun's disc
    CloudData clouds; // enabled == 0: none
    uint volumeCount; // the scene's volumes, read with LoadVolume(volumeTable, i)
    uint volumeTable; // bindless StructuredBuffer<VolumeData> on the GPU
    // The fog's media (docs/architecture.md §8.38), read with LoadFogMedium(fogTable, i), tracked by the AIR_PT_VOLUME
    // kernels (0 where the froxels light it in real time); their noise moved by fogDrift (metres). fogSunLayer: the
    // kernels that do not track it dim the sun's light by the share of it the layer (the table's first medium) lets
    // through, and light the rays that leave the scene through it as the froxels light it (FogEscape).
    uint fogCount;
    uint fogTable;
    uint fogSunLayer;
    float3 fogDrift;
    uint textureSets; // the materials' textures: bindless StructuredBuffer<TextureSetData> on the GPU
#if AIR_PT_PARTICLE_SHADE
    uint particleShade; // the shadows the scene's particles cast on the sun's light; kInvalidIndex: none
#endif
    uint coatFrameSeed; // shared by every evaluation of a coat's random walk within this frame
    uint coatModel;   // kCoat*: how coated materials evaluate their coat's inner part
    uint subsurfaceModel; // kSubsurface*: how the light beneath subsurface materials finds where it leaves
    uint lightCount;
    uint maxBounces;
    uint flags;            // kFlagFurnace, kFlagNoNee
    uint lightTreeBounces; // vertices 0 .. lightTreeBounces - 1 choose lights with the light tree
    uint cloudEvents;      // scattering events a walk through the clouds may take
    uint volumeEvents;     // scattering events a path may take in the volume, besides its bounces
    bool sunAlone;         // kFlagExternalGi: the first surface leaves the sun to its next event estimation (FrameData)
    // Path regularization (Kaplanyan and Dachsbacher 2013), 0: none. A vertex after the first is at least this
    // share of the roughest vertex before it as rough (Regularize).
    float regularization;
    // kFlagTextureFilter: the camera rays' angle per pixel (radians), for the first surface's footprint; 0: the
    // textures at level 0.
    float pixelSpread;
    // The share of the sea's slope variance under a footprint that its GGX lobe takes as alpha^2 (raytracing.seaLobe).
    float seaLobe;
    // The ripples of rippled materials (Ripples.hlsli; FrameData's): the wind's heading (where it blows to, over x and
    // z), the waves' clock (seconds), the wind's speed (m/s: RippleStrength, RippleSwellStrength), how far it has blown
    // (metres, within kRippleDriftWrap: the gusts' patches drift by shares of it), its gustiness (how much of the water
    // its lulls leave calm, RipplePatch) and a scale of them all (raytracing.ripples; 0: still water).
    float2 rippleHeading;
    float rippleTime;
    float rippleWind;
    float2 rippleDrift;
    float rippleGusts;
    float rippleScale;
#if AIR_PT_WATER
    uint waterCamera; // the water the camera is in (its material), kInvalidIndex: the air
    // After a scattering event in water a path goes on with probability min(1, this times its throughput's largest
    // component) (Russian roulette: unbiased; lower ends the long walks of deep water sooner, noisier).
    float waterRoulette;
    // Metres; 0: none. Where the camera's ray met a water surface farther than this, the light the water sends back up
    // to it is the body's term (WaterBodyLight) instead of the paths through the water (biased, cheap).
    float waterBody;
#endif
    uint waterMirror; // kWaterMirror*: the camera's water surfaces shown without a random choice
    // The sun's light at a ray's hit (HitDirectLight, WaterSun) from its disc's centre, not from a random point of
    // it: for light that no denoiser smooths.
    bool sunCentre;
};

#if AIR_PT_WATER
// No valid MIS density is negative. The deterministic ray uses the negative
// range to carry its angular width without expanding the branch buffer.
// The original sentinel decodes to a sharp mirror in either tracing path.
AIR_CONST float kOceanMirrorBranch = -1.0f;
#endif

// In place of a direction's pdf where it went on through a thin leaf (SampleLeafBehind), for what it finds there: the
// lamps are looked for on a leaf's lit side alone, so theirs counts whole; the sun's light through the leaf is taken
// whole where the vertex looks for the sun, so its disc does not count then.
AIR_CONST float kPdfLeaf = -1.0f;
AIR_CONST float kPdfLeafSunTaken = -2.0f;

#ifndef AIR_PT_GRASS
#define AIR_PT_GRASS 0 // the camera ray's first hit may show the raster grass (GrassSurface.hlsli)
#endif
#if AIR_PT_GRASS
AIR_CONST uint kSurfaceGrassLeaf = 1u;   // Surface::grass: a blade or a plant
AIR_CONST uint kSurfaceGrassGround = 2u; // the ground under them
#endif

// Path regularization: light that only a narrow lobe leads to after a rough bounce (the low sun mirrored by
// water onto a wall, seen again in the water; a glossy floor's caustic) reaches a path as a rare spike that
// no sample count or denoiser smooths. Making the narrow lobe at least as rough as the path before it spreads
// that light over directions a path finds. Biased (such caustics blur), but the energy stays: the GGX lobes
// keep their multiple-scattering compensation at any roughness.
void Regularize(AIR_INOUT(BsdfMaterial) m, float roughness)
{
    m.roughness = max(m.roughness, roughness);
    m.coatRoughness = max(m.coatRoughness, roughness);
    m.flakeRoughness = max(m.flakeRoughness, roughness);
}

struct Surface
{
    float3 position;
    float3 geometricNormal; // unit, facing the incoming ray
    float3 shadingNormal;   // unit, same side as geometricNormal
    float3 emission;        // radiance towards the incoming ray (0 when hit from the back)
    uint lightIndex;        // this triangle in the light list; kInvalidIndex when it does not emit
    BsdfMaterial material;
    // A thin leaf's or grass blade's share of the light that passes through it from behind, diffusely, in its base
    // colour (MaterialData::translucency; the lamps' is left out).
    float translucency;
    // A water surface's index of refraction (MaterialData::waterIor; the interface's roughness is material.roughness),
    // 0 elsewhere. Its pixel is the water kernel's: the hybrid frame leaves its light to it (HybridSurfaces.hlsli).
    float waterIor;
#if AIR_PT_THIN_GLASS
    float paneShare;
#endif
#if AIR_PT_GRASS
    uint grass; // kSurfaceGrass*: what of the raster grass a pixel's first surface shows (GrassSurface.hlsli); 0: none
#endif
    // A plain water's surface the camera sees that the frame shows as a mirror (kWaterMirrorPlain).
    bool plainWater;
    // The sea's facet weight (OceanFacetWeight, docs/architecture.md §8.36): the share in which the ray sees the facet
    // it met, by which a path multiplies its throughput there (0: none, the path ends); 1 elsewhere.
    float seaWeight;
#if AIR_PT_SUBSURFACE
    // Subsurface scattering (MaterialData::subsurfaceRadius > 0): `material` is then its specular
    // lobes alone, the light beneath has this colour (baseColor), radius and anisotropy.
    bool subsurface;
    float3 subsurfaceColor;
    float3 subsurfaceRadius;
    float subsurfaceAnisotropy;
    bool frontFace; // the ray met the side its triangle winds towards (the outside of a closed mesh)
#endif
#if AIR_PT_WATER
    // A water surface (waterIor > 0): its material (the water behind it; kInvalidIndex: not water), whether the ray
    // came from the air, and the foam.
    uint water;
    bool waterFront;
    float waterFoam;
    float3 waterFoamColor;
    float mirrorVariance; // unresolved ocean slope variance, both axes
#endif
};

// The indirect light of a path, as ReSTIR GI (ReSTIRGI.hlsli) resamples it: the part of the path
// beyond its second vertex x2 (the hit of the first surface's BSDF ray). From x2 it goes on in
// `direction`, either to the light NEE chose there (strategy 0) or along x2's BSDF sample
// (strategy 1). The radiance arriving at x2 along it is radianceMis (emission at the end of that
// segment, weighted against the other technique by the power heuristic, whose pdfs depend on the
// direction x2 is seen from) plus radianceFixed (everything further). One of the two candidates is
// chosen by RIS; `weight` is its unbiased contribution weight W in area measure at x2 times solid
// angle at x2.
struct GiPath
{
    bool valid;
    uint instance; // x2
    uint primitive;
    float2 barycentrics;
    float3 direction;
    uint strategy;
    float3 radianceMis;
    float3 radianceFixed;
    float lightPdf; // solid angle pdf of NEE at x2 choosing the light at the end of `direction`; 0: none
    float weight;
};

struct PathSample
{
    float3 radiance;
    float3 directRadiance; // part of `radiance` from paths with at most one bounce
    // First hit, for denoiser guides and debug views.
    bool hit;
    float hitDistance;
    float3 position;
    float3 normal;
    BsdfMaterial material;
    float3 diffuseAlbedo;
    float3 specularAlbedo;
    // The first hit's emission towards the camera (slots::kEmission), and the sky the first surface's
    // BSDF sample reached, times its throughput: part of directRadiance, but an external GI's light
    // (kDebugExternalGi).
    float3 emission;
    float3 skyRadiance;
    uint bounces; // surfaces the path scattered at
    // The first hit as TraceClosest reported it (instance kInvalidIndex: none), for ReSTIR.
    uint instance;
    uint primitive;
    float2 barycentrics;
    GiPath gi; // with kFlagRecordGi
    // With kFlagSignals, for denoisers: the indirect light the first vertex reflects, split by the lobe
    // that reflects it (its own emission, its direct light and the sky a miss sees are in neither), and
    // how far its reflected ray went (0: none).
    float3 diffuseRadiance;
    float3 specularRadiance;
    float reflectionDistance;
    // kDebugExternalGi's light split by the first vertex's lobe that reflects it, before the air in front
    // (kDebugGiIrradiance, kDebugGiSpecular). Without ReSTIR GI.
    float3 giDiffuse;
    float3 giSpecular;
#if AIR_PT_WATER
    // The first vertex was a water surface, or the camera is in water: the path gathered all of the pixel's light
    // itself (ReSTIR and an external GI leave the pixel alone). waterTransmittance: what the water let through from
    // the camera, or from that surface, to the next vertex (kDebugWaterTransmittance).
    bool water;
    float surfaceFoam; // the camera's water surface, for the one-sample sea resolve
    bool mirrored;     // that surface is shown without a random choice (IntegratorParams::waterMirror)
    float3 waterTransmittance;
    // Behind a water surface first (kFlagWaterSplit, the path went through it): the surface the path met there, for
    // the guides: its shading normal, roughness, albedos, the share of its light that reaches the camera (the
    // interface's transmission and the water's transmittance) and how far it lies behind the water's surface.
    bool through;
    float throughShare; // of the camera's view through the water's surface and the water (Fresnel, transmittance)
    float3 throughNormal;
    float throughRoughness;
    float3 throughDiffuseAlbedo;
    float3 throughSpecularAlbedo;
    float3 throughWeight;
    float throughDistance;
    // kFlagWaterSplit: the reflection the first water surface left to a second path, TracePathFrom(branchOrigin,
    // branchDirection, ...), whose light counts times branchWeight (branchWeight 0: none).
    float3 branchOrigin;
    float3 branchDirection;
    float3 branchWeight;
    float branchPdf;    // for MIS at its first vertex, or kOceanMirrorBranch minus reflected angular width
    // Of a mirror ray's surface (kWaterMirrorCache): what the pixel shows of the light that falls on it from the sky
    // and its surroundings, which Water.Mirror adds.
    float3 branchDiffuse;
    float3 branchVertex; // the surface's point (the light tree's view of it); a mirror ray's: the surface's normal
    bool branchTree;     // the vertex chose its lights with the light tree
    uint branchMedium;   // the water it starts in
    // kFlagWaterRefract: the camera's path ended at its first vertex in the water, which Water.Refract shades
    // (WaterShared.h's WaterRefraction): the throughput there (0: none), the ray that reached it, and the point of the
    // medium where it scattered or the surface it hit (refractScatters: the former); refractFirst: the camera is in
    // the water and that vertex is its first (else the second, behind the water surface the path went through).
    float3 refractWeight;
    float3 refractDirection;
    float3 refractPosition;
    bool refractScatters;
    HitInfo refractHit;
    uint refractMedium;
    float refractRoughness; // the regularization the path gave x2 (pathRoughness)
    bool refractFirst;
#endif
};

float3 TransformRow3(float4 r0, float4 r1, float4 r2, float3 p, float w)
{
    float4 h = float4(p, w);
    return float3(dot(r0, h), dot(r1, h), dot(r2, h));
}

// Offsets a ray origin off the surface along the normal of the side it leaves from, past what a float's error at p
// may reach: 1e-5 of its largest coordinate (80 - 170 units in its last place) and 0.1 mm. It grows with the distance
// from the GPU's origin, which the render origin keeps near the camera (docs/architecture.md §8.29): 1e-4 of it lit
// crevices 3 cm deep 300 m out, and changed their light where the origin moved.
float3 OffsetRayOrigin(float3 p, float3 n)
{
    float scale = 1e-4f + 1e-5f * MaxComponent(abs(p));
    return p + n * scale;
}


// --- Lights --------------------------------------------------------------------------------------

// Chooses a light with its `probability` in O(1) from the alias table in the light list: one load
// when the drawn entry is kept, two when it defers to its alias. uAlias must be independent of
// uSelect (using the fraction of uSelect * count would quantize the choice for large lists).
LightTriangle SampleLight(float uSelect, float uAlias, uint count)
{
    uint i = min(uint(uSelect * float(count)), count - 1u);
    LightTriangle light = LoadLight(i);
    if (uAlias >= light.aliasThreshold)
    {
        light = LoadLight(light.alias);
    }
    return light;
}

// The light-list index SampleLight(uSelect, uAlias, count) chooses.
uint SampleLightIndex(float uSelect, float uAlias, uint count)
{
    uint i = min(uint(uSelect * float(count)), count - 1u);
    LightTriangle light = LoadLight(i);
    return uAlias >= light.aliasThreshold ? light.alias : i;
}

// Solid angle pdf of NEE choosing, with probability `pmf`, a light of `area` and the point on it at
// distance `dist`, seen under cosLight.
float LightPdf(float pmf, float area, float dist, float cosLight)
{
    return cosLight > 0.0f ? pmf * dist * dist / (area * cosLight) : 0.0f;
}

// --- Light tree ----------------------------------------------------------------------------------

float SafeSqrt(float v)
{
    return sqrt(max(v, 0.0f));
}

// cos(a - b) with the angle difference clamped at 0, from the sines and cosines of a and b.
float CosSubClamped(float sinA, float cosA, float sinB, float cosB)
{
    return cosA > cosB ? 1.0f : cosA * cosB + sinA * sinB;
}

float SinSubClamped(float sinA, float cosA, float sinB, float cosB)
{
    return cosA > cosB ? 0.0f : sinA * cosB - cosA * sinB;
}

// Importance of the emitters below `node` for point p with normal n (n = 0: no receiver cosine):
// power x a bound of the emitter cosine towards p x a bound of the receiver cosine / distance^2.
// The angles widen by the cone under which p sees the node's box; the distance is clamped so the
// importance stays finite inside the box. Zero only when no emitter below can light p: none faces
// it, or (the BSDFs only reflect) all are below its horizon.
float LightNodeImportance(LightTreeNode node, float3 p, float3 n)
{
    float3 center = (node.boundsMin + node.boundsMax) * 0.5f;
    float3 diagonal = node.boundsMax - node.boundsMin;
    float3 toPoint = p - center;
    // Emitters sharing one normal (a row of ceiling panels): exact test of p against the side of the
    // box they emit from, which the bounding sphere below would blur for a long, flat group.
    if (node.cosThetaO >= 0.9999f && dot(node.axis, toPoint) + dot(abs(node.axis), diagonal * 0.5f) <= 0.0f)
    {
        return 0.0f;
    }
    float distance2 = dot(toPoint, toPoint);
    float3 wi = toPoint * rsqrt(max(distance2, 1e-30f));
    float cosThetaW = dot(node.axis, wi);
    float sinThetaW = SafeSqrt(1.0f - cosThetaW * cosThetaW);
    // Directions from p into the box's bounding sphere: all of them from inside it.
    float radius2 = dot(diagonal, diagonal) * 0.25f;
    float cosThetaB = distance2 <= radius2 ? -1.0f : SafeSqrt(1.0f - radius2 / distance2);
    float sinThetaB = SafeSqrt(1.0f - cosThetaB * cosThetaB);
    float sinThetaO = SafeSqrt(1.0f - node.cosThetaO * node.cosThetaO);
    float cosThetaX = CosSubClamped(sinThetaW, cosThetaW, sinThetaO, node.cosThetaO);
    float sinThetaX = SinSubClamped(sinThetaW, cosThetaW, sinThetaO, node.cosThetaO);
    float cosThetaP = CosSubClamped(sinThetaX, cosThetaX, sinThetaB, cosThetaB);
    if (cosThetaP <= node.cosThetaE)
    {
        return 0.0f;
    }
    float importance = node.power * cosThetaP / max(distance2, length(diagonal) * 0.5f);
    if (any(n))
    {
        // Exact horizon test on the box (its support along n): a long, flat group of lights below
        // the tangent plane has a bounding sphere reaching far above it, which would keep it.
        if (dot(n, center - p) + dot(abs(n), diagonal * 0.5f) <= 0.0f)
        {
            return 0.0f;
        }
        float cosThetaI = dot(-wi, n); // towards the node
        float sinThetaI = SafeSqrt(1.0f - cosThetaI * cosThetaI);
        importance *= max(CosSubClamped(sinThetaI, cosThetaI, sinThetaB, cosThetaB), 0.0f);
    }
    return max(importance, 0.0f);
}

struct LightChoice
{
    uint light; // kInvalidIndex: no light can reach the point
    float pmf;
};

// Walks the light tree from the root, choosing each child by its importance at p (one uniform,
// rescaled at every level).
LightChoice SampleLightTree(float3 p, float3 n, float u)
{
    LightChoice choice;
    choice.light = kInvalidIndex;
    choice.pmf = 0.0f;
    uint index = 0u;
    LightTreeNode node = LoadLightNode(0u);
    float pmf = 1.0f;
    for (uint depth = 0u; depth <= 64u; ++depth)
    {
        if (node.isLeaf != 0u)
        {
            if (index > 0u || LightNodeImportance(node, p, n) > 0.0f)
            {
                choice.light = node.child;
                choice.pmf = pmf;
            }
            return choice;
        }
        LightTreeNode first = LoadLightNode(index + 1u);
        LightTreeNode second = LoadLightNode(node.child);
        float i0 = LightNodeImportance(first, p, n);
        float i1 = LightNodeImportance(second, p, n);
        if (i0 + i1 <= 0.0f)
        {
            return choice;
        }
        float p0 = i0 / (i0 + i1);
        if (u < p0)
        {
            u = min(u / p0, 0.99999994f);
            pmf *= p0;
            index = index + 1u;
            node = first;
        }
        else
        {
            u = min((u - p0) / (1.0f - p0), 0.99999994f);
            pmf *= 1.0f - p0;
            index = node.child;
            node = second;
        }
    }
    return choice;
}

// The probability SampleLightTree(p, n, u) chooses `light`: follows its trail from the root.
float LightTreePmf(uint light, float3 p, float3 n)
{
    LightTriangle l = LoadLight(light);
    if (l.treeDepth == kInvalidIndex)
    {
        return 0.0f;
    }
    uint index = 0u;
    LightTreeNode node = LoadLightNode(0u);
    float pmf = 1.0f;
    for (uint depth = 0u; depth < l.treeDepth; ++depth)
    {
        LightTreeNode first = LoadLightNode(index + 1u);
        LightTreeNode second = LoadLightNode(node.child);
        float i0 = LightNodeImportance(first, p, n);
        float i1 = LightNodeImportance(second, p, n);
        if (i0 + i1 <= 0.0f)
        {
            return 0.0f;
        }
        uint bit = depth < 32u ? (l.treeTrailLow >> depth) & 1u : (l.treeTrailHigh >> (depth - 32u)) & 1u;
        pmf *= (bit != 0u ? i1 : i0) / (i0 + i1);
        if (bit != 0u) // (HLSL has no conditional operator on structs)
        {
            index = node.child;
            node = second;
        }
        else
        {
            index = index + 1u;
            node = first;
        }
    }
    if (l.treeDepth == 0u && LightNodeImportance(node, p, n) <= 0.0f)
    {
        return 0.0f; // the only light, facing away (sampling finds nothing either)
    }
    return pmf;
}

// --- Surfaces ------------------------------------------------------------------------------------

// What LoadSurface reads of a material's textures.
AIR_CONST uint kSurfaceGeometry = 0u; // none: the material's constants and the interpolated normal
AIR_CONST uint kSurfaceDetail = 1u;
AIR_CONST uint kSurfaceCoarse = 2u;
// kSurfaceDetail, but a water surface as kSurfaceGeometry: a pixel the water kernel shades, where the hybrid's surfaces
// (docs/architecture.md §8.34) need its geometry alone (the sea's waves are costly to read).
AIR_CONST uint kSurfaceDetailDry = 3u;
// kSurfaceCoarse, but rippled water's waves (Ripples.hlsli) as a rough lobe alone: the hits of the hybrid's rays
// (HitShading.hlsli). The waves' loop held registers in their passes whether any water rippled or not: on Zorah it slowed
// the GI by 0.19 ms (of 2.59) and the reflections by 0.25 (of 0.76).
AIR_CONST uint kSurfaceHit = 4u;

// A perceptual roughness whose GGX alpha^2 grows by `add`.
float WidenRoughness(float roughness, float add)
{
    float alpha = roughness * roughness;
    return saturate(sqrt(sqrt(alpha * alpha + add)));
}

// The width of the square of its waves that a mirrored water's pixel takes, `pixel` metres wide across the sight there:
// the geometric mean of the footprint's sides, which stretches along the sight, on the level water or on a wave's face
// that turns away from the eye (a crest's last pixels each showed a ripple of their own: a dashed line).
float MirrorFootprint(float3 rayDirection, float3 ng, float pixel)
{
    float slant = min(abs(rayDirection.y), abs(dot(rayDirection, ng)));
    return pixel / sqrt(max(slant, 1.0f / 64.0f));
}

#if AIR_PT_GRASS
#include "air/renderer/shader/GrassSurface.hlsli"
#endif

Surface LoadSurface(HitInfo hit, float3 rayDirection, IntegratorParams params, uint textures)
{
#if AIR_PT_GRASS
    if (IsGrassHit(hit.instance)) // no scene instance: the pixel's record
    {
        Surface grass = LoadGrassSurface(hit);
        if ((params.flags & kFlagFurnace) != 0u)
        {
            grass.material.baseColor = float3(1.0f, 1.0f, 1.0f); // as every material below (the blades lost 60%)
        }
        grass.seaWeight = 1.0f;
#if AIR_PT_WATER
        grass.water = kInvalidIndex; // no water ((Surface)0 made it material 0's)
#endif
        return grass;
    }
#endif
    InstanceData instance = LoadInstance(hit.instance);
    Vertex v0;
    Vertex v1;
    Vertex v2;
    uint materialIndex;
    float2 barycentrics;
    LoadHitTriangle(instance, hit, rayDirection, v0, v1, v2, materialIndex, barycentrics);
    float b1 = barycentrics.x;
    float b2 = barycentrics.y;
    float b0 = 1.0f - b1 - b2;

    float3 p0 = TransformRow3(instance.objectToWorld0, instance.objectToWorld1, instance.objectToWorld2, v0.position, 1.0f);
    float3 p1 = TransformRow3(instance.objectToWorld0, instance.objectToWorld1, instance.objectToWorld2, v1.position, 1.0f);
    float3 p2 = TransformRow3(instance.objectToWorld0, instance.objectToWorld1, instance.objectToWorld2, v2.position, 1.0f);
    float3 objectNormal = v0.normal * b0 + v1.normal * b1 + v2.normal * b2;

    Surface s;
    s.position = p0 * b0 + p1 * b1 + p2 * b2;
    s.seaWeight = 1.0f;
#if AIR_PT_WATER
    s.mirrorVariance = 0.0f;
#endif
    float3 ng = normalize(cross(p1 - p0, p2 - p0)); // the emitting side of a light triangle
    bool frontFace = dot(ng, rayDirection) < 0.0f;
    s.geometricNormal = frontFace ? ng : -ng;
    float3 ns = normalize(TransformRow3(instance.normalToWorld0, instance.normalToWorld1, instance.normalToWorld2,
                                        objectNormal, 0.0f));
    s.shadingNormal = dot(ns, s.geometricNormal) < 0.0f ? -ns : ns;

    MaterialData m = LoadMaterial(materialIndex);
    // A plant card's triangle (PlantCards.hlsli, docs/architecture.md §8.42) shows the record of the fragment hit, from
    // the side the ray comes from: the normal of what it stands for, its texture coordinates (a fragment's: no
    // footprint, no normal map) and its material, one of the plant's, which follow the card material in their order.
    bool card = false;
    float2 cardUv = float2(0.0f, 0.0f);
    if (m.plantCards != kInvalidIndex && v0.v == kPlantCardMarker)
    {
        PlantCardRecord record;
        if (PlantCardLookup(m.plantCards, uint(floor(v0.u + 0.5f)), hit.barycentrics, frontFace, record))
        {
            card = true;
            materialIndex += 1u + PlantCardRecordMaterial(record.normal);
            m = LoadMaterial(materialIndex);
            float3 n = PlantCardWorldNormal(record, p0, p1, p2);
            s.shadingNormal = dot(n, s.geometricNormal) < 0.0f ? -n : n;
            cardUv = PlantDecodeCardRecordUv(record.uv);
        }
    }
    if (textures == kSurfaceDetailDry)
    {
        textures = m.waterIor > 0.0f ? kSurfaceGeometry : kSurfaceDetail;
    }
    bool rippleLobe = textures == kSurfaceHit;
    textures = rippleLobe ? kSurfaceCoarse : textures;
    s.translucency = m.translucency;
    s.material.baseColor = m.baseColor;
    s.material.roughness = m.roughness;
    s.material.metallic = m.metallic;
    s.material.coat = m.coat != 0u ? params.coatModel : kCoatNone;
    s.material.coatRoughness = m.coatRoughness;
    s.material.coatColor = m.coatColor;
    s.material.flakes = m.flakes;
    s.material.flakeRoughness = m.flakeRoughness;
    s.material.flakeColor = m.flakeColor;
    s.material.specularCut = m.specularCut;
    // The first surface (the trace's, or ReSTIR's reading of it) of a mirror whose reflection is drawn elsewhere.
    s.material.mirror = (params.flags & kFlagMirrorElsewhere) != 0u && textures != kSurfaceCoarse ? m.mirror : 0u;
    // The coat's random walks (kCoatRandomWalk): new for every hit and frame, the same wherever the
    // frame loads the hit again.
    s.material.coatSeed = Pcg(hit.instance * 0x9e3779b9u ^ Pcg(hit.primitive ^ Pcg(asuint(hit.barycentrics.x) ^
                                                                                Pcg(asuint(hit.barycentrics.y) +
                                                                                    params.coatFrameSeed))));
    float mirrorFootprint = 0.0f;
    float seaFoam = 0.0f;       // the sea's foam at the hit: its coverage
    float3 seaFoamAlbedo = float3(1.0f, 1.0f, 1.0f); // including light returned by submerged bubbles
    if ((instance.flags & kInstanceOcean) != 0u && textures != kSurfaceGeometry)
    {
        // The sea's waves and foam at the hit's rest point (docs/architecture.md §8.36): at the camera's footprint
        // for its first surface in real time, a path's further hits over a footprint of 1/32 of their distance (a
        // spread its scattering lobes exceed; the coarse mips are cheap to read), the finest detail when accumulating.
        float slant = max(abs(dot(rayDirection, s.geometricNormal)), 1.0f / 16.0f);
        float footprint = textures == kSurfaceDetail ? hit.t * params.pixelSpread / sqrt(slant)
                                                     : (params.pixelSpread > 0.0f ? hit.t / 32.0f : 0.0f);
#if AIR_PT_WATER
        // The reflected ray rotates twice as far as the facet, so retain a two-pixel margin.
        if ((params.waterMirror & kWaterMirrorSea) != 0u && frontFace && textures == kSurfaceDetail &&
            m.waterIor > 0.0f)
        {
            mirrorFootprint = MirrorFootprint(rayDirection, s.geometricNormal, 2.0f * hit.t * params.pixelSpread);
            footprint = mirrorFootprint;
        }
#endif
        float2 rest = float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * b1 + float2(v2.u, v2.v) * b2;
        float3 n;
        float slopes;
        float3 displaced = v0.position * b0 + v1.position * b1 + v2.position * b2;
        OceanMaterialSample(instance, rest, displaced, footprint, n, slopes, seaFoam, m.waterAbsorption, seaFoamAlbedo);
        // The slopes the footprint averages away widen the lobe as the textures' normals do (below), by the share of
        // their variance that makes GGX reflect what Gaussian slopes do (IntegratorParams::seaLobe).
        s.material.roughness = WidenRoughness(s.material.roughness, params.seaLobe * slopes);
#if AIR_PT_WATER
        s.mirrorVariance = max(0.0f, slopes);
#endif
#if AIR_PT_WATER
        if (m.waterIor <= 0.0f)
#endif
        {
            // Where no water's foam layer takes it (the kernels without water, a sea of another material), the foam
            // mixed into the surface's colour, rough.
            s.material.baseColor = lerp(s.material.baseColor, seaFoamAlbedo, seaFoam);
            s.material.roughness = lerp(s.material.roughness, 0.6f, seaFoam);
        }
        n = frontFace ? n : -n; // from under the water
        if (dot(n, s.geometricNormal) > 0.0f)
        {
            s.shadingNormal = n;
        }
        // The facet met as the ray sees it (OceanFacetWeight) at every hit when accumulating. In real time not: at the
        // camera's hit it changed with the jitter's (under DLSS the open sea flickered 1.4 times as much), and the
        // wider lobe (IntegratorParams::seaLobe) darkens the far sea as it does (docs/architecture.md §8.36); a path's
        // further hits see the sea from steep angles, where it is about 1. Facing away, the normal bends either way.
        if ((textures == kSurfaceDetail || params.pixelSpread == 0.0f) && dot(rayDirection, rayDirection) > 0.0f)
        {
            float3 wo = -rayDirection;
            if (params.pixelSpread == 0.0f)
            {
                float unresolved = OceanTriangleSlopeVariance(instance, hit.primitive, rest);
                s.seaWeight =
                    OceanFacetWeight(wo, s.geometricNormal, s.shadingNormal, unresolved, min(slopes, unresolved));
            }
            float cosM = dot(wo, s.shadingNormal);
            if (cosM < 0.02f && s.seaWeight > 0.0f)
            {
                // Facing away (or nearly), its lobe's facets that still face wo: the lobe about a normal bent to wo.
                s.shadingNormal = normalize(s.shadingNormal + (0.02f - cosM) * wo);
            }
        }
    }
    else if ((instance.flags & kInstanceTerrain) != 0u && textures != kSurfaceGeometry)
    {
        // The terrain's layers, baked into its virtual texture (docs/architecture.md §8.30): at the camera's
        // footprint for its first surface in real time (the finest level there when accumulating), coarse deeper.
        float slant = max(abs(dot(rayDirection, s.geometricNormal)), 1.0f / 16.0f);
        float footprint = textures == kSurfaceDetail ? hit.t * params.pixelSpread / sqrt(slant) : 0.0f;
        float3 n = s.shadingNormal;
        if (TerrainMaterialSample(instance, s.position, footprint, textures == kSurfaceCoarse, s.material.baseColor,
                                  s.material.roughness, n) &&
            dot(n, s.geometricNormal) > 0.0f)
        {
            s.shadingNormal = n;
        }
    }
    // Mirrored water, as the mirrored sea above: the reflected ray turns twice as far as its facet.
    bool mirrorSurface = params.waterMirror != 0u && frontFace && textures == kSurfaceDetail;
    s.plainWater = mirrorSurface && (params.waterMirror & kWaterMirrorPlain) != 0u && m.ripples > 0.0f &&
                   m.roughness < kPlainWaterRoughness;
#if AIR_PT_WATER
    float4 waterTexel = float4(1.0f, 1.0f, 1.0f, 1.0f); // a water surface's: the foam's colour and coverage
    bool mirrorBody = mirrorSurface && (params.waterMirror & kWaterMirrorBodies) != 0u && m.waterIor > 0.0f &&
                      (instance.flags & kInstanceOcean) == 0u;
    if (mirrorBody || s.plainWater)
    {
        // Twice the sea's: a ripple a few pixels long sweeps the image of all it mirrors past them every fraction of a
        // second. Its slopes smear the image instead (MirrorLobe.hlsli).
        mirrorFootprint = MirrorFootprint(rayDirection, s.geometricNormal, 4.0f * hit.t * params.pixelSpread);
    }
#endif
    if (m.textureSet != kInvalidIndex && textures != kSurfaceGeometry)
    {
        // The textures at the hit's texture coordinates: at level 0 (a path has no footprint to filter by; the
        // samples filter as they accumulate), but for the camera's first surface in real time.
        float2 uv0 = float2(v0.u, v0.v) * m.uvScale;
        float2 uv1 = float2(v1.u, v1.v) * m.uvScale;
        float2 uv2 = float2(v2.u, v2.v) * m.uvScale;
        TextureSetData set = LoadTextureSet(params.textureSets, m.textureSet);
        float2 uv = card ? cardUv * m.uvScale : uv0 * b0 + uv1 * b1 + uv2 * b2;
        uv.x += frontFace || card ? 0.0f : m.undersideOffset; // a leaf's underside beside its upper side
        float2 d1 = uv1 - uv0;
        float2 d2 = uv2 - uv0;
        float det = d1.x * d2.y - d1.y * d2.x;
        float4 color;
        float4 surface;
        float spread = 0.0f; // of the normals the footprint covers (TextureSetData::spread)
        float slant = 1.0f;  // |cos| of the ray to the surface
        float3 e1 = p1 - p0;
        float3 e2 = p2 - p0;
        float g11 = dot(e1, e1);
        float g12 = dot(e1, e2);
        float g22 = dot(e2, e2);
        float gram = g11 * g22 - g12 * g12;
        bool footprint = textures == kSurfaceDetail && params.pixelSpread > 0.0f && set.spread != kInvalidIndex &&
                         abs(det) > 1e-12f && gram > 1e-20f;
        if (footprint)
        {
            // The pixel's footprint (a ray cone, Akenine-Moller et al. 2021): a disc as wide as the cone at the
            // hit, stretched along the ray's slant over the surface (16 times at most), its axes taken to texture
            // coordinates through the triangle's mapping (in-plane X = a e1 + b e2 -> a d1 + b d2).
            float3 n = s.geometricNormal;
            float width = hit.t * params.pixelSpread;
#if AIR_PT_WATER
            width *= mirrorBody ? 2.0f : 1.0f;
#endif
            slant = abs(dot(rayDirection, n));
            float3 along = rayDirection - n * dot(rayDirection, n);
            along = dot(along, along) > 1e-12f ? normalize(along) : normalize(e1);
            float3 across = cross(n, along);
            float3 axes[2] = {along * (width / max(slant, 1.0f / 16.0f)), across * width}; // the filter takes 16
            float2 grad[2];
            for (uint k = 0u; k < 2u; ++k)
            {
                float a = (g22 * dot(axes[k], e1) - g12 * dot(axes[k], e2)) / gram;
                float b = (g11 * dot(axes[k], e2) - g12 * dot(axes[k], e1)) / gram;
                grad[k] = d1 * a + d2 * b;
            }
            color = MaterialTextureSampleGrad(set.color, uv, grad[0], grad[1]);
            surface = MaterialTextureSampleGrad(set.surface, uv, grad[0], grad[1]);
            spread = MaterialNormalSpread(set.spread, uv, grad[0], grad[1]);
        }
        else
        {
            color = MaterialTextureSample(set.color, uv);
            surface = MaterialTextureSample(set.surface, uv);
        }
        s.material.baseColor *= float3(color.x, color.y, color.z);
#if AIR_PT_WATER
        waterTexel = color;
#endif
        s.material.roughness = saturate(s.material.roughness * surface.z);
        s.material.metallic = saturate(s.material.metallic * surface.w);
#if AIR_PT_WATER
        s.mirrorVariance += spread * spread;
#endif
        if (spread > 0.0f)
        {
            // The normals the footprint averages widen the lobes (Tokuyoshi and Kaplanyan 2019): alpha^2 grows by
            // twice their variance (1 - |mean|^2 = spread^2), at most by 0.18, and only so far that the lobe stays
            // above the horizon (alpha within the reflection's elevation, about the slant): an isotropic lobe
            // widened at a grazing view sends most of the light into the surface, where waves would reflect it
            // again (distant water lost its reflection, at roughness 0.4 more than half of it).
            float widen = min(2.0f * spread * spread, min(0.18f, 0.25f * slant * slant));
            s.material.roughness = WidenRoughness(s.material.roughness, widen);
            s.material.coatRoughness = WidenRoughness(s.material.coatRoughness, widen);
            s.material.flakeRoughness = WidenRoughness(s.material.flakeRoughness, widen);
        }
        // The normal map in the triangle's tangent frame (along increasing u and v), around the
        // shading normal.
        float2 bend = float2(surface.x, surface.y) * 2.0f - 1.0f;
#if AIR_PT_WATER
        // Seen from below, a water surface's normal map bends the other way: the same waves from either side.
        bend = m.waterIor > 0.0f && !frontFace ? -bend : bend;
#endif
        if (abs(det) > 1e-12f && (bend.x != 0.0f || bend.y != 0.0f))
        {
            float3 tangent = ((p1 - p0) * d2.y - (p2 - p0) * d1.y) / det;
            float3 bitangent = ((p2 - p0) * d1.x - (p1 - p0) * d2.x) / det;
            float3 n = s.shadingNormal;
            float3 t = tangent - n * dot(n, tangent);
            if (dot(t, t) > 1e-20f)
            {
                t = normalize(t);
                float3 b = cross(n, t);
                b = dot(b, bitangent) < 0.0f ? -b : b;
                float3 bent = normalize(t * bend.x + b * bend.y + n * sqrt(saturate(1.0f - dot(bend, bend))));
                if (dot(bent, s.geometricNormal) > 0.0f)
                {
                    s.shadingNormal = bent;
                }
            }
        }
    }
    float rippleAmplitude = m.ripples * params.rippleScale;
    bool running = m.flow != kInvalidIndex; // a river's water (FlowWaves.hlsli)
#if AIR_PT_WATER
    waterTexel.w = running ? 0.0f : waterTexel.w; // its foam is its current's, below
#endif
    if ((rippleAmplitude > 0.0f || running) && textures != kSurfaceGeometry)
    {
        // The ripples (Ripples.hlsli) over the hit's footprint as the sea's: the camera's for its first surface in real
        // time, a path's further hits over 1/32 of their distance, every wave when accumulating. The slopes the
        // footprint averages away widen the lobe by the sea's share of their variance, within the textures' bounds; a
        // hybrid ray's hit (kSurfaceHit) takes them all so, as where the gusts strike whole (no patches).
        float slant = max(abs(dot(rayDirection, s.geometricNormal)), 1.0f / 16.0f);
        float unresolved = RippleVariance(rippleAmplitude, params.rippleWind);
        float2 at = float2(s.position.x - instance.objectToWorld0.w, s.position.z - instance.objectToWorld2.w);
        FlowSample flow = FlowStill();
        if (running)
        {
            flow = SampleFlow(m.flow, at);
        }
        if (rippleLobe && running)
        {
            unresolved = FlowVariance(flow, unresolved);
#if AIR_PT_WATER
            waterTexel.w = flow.foam;
#endif
        }
        if (!rippleLobe)
        {
            float footprint = textures == kSurfaceDetail ? hit.t * params.pixelSpread / sqrt(slant)
                                                         : (params.pixelSpread > 0.0f ? hit.t / 32.0f : 0.0f);
            footprint = max(footprint, mirrorFootprint);
            float2 slope = RippleSlope(float2(s.position.x, s.position.z), rippleAmplitude, params.rippleWind,
                                       params.rippleHeading, params.rippleTime, params.rippleDrift, params.rippleGusts,
                                       footprint, unresolved);
            if (running)
            {
                slope = FlowSlope(flow, at, slope, params.rippleTime, footprint, unresolved);
#if AIR_PT_WATER
                waterTexel.w = FlowFoam(flow, at, params.rippleTime, footprint);
#endif
            }
            // The level parts' normals, bent the same way seen from either side (the slopes of one height field).
            float3 n = s.shadingNormal;
            float3 bent = normalize(float3(n.x - slope.x * n.y, n.y, n.z - slope.y * n.y));
            if (dot(bent, s.geometricNormal) > 0.0f)
            {
#if AIR_PT_WATER
                // Ripple slopes come after the ocean's facing correction.
                // Roll them continuously back towards the visible hemisphere
                // before a grazing facet could flip to the triangle normal.
                if (mirrorFootprint > 0.0f)
                {
                    float cosine = dot(-rayDirection, bent);
                    float lift = 0.5f * (sqrt(cosine * cosine + 0.0016f) - cosine);
                    bent = normalize(bent - lift * rayDirection);
                }
#endif
                s.shadingNormal = bent;
            }
        }
#if AIR_PT_WATER
        s.mirrorVariance += max(0.0f, unresolved);
#endif
        float widen = min(params.seaLobe * unresolved, min(0.18f, 0.25f * slant * slant));
        s.material.roughness = WidenRoughness(s.material.roughness, widen);
    }
    s.emission = frontFace ? m.emission : float3(0.0f, 0.0f, 0.0f);
    if ((params.flags & kFlagFurnace) != 0u)
    {
        s.material.baseColor = float3(1.0f, 1.0f, 1.0f);
        s.material.coatColor = float3(1.0f, 1.0f, 1.0f);
        s.material.flakeColor = float3(1.0f, 1.0f, 1.0f);
        s.emission = float3(0.0f, 0.0f, 0.0f);
    }
    s.waterIor = m.waterIor;
#if AIR_PT_GRASS
    s.grass = 0u; // (GrassOverGround makes a pixel's first surface the sward's ground)
#endif
#if AIR_PT_THIN_GLASS
    s.paneShare = m.waterAbsorption.x;
#endif
#if AIR_PT_WATER
    s.water = m.waterIor > 0.0f ? materialIndex : kInvalidIndex;
    s.waterFront = frontFace;
    s.waterFoam = saturate(m.foam * waterTexel.w + seaFoam); // (the sea's material has no foam of its own)
    s.waterFoamColor = (params.flags & kFlagFurnace) != 0u
                           ? float3(1.0f, 1.0f, 1.0f)
                           : saturate(m.foamColor * float3(waterTexel.x, waterTexel.y, waterTexel.z) * seaFoamAlbedo);
#endif
    s.lightIndex = any(s.emission) ? LoadInstanceLight(hit.instance) + hit.primitive : kInvalidIndex;
    s.material.subsurfaceExit = 0u;
#if AIR_PT_SUBSURFACE
    s.subsurface = m.subsurfaceRadius.x > 0.0f || m.subsurfaceRadius.y > 0.0f || m.subsurfaceRadius.z > 0.0f;
    s.subsurfaceColor = s.material.baseColor;
    s.subsurfaceRadius = m.subsurfaceRadius;
    s.subsurfaceAnisotropy = m.subsurfaceAnisotropy;
    s.frontFace = frontFace;
    if (s.subsurface)
    {
        s.material.baseColor = float3(0.0f, 0.0f, 0.0f); // the diffuse light goes beneath
        s.material.metallic = 0.0f;
    }
#endif
    return s;
}

#if AIR_PT_SUBSURFACE
#include "air/renderer/shader/Subsurface.hlsli"

// Where the light that entered a subsurface material at `s` (hit on `instance`) leaves it, as the
// surface there with the exit lobe for its BSDF, its normals outwards; `weight` is what the light
// carries there per unit that entered. False: it does not leave (lost).
bool SubsurfaceTransport(IntegratorParams params, Surface s, uint instance, AIR_INOUT(uint) seed,
                         AIR_OUT(Surface) exit, AIR_OUT(float3) weight)
{
    // The outward normal: the side the triangles wind towards.
    float3 n = s.frontFace ? s.geometricNormal : -s.geometricNormal;
    SubsurfaceMedium m = MakeSubsurfaceMedium(s.subsurfaceColor, s.subsurfaceRadius, s.subsurfaceAnisotropy);
    SubsurfaceExit e;
    if (params.subsurfaceModel == kSubsurfaceRandomWalk)
    {
        e = SubsurfaceWalk(m, s.position, n, seed);
    }
    else
    {
        e = SubsurfaceProbe(m, s.position, n, instance, seed);
    }
    exit = s;
    weight = float3(0.0f, 0.0f, 0.0f);
    if (!e.valid)
    {
        return false;
    }
    exit = LoadSurface(e.hit, e.direction, params, kSurfaceCoarse);
    // The walk reaches the surface from inside; the probe from either side: outwards is where the
    // triangle winds.
    bool flip = params.subsurfaceModel == kSubsurfaceRandomWalk ? true : !exit.frontFace;
    if (flip)
    {
        exit.geometricNormal = -exit.geometricNormal;
        exit.shadingNormal = -exit.shadingNormal;
    }
    weight = e.weight;
    if (params.subsurfaceModel != kSubsurfaceRandomWalk)
    {
        weight = SubsurfaceProbeWeight(m, s.position, n, exit.position, exit.geometricNormal, e.weight.x);
    }
    exit.material.baseColor = float3(1.0f, 1.0f, 1.0f);
    exit.material.metallic = 0.0f;
    exit.material.coat = kCoatNone;
    exit.material.subsurfaceExit = 1u;
    exit.emission = float3(0.0f, 0.0f, 0.0f);
    exit.lightIndex = kInvalidIndex;
    exit.subsurface = false;
    return any(weight);
}
#endif

// --- Clouds --------------------------------------------------------------------------------------

// Radiance arriving at `origin` along `direction` from the clouds and the sky beyond them, for a ray
// that meets no surface before tMax (1e30: none at all). A random walk by delta tracking: at every
// scattering event, next event estimation of the sun (its transmittance by ratio tracking) weighed
// by the power heuristic against phase sampling, which continues the walk. A walk that leaves the
// layer downwards sees the ground of the sky table: light the scene's own geometry would reflect
// back up into the clouds is not traced. `sun` is the disc seen straight through (the caller weighs
// it against its sun NEE); `rest` is everything else, the air in front of the clouds included.
// `surface`: the ray reached its surface at tMax without meeting the clouds, and nothing else was
// gathered.
struct Escape
{
    float3 sun;
    float3 rest;
    bool surface;
};

#ifndef __cplusplus
// A sky miss normally reprojects at infinity. For the upscaler, let a cloud carry its own
// translation and its wind (where Clouds.Reconstruct finds its history), retaining the sky
// vector in the holes. A translucent fringe moves with its cloud: the sky behind it has no
// detail a cloud's vector could misplace.
float2 CloudPreviousPixel(FrameData f, uint2 pixel, float3 direction, float2 size, float2 previous)
{
    if ((f.flags & kFlagCloudMaps) != 0u)
    {
        Texture2D<float4> layer = ResourceDescriptorHeap[f.cloudLayer];
        Texture2D<float> depth = ResourceDescriptorHeap[f.cloudDepth];
        float opacity = 1.0f - layer[pixel].a;
        float3 p = Xyz(f.camera.position) + direction * depth[pixel] - float3(f.cloudWindX, 0.0f, f.cloudWindZ);
        if (dot(p - Xyz(f.previousCamera.position), Xyz(f.previousCamera.forward)) > 0.01f)
        {
            float2 cloud = CameraProject(f.previousCamera, p, 1.0f, size);
            previous = lerp(previous, cloud, smoothstep(0.01f, 0.12f, opacity));
        }
    }
    return previous;
}

// The view depth guide of a sky miss: with FrameData::cloudDepthGuide the clouds' where they hide
// most of the sky, so that a denoiser which reprojects its history by depth moves them as their
// motion vectors do (CloudPreviousPixel). Others keep the sky's.
float CloudGuideDepth(FrameData f, uint2 pixel, float3 direction, float sky)
{
    if ((f.flags & kFlagCloudMaps) != 0u && f.cloudDepthGuide != 0u)
    {
        Texture2D<float4> layer = ResourceDescriptorHeap[f.cloudLayer];
        Texture2D<float> depth = ResourceDescriptorHeap[f.cloudDepth];
        if (layer[pixel].a < 0.5f)
        {
            return min(depth[pixel] * dot(direction, Xyz(f.camera.forward)), sky);
        }
    }
    return sky;
}
#endif

// With the real-time clouds' maps (kFlagCloudMaps) a camera ray (`camera`) sees the sky alone: the clouds
// over it come from FrameData::cloudLayer (TracePixel). Any other ray takes them from the sky map.
Escape EscapeRadianceClear(IntegratorParams params, float3 origin, float3 direction, float tMax, bool camera,
                           AIR_INOUT(uint) seed)
{
    Escape escape;
    escape.sun = float3(0.0f, 0.0f, 0.0f);
    escape.rest = float3(0.0f, 0.0f, 0.0f);
    escape.surface = false;
    CloudData c = params.clouds;
    if ((params.flags & kFlagCloudMaps) != 0u)
    {
        escape.surface = tMax < 1e30f;
        if (!escape.surface)
        {
            if (HasSun(params.sky) && dot(direction, params.sky.sunDirection) >= params.sky.sunCosRadius)
            {
                escape.sun = params.sky.sunRadiance;
            }
            escape.rest = camera ? CameraSkyRadiance(params.sky, direction, origin.y)
                                 : SkyRadiance(params.sky, direction);
            if (!camera)
            {
                float4 clouds = CloudSkyMapLookup(c, direction);
                escape.sun *= clouds.w;
                escape.rest = float3(clouds.x, clouds.y, clouds.z) + escape.rest * clouds.w;
            }
        }
        return escape;
    }
    float albedo = (params.flags & kFlagFurnace) != 0u ? 1.0f : c.albedo;
    bool sunNee = HasSun(params.sky) && (params.flags & (kFlagNoNee | kFlagFurnace)) == 0u;
    float sunPdf = sunNee ? 1.0f / SunSolidAngle(params.sky) : 0.0f;
    float throughput = 1.0f;
    float phasePdf = 0.0f; // of the phase sample that produced `d`
    float3 p = origin;
    float3 d = direction;
    Aerial air; // between the origin and the first collision
    air.inscatter = float3(0.0f, 0.0f, 0.0f);
    air.transmittance = float3(1.0f, 1.0f, 1.0f);
    for (uint event = 0u; event <= params.cloudEvents; ++event)
    {
        float t = 0.0f;
        if (!CloudCollision(c, p, d, event == 0u ? tMax : 1e30f, seed, t))
        {
            if (event == 0u && tMax < 1e30f)
            {
                escape.surface = true;
                break;
            }
            float3 sun = float3(0.0f, 0.0f, 0.0f);
            if (HasSun(params.sky) && dot(d, params.sky.sunDirection) >= params.sky.sunCosRadius)
            {
                sun = params.sky.sunRadiance;
            }
            float3 sky = event == 0u && camera ? CameraSkyRadiance(params.sky, d, origin.y)
                                                : SkyRadiance(params.sky, d);
            if (event == 0u)
            {
                escape.sun = sun;
                escape.rest = sky;
            }
            else
            {
                escape.rest += (sky + sun * (sunNee ? PowerHeuristic(phasePdf, sunPdf) : 1.0f)) * throughput;
            }
            break;
        }
        if (event == params.cloudEvents)
        {
            break; // the walk is too long: its light is lost (rare, see docs/architecture.md §8.10)
        }
        if (event == 0u)
        {
            air = AerialPerspective(params.sky, direction, t);
        }
        p = p + d * t;
        throughput *= albedo;
        if (sunNee)
        {
            float3 wi = SampleSunDirection(params.sky, Rand2(seed));
            float phase = CloudPhase(c, dot(d, wi));
            float transmittance = CloudTransmittance(c, p, wi, 1e30f, seed);
            float weight = PowerHeuristic(sunPdf, phase);
            escape.rest += params.sky.sunRadiance * (throughput * transmittance * phase * weight / sunPdf);
        }
        float3 u = Rand3(seed);
        float3 next = SampleCloudPhase(c, d, u);
        phasePdf = CloudPhase(c, dot(d, next));
        d = next;
        if (throughput < 0.25f)
        {
            if (Rand(seed) >= throughput * 4.0f)
            {
                break;
            }
            throughput = 0.25f;
        }
    }
    escape.rest = air.inscatter + air.transmittance * escape.rest;
    return escape;
}

// Under the froxels (fogSunLayer) a ray that leaves the scene (not the camera's: Resolve lays the froxels over those)
// crosses the fog layer to the sky: the sky's light comes through as its transmittance lets, the rest is the fog's own,
// its single scattering (the sun's, through the share of the sun's light where the ray has crossed half of its optical
// depth, unshadowed; the sky's, isotropic) taken as constant along the ray. The light scattered more than once comes
// with the sun's shadow rays (FogSunLayerTransmittance keeps what forward scattering carries towards the surface: with
// FogInject's octaves here too the ground of a fogged plane got 1.4 times the light tracking gives it, without them
// 1.03). The sun's disc dims as the sun's shadow rays do, so that their weights agree. Without any of it the surfaces in
// the fog were lit by the clear sky, too blue against the paths that track it.
void FogEscape(IntegratorParams params, float3 origin, float3 direction, AIR_INOUT(Escape) escape)
{
    FogMedium layer = LoadFogMedium(params.fogTable, 0u);
    float depth = FogLayerOpticalDepth(layer, origin.y, direction.y, 1e30f);
    float transmittance = exp(-depth);
    float forward = layer.albedo * max(layer.anisotropy, 0.0f);
    escape.sun *= exp(-depth * (1.0f - forward));
    float3 source = 0.5f * params.sky.meanRadiance;
    float3 sunDirection = params.sky.sunDirection;
    if (HasSun(params.sky) && sunDirection.y > 0.0f)
    {
        // A rising ray's fog lies above it, half as dense where half of its optical depth is behind it.
        float toSun = FogLayerOpticalDepth(layer, origin.y, sunDirection.y, 1e30f) * (direction.y > 0.0f ? 0.5f : 1.0f);
        source += params.sky.sunRadiance * SunSolidAngle(params.sky) *
                  FogSunScattering(layer.anisotropy, dot(direction, sunDirection), toSun, 0.0f, 1.0f);
    }
    escape.rest = escape.rest * transmittance + source * (layer.albedo * (1.0f - transmittance));
}

Escape EscapeRadiance(IntegratorParams params, float3 origin, float3 direction, float tMax, bool camera,
                      AIR_INOUT(uint) seed)
{
    Escape escape = EscapeRadianceClear(params, origin, direction, tMax, camera, seed);
    if (params.fogSunLayer != 0u && !camera && !escape.surface)
    {
        FogEscape(params, origin, direction, escape);
    }
    return escape;
}

#if AIR_PT_VOLUME
// What scatters a path in a medium: a volume's or a fog medium's albedo and phase function's anisotropy.
struct ScatterMedium
{
    float albedo;
    float anisotropy;
};

float MediumPhase(ScatterMedium m, float u)
{
    return HgPhase(m.anisotropy, u);
}

// The nearest real collision with any of the volumes and the fog's media along o + t d within [0, tMax], and what it
// scatters in. Each is tracked only up to the nearest collision found so far.
bool VolumesCollision(IntegratorParams params, float3 o, float3 d, float tMax, AIR_INOUT(uint) seed,
                      AIR_OUT(float) tHit, AIR_OUT(ScatterMedium) medium)
{
    tHit = tMax;
    medium.albedo = 1.0f;
    medium.anisotropy = 0.0f;
    bool found = false;
    for (uint i = 0u; i < params.volumeCount; ++i)
    {
        VolumeData v = LoadVolume(params.volumeTable, i);
        float t;
        if (VolumeCollision(v, o, d, tHit, seed, t))
        {
            tHit = t;
            medium.albedo = v.albedo;
            medium.anisotropy = v.anisotropy;
            found = true;
        }
    }
    for (uint j = 0u; j < params.fogCount; ++j)
    {
        FogMedium m = LoadFogMedium(params.fogTable, j);
        float t;
        if (FogMediumCollision(m, o, d, tHit, params.fogDrift, seed, t))
        {
            tHit = t;
            medium.albedo = m.albedo;
            medium.anisotropy = m.anisotropy;
            found = true;
        }
    }
    return found;
}

// The transmittance through every volume and fog medium along o + t d over [0, tMax]: the product of each one's
// estimate.
float VolumesTransmittance(IntegratorParams params, float3 o, float3 d, float tMax, AIR_INOUT(uint) seed)
{
    float transmittance = 1.0f;
    for (uint i = 0u; i < params.volumeCount && transmittance > 0.0f; ++i)
    {
        transmittance *= VolumeTransmittance(LoadVolume(params.volumeTable, i), o, d, tMax, seed);
    }
    for (uint j = 0u; j < params.fogCount && transmittance > 0.0f; ++j)
    {
        transmittance *= FogMediumTransmittance(LoadFogMedium(params.fogTable, j), o, d, tMax, params.fogDrift, seed);
    }
    return transmittance;
}
#endif

// The volumes' transmittance along a shadow ray from a surface towards a triangle light, and towards
// the sun: tracked, from their moment shadow maps, or 1 in kernels without volumes.
float LightTransmittance(IntegratorParams params, LightTriangle light, float3 origin, float3 direction, float tMax,
                         AIR_INOUT(uint) seed)
{
#if AIR_PT_VOLUME
    return VolumesTransmittance(params, origin, direction, tMax, seed);
#elif AIR_PT_VOLUME_SHADOWS
    return VolumeGroupShadow(light.group, origin, origin + direction * tMax);
#else
    return 1.0f;
#endif
}

// The sun's light through the clouds: from their shadow map (kFlagCloudMaps), else ratio tracking.
float CloudSunTransmittance(IntegratorParams params, float3 origin, float3 direction, AIR_INOUT(uint) seed)
{
    if ((params.flags & kFlagCloudMaps) != 0u)
    {
        return CloudShadowMapTransmittance(params.clouds, origin, direction);
    }
    return CloudTransmittance(params.clouds, origin, direction, 1e30f, seed);
}

// The share of the sun's light that comes through the fog layer, where the kernel does not track the fog (fogSunLayer):
// what forward scattering keeps going towards the surface counts with what passes unscattered (similarity: the
// extinction less the part scattered within the forward peak, sigma_t (1 - albedo g)), which tracking finds as the
// light the paths scatter in the fog above the surface.
float FogSunLayerTransmittance(IntegratorParams params, float3 origin, float3 direction)
{
    if (params.fogSunLayer == 0u)
    {
        return 1.0f;
    }
    FogMedium layer = LoadFogMedium(params.fogTable, 0u);
    float forward = layer.albedo * max(layer.anisotropy, 0.0f);
    return exp(-FogLayerOpticalDepth(layer, origin.y, direction.y, 1e30f) * (1.0f - forward));
}

float SunTransmittance(IntegratorParams params, float3 origin, float3 direction, AIR_INOUT(uint) seed)
{
#if AIR_PT_PARTICLE_SHADE
    float particles = ParticleSunTransmittance(params.particleShade, origin);
#define AIR_PT_TIMES_PARTICLES particles *
#else
#define AIR_PT_TIMES_PARTICLES // (nothing, not 1: AIR_PT_PARTICLE_SHADE)
#endif
#if AIR_PT_VOLUME
    return AIR_PT_TIMES_PARTICLES VolumesTransmittance(params, origin, direction, 1e30f, seed);
#elif AIR_PT_VOLUME_SHADOWS
    return AIR_PT_TIMES_PARTICLES VolumeSunShadow(origin) * FogSunLayerTransmittance(params, origin, direction);
#else
    return AIR_PT_TIMES_PARTICLES FogSunLayerTransmittance(params, origin, direction);
#endif
#undef AIR_PT_TIMES_PARTICLES
}

// --- The air's light where the air is lit (kFlagAirShadows, docs/architecture.md §8.9) -------------------------------

// What reaches a point of the air of the sun's light: a ray towards a point of its disc (u), against the scene, and the
// clouds and volumes on the way, as a surface's sun.
float AirSunVisibility(IntegratorParams params, float3 p, float2 u, AIR_INOUT(uint) seed)
{
    float3 wi = SampleSunDirection(params.sky, u);
    if (!TraceVisible(p, wi, 1e30f))
    {
        return 0.0f;
    }
    // One estimate after the other: the operands of * are unsequenced in C++.
    float t = CloudSunTransmittance(params, p, wi, seed);
    t *= SunTransmittance(params, p, wi, seed);
    return t;
}

// Whether a point of the air sees the sky towards a direction drawn by its cosine about the zenith (u). The light the
// air scatters more than once comes from the whole sky (and the planet's ground below, which the scene's ground stands
// in for); the zenith's directions weigh most, so that far ridges low over the horizon change an open view's air little
// while a roof or a canopy above takes its light.
float AirSkyVisibility(float3 p, float2 u)
{
    float3 local = SampleCosineHemisphere(u);
    return TraceVisible(p, float3(local.x, local.z, local.y), 1e30f) ? 1.0f : 0.0f;
}

// FrameData::sunAlone: whether a BSDF sample from a surface of this material may leave the sun's disc to its next event
// estimation: its lobes are no sharper than GGX at roughness kSunAloneRoughness (broader than the disc, so that the
// BSDF barely changes across it and the disc's own samples take its light with little noise). Coats keep their sample
// (a sharp interface over any base). The vertex then decides by the BSDF's pdf towards the disc's centre
// (kSunAlonePdfShare, TracePathFrom): a decision of the vertex alone, not of a sample, keeps the MIS weights of every
// direction summing to 1.
AIR_CONST float kSunAloneRoughness = 0.1f;
// The BSDF's largest share of the disc's pdf at which its sample is left out: the power heuristic would leave it at most
// a 400th of the disc's light (at grazing angles a glossy lobe's pdf grows by 1 / cos: GGX at roughness 0.1 seen at
// 84 degrees reaches half the disc's 1 / 6.8e-5 per steradian, and keeps its sample).
AIR_CONST float kSunAlonePdfShare = 0.05f;
bool SunAlone(BsdfMaterial m)
{
    return m.coat == 0u && (m.roughness >= kSunAloneRoughness || m.mirror != 0u || m.specularCut >= 1.0f);
}

// The air between `origin` and the surface its ray along `direction` hit `distance` away (AerialPerspective) with its
// light counted where the air is lit (kFlagAirShadows): at a point drawn along the ray (AirSamplePoint), the sun's part
// of it (the sun's light scattered once) times what reaches that point of the sun, the sky's part (scattered more than
// once) times whether it sees the sky about the zenith; one ray each. Unbiased where the air's light per metre falls as
// its transmittance does (nearly so within a scene: the air's density and the sun's light through it barely change
// over its height); exact, without noise, where both see the same all along the ray: open air keeps the tables' light,
// a sealed room has none. Without the flag (or a physical sky) the tables' light as it is.
Aerial LitAerialPerspective(IntegratorParams params, float3 origin, float3 direction, float distance,
                            AIR_INOUT(uint) seed)
{
    AerialParts parts = AerialPerspectiveParts(params.sky, direction, distance);
    Aerial air;
    air.inscatter = parts.sun + parts.sky;
    air.transmittance = parts.transmittance;
    if ((params.flags & kFlagAirShadows) == 0u || !(MaxComponent(air.inscatter) > 0.0f))
    {
        return air;
    }
    float u = Rand(seed);
    float2 uSun = Rand2(seed);
    float2 uSky = Rand2(seed);
    float3 p = origin + direction * AirSamplePoint(parts.transmittance, distance, u);
    float sun = MaxComponent(parts.sun) > 0.0f ? AirSunVisibility(params, p, uSun, seed) : 0.0f;
    float sky = MaxComponent(parts.sky) > 0.0f ? AirSkyVisibility(p, uSky) : 0.0f;
    air.inscatter = parts.sun * sun + parts.sky * sky;
    return air;
}

// The air between the camera at `origin` and the surface its ray hit: what it adds (where it is lit,
// LitAerialPerspective; returned) and what it lets through of the path's light. ReSTIR's light at that surface goes
// through the same air (ReSTIRCommon.hlsli).
float3 AddAerialPerspective(IntegratorParams params, float3 origin, float3 direction, AIR_INOUT(PathSample) s,
                            AIR_INOUT(uint) seed)
{
#if AIR_PT_WATER
    if (params.waterCamera != kInvalidIndex)
    {
        return float3(0.0f, 0.0f, 0.0f); // the camera's ray crosses water, which dimmed it already
    }
#endif
    if (!s.hit)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
#if AIR_PT_WATER
    // The unfiltered ocean needs the integrated air tables, without a random visibility sample.
    if (s.branchPdf <= kOceanMirrorBranch)
    {
        params.flags &= ~kFlagAirShadows;
    }
#endif
    Aerial air = LitAerialPerspective(params, origin, direction, s.hitDistance, seed);
    s.radiance = air.inscatter + air.transmittance * s.radiance;
    s.directRadiance = air.inscatter + air.transmittance * s.directRadiance;
    s.diffuseRadiance *= air.transmittance;
    s.specularRadiance *= air.transmittance;
    s.emission *= air.transmittance;
    s.skyRadiance *= air.transmittance;
#if AIR_PT_WATER
    s.branchWeight *= air.transmittance; // a reflection path traced later (PathTracerKernel.hlsli)
    s.branchDiffuse *= air.transmittance;
    s.refractWeight *= air.transmittance; // a vertex in the water shaded later (WaterRefract.hlsl)
#endif
    return air.inscatter;
}

#if AIR_PT_WATER
#include "air/renderer/shader/WaterTransport.hlsli"

// Where a path starts: at the camera (TracePath), or as the second continuation of another path's vertex (the
// reflection of the camera's water surface, PathSample::branch*): its first bounce, the pdf of the sample that left
// that vertex and the vertex as its next event estimation saw it (MIS), and the water it starts in.
struct PathStart
{
    uint bounce;
    float bsdfPdf;
    float3 vertex;
    bool tree;
    uint medium;
};

// The surface a path met behind the water surface it went through first, for the denoisers' guides
// (PathSample::through): `weight` what reaches the camera of its light, `distance` how far its image lies behind
// the water's surface.
void RecordThrough(AIR_INOUT(PathSample) result, Surface s, float3 direction, float3 weight, float distance)
{
    result.through = true;
    result.throughNormal = s.shadingNormal;
    result.throughRoughness = s.material.roughness;
    GuideAlbedos(s.material, dot(s.shadingNormal, -direction), result.throughDiffuseAlbedo,
                 result.throughSpecularAlbedo);
    result.throughWeight = weight;
    result.throughDistance = distance;
}

// The part of the scattering that sends light back the way it came (b_b, 1/m): what scatters forwards goes on with
// the light it left.
float3 WaterBackscatter(WaterMedium water)
{
    float g = water.anisotropy;
    float backward = abs(g) < 1e-3f ? 0.5f : (1.0f - g) / (2.0f * g) * ((1.0f + g) / sqrt(1.0f + g * g) - 1.0f);
    return backward * water.scattering;
}

// The body's irradiance reflectance over the bed under it (Gordon's
// 0.33 b_b / (a + b_b) of the deep water, the bed's albedo shining through 2 x 1.2 times its depth; WaterBodyColor,
// Water.h, with the light lost and returned at the surface). A depth of 1e30 means open water.
float3 WaterBodyReflectance(WaterMedium water, float depth, float3 bed)
{
    float3 bb = WaterBackscatter(water);
    float3 k = water.absorption + bb;
    float3 deep = 0.33f * bb / max(k, float3(1e-30f, 1e-30f, 1e-30f));
    float3 reflectance = deep + (bed - deep) * exp(-2.4f * k * min(depth, 1e4f));
    return reflectance / (1.0f - 0.46f * reflectance);
}

// Diffuse light returned just below the surface: the sun through the surface as WaterSun sees it
// from `below`, the sky by one cosine-weighted direction, shadowed by what lies over the water.
float3 WaterBodyLight(IntegratorParams params, uint medium, WaterMedium water, float3 surface, float3 below,
                      float depth, float3 bed, AIR_INOUT(uint) seed)
{
    float3 reflectance = WaterBodyReflectance(water, depth, bed);
    float3 wi;
    float3 sun = WaterSun(params, medium, below, seed, wi);
    float3 up = float3(0.0f, 1.0f, 0.0f);
    float3 skyDirection = ToWorld(MakeFrame(up), SampleCosineHemisphere(Rand2(seed)));
    float3 air = OffsetRayOrigin(surface, up);
    float3 sky = float3(0.0f, 0.0f, 0.0f);
    if (TraceVisible(air, skyDirection, 1e30f))
    {
        sky = EscapeRadiance(params, air, skyDirection, 1e30f, false, seed).rest;
    }
    // (1 - 0.066: the Fresnel transmittance of diffuse light into water.)
    return reflectance * (sun * max(wi.y, 0.0f) + 0.934f * kPi * sky) / kPi;
}

// The sun's irradiance / pi for foam, the water body and reflected objects. A single fixed sun ray
// avoids both jitter across the disc and the raster shadow map's rotating filter.
float3 OceanSunLight(IntegratorParams params, float3 origin, float3 n)
{
    float3 light = float3(0.0f, 0.0f, 0.0f);
    float3 sun = params.sky.sunDirection;
    float cosine = dot(n, sun);
    if (HasSun(params.sky) && cosine > 0.0f && TraceVisible(origin, sun, 1e30f))
    {
        float t = FogSunLayerTransmittance(params, origin, sun);
#if AIR_PT_PARTICLE_SHADE
        t *= ParticleSunTransmittance(params.particleShade, origin);
#endif
        if ((params.flags & kFlagCloudMaps) != 0u)
        {
            t *= CloudShadowMapTransmittance(params.clouds, origin, sun);
        }
        light = params.sky.sunRadiance * (SunSolidAngle(params.sky) * kInvPi * cosine * t);
    }
    return light;
}

// The open sky's: nothing stands before it.
float3 OceanSkyLight(IntegratorParams params, float3 n)
{
    return params.sky.meanRadiance * (0.5f + 0.5f * n.y);
}

float3 OceanDiffuseLight(IntegratorParams params, float3 origin, float3 n)
{
    return OceanSkyLight(params, n) + OceanSunLight(params, origin, n);
}

// The directions a mirrored ray turns in as the water's facets tilt: `rise` in the plane of incidence, by twice the
// tilt, `side` across it, by twice the tilt times the ray's cosine with the surface alone (little where it grazes it:
// a low sun's glitter is a narrow path towards it, long and not wide).
void MirrorFootprintAxes(float3 d, AIR_OUT(float3) side, AIR_OUT(float3) rise)
{
    side = normalize(abs(d.y) < 0.999f ? float3(d.z, 0.0f, -d.x) : float3(1.0f, 0.0f, 0.0f));
    rise = cross(d, side);
}

// Integrate the reflected cloud radiance and transmittance together.
// A centred five-point quadrature keeps the cloud edge deterministic.
float4 OceanCloudFootprint(CloudData clouds, float3 d, float spread)
{
    float4 centre = CloudSkyMapLookup(clouds, d);
    if (spread <= 0.002f || clouds.enabled == 0u)
        return centre;
    float3 side;
    float3 rise;
    MirrorFootprintAxes(d, side, rise);
    float3 dy = rise * (1.73205f * spread);
    float3 dx = side * (1.73205f * spread * max(0.20f, abs(d.y)));
    float4 vertical = CloudSkyMapLookup(clouds, normalize(d + dy)) +
                      CloudSkyMapLookup(clouds, normalize(d - dy));
    float4 across = CloudSkyMapLookup(clouds, normalize(d + dx)) +
                    CloudSkyMapLookup(clouds, normalize(d - dx));
    float x = saturate((spread - 0.002f) * 100.0f);
    float weight = x * x * (3.0f - 2.0f * x) / 6.0f;
    return centre + (vertical + across - centre * 4.0f) * weight;
}

// Distribute the sun's solid angle over a normalized angular footprint. A footprint past the top of a wall reaches
// behind it: the sun's part counts where `origin` sees the sun.
float3 OceanSky(IntegratorParams params, float3 origin, float3 d, float spread)
{
    Escape sky;
    sky.surface = false;
    sky.rest = SkyRadiance(params.sky, d);
    sky.sun = float3(0.0f, 0.0f, 0.0f);
    if (HasSun(params.sky))
    {
        float omega = SunSolidAngle(params.sky);
        float least = max(0.022f * 0.022f + params.pixelSpread * params.pixelSpread, omega / (2.0f * kPi));
        float3 side;
        float3 rise;
        MirrorFootprintAxes(d, side, rise);
        float across = spread * d.y;
        float2 variance = float2(least + spread * spread, least + across * across);
        float2 away = float2(dot(rise, params.sky.sunDirection), dot(side, params.sky.sunDirection));
        if (dot(d, params.sky.sunDirection) > 0.0f)
        {
            float falloff = exp(-0.5f * (away.x * away.x / variance.x + away.y * away.y / variance.y));
            sky.sun = params.sky.sunRadiance * (omega * falloff / (2.0f * kPi * sqrt(variance.x * variance.y)));
        }
    }
    if ((params.flags & kFlagCloudMaps) != 0u)
    {
        float4 clouds = OceanCloudFootprint(params.clouds, d, spread);
        sky.rest = float3(clouds.x, clouds.y, clouds.z) + sky.rest * clouds.w;
        sky.sun *= clouds.w;
    }
    if (params.fogSunLayer != 0u)
    {
        FogEscape(params, origin, d, sky);
    }
    if (Luminance(sky.sun) > 0.005f * Luminance(sky.rest) &&
        (!TraceVisible(origin, params.sky.sunDirection, 1e30f) || WavesHideSun(origin, params.sky.sunDirection)))
    {
        sky.sun = float3(0.0f, 0.0f, 0.0f);
    }
    return sky.rest + sky.sun;
}

// What the water a mirror ray met (at `s`) sends back along it, where a crest hides the horizon from another wave: the
// sky once more, off the facets the ray sees of its averaged waves, its foam and the light out of the water. `spread`:
// the ray's own angular width.
float3 OceanReflectedWater(IntegratorParams params, Surface s, float3 direction, float spread)
{
    float3 p = OffsetRayOrigin(s.position, s.geometricNormal);
    float3 light = OceanDiffuseLight(params, p, s.shadingNormal);
    float3 n = dot(direction, s.shadingNormal) < 0.0f ? s.shadingNormal : s.geometricNormal;
    float variance = min(0.04f, s.mirrorVariance);
    float2 facets = WaterFacets(saturate(-dot(direction, n)), variance, s.waterIor);
    float r = (1.0f - s.waterFoam) * facets.x;
    float3 sky = OceanSky(params, p, reflect(direction, WaterLeaningNormal(n, -direction, facets.y)),
                          sqrt(spread * spread + 2.0f * variance));
    float3 body = WaterBodyReflectance(LoadWaterMedium(s.water, false), 1e30f, float3(0.0f, 0.0f, 0.0f));
    return r * sky + light * (s.waterFoam * s.waterFoamColor + (1.0f - s.waterFoam - r) * body);
}

// One actual reflection hit. Close the path with direct lighting instead of a random walk.
float3 OceanReflection(IntegratorParams params, float3 origin, float3 direction, HitInfo hit, float spread)
{
    if (!hit.hit)
    {
        return OceanSky(params, origin, direction, spread);
    }
    Surface s = LoadSurface(hit, direction, params, kSurfaceCoarse);
    float3 color;
    if (s.water != kInvalidIndex)
    {
        color = OceanReflectedWater(params, s, direction, spread);
    }
    else
    {
        float3 p = OffsetRayOrigin(s.position, s.geometricNormal);
        color = s.emission + s.material.baseColor * OceanDiffuseLight(params, p, s.shadingNormal);
    }
    Aerial air = AerialPerspective(params.sky, direction, hit.t);
    return air.inscatter + air.transmittance * color;
}

#ifndef __cplusplus
#include "air/renderer/shader/CoastCaustics.hlsli"

// A finite, lit ridge above mean level. Estimate the chord across its raised
// face from the displaced height and the slope towards the eye. The reflected
// ray, foam and the light from the bed remain separate. This is single scatter
// with an approximate entry path, reusing the visible sun and sky of this hit.
float3 OceanCrestScatter(IntegratorParams params, WaterMedium water, float3 light, float3 viewRay, float3 n,
                         float height, float depth)
{
    float face = saturate(-dot(n.xz, viewRay.xz));
    float crest = smoothstep(0.012f, 0.33f, height) * smoothstep(0.04f, 0.46f, depth);
    crest *= (0.32f + 0.68f * smoothstep(0.0f, 0.22f, face)) * saturate(dot(viewRay.xz, viewRay.xz));
    if (crest <= 0.0f)
        return 0.0f;

    // Integrate the scattering source over the exit segment, attenuated
    // over the sunward side. Shallow swash has little scattering volume.
    float chord = min(min(1.7f * depth, 4.5f), height / (0.09f + 0.65f * face) + 0.65f);
    float3 extinction = water.absorption + water.scattering;
    float3 albedo = water.scattering / max(extinction, 1e-6f);
    float3 transmittance = exp(-extinction * chord);
    float3 scatter = albedo * (1.0f - transmittance) * transmittance;

    // A broad forward lobe for light entering the far face. The separate
    // skylight term keeps cloud shadows and occluded crests from glowing.
    float3 sky = params.sky.meanRadiance * (0.5f + 0.5f * n.y);
    float3 sun = max(0.0f, light - sky);
    float towards = saturate(dot(viewRay.xz, params.sky.sunDirection.xz));
    float forward = towards * towards * towards * saturate(water.anisotropy);
    return crest * scatter * (0.56f * sky + (0.46f + 2.6f * forward) * sun);
}

#endif

// Look through the water along Snell's direction for the local bottom colour and depth.
float3 OceanBody(IntegratorParams params, uint medium, float3 pWater, float3 direction, float3 up, float ior,
                 InstanceData instance, float3 light, float pixel)
{
    float eta = 1.0f / ior;
    float c = saturate(-dot(direction, up));
    float3 transmitted = eta * direction + (eta * c - sqrt(max(0.0f, 1.0f - eta * eta * (1.0f - c * c)))) * up;
    HitInfo hit = TraceClosest(pWater, transmitted, 1u);
    float depth = 1e30f;
    float3 bed = float3(0.0f, 0.0f, 0.0f);
#ifndef __cplusplus
    float3 bedNormal = 0.f;
#endif
    if (hit.hit)
    {
        Surface bottom = LoadSurface(hit, transmitted, params, kSurfaceCoarse);
        if (bottom.water == kInvalidIndex)
        {
            depth = hit.t * abs(transmitted.y);
            bed = bottom.material.baseColor * (1.0f - bottom.material.metallic);
#ifndef __cplusplus
            bedNormal = bottom.shadingNormal;
#endif
        }
    }
    WaterMedium water = LoadWaterMedium(medium, false);
    float3 body = WaterBodyReflectance(water, depth, bed) * light;
#ifndef __cplusplus
    ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
    OceanHeader h = OceanLoadHeader(info);
    if (h.shallow.depthMap == kOceanNoDepth && h.shallow.depthTexel < 0.0f)
    {
        float height = pWater.y - instance.objectToWorld1.w - h.surface.seaLevel;
        // The existing visibility ray includes clouds, fog and local
        // occlusion. Focus just the transmitted bed term, before foam,
        // scattering and the independently traced mirror contribution.
        float3 direct = max(0.f, light - params.sky.meanRadiance * (.5f + .5f * up.y));
        [branch]
        if (depth < 4.6f && depth > .025f && transmitted.y < 0.f && any(direct > 0.f) && any(bed > 0.f))
        {
            float amplitude = LoadMaterial(instance.materialIndex).ripples * params.rippleScale;
            float2 receiver = pWater.xz + hit.t * transmitted.xz;
            // Anchor the projected sun ray to mean sea level, independent
            // of the crest through which the camera happens to see the bed.
            float bedDepth = max(0.f, depth - height);
            float focus = CoastFocus(params, receiver, bedNormal, bedDepth, eta, amplitude, pixel);
            focus *= smoothstep(.025f, .16f, depth) * (1.f - smoothstep(3.6f, 4.6f, depth));
            float3 attenuation = exp(-2.4f * depth * (water.absorption + water.scattering));
            body += focus * direct * bed * attenuation;
        }
        body += OceanCrestScatter(params, water, light, direction, up, height, depth);
    }
#else
    (void)instance;
    (void)pixel;
#endif
    return body * (0.934f * eta * eta);
}

// What a mirrored body of water shows through its surface (kWaterMirrorBodies): along Snell's ray the first thing
// under it that is not water, dimmed by the water on the way, and the light the water itself sends up along the ray,
// per unit of the light (irradiance / pi) at its surface. The water neither takes a random flight nor scatters the ray:
// what scatters forwards goes on with it, what scatters back makes the water's own light (WaterBodyReflectance).
struct WaterUnder
{
    HitInfo bed;      // t: from the surface
    float3 direction; // the ray's
    float3 pass;      // the bed's light the water lets through
    float3 down;      // the light at the surface that the water lets down to the bed
    float3 scattered;
    float distance;   // the ray's way in the water
    bool leaves;      // it leaves the water before the bed (a closed body, a wave's far side)
};

WaterUnder TraceWaterUnder(WaterMedium water, float ior, float3 pWater, float3 direction, float3 up, float3 upGeometric)
{
    WaterUnder u;
    float eta = 1.0f / ior;
    float c = saturate(-dot(direction, up));
    u.direction = eta * direction + (eta * c - sqrt(max(0.0f, 1.0f - eta * eta * (1.0f - c * c)))) * up;
    // A shading normal can send a grazing ray back out of its own triangle.
    u.direction = normalize(u.direction - max(0.0f, 0.001f + dot(u.direction, upGeometric)) * upGeometric);
    uint mask = kWaterShadowBlockers;
#ifndef __cplusplus
    mask &= gSceneMask; // (panes that are a layer of their own are no bed: TraceClosest's)
#endif
    u.bed = TraceClosestMasked(pWater, u.direction, 1e30f, mask);
#ifndef __cplusplus
    gSeaSide = -1.0f;
#endif
    HitInfo exit = TraceClosestMasked(pWater, u.direction, u.bed.hit ? u.bed.t : 1e30f, kInstanceMaskWater);
#ifndef __cplusplus
    gSeaSide = 0.0f;
#endif
    u.leaves = exit.hit;
    u.distance = min(exit.hit ? exit.t : (u.bed.hit ? u.bed.t : 1e4f), 1e4f);
    float3 k = water.absorption + WaterBackscatter(water);
    u.pass = exp(-k * u.distance);
    // Down to the bed the light comes from all over the sky: 1.2 times the depth, as the reflectance takes it.
    u.down = 0.934f * exp(-1.2f * k * (u.distance * abs(u.direction.y)));
    u.scattered =
        WaterBodyReflectance(water, 1e30f, float3(0.0f, 0.0f, 0.0f)) * (0.934f - u.pass * u.down);
    return u;
}

// The irradiance / pi one emissive triangle's point, `dist` away along `wi`, gives a mirrored surface or one it shows,
// at p, weighed against a cosine ray from there taken with probability `continued` (0: weight 1).
float3 WaterLampLight(IntegratorParams params, float3 p, float3 n, bool lightTree, float continued,
                      AIR_INOUT(uint) seed, AIR_OUT(float3) wi, AIR_OUT(float) dist)
{
    EmitterPoint emitter = SampleEmitter(params, p, n, lightTree, seed);
    float pdf;
    if (!EmitterSeenFrom(emitter, p, wi, dist, pdf) || dot(wi, n) <= 0.0f ||
        !TraceVisible(p, wi, dist * (1.0f - 1e-4f)))
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float t = LightTransmittance(params, LoadLight(0u), p, wi, dist, seed);
    float cosine = dot(wi, n) * kInvPi;
    return emitter.radiance * (t * cosine * PowerHeuristic(pdf, continued * cosine) / pdf);
}

// Whether kFlagWaterRefract ends the camera's paths at their first vertex in this water: where its light scatters
// little within kWaterRefractFreePath (clear water: pools, mountain lakes), the walks Water.Refract continues
// them with reach the bed and the walls, whose cells give the light beyond them. In waters that scatter more (the sea,
// coastal and murky waters) they end in the water or across its surface, where the cache knows nothing that would
// shorten them: the pass only added its own cost (the still sea's frame 0.3 ms longer from above, 0.5 ms under it, and
// 1.5 ms under it with its surfaces alone), and the kernel keeps the paths. (RaytracerPlan.cpp sets the flag only for
// scenes with clear water, by the same test.)
bool WaterRefracts(WaterMedium water)
{
    return max(water.scattering.x, max(water.scattering.y, water.scattering.z)) * kWaterRefractFreePath < 1.0f;
}
#endif

#if AIR_PT_THIN_GLASS
#include "air/renderer/shader/ThinGlass.hlsli"
#endif

// --- Path ----------------------------------------------------------------------------------------

#if AIR_PT_WATER
// The bits TracePathFrom keeps with the water of the event that takes a walk's look at the sun (kFlagWaterSunOnce).
AIR_CONST uint kSunOnceDirect = 0x80000000u; // the path's first vertex from the camera: its light is direct light too
AIR_CONST uint kSunOnceFirst = 0x40000000u;  // the vertex the denoisers' split starts after (`reflectedFrom`)

PathSample TracePathFrom(float3 origin, float3 direction, IntegratorParams params, PathStart start,
                         AIR_INOUT(uint) seed)
#else
PathSample TracePath(float3 origin, float3 direction, IntegratorParams params, AIR_INOUT(uint) seed)
#endif
{
    PathSample result;
    result.radiance = float3(0.0f, 0.0f, 0.0f);
    result.directRadiance = float3(0.0f, 0.0f, 0.0f);
    result.hit = false;
    result.hitDistance = 0.0f;
    result.position = float3(0.0f, 0.0f, 0.0f);
    result.normal = float3(0.0f, 0.0f, 0.0f);
    result.material.baseColor = float3(0.0f, 0.0f, 0.0f);
    result.material.roughness = 0.0f;
    result.material.metallic = 0.0f;
    result.diffuseAlbedo = float3(0.0f, 0.0f, 0.0f);
    result.specularAlbedo = float3(0.0f, 0.0f, 0.0f);
    result.emission = float3(0.0f, 0.0f, 0.0f);
    result.skyRadiance = float3(0.0f, 0.0f, 0.0f);
    result.bounces = 0u;
    result.instance = kInvalidIndex;
    result.primitive = 0u;
    result.barycentrics = float2(0.0f, 0.0f);
    result.gi.valid = false;
    result.gi.instance = kInvalidIndex;
    result.gi.primitive = 0u;
    result.gi.barycentrics = float2(0.0f, 0.0f);
    result.gi.direction = float3(0.0f, 0.0f, 1.0f);
    result.gi.strategy = 0u;
    result.gi.radianceMis = float3(0.0f, 0.0f, 0.0f);
    result.gi.radianceFixed = float3(0.0f, 0.0f, 0.0f);
    result.gi.lightPdf = 0.0f;
    result.gi.weight = 0.0f;
    result.diffuseRadiance = float3(0.0f, 0.0f, 0.0f);
    result.specularRadiance = float3(0.0f, 0.0f, 0.0f);
    result.reflectionDistance = 0.0f;
    result.giDiffuse = float3(0.0f, 0.0f, 0.0f);
    result.giSpecular = float3(0.0f, 0.0f, 0.0f);
#if AIR_PT_WATER
    result.water = false;
    result.surfaceFoam = 0.0f;
    result.mirrored = false;
    result.waterTransmittance = float3(1.0f, 1.0f, 1.0f);
    result.through = false;
    result.throughShare = 0.0f;
    result.throughNormal = float3(0.0f, 0.0f, 1.0f);
    result.throughRoughness = 1.0f;
    result.throughDiffuseAlbedo = float3(0.0f, 0.0f, 0.0f);
    result.throughSpecularAlbedo = float3(0.0f, 0.0f, 0.0f);
    result.throughWeight = float3(0.0f, 0.0f, 0.0f);
    result.throughDistance = 0.0f;
    result.branchOrigin = float3(0.0f, 0.0f, 0.0f);
    result.branchDirection = float3(0.0f, 0.0f, 1.0f);
    result.branchWeight = float3(0.0f, 0.0f, 0.0f);
    result.branchPdf = 0.0f;
    result.branchDiffuse = float3(0.0f, 0.0f, 0.0f);
    result.branchVertex = float3(0.0f, 0.0f, 0.0f);
    result.branchTree = false;
    result.branchMedium = kInvalidIndex;
    result.refractWeight = float3(0.0f, 0.0f, 0.0f);
    result.refractDirection = float3(0.0f, 0.0f, 1.0f);
    result.refractPosition = float3(0.0f, 0.0f, 0.0f);
    result.refractScatters = false;
    result.refractHit.hit = false;
    result.refractHit.t = 0.0f;
    result.refractHit.instance = kInvalidIndex;
    result.refractHit.primitive = 0u;
    result.refractHit.barycentrics = float2(0.0f, 0.0f);
    result.refractMedium = kInvalidIndex;
    result.refractRoughness = 0.0f;
    result.refractFirst = false;
#endif
    // The split: the path beyond the first vertex (from `reflectedFrom` on) by the parts of the BSDF
    // sample it continued with. The first vertex's next event estimation is in neither: the direct
    // light passes the denoiser (docs/architecture.md §8.14).
    bool signals = (params.flags & kFlagSignals) != 0u;
    // The diffuse lobe's part of the first vertex's next event estimation of the emissive triangles too
    // (kFlagDirectSignals). Not the specular part (sharp highlights of small lights, which the specular
    // filter smeared: veach_mis lost 5% of its light) nor the sun's (its sharp shadows washed out;
    // docs/architecture.md §8.14).
    bool directSignals = signals && (params.flags & kFlagDirectSignals) != 0u;
    bool reflected = false;
    float3 reflectedFrom = float3(0.0f, 0.0f, 0.0f);
    float3 reflectedDirectFrom = float3(0.0f, 0.0f, 0.0f); // directRadiance at that point
    float3 diffuseShare = float3(0.0f, 0.0f, 0.0f);

    bool useNee = params.lightCount > 0u && (params.flags & kFlagNoNee) == 0u && (params.flags & kFlagFurnace) == 0u;
    bool sunNee = HasSun(params.sky) && (params.flags & (kFlagNoNee | kFlagFurnace)) == 0u;
    float sunPdf = sunNee ? 1.0f / SunSolidAngle(params.sky) : 0.0f; // of sun NEE, per solid angle
    // ReSTIR DI estimates the whole direct light at the first surface (from emissive triangles): the
    // path neither samples a light there nor counts the emission its BSDF sample reaches.
    bool restir = useNee && (params.flags & kFlagReSTIR) != 0u;
    // The hybrid frame's direct light holds the sun's at the first surface (kFlagHybridDirect): likewise for the sun.
    // Not where the camera sees water or is in it: HybridSurfaces leaves those pixels' light to the paths (below).
    bool hybridSun = sunNee && (params.flags & kFlagHybridDirect) != 0u;
    // ReSTIR GI estimates the light of every path with two or more bounces, so none of it goes into
    // `radiance`. The sample that records it (kFlagRecordGi) gathers it as candidates at x2: NEE
    // there (a triangle and the sun, streamed into one by weighted reservoir sampling), and the BSDF
    // continuation, whose incoming radiance splits into the emission it reaches (triangle or sun) and
    // the rest. Other samples stop at x2.
    bool gi = AIR_PT_RESTIR_GI != 0 && (params.flags & kFlagReSTIRGI) != 0u;
    bool recordGi = gi && (params.flags & kFlagRecordGi) != 0u;
    // Another feature adds the first surface's reflection of the sky and of other surfaces' light: the
    // path ends at the hit of the first surface's BSDF sample, with what it found there of the emitters
    // and the sun's disc.
    bool externalGi = (params.flags & kFlagExternalGi) != 0u;
    float firstBsdfPdf = 0.0f; // solid angle pdf of the ray from the first surface to x2
    float x2AreaPdf = 0.0f;
    float3 x2Throughput = float3(0.0f, 0.0f, 0.0f);
    float neeWeightSum = 0.0f; // candidate 0, NEE at x2: luminances of the contributions streamed
    float neeWeight = 0.0f;    // of the one kept
    float3 neeDirection = float3(0.0f, 0.0f, 1.0f);
    float3 neeRadiance = float3(0.0f, 0.0f, 0.0f);
    float neeLightPdf = 0.0f;
    bool continued = false; // candidate 1: the BSDF continuation from x2
    float3 continuationDirection = float3(0.0f, 0.0f, 1.0f);
    float continuationPdf = 0.0f;
    float3 continuationWeight = float3(0.0f, 0.0f, 0.0f);
    float3 continuationEmission = float3(0.0f, 0.0f, 0.0f);
    float continuationLightPdf = 0.0f;
    float3 continuationRest = float3(0.0f, 0.0f, 0.0f);
    float3 restThroughput = float3(1.0f, 1.0f, 1.0f); // from x3 on, relative to the radiance reaching x2

    float3 throughput = float3(1.0f, 1.0f, 1.0f);
    float previousBsdfPdf = 0.0f; // solid angle pdf of the BSDF sample that produced `direction`, or kPdfLeaf*
    // The vertex that produced `direction` and how NEE chose lights there (for MIS).
    float3 previousPosition = origin;
    float3 previousNormal = float3(0.0f, 0.0f, 0.0f);
    bool previousTree = false;
    uint events = 0u; // scattering events in the volumes so far; `bounce` counts them as vertices
    // The first vertex sent its light beneath a subsurface material and the path goes on from where it
    // left: ReSTIR's estimates at the first surface do not cover it (they see the specular lobes).
    bool beneath = false;
    float lobeProbability = 1.0f; // of the first vertex's lobes the path took (ReSTIR GI's pdf)
    float pathRoughness = 0.0f;   // the least roughness of the vertices to come (params.regularization)
    uint firstBounce = 0u;
#if AIR_PT_WATER
    // Water (WaterTransport.hlsli): the water the ray goes through (kInvalidIndex: the air); whether the vertex the
    // ray left took the light across the water's surface in straight lines, and the share of the emitters and the sun
    // the ray may still count (waterKeep: 0 where that light was taken, the foam's share after crossing by it).
    uint medium = start.medium;
    bool straight = (params.flags & kFlagWaterBlocked) == 0u;
    bool waterNee = false; // (a path's start, the camera or a water surface, takes no light in straight lines)
    float3 waterKeep = float3(1.0f, 1.0f, 1.0f);
    bool waterFirst = false;                        // the path went through the water surface first
    // kFlagWaterRefract: a camera's path ends at its first vertex in the water (PathSample::refract*), behind the water
    // surface it went through first (bounce 1) or, the camera in water, its first (bounce 0); in clear water only
    // (WaterRefracts).
    bool refract = (params.flags & kFlagWaterRefract) != 0u && start.bounce == 0u;
    float3 waterThrough = float3(1.0f, 1.0f, 1.0f); // what reached the camera from beyond it, per unit
    float throughScale = 1.0f;                      // an image's distance behind that surface per unit
    // kFlagWaterSunOnce (real time): the walk's scattering events in water take the sun in straight lines at one of
    // them, chosen by weighted reservoir sampling by what each would take unshadowed, its light over the probability of
    // that choice (after the loop): one shadow test of three rays a walk instead of one at every event, unbiased.
    bool sunOnce = (params.flags & kFlagWaterSunOnce) != 0u;
    float sunOnceSum = 0.0f;                         // the events' weights so far
    uint sunOnceSeed = 0u;                           // the random state the chosen one drew its direction from
    float3 sunOncePosition = float3(0.0f, 0.0f, 0.0f);
    float3 sunOnceScale = float3(0.0f, 0.0f, 0.0f);  // its throughput times its phase function, over its weight
    uint sunOnceMedium = kInvalidIndex;              // its water, and kSunOnce* bits
    firstBounce = start.bounce;
    previousBsdfPdf = start.bsdfPdf;
    previousPosition = start.vertex;
    previousTree = start.tree;
    if (medium != kInvalidIndex && start.bounce == 0u)
    {
        // The camera is in water: the pixel is the path's alone.
        result.water = true;
        restir = false;
        gi = false;
        recordGi = false;
        externalGi = false;
        hybridSun = false;
    }
#endif

#if AIR_PT_THIN_GLASS
    bool panes = (params.flags & kFlagThinGlass) != 0u;
    uint advance = 1u;
    uint sheets = 0u;
    float paneDistance = 0.0f;
    bool paneReflection = false;
    for (uint bounce = firstBounce; bounce <= params.maxBounces + events; bounce += advance)
    {
        if (advance != 0u)
        {
            paneDistance = 0.0f;
            paneReflection = false;
        }
        advance = 1u;
#else
    for (uint bounce = firstBounce; bounce <= params.maxBounces + events; ++bounce)
    {
#endif
#if AIR_PT_WATER
        // In water, past the segments whose hits the guides describe (below), the free flight is drawn first and the
        // ray traced only that far: the same flights and hits (a hit before the flight's end is the closest one),
        // shorter rays.
        bool flightFirst = medium != kInvalidIndex && bounce > 2u;
        float flightU = 0.0f;
        HitInfo hit;
        if (flightFirst)
        {
            flightU = Rand(seed);
            float tFlight;
            float3 unused;
            WaterFreeFlight(LoadWaterMedium(medium, (params.flags & kFlagFurnace) != 0u), 1e30f, flightU, tFlight,
                            unused);
            hit = TraceClosestMasked(origin, direction, tFlight, 0xFFu);
        }
        else
        {
            hit = TraceClosest(origin, direction, bounce);
        }
#else
        HitInfo hit = TraceClosest(origin, direction, bounce);
#endif
        bool direct = bounce <= 1u;
        if (bounce == 1u && reflected)
        {
            result.reflectionDistance = hit.hit ? hit.t : kMissReflectionDistance;
        }
#if AIR_PT_WATER
        if (start.bounce == 1u && start.bsdfPdf <= kOceanMirrorBranch)
        {
            float spread = kOceanMirrorBranch - start.bsdfPdf;
            result.radiance = OceanReflection(params, origin, direction, hit, spread);
            result.directRadiance = result.radiance;
            result.bounces = hit.hit ? 2u : 1u;
            break;
        }
        if (bounce == 2u && waterFirst && reflected)
        {
            result.reflectionDistance = hit.hit ? hit.t : kMissReflectionDistance;
        }
#endif
        bool beyondX2 = gi && bounce >= 2u; // light found here is the continuation candidate's
#if AIR_PT_WATER
        if (medium != kInvalidIndex)
        {
            // In water: the segment is dimmed, or the path scatters in the water before its end.
            WaterMedium water = LoadWaterMedium(medium, (params.flags & kFlagFurnace) != 0u);
            if (bounce == 1u && waterFirst && params.waterBody > 0.0f && result.hitDistance > params.waterBody &&
                (params.flags & kFlagFurnace) == 0u)
            {
                // Far water seen from the air: the body's term instead of the paths through it (biased), the guides
                // as the paths would leave them.
                result.waterTransmittance = WaterTransmittance(water, hit.hit ? hit.t : 1e30f);
                waterThrough *= result.waterTransmittance;
                result.throughShare *= Luminance(result.waterTransmittance);
                float depth = 1e30f;
                float3 bed = float3(0.0f, 0.0f, 0.0f);
                if (hit.hit)
                {
                    Surface floor = LoadSurface(hit, direction, params, kSurfaceCoarse);
                    RecordThrough(result, floor, direction, waterThrough, hit.t * throughScale);
                    if (floor.water == kInvalidIndex) // (else a wave's underside: no bed found)
                    {
                        depth = hit.t * abs(direction.y);
                        bed = floor.material.baseColor * (1.0f - floor.material.metallic);
                    }
                }
                result.radiance +=
                    throughput * WaterBodyLight(params, medium, water, previousPosition, origin, depth, bed, seed);
                break;
            }
            float tWater;
            float3 flight;
            bool scatters =
                WaterFreeFlight(water, hit.hit ? hit.t : 1e30f, flightFirst ? flightU : Rand(seed), tWater, flight);
            throughput *= flight;
            if (beyondX2)
            {
                restThroughput *= flight;
            }
            if (bounce == 0u || (bounce == 1u && waterFirst))
            {
                result.waterTransmittance = WaterTransmittance(water, hit.hit ? hit.t : 1e30f);
                waterThrough *= result.waterTransmittance;
                result.throughShare *= Luminance(result.waterTransmittance);
            }
            if (scatters && bounce == 1u && waterFirst && hit.hit)
            {
                // The guides' surface behind the water all the same (they must not change with the flights).
                RecordThrough(result, LoadSurface(hit, direction, params, kSurfaceCoarse), direction, waterThrough,
                              hit.t * throughScale);
            }
            if (scatters)
            {
                float3 p = origin + direction * tWater;
                if (bounce == 0u && hit.hit)
                {
                    // The camera's ray scattered before the surface it would have met: the guides describe that
                    // surface all the same (they must not change with the flights).
                    Surface first = LoadSurface(hit, direction, params, kSurfaceDetail);
                    result.hit = true;
                    result.hitDistance = hit.t;
                    result.position = first.position;
                    result.normal = first.shadingNormal;
                    result.material = first.material;
                    GuideAlbedos(first.material, dot(first.shadingNormal, -direction), result.diffuseAlbedo,
                                 result.specularAlbedo);
                    result.instance = hit.instance;
                    result.primitive = hit.primitive;
                    result.barycentrics = hit.barycentrics;
                }
                else if (bounce == 0u)
                {
                    // Nothing behind: the guides see the medium, as the volumes' (below), a free path away.
                    result.hit = true;
                    result.hitDistance = 1.0f / max(WaterMajorant(water), 1e-6f);
                    result.position = origin + direction * result.hitDistance;
                    result.normal = -direction;
                    result.material.baseColor =
                        water.scattering / max(water.absorption + water.scattering, float3(1e-30f, 1e-30f, 1e-30f));
                    result.material.roughness = 1.0f;
                    result.material.metallic = 0.0f;
                    result.diffuseAlbedo = result.material.baseColor;
                }
                if (refract && (bounce == 0u || (bounce == 1u && waterFirst)) && events < params.volumeEvents &&
                    WaterRefracts(water))
                {
                    // The path's first vertex in the water, a point of the medium: Water.Refract's.
                    result.refractWeight = throughput;
                    result.refractDirection = direction;
                    result.refractPosition = p;
                    result.refractScatters = true;
                    result.refractMedium = medium;
                    result.refractFirst = bounce == 0u;
                    break;
                }
                if (events == params.volumeEvents)
                {
                    break; // the walk is too long: its light is lost
                }
                ++events;
                result.bounces = bounce + 1u;
                bool lightTree = bounce < params.lightTreeBounces;
                float3 light = float3(0.0f, 0.0f, 0.0f);
                float3 wi;
                float dist;
                float lightPdf;
                if (useNee)
                {
                    EmitterPoint emitter = SampleEmitter(params, p, float3(0.0f, 0.0f, 0.0f), lightTree, seed);
                    if (EmitterSeenFrom(emitter, p, wi, dist, lightPdf))
                    {
                        bool crossed;
                        float3 pass = WaterShadow(params, medium, p, wi, wi, dist * (1.0f - 1e-4f), true, crossed);
                        float phase = WaterPhase(water, dot(direction, wi));
                        float weight = crossed ? 1.0f : PowerHeuristic(lightPdf, phase);
                        light += emitter.radiance * pass * (phase * weight / lightPdf);
                    }
                }
                if (sunNee && sunOnce && !beyondX2)
                {
                    // kFlagWaterSunOnce: this event takes the walk's one look at the sun (after the loop) with the
                    // share of its weight in the events' so far, what it would take unshadowed (weighted reservoir
                    // sampling; its light then over that share).
                    uint drawn = seed;
                    float3 wiAir;
                    float factor;
                    float3 wiSun = WaterSunDirection(params, medium, seed, wiAir, factor);
                    float3 scale = throughput * WaterPhase(water, dot(direction, wiSun));
                    float weight = Luminance(scale) * factor;
                    sunOnceSum += weight;
                    if (weight > 0.0f && Rand(seed) * sunOnceSum < weight)
                    {
                        sunOnceSeed = drawn;
                        sunOncePosition = p;
                        sunOnceScale = scale / weight;
                        sunOnceMedium = medium | (bounce == 0u ? kSunOnceDirect : 0u) |
                                        (bounce == 0u || (bounce == 1u && waterFirst) ? kSunOnceFirst : 0u);
                    }
                }
                else if (sunNee)
                {
                    float3 sun = WaterSun(params, medium, p, seed, wi);
                    light += sun * WaterPhase(water, dot(direction, wi));
                }
                if (beyondX2)
                {
                    continuationRest += restThroughput * light;
                }
                else
                {
                    result.radiance += throughput * light;
                    if (bounce == 0u)
                    {
                        result.directRadiance += throughput * light;
                    }
                }
                float3 next = SampleWaterPhase(water, direction, Rand2(seed));
                if (bounce == 0u || (bounce == 1u && waterFirst))
                {
                    reflected = true; // a medium reflects like a diffuse surface
                    reflectedFrom = result.radiance;
                    reflectedDirectFrom = result.directRadiance;
                    diffuseShare = float3(1.0f, 1.0f, 1.0f);
                }
                previousBsdfPdf = WaterPhase(water, dot(direction, next));
                previousPosition = p;
                previousNormal = float3(0.0f, 0.0f, 0.0f);
                previousTree = lightTree;
                waterNee = straight && (useNee || sunNee);
                waterKeep = float3(1.0f, 1.0f, 1.0f);
                origin = p;
                direction = next;
                float survive = MaxComponent(throughput) * params.waterRoulette;
                if (survive < 1.0f)
                {
                    if (Rand(seed) >= survive)
                    {
                        break;
                    }
                    throughput /= survive;
                    if (beyondX2)
                    {
                        restThroughput /= survive;
                    }
                }
                continue;
            }
        }
#endif

#if AIR_PT_VOLUME
        // The volumes: a real collision before the surface (or before the ray leaves the scene)
        // scatters the path there, as the volume it is in does.
        float tVolume = 0.0f;
        ScatterMedium volume;
        if ((params.volumeCount > 0u || params.fogCount > 0u) &&
            VolumesCollision(params, origin, direction, hit.hit ? hit.t : 1e30f, seed, tVolume, volume))
        {
            float3 p = origin + direction * tVolume;
            float albedo = (params.flags & kFlagFurnace) != 0u ? 1.0f : volume.albedo;
            if (bounce == 0u)
            {
                result.hit = true;
                result.hitDistance = tVolume;
                result.position = p;
                result.normal = -direction;
                result.material.baseColor = float3(albedo, albedo, albedo);
                result.material.roughness = 1.0f;
                result.material.metallic = 0.0f;
                result.diffuseAlbedo = result.material.baseColor;
            }
            if (events == params.volumeEvents)
            {
                break; // the walk is too long: its light is lost
            }
            ++events;
            result.bounces = bounce + 1u;
            throughput *= albedo;
            bool lightTree = bounce < params.lightTreeBounces;
            if (useNee)
            {
                // One point on one emissive triangle, through the volumes and past the surfaces.
                float uLight = Rand(seed);
                float uAlias = Rand(seed);
                float2 uPoint = Rand2(seed);
                LightTriangle light = LoadLight(0u);
                float pmf = 0.0f;
                if (lightTree)
                {
                    LightChoice choice = SampleLightTree(p, float3(0.0f, 0.0f, 0.0f), uLight);
                    if (choice.light != kInvalidIndex)
                    {
                        light = LoadLight(choice.light);
                        pmf = choice.pmf;
                    }
                }
                else
                {
                    light = SampleLight(uLight, uAlias, params.lightCount);
                    pmf = light.probability;
                }
                float2 b = SampleTriangle(uPoint);
                float3 toLight = light.p0 + light.e1 * b.x + light.e2 * b.y - p;
                float dist = length(toLight);
                float3 wi = toLight / dist;
                float cosLight = dot(-wi, normalize(cross(light.e1, light.e2)));
                float lightPdf = pmf > 0.0f ? LightPdf(pmf, light.area, dist, cosLight) : 0.0f;
                if (lightPdf > 0.0f && TraceVisible(p, wi, dist * (1.0f - 1e-4f)))
                {
                    float phase = MediumPhase(volume, dot(direction, wi));
                    float transmittance = VolumesTransmittance(params, p, wi, dist, seed);
                    float3 contribution =
                        throughput * light.radiance * (phase * transmittance * PowerHeuristic(lightPdf, phase) / lightPdf);
                    result.radiance += contribution;
                    if (bounce == 0u)
                    {
                        result.directRadiance += contribution;
                    }
                }
            }
            if (sunNee)
            {
                float3 wi = SampleSunDirection(params.sky, Rand2(seed));
                if (TraceVisible(p, wi, 1e30f))
                {
                    float phase = MediumPhase(volume, dot(direction, wi));
                    // One estimate after the other: the operands of * are unsequenced in C++.
                    float transmittance = VolumesTransmittance(params, p, wi, 1e30f, seed);
                    transmittance *= CloudSunTransmittance(params, p, wi, seed);
                    float3 contribution = throughput * params.sky.sunRadiance *
                                          (phase * transmittance * PowerHeuristic(sunPdf, phase) / sunPdf);
                    result.radiance += contribution;
                    if (bounce == 0u)
                    {
                        result.directRadiance += contribution;
                    }
                }
            }
            // Continue along a direction the phase function chose.
            float3 next = SampleHgDirection(volume.anisotropy, direction, Rand2(seed));
            if (bounce == 0u)
            {
                reflected = true; // a medium reflects like a diffuse surface
                reflectedFrom = result.radiance;
                diffuseShare = float3(1.0f, 1.0f, 1.0f);
            }
            previousBsdfPdf = MediumPhase(volume, dot(direction, next));
            previousPosition = p;
            previousNormal = float3(0.0f, 0.0f, 0.0f);
            previousTree = lightTree;
            origin = p;
            direction = next;
            float survive = MaxComponent(throughput) * 4.0f;
            if (survive < 1.0f)
            {
                if (Rand(seed) >= survive)
                {
                    break;
                }
                throughput /= survive;
            }
            continue;
        }
#endif
        // Misses go on through the clouds; a ray that reaches above their base before its surface (one
        // from above it, or to a mountain reaching into the layer) may meet them first. The altitude along
        // a ray is convex (the planet curves away under it): its highest point is one of the two ends.
        Escape escape;
        escape.sun = float3(0.0f, 0.0f, 0.0f);
        escape.rest = float3(0.0f, 0.0f, 0.0f);
        escape.surface = true;
        bool cloudMaps = (params.flags & kFlagCloudMaps) != 0u;
        bool throughClouds = params.clouds.enabled != 0u && hit.hit && !cloudMaps &&
                             max(CloudAltitude(origin), CloudAltitude(origin + direction * hit.t)) >
                                 params.clouds.bottom;
        if (!hit.hit || throughClouds)
        {
            bool camera = bounce == 0u && (params.flags & kFlagProbe) == 0u;
            escape = EscapeRadiance(params, origin, direction, hit.hit ? hit.t : 1e30f, camera, seed);
        }
        if (!hit.hit || !escape.surface)
        {
            // The sky and the clouds, and the sun when the ray reaches it within its disc, weighed
            // against sun NEE at the vertex the ray left.
            float3 sky = escape.rest;
            float3 sun = escape.sun;
            if (beyondX2 && bounce == 2u)
            {
                // Reached from x2: ReSTIR GI weighs the sun itself (see the emission below).
                continuationEmission = sun;
                continuationLightPdf = sunPdf;
                continuationRest += sky;
            }
            else
            {
                float sunWeight = bounce > 0u ? PowerHeuristic(previousBsdfPdf, sunPdf) : 1.0f;
                sunWeight = previousBsdfPdf < 0.0f ? (previousBsdfPdf == kPdfLeafSunTaken ? 0.0f : 1.0f) : sunWeight;
#if AIR_PT_THIN_GLASS
                // A reflected path is not sampled by straight connections to the sun.
                sunWeight = paneReflection ? 1.0f : sunWeight;
#endif
#if AIR_PT_WATER
                sun *= waterKeep;
#endif
                if (hybridSun && bounce == 1u && !beneath)
                {
                    sunWeight = 0.0f; // the hybrid frame's direct light has the whole disc
                }
#if AIR_PT_PROBE
                if (bounce == 0u && (params.flags & kFlagProbe) != 0u)
                {
                    sunWeight = 0.0f; // a probe's direct sunlight: the march's own
                }
#endif
                if (bounce == 1u && externalGi)
                {
                    sky = float3(0.0f, 0.0f, 0.0f); // the external GI's
                }
                else if (bounce == 1u)
                {
                    result.skyRadiance += throughput * sky;
                }
                float3 environment = sky + sun * sunWeight;
                if (beyondX2)
                {
                    continuationRest += restThroughput * environment;
                }
                else
                {
                    result.radiance += throughput * environment;
                    if (direct)
                    {
                        result.directRadiance += throughput * environment;
                    }
                }
            }
            break;
        }
        Surface s = LoadSurface(hit, direction, params, bounce == 0u ? kSurfaceDetail : kSurfaceCoarse);
#if AIR_PT_GRASS
        if (bounce == 0u && (params.flags & kFlagFurnace) == 0u)
        {
            GrassOverGround(s);
        }
#endif
#if AIR_PT_THIN_GLASS
        if (panes && s.waterIor < 0.0f)
        {
            // With partial coverage the remaining share shades as the original opaque surface.
            bool glass = s.paneShare >= 1.0f;
            if (!glass)
            {
                glass = Rand(seed) < s.paneShare;
            }
            if (glass)
            {
                if (++sheets > 16u)
                {
                    break; // bound paths trapped between parallel panes
                }
                PaneOptics pane = ThinPane(s, direction);
                float r = Luminance(pane.reflection);
                float t = Luminance(pane.transmission);
                if (r + t <= 0.0f)
                {
                    break;
                }
                float p = r / (r + t);
                if (p >= 1.0f || Rand(seed) < p)
                {
                    throughput *= pane.reflection / p;
                    direction = reflect(direction, s.geometricNormal);
                    origin = OffsetRayOrigin(s.position, s.geometricNormal);
                    paneReflection = true;
                }
                else
                {
                    throughput *= pane.transmission / (1.0f - p);
                    origin = OffsetRayOrigin(s.position, -s.geometricNormal);
                }
                paneDistance += hit.t;
                advance = 0u; // the pane leaves the surface bounce budget intact
                continue;
            }
        }
        hit.t += paneDistance;
#endif
        if (bounce > 0u)
        {
            Regularize(s.material, pathRoughness);
        }
        if (bounce == 0u)
        {
            result.hit = true;
            result.hitDistance = hit.t;
            result.position = s.position;
            result.normal = s.shadingNormal;
            result.material = s.material;
            result.emission = s.emission;
            GuideAlbedos(s.material, dot(s.shadingNormal, -direction), result.diffuseAlbedo, result.specularAlbedo);
#if AIR_PT_SUBSURFACE
            if (s.subsurface)
            {
                // The denoisers see the light beneath as the diffuse lobe it replaces.
                BsdfMaterial lambert = s.material;
                lambert.baseColor = s.subsurfaceColor;
                result.material = lambert;
                GuideAlbedos(lambert, dot(s.shadingNormal, -direction), result.diffuseAlbedo, result.specularAlbedo);
            }
#endif
            result.instance = hit.instance;
            result.primitive = hit.primitive;
            result.barycentrics = hit.barycentrics;
#if AIR_PT_WATER
            if (s.water != kInvalidIndex)
            {
                // A water surface first: the pixel is the path's alone.
                result.water = true;
                result.surfaceFoam = s.waterFoam;
                restir = false;
                gi = false;
                recordGi = false;
                externalGi = false;
                hybridSun = false;
            }
#endif
        }
#if AIR_PT_WATER
        if (bounce == 1u && waterFirst)
        {
            RecordThrough(result, s, direction, waterThrough, hit.t * throughScale);
        }
        if (bounce == 1u && gi && s.water != kInvalidIndex)
        {
            // ReSTIR GI does not reuse paths through water: the path gathers the light beyond this x2 itself.
            gi = false;
            recordGi = false;
        }
#endif
        if (s.seaWeight != 1.0f)
        {
            // The sea's facet in the share the ray sees it (LoadSurface): one it does not see ends the path.
            if (!(s.seaWeight > 0.0f))
            {
                break;
            }
            throughput *= s.seaWeight;
            if (beyondX2)
            {
                restThroughput *= s.seaWeight;
            }
        }
        if (bounce == 1u && recordGi)
        {
            result.gi.instance = hit.instance;
            result.gi.primitive = hit.primitive;
            result.gi.barycentrics = hit.barycentrics;
            x2AreaPdf = firstBsdfPdf * abs(dot(s.geometricNormal, direction)) / (hit.t * hit.t);
            x2Throughput = throughput;
        }

        // Emission found by the BSDF sample, weighted against NEE having found it.
#if AIR_PT_WATER
        s.emission *= waterKeep;
#endif
        // (ReSTIR DI holds the lamps' light on x1, but for what comes through a leaf.)
        bool emits = any(s.emission) && !(restir && bounce == 1u && !beneath && previousBsdfPdf >= 0.0f);
#if AIR_PT_PROBE
        if (emits && bounce == 0u && (params.flags & kFlagProbe) != 0u)
        {
            emits = !VolumeExplicitGroup(LoadLight(s.lightIndex).group); // the march's own light
        }
#endif
        if (emits)
        {
            float weight = 1.0f;
            float lightPdf = 0.0f;
            if (bounce > 0u && useNee)
            {
                LightTriangle light = LoadLight(s.lightIndex);
                float pmf = previousTree ? LightTreePmf(s.lightIndex, previousPosition, previousNormal) : light.probability;
                lightPdf = LightPdf(pmf, light.area, hit.t, dot(-direction, s.geometricNormal));
                weight = previousBsdfPdf < 0.0f ? 1.0f : PowerHeuristic(previousBsdfPdf, lightPdf);
#if AIR_PT_THIN_GLASS
                weight = paneReflection ? 1.0f : weight;
#endif
            }
            if (beyondX2 && bounce == 2u)
            {
                // Reached from x2: the MIS weight depends on the direction x2 is seen from, which
                // ReSTIR GI changes, so it keeps the unweighted emission and the light pdf.
                continuationEmission = s.emission;
                continuationLightPdf = lightPdf;
            }
            else if (beyondX2)
            {
                continuationRest += restThroughput * s.emission * weight;
            }
            else
            {
                float3 emitted = throughput * s.emission * weight;
                result.radiance += emitted;
                if (direct)
                {
                    result.directRadiance += emitted;
                }
            }
        }
        if (bounce == params.maxBounces + events || (((gi && !recordGi) || externalGi) && bounce == 1u))
        {
            break;
        }
#if AIR_PT_WATER
        if (refract && (bounce == 0u || (bounce == 1u && waterFirst)) && medium != kInvalidIndex &&
            s.water == kInvalidIndex && WaterRefracts(LoadWaterMedium(medium, false)))
        {
            // The path's first vertex in the water, a surface (its emission counted above, the guides recorded):
            // Water.Refract's.
            result.refractWeight = throughput;
            result.refractDirection = direction;
            result.refractScatters = false;
            result.refractHit = hit;
            result.refractMedium = medium;
            result.refractRoughness = pathRoughness;
            result.refractFirst = bounce == 0u;
            break;
        }
#endif
        result.bounces = bounce + 1u;

#if AIR_PT_WATER
        if (s.water != kInvalidIndex)
        {
            // A water surface (Water.hlsli): its frame's z points out of the water, along the shading normal unless
            // that sees wo from the other side than the triangle does; which side a direction lies on (and the water
            // the path goes on in) is the triangle's. Lights on both sides, the light tree without a receiver normal.
            float3 up = s.waterFront ? s.shadingNormal : -s.shadingNormal;
            float3 upGeometric = s.waterFront ? s.geometricNormal : -s.geometricNormal;
            float3 wo = -direction;
            if (dot(up, wo) * dot(upGeometric, wo) <= 0.0f)
            {
                up = upGeometric;
            }
            Frame frame = MakeFrame(up);
            float3 woLocal = ToLocal(frame, wo);
            WaterSurface w;
            w.ior = s.waterIor;
            w.alpha = RoughnessToAlpha(s.material.roughness);
            w.foam = s.waterFoam;
            w.foamColor = s.waterFoamColor;
            float3 pAir = OffsetRayOrigin(s.position, upGeometric);
            float3 pWater = OffsetRayOrigin(s.position, -upGeometric);
            bool lightTree = bounce < params.lightTreeBounces;
            // kFlagWaterSplit at the camera's surface: this path goes across, a second one takes the reflection. Not
            // seen from below: there the reflection is total outside Snell's window and the dim water's inside it
            // (the split cost 2.6 ms of coast's frame under the sea for as little flicker under DLSS).
            bool split = bounce == 0u && s.waterFront && (params.flags & kFlagWaterSplit) != 0u;
            bool sea = split && (LoadInstance(hit.instance).flags & kInstanceOcean) != 0u;
            if (split && (params.waterMirror & (sea ? kWaterMirrorSea : kWaterMirrorBodies)) != 0u &&
                (params.flags & kFlagFurnace) == 0u)
            {
                // Keep the interface and the foam together at every pixel. The existing water
                // branch carries only the exact mirror ray and receives aerial attenuation once.
                // It leaves the facets of the averaged waves that the eye sees: off the level surface it showed the
                // horizon where they mirror the sky well above it.
                float mu = saturate(woLocal.z);
                float variance = params.pixelSpread > 0.0f ? min(0.04f, s.mirrorVariance) : 0.0f;
                float2 facets = WaterFacets(mu, variance, w.ior);
                float3 facet = WaterLeaningNormal(up, wo, facets.y);
                float r = (1.0f - w.foam) * facets.x;
                if (sea)
                {
                    // Its waves hide one another too (OceanFacetWeight): with the facets' whole share the sea came out
                    // farther above the accumulated one than with the projected cosine's, estimated from the second
                    // moment and bounded by the normal-incidence case.
                    r = WaterMirrorShare(w, sqrt(mu * mu + (1.0f - mu * mu) * variance));
                }
                // The transmitted branch receives exactly the remainder.
                float3 light = OceanSunLight(params, pAir, up);
                // What falls on a body from the sky, its surroundings and the lamps is the cache's, which knows the
                // roof over an indoor pool (Water.Mirror); the sea lies open.
                bool cached = !sea && (params.waterMirror & kWaterMirrorCache) != 0u;
                if (!cached)
                {
                    light += OceanSkyLight(params, up);
                    if (useNee)
                    {
                        float3 towards;
                        float away;
                        light += WaterLampLight(params, pAir, up, lightTree, 0.0f, seed, towards, away);
                    }
                }
                float3 shown = w.foam * w.foamColor; // of the light on the surface, what the pixel shows
                float3 body = float3(0.0f, 0.0f, 0.0f);
                if (sea)
                {
                    float pixel = hit.t * params.pixelSpread / sqrt(max(.04f, abs(direction.y)));
                    body = OceanBody(params, s.water, pWater, direction, up, w.ior, LoadInstance(hit.instance), light,
                                     pixel);
                    body *= 1.0f - w.foam - r;
                }
                else
                {
                    WaterMedium water = LoadWaterMedium(s.water, false);
                    WaterUnder under = TraceWaterUnder(water, w.ior, pWater, direction, up, upGeometric);
                    // The bed's own light: Water.Refract's, or closed here with the light at the surface.
                    bool shaded = refract && under.bed.hit && !under.leaves && WaterRefracts(water);
                    float share = 1.0f - w.foam - r;
                    float gain = 1.0f / (w.ior * w.ior); // radiance spreads as it leaves the water
                    float3 back = under.scattered;       // of the light on the surface, what comes back through it
                    float3 pass = under.pass;
                    if (under.leaves)
                    {
                        // What lies past the water's far side, taken as steep as this one, comes in through it.
                        pass *= w.ior * w.ior * (1.0f - facets.x);
                    }
                    result.waterTransmittance = under.pass;
                    result.throughShare = share * Luminance(under.pass);
                    if (under.bed.hit)
                    {
                        // Its textures over the pixel's footprint at the whole way's length.
                        HitInfo bed = under.bed;
                        bed.t += hit.t;
                        Surface bottom = LoadSurface(bed, under.direction, params, kSurfaceDetail);
                        RecordThrough(result, bottom, under.direction, throughput * (share * gain) * pass,
                                      under.bed.t / w.ior);
                        body = pass * bottom.emission;
                        float3 albedo = bottom.material.baseColor * (1.0f - bottom.material.metallic);
                        if (shaded)
                        {
                            result.refractWeight = throughput * (share * gain) * pass;
                            result.refractDirection = under.direction;
                            result.refractScatters = false;
                            result.refractHit = bed;
                            result.refractMedium = s.water;
                            result.refractRoughness = 0.0f;
                            result.refractFirst = false;
                        }
                        else if (under.leaves)
                        {
                            back += pass * albedo;
                        }
                        else
                        {
                            // What the surface returns to a diffuse bed from below (WaterBodyReflectance) makes the
                            // way there and back again.
                            float3 there = under.down / 0.934f;
                            back += pass * under.down * albedo / (1.0f - 0.46f * albedo * there * there);
                        }
                    }
                    else if (under.leaves)
                    {
                        // Two faces alike: the ray leaves for the sky the way it came.
                        float3 beyond = pWater + (under.distance + 0.01f) * under.direction;
                        body = pass * OceanSky(params, beyond, direction, 0.0f);
                    }
                    body *= share * gain;
                    shown += share * gain * back;
                }
                result.branchDiffuse = cached ? throughput * shown : float3(0.0f, 0.0f, 0.0f);
                float3 returned = throughput * (shown * light + body);
                result.radiance += returned;
                result.directRadiance += returned;
                result.mirrored = true;
                float3 ray = reflect(direction, facet);
                // A shading normal can send a grazing ray into its own triangle.
                ray += max(0.0f, 0.001f - dot(ray, upGeometric)) * upGeometric;
                result.branchOrigin = pAir;
                result.branchDirection = normalize(ray);
                result.branchWeight = throughput * r;
                // Reflection doubles a small facet rotation. Split total
                // slope variance between the two tangent directions.
                float spread = min(0.19f, sqrt(2.0f * variance));
                result.branchPdf = kOceanMirrorBranch - (params.pixelSpread > 0.0f ? spread : 0.0f);
                result.branchVertex = upGeometric; // (a mirror ray's: WaterBranch)
                result.branchTree = false;
                result.branchMedium = kInvalidIndex;
                break;
            }
            // The vertex the ray left (in this water) took the light from the air across this surface in straight
            // lines: of that light only what the foam lets through is left here (taken).
            bool taken = waterNee && !s.waterFront;
            float3 light = float3(0.0f, 0.0f, 0.0f); // next event estimation's, per unit of throughput
            float3 wi;
            float dist;
            float lightPdf;
            if (useNee)
            {
                // The light tree without a receiver normal (the surface passes light both ways), as previousNormal.
                EmitterPoint emitter = SampleEmitter(params, s.position, float3(0.0f, 0.0f, 0.0f), lightTree, seed);
                bool air = dot(emitter.position - s.position, upGeometric) > 0.0f;
                float3 wiLocal = float3(0.0f, 0.0f, 0.0f);
                BsdfEval e;
                e.fCos = float3(0.0f, 0.0f, 0.0f);
                e.fCosDiffuse = float3(0.0f, 0.0f, 0.0f);
                e.pdf = 0.0f;
                if (EmitterSeenFrom(emitter, air ? pAir : pWater, wi, dist, lightPdf))
                {
                    wiLocal = ToLocal(frame, wi);
                    e = EvaluateWater(w, woLocal, wiLocal);
                }
                float3 fCos = taken && air ? e.fCosDiffuse : e.fCos;
                if (wiLocal.z * dot(wi, upGeometric) > 0.0f && any(fCos))
                {
                    // A light on the water's side counts only in this water, dimmed along the way: one beyond another
                    // water surface is the next vertex's, where the ray across this water meets that surface. (Straight
                    // lines from a surface would meet its sharp lobes at random, without MIS, and take light the next
                    // surface's vertex counts again.)
                    float shadow = dist * (1.0f - 1e-4f);
                    float3 pass = float3(0.0f, 0.0f, 0.0f);
                    if (air)
                    {
                        float t = TraceVisible(pAir, wi, shadow)
                                      ? LightTransmittance(params, LoadLight(0u), pAir, wi, dist, seed)
                                      : 0.0f;
                        pass = float3(t, t, t);
                    }
                    else if (TraceVisible(pWater, wi, shadow))
                    {
                        pass = WaterTransmittance(LoadWaterMedium(s.water, false), shadow); // (no NEE in a furnace)
                    }
                    bool sameSide = air == s.waterFront;
                    float bsdfPdf = split ? WaterSidePdf(w, woLocal, wiLocal, sameSide) : e.pdf;
                    light += fCos * emitter.radiance * pass * (PowerHeuristic(lightPdf, bsdfPdf) / lightPdf);
                }
            }
            if (sunNee)
            {
                float3 wiSun = SampleSunDirection(params.sky, Rand2(seed));
                float3 wiLocal = ToLocal(frame, wiSun);
                BsdfEval e = EvaluateWater(w, woLocal, wiLocal);
                float3 fCos = taken ? e.fCosDiffuse : e.fCos;
                if (dot(wiSun, upGeometric) > 0.0f && wiLocal.z > 0.0f && any(fCos))
                {
                    float visible = SunVisibility(pAir, wiSun, upGeometric, bounce);
                    if (visible > 0.0f && !WavesHideSun(pAir, wiSun))
                    {
                        // One estimate after the other: the operands of * are unsequenced in C++.
                        float t = visible * CloudSunTransmittance(params, pAir, wiSun, seed);
                        t *= SunTransmittance(params, pAir, wiSun, seed);
                        float bsdfPdf = split ? WaterSidePdf(w, woLocal, wiLocal, s.waterFront) : e.pdf;
                        light += fCos * params.sky.sunRadiance * (t * PowerHeuristic(sunPdf, bsdfPdf) / sunPdf);
                    }
                }
            }
            if (beyondX2)
            {
                continuationRest += restThroughput * light;
            }
            else
            {
                result.radiance += throughput * light;
                if (bounce == 0u)
                {
                    result.directRadiance += throughput * light;
                }
            }

            if (split)
            {
                // The reflection's path: run by the kernel (TracePathFrom), from wo's side of the surface.
                float uBranch = Rand(seed);
                float2 uReflection = Rand2(seed);
                BsdfSample r = SampleWaterSide(w, woLocal, uBranch, uReflection, true);
                float3 wiBranch = ToWorld(frame, r.wi);
                if (r.valid && dot(wiBranch, upGeometric) * dot(wo, upGeometric) > 0.0f)
                {
                    result.branchOrigin = s.waterFront ? pAir : pWater;
                    result.branchDirection = wiBranch;
                    result.branchWeight = throughput * r.weight;
                    result.branchPdf = r.pdf;
                    result.branchVertex = s.position;
                    result.branchTree = lightTree;
                    result.branchMedium = s.waterFront ? kInvalidIndex : s.water;
                }
            }
            float uLobe = Rand(seed);
            float2 u = Rand2(seed);
            BsdfSample bs;
            if (split) // (HLSL has no conditional operator on structs)
            {
                bs = SampleWaterSide(w, woLocal, uLobe, u, false);
            }
            else
            {
                bs = SampleWater(w, woLocal, uLobe, u);
            }
            float3 wiWorld = ToWorld(frame, bs.wi);
            bool across = dot(wiWorld, upGeometric) * dot(wo, upGeometric) < 0.0f;
            if (!bs.valid || (bs.wi.z * woLocal.z < 0.0f) != across)
            {
                break; // the shading normal sent the ray to the other side than the triangle does
            }
            bool intoWater = across == s.waterFront;
            if (bounce == 0u)
            {
                // Across, the surface behind (what the guides describe there) takes the first vertex's part in the
                // signals; the reflection passes them as the direct light does.
                reflected = !across;
                reflectedFrom = result.radiance;
                reflectedDirectFrom = result.directRadiance;
                diffuseShare = bs.diffuseWeight / max(bs.weight, float3(1e-30f, 1e-30f, 1e-30f));
                waterFirst = across;
                waterThrough *= bs.weight;
                throughScale = s.waterFront ? 1.0f / w.ior : w.ior;
                result.throughShare = (1.0f - w.foam) * (1.0f - FrDielectric(woLocal.z, w.ior));
            }
            throughput *= bs.weight;
            if (beyondX2)
            {
                restThroughput *= bs.weight;
            }
            if (params.regularization > 0.0f)
            {
                float diffuse = saturate(Luminance(bs.diffuseWeight) / max(Luminance(bs.weight), 1e-30f));
                pathRoughness = max(pathRoughness, params.regularization * lerp(s.material.roughness, 1.0f, diffuse));
            }
            // Across into the air after the straight lines took the interface's part: the foam's share of what
            // this sample reaches of the emitters and the sun is left.
            waterKeep = taken && across ? bs.diffuseWeight / max(bs.weight, float3(1e-30f, 1e-30f, 1e-30f))
                                        : float3(1.0f, 1.0f, 1.0f);
            waterNee = false; // (this vertex took nothing beyond another water surface)
            medium = intoWater ? s.water : kInvalidIndex;
            previousBsdfPdf = bs.pdf;
            previousPosition = s.position;
            previousNormal = float3(0.0f, 0.0f, 0.0f);
            previousTree = lightTree;
            origin = intoWater ? pWater : pAir;
            direction = wiWorld;
            if (bounce >= 3u)
            {
                float survive = min(MaxComponent(throughput), 0.95f);
                if (Rand(seed) >= survive)
                {
                    break;
                }
                throughput /= survive;
                restThroughput /= survive;
            }
            continue;
        }
#endif

#if AIR_PT_SUBSURFACE
        // A subsurface material: its specular lobes here (s.material), or the light that enters, carried
        // to where it leaves, which becomes the vertex. The choice is by the lobes' energy towards wo.
        if (s.subsurface)
        {
            float muO = saturate(dot(s.shadingNormal, -direction));
            float eso = DielectricEs(s.material, muO, max(s.material.roughness, kMinRoughness));
            float enter = (1.0f - eso) * max(Luminance(s.subsurfaceColor), 0.0f);
            float q = clamp(enter / max(enter + eso, 1e-6f), 0.1f, 0.9f);
            if (Rand(seed) < q)
            {
                Surface exit;
                float3 weight;
                if (!SubsurfaceTransport(params, s, hit.instance, seed, exit, weight))
                {
                    break;
                }
                throughput *= weight * ((1.0f - eso) / q);
                s = exit;
                direction = -exit.shadingNormal; // the exit lobe does not depend on wo
                if (bounce == 0u)
                {
                    // Not ReSTIR's: the path gathers this light itself, all of it the diffuse lobe's.
                    beneath = true;
                    gi = false;
                    recordGi = false;
                    reflected = true;
                    reflectedFrom = result.radiance;
                    reflectedDirectFrom = result.directRadiance;
                    diffuseShare = float3(1.0f, 1.0f, 1.0f);
                }
            }
            else
            {
                throughput /= 1.0f - q;
                if (bounce == 0u)
                {
                    lobeProbability = 1.0f - q;
                }
            }
        }
#endif

        float3 ns = s.shadingNormal;
        float3 ng = s.geometricNormal;
        float3 wo = -direction;
        if (dot(ns, wo) <= 0.0f)
        {
            ns = ng; // the interpolated normal faces away from the viewer: fall back to the facet
        }
        Frame frame = MakeFrame(ns);
        // The BSDF is prepared per call below: keeping a BsdfContext alive across the shadow ray
        // costs registers, which measured slower than repeating its cached LUT lookups.
        float3 woLocal = ToLocal(frame, wo);
        float3 ngLocal = ToLocal(frame, ng);
        float3 rayOrigin = OffsetRayOrigin(s.position, ng);
        bool lightTree = bounce < params.lightTreeBounces;
        bool airNee = true;
#if AIR_PT_WATER
        airNee = medium == kInvalidIndex;
#endif
        // FrameData::sunAlone: the sun's sample takes the whole disc and the path ends after it (the first vertex's BSDF
        // sample would look for nothing else: an external GI takes the rest, and nothing emits).
        bool sunAlone = params.sunAlone && externalGi && bounce == 0u && airNee && !beneath &&
                        !gi && !useNee && SunAlone(s.material);
#if AIR_PT_SUBSURFACE
        sunAlone = sunAlone && !s.subsurface;
#endif
        if (sunAlone && sunNee)
        {
            // Where the BSDF's sample would find the disc with a weight that counts, it keeps it.
            float3 centre = ToLocal(frame, params.sky.sunDirection);
            float pdf = centre.z > 0.0f ? EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, centre).pdf : 0.0f;
            sunAlone = pdf < kSunAlonePdfShare * sunPdf;
        }
#if AIR_PT_WATER
        if (!airNee)
        {
            // In water (WaterTransport.hlsli): shadow rays through the water and across its surface in straight
            // lines, the sun refracted by a level surface.
            float3 light = float3(0.0f, 0.0f, 0.0f);
            float3 lightDiffuse = float3(0.0f, 0.0f, 0.0f);
            float3 wi;
            float dist;
            float lightPdf;
            if (useNee)
            {
                EmitterPoint emitter = SampleEmitter(params, s.position, ns, lightTree, seed);
                BsdfEval e;
                e.fCos = float3(0.0f, 0.0f, 0.0f);
                e.fCosDiffuse = float3(0.0f, 0.0f, 0.0f);
                e.pdf = 0.0f;
                if (EmitterSeenFrom(emitter, rayOrigin, wi, dist, lightPdf) && dot(wi, ng) > 0.0f)
                {
                    e = EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, ToLocal(frame, wi));
                }
                if (any(e.fCos))
                {
                    bool crossed;
                    float3 pass = WaterShadow(params, medium, rayOrigin, wi, wi, dist * (1.0f - 1e-4f), true, crossed);
                    float weight = crossed ? 1.0f : PowerHeuristic(lightPdf, e.pdf);
                    float3 c = emitter.radiance * pass * (weight / lightPdf);
                    light += e.fCos * c;
                    lightDiffuse += e.fCosDiffuse * c;
                }
            }
            if (sunNee)
            {
                float3 sun = WaterSun(params, medium, rayOrigin, seed, wi);
                if (any(sun) && dot(wi, ng) > 0.0f)
                {
                    light += EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, ToLocal(frame, wi)).fCos * sun;
                }
            }
            if (beyondX2)
            {
                continuationRest += restThroughput * light;
            }
            else
            {
                result.radiance += throughput * light;
                if (bounce == 0u)
                {
                    result.directRadiance += throughput * light;
                }
                if (directSignals && (bounce == 0u || (bounce == 1u && waterFirst)))
                {
                    result.diffuseRadiance += throughput * lightDiffuse;
                }
            }
        }
#endif

        // Next event estimation: one point on one emissive triangle.
        if (airNee && useNee && !(restir && bounce == 0u && !beneath))
        {
            float uLight = Rand(seed);
            float uAlias = Rand(seed); // drawn in both modes: the random sequence stays the same
            float2 uPoint = Rand2(seed);
            LightTriangle light = LoadLight(0u); // the list has an entry even without lights
            float pmf = 0.0f;
            if (lightTree)
            {
                LightChoice choice = SampleLightTree(s.position, ns, uLight);
                if (choice.light != kInvalidIndex)
                {
                    light = LoadLight(choice.light);
                    pmf = choice.pmf;
                }
            }
            else
            {
                light = SampleLight(uLight, uAlias, params.lightCount);
                pmf = light.probability;
            }
            float2 b = SampleTriangle(uPoint);
            float3 lightPoint = light.p0 + light.e1 * b.x + light.e2 * b.y;
            float3 toLight = lightPoint - rayOrigin;
            float dist = length(toLight);
            float3 wi = toLight / dist;
            float3 lightNormal = normalize(cross(light.e1, light.e2));
            float cosLight = dot(-wi, lightNormal);
            if (pmf > 0.0f && cosLight > 0.0f && dot(wi, ng) > 0.0f)
            {
                BsdfEval e = EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, ToLocal(frame, wi));
                float lightPdf = LightPdf(pmf, light.area, dist, cosLight);
#if AIR_PT_THIN_GLASS
                bool visible = any(e.fCos) && lightPdf > 0.0f;
                if (visible && panes)
                {
                    light.radiance *= PaneShadow(rayOrigin, wi, dist * (1.0f - 1e-4f), params);
                    visible = any(light.radiance);
                }
                else if (visible)
                {
                    visible = TraceVisible(rayOrigin, wi, dist * (1.0f - 1e-4f));
                }
                if (visible)
#else
                if (any(e.fCos) && lightPdf > 0.0f && TraceVisible(rayOrigin, wi, dist * (1.0f - 1e-4f)))
#endif
                {
                    float weight =
                        PowerHeuristic(lightPdf, e.pdf) * LightTransmittance(params, light, rayOrigin, wi, dist, seed);
                    float3 contribution = throughput * e.fCos * light.radiance * (weight / lightPdf);
                    if (gi && bounce == 1u)
                    {
                        float w = Luminance(contribution);
                        neeWeightSum += w;
                        if (Rand(seed) * neeWeightSum < w)
                        {
                            neeWeight = w;
                            neeDirection = wi;
                            neeRadiance = light.radiance;
                            neeLightPdf = lightPdf;
                        }
                    }
                    else if (beyondX2)
                    {
                        continuationRest += restThroughput * e.fCos * light.radiance * (weight / lightPdf);
                    }
                    else
                    {
                        result.radiance += contribution;
                        if (bounce == 0u)
                        {
                            result.directRadiance += contribution;
                            if (directSignals && !beneath)
                            {
                                result.diffuseRadiance += throughput * e.fCosDiffuse * light.radiance * (weight / lightPdf);
                            }
                        }
                    }
                }
            }
        }

        // The sun: one direction within its disc, through the clouds. (ReSTIR DI only takes over
        // the triangles.)
        if (airNee && sunNee && !(hybridSun && bounce == 0u && !beneath))
        {
            float2 uSun = Rand2(seed);
            float3 wi = SampleSunDirection(params.sky, uSun);
            // Through a thin leaf from behind (Surface::translucency): diffuse transmission, which the BSDF never
            // samples (its MIS weight is 1).
            bool through = dot(wi, ng) <= 0.0f && s.translucency > 0.0f;
            if (dot(wi, ng) > 0.0f || through)
            {
                BsdfEval e;
                float3 sunOrigin = rayOrigin;
                if (through)
                {
                    float mu = abs(dot(wi, s.shadingNormal));
                    e.fCos = LeafTransmittance(s.material, s.translucency, mu) * (kInvPi * mu);
                    e.fCosDiffuse = e.fCos;
                    e.pdf = 0.0f;
                    sunOrigin = OffsetRayOrigin(s.position, -ng);
                }
                else
                {
                    e = EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, ToLocal(frame, wi));
                }
#if AIR_PT_GRASS
                if (s.grass != 0u)
                {
                    // (Its weight stays the BSDF's: the light a sampled direction finds in the sun is that of a plain
                    // surface.)
                    if (!through)
                    {
                        e.fCos = EvaluateSurfaceBsdf(GrassPlainMaterial(s), woLocal, ngLocal, ToLocal(frame, wi)).fCos;
                    }
                    e.fCos = GrassSun(s, e.fCos, wo, wi);
                }
#endif
#if AIR_PT_THIN_GLASS
                float3 paneTint = float3(1.0f, 1.0f, 1.0f);
                float visible = 0.0f;
                if (any(e.fCos) && panes)
                {
                    paneTint = PaneShadow(sunOrigin, wi, 1e30f, params);
                    visible = any(paneTint) ? 1.0f : 0.0f;
                }
                else if (any(e.fCos))
                {
                    visible = SunVisibility(sunOrigin, wi, through ? -ng : ng, bounce);
                }
#else
                float visible = any(e.fCos) ? SunVisibility(sunOrigin, wi, through ? -ng : ng, bounce) : 0.0f;
#endif
                if (visible > 0.0f)
                {
                    // One estimate after the other: the operands of * are unsequenced in C++.
                    float transmittance = visible * CloudSunTransmittance(params, sunOrigin, wi, seed);
                    transmittance *= SunTransmittance(params, sunOrigin, wi, seed);
                    float3 sunRadiance = params.sky.sunRadiance * transmittance;
#if AIR_PT_THIN_GLASS
                    sunRadiance *= paneTint;
#endif
                    float weight = sunAlone ? 1.0f : PowerHeuristic(sunPdf, e.pdf);
                    float3 contribution = throughput * e.fCos * sunRadiance * (weight / sunPdf);
                    if (gi && bounce == 1u)
                    {
                        float w = Luminance(contribution);
                        neeWeightSum += w;
                        if (Rand(seed) * neeWeightSum < w)
                        {
                            neeWeight = w;
                            neeDirection = wi;
                            neeRadiance = sunRadiance;
                            neeLightPdf = sunPdf;
                        }
                    }
                    else if (beyondX2)
                    {
                        continuationRest += restThroughput * e.fCos * sunRadiance * (weight / sunPdf);
                    }
                    else
                    {
                        result.radiance += contribution;
                        if (bounce == 0u)
                        {
                            result.directRadiance += contribution;
                        }
                    }
                }
            }
        }

        if (sunAlone)
        {
            break;
        }

        // Continue the path by sampling the BSDF, or what comes through a thin leaf from behind (not for ReSTIR GI,
        // whose samples lie on the lit side).
        float behind = gi ? 0.0f : LeafBehindShare(s.material, s.translucency);
#if AIR_PT_GRASS
        behind = s.grass != 0u ? 0.0f : behind; // a raster blade's colour holds the sky's light in the sward
#endif
        bool through = behind > 0.0f && Rand(seed) < behind;
        float uLobe = Rand(seed);
        float2 u = Rand2(seed);
        BsdfSample bs = InvalidBsdfSample();
        if (through)
        {
            bs = SampleLeafBehind(s.material, s.translucency, ngLocal, u);
        }
        else
        {
            bs = SampleSurfaceBsdf(s.material, woLocal, ngLocal, uLobe, u);
        }
        if (!bs.valid)
        {
            break;
        }
        float3 wiWorld = ToWorld(frame, bs.wi);
        if (!through && dot(wiWorld, ng) <= 0.0f)
        {
            break; // shading normal sent the ray into the surface
        }
        if (behind > 0.0f)
        {
            float chosen = through ? behind : 1.0f - behind;
            bs.weight /= chosen;
            bs.diffuseWeight /= chosen;
        }
        throughput *= bs.weight;
        if (params.regularization > 0.0f)
        {
            // This vertex's roughness as the lobe it took: a diffuse bounce is as rough as it gets.
            float diffuse = saturate(Luminance(bs.diffuseWeight) / max(Luminance(bs.weight), 1e-30f));
            pathRoughness = max(pathRoughness, params.regularization * lerp(s.material.roughness, 1.0f, diffuse));
        }
        bool signalVertex = bounce == 0u;
#if AIR_PT_WATER
        signalVertex = signalVertex || (bounce == 1u && waterFirst && !reflected); // behind the camera's water
#endif
        if (signalVertex && !beneath)
        {
            reflected = true;
            reflectedFrom = result.radiance;
            reflectedDirectFrom = result.directRadiance;
            // diffuseWeight is 0 wherever weight is.
            diffuseShare = bs.diffuseWeight / max(bs.weight, float3(1e-30f, 1e-30f, 1e-30f));
        }
        if (gi && bounce == 0u)
        {
            firstBsdfPdf = bs.pdf * lobeProbability;
        }
        else if (gi && bounce == 1u)
        {
            continued = true;
            continuationDirection = wiWorld;
            continuationPdf = bs.pdf;
            continuationWeight = bs.weight;
        }
        else if (beyondX2)
        {
            restThroughput *= bs.weight;
        }
        previousBsdfPdf = !through ? bs.pdf : airNee && sunNee ? kPdfLeafSunTaken : kPdfLeaf;
        previousPosition = s.position;
        previousNormal = ns;
        previousTree = lightTree;
        origin = through ? OffsetRayOrigin(s.position, -ng) : rayOrigin;
        direction = wiWorld;
#if AIR_PT_WATER
        waterNee = !airNee && straight && !through && (useNee || sunNee); // (it looks at a leaf's lit side alone)
        waterKeep = float3(1.0f, 1.0f, 1.0f);
#endif

        if (bounce >= 3u)
        {
            float survive = min(MaxComponent(throughput), 0.95f);
            if (Rand(seed) >= survive)
            {
                break;
            }
            throughput /= survive;
            restThroughput /= survive;
        }
    }
#if AIR_PT_WATER
    if (sunOnceSum > 0.0f)
    {
        // The walk's look at the sun (kFlagWaterSunOnce) from the event chosen, its direction drawn again.
        uint sunWater = sunOnceMedium & ~(kSunOnceDirect | kSunOnceFirst);
        float3 wiAir;
        float factor;
        float3 wiSun = WaterSunDirection(params, sunWater, sunOnceSeed, wiAir, factor);
        float3 light = sunOnceScale * sunOnceSum *
                       WaterSunAlong(params, sunWater, sunOncePosition, wiSun, wiAir, factor, seed);
        result.radiance += light;
        if ((sunOnceMedium & kSunOnceDirect) != 0u)
        {
            result.directRadiance += light;
            reflectedDirectFrom += light;
        }
        if ((sunOnceMedium & kSunOnceFirst) != 0u)
        {
            reflectedFrom += light; // (the first vertex's light stays out of the denoisers' signals)
        }
    }
#endif

    // ReSTIR GI: RIS between the candidates at x2 by the luminance of what each contributes (the NEE
    // ones were already streamed into one, with their weight sum).
    if (recordGi && x2AreaPdf > 0.0f)
    {
        float continuationMis = continuationLightPdf > 0.0f ? PowerHeuristic(continuationPdf, continuationLightPdf) : 1.0f;
        float3 continuationContribution = float3(0.0f, 0.0f, 0.0f);
        if (continued)
        {
            continuationContribution =
                x2Throughput * continuationWeight * (continuationEmission * continuationMis + continuationRest);
        }
        float wContinuation = Luminance(continuationContribution);
        float total = neeWeightSum + wContinuation;
        if (total > 0.0f)
        {
            // W = sum(w) / p̂(Y), p̂(Y) being the luminance of the integrand: contribution * pdf(Y).
            bool nee = Rand(seed) * total < neeWeightSum;
            result.gi.valid = true;
            if (nee)
            {
                result.gi.strategy = 0u;
                result.gi.direction = neeDirection;
                result.gi.radianceMis = neeRadiance;
                result.gi.lightPdf = neeLightPdf;
                result.gi.weight = total / (neeWeight * x2AreaPdf * neeLightPdf);
            }
            else
            {
                result.gi.strategy = 1u;
                result.gi.direction = continuationDirection;
                result.gi.radianceMis = continuationEmission;
                result.gi.radianceFixed = continuationRest;
                result.gi.lightPdf = continuationLightPdf;
                result.gi.weight = total / (wContinuation * x2AreaPdf * continuationPdf);
            }
        }
    }
    if (signals && reflected)
    {
        float3 rest = result.radiance - reflectedFrom;
        result.diffuseRadiance += rest * diffuseShare;
        result.specularRadiance += rest * (1.0f - diffuseShare);
    }
    if (reflected)
    {
        // What the path found beyond the first vertex, less what its BSDF sample reached directly of the
        // emitters and the sun (the sky it reached stays: an external GI's).
        float3 external =
            result.radiance - reflectedFrom - (result.directRadiance - reflectedDirectFrom) + result.skyRadiance;
        result.giDiffuse = external * diffuseShare;
        result.giSpecular = external * (1.0f - diffuseShare);
    }
    return result;
}

#if AIR_PT_WATER
// A path from the camera, which may be in water (IntegratorParams::waterCamera).
PathSample TracePath(float3 origin, float3 direction, IntegratorParams params, AIR_INOUT(uint) seed)
{
    PathStart start;
    start.bounce = 0u;
    start.bsdfPdf = 0.0f;
    start.vertex = origin;
    start.tree = false;
    start.medium = params.waterCamera;
    return TracePathFrom(origin, direction, params, start, seed);
}
#endif

#endif
