// The raster grass in the integrator (AIR_PT_GRASS, docs/architecture.md §8.31): what a camera ray's first hit shows of
// it, from the pixel's record (gGrass, RasterHit.hlsli). The including shader's `g` has `frameData` and `frameSlot`.
#ifndef AIR_PT_GRASS_SURFACE_HLSLI
#define AIR_PT_GRASS_SURFACE_HLSLI

static float3 gGrassSoil; // the ground's own look under the sward (GrassOverGround)
static float gGrassSoilRoughness;

// A blade's or a plant's surface: two-sided, letting the sun through (Surface::translucency).
Surface LoadGrassSurface(HitInfo hit)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    Surface s = (Surface)0;
    s.position = frames[g.frameSlot].camera.position.xyz + GrassHitOffset(hit.primitive, hit.barycentrics);
    s.geometricNormal = gGrass.normal;
    s.shadingNormal = gGrass.normal;
    s.lightIndex = kInvalidIndex;
    s.material.baseColor = gGrass.color;
    s.material.roughness = gGrass.roughness;
    s.material.specularCut = 1.0f - gGrass.open * gGrass.mirror; // deep in the sward it mirrors other leaves, no sky
    s.material.coat = kCoatNone;
    s.translucency = gGrass.translucency;
    s.grass = kSurfaceGrassLeaf;
    return s;
}

// The ground under the sward, a pixel's first surface: darker between the blades, and where they are missing for the
// distance, the sward. Shallow water over it, within the ground's tolerance, stays water.
void GrassOverGround(inout Surface s)
{
    if (!gGrass.ground || s.waterIor > 0.0f)
    {
        return;
    }
    s.grass = kSurfaceGrassGround;
    gGrassSoil = s.material.baseColor * gGrass.open;
    gGrassSoilRoughness = s.material.roughness;
    s.material.baseColor = lerp(gGrassSoil, gGrass.color, gGrass.canopy);
    s.material.roughness = lerp(s.material.roughness, max(gGrass.roughness, 0.8f), gGrass.canopy);
    s.material.metallic *= 1.0f - gGrass.canopy;
    // Half of a sward's leaves' mirror light finds its way out.
    s.material.specularCut =
        lerp(1.0f - (1.0f - s.material.specularCut) * gGrass.open, 1.0f - 0.5f * gGrass.mirror, gGrass.canopy);
    float3 n = normalize(lerp(s.shadingNormal, gGrass.normal, gGrass.canopy));
    s.shadingNormal = dot(n, s.geometricNormal) > 0.0f ? n : s.shadingNormal;
}

// The material whose BSDF GrassSun takes as `plain`: the soil's own, not mixed with the sward's.
BsdfMaterial GrassPlainMaterial(Surface s)
{
    BsdfMaterial m = s.material;
    if (s.grass == kSurfaceGrassGround)
    {
        m.baseColor = gGrassSoil;
        m.roughness = gGrassSoilRoughness;
    }
    return m;
}

// The sun's light a surface with grass reflects towards wo from wi, times the cosine: `plain` (what its BSDF, or a
// leaf's transmission, makes of it) as far as it is a surface of its own, the mean of its leaves as far as it is not,
// in the shade of the plants around.
float3 GrassSun(Surface s, float3 plain, float3 wo, float3 wi)
{
    float gloss = GrassGloss(gGrass.roughness);
    float3 mean = s.grass == kSurfaceGrassGround
                      ? GrassCanopy(gGrass.color, gGrass.translucency, gloss, s.shadingNormal, wo, wi)
                      : GrassLeaves(gGrass.color, gGrass.translucency, gloss * gGrass.open, wo, wi);
    return lerp(plain, mean, gGrass.canopy) * gGrass.sunlit;
}

#endif
