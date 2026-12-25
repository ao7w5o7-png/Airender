// The sun's cascaded shadow maps of a rasterized first surface (kFlagRaster, FrameData::raster, PrimaryRaster,
// docs/architecture.md §8.23): the cascade a point's view distance falls in, a blocker search and a
// percentage-closer filter over the penumbra the sun's disc casts from the blockers found (PCSS: its radius
// is the blockers' distance times the tangent of the disc's angular radius). Vogel disc taps turned per pixel
// and frame (temporal filters and accumulation average them), each a bilinear comparison of four texels.
// Where that filter finds the point partly lit on a sharp shadow's edge (a penumbra narrower than
// kTracedPenumbraTexels), shadow rays across the sun's disc decide instead (RasterSettings::traceShadowEdges,
// the kernel's SunDiscVisibility): the maps keep what is plainly lit or in shadow, and the wider penumbrae.
#ifndef AIR_PT_RASTER_SHADOWS_HLSLI
#define AIR_PT_RASTER_SHADOWS_HLSLI

SamplerState gPointClamp : register(s1);

// Penumbrae narrower than this (radius, in map texels) have their edges traced (RasterSettings::traceShadowEdges).
static const float kTracedPenumbraTexels = 1.5f;
// SunShadowMapVisibility's answers besides a fraction lit: no map covers the point (a ray decides, as on
// any later bounce), or it lies on a sharp shadow's edge (rays across the sun's disc decide).
static const float kSunShadowUncovered = -1.0f;
static const float kSunShadowEdge = -2.0f;

float2 VogelDisc(uint i, uint n, float angle)
{
    float r = sqrt((float(i) + 0.5f) / float(n));
    float theta = float(i) * 2.39996323f + angle;
    return r * float2(cos(theta), sin(theta));
}

float InterleavedGradientNoise(uint2 pixel, uint frame)
{
    float2 p = float2(pixel) + 5.588238f * float(frame % 64u);
    return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
}

// How lit a point at depth `receiver` is at uv: the four texels around uv compared with it and the results
// weighted bilinearly, as a comparison sampler's linear filter would. A filter tap that only compared the
// nearest texel drew each texel's edge: steps a few pixels wide along every shadow, where a map texel
// covers several pixels.
float ShadowTap(Texture2DArray<float> shadow, float3 uvLayer, float size, float receiver)
{
    float2 st = uvLayer.xy * size - 0.5f;
    float2 corner = floor(st);
    float2 f = st - corner;
    // The 2 x 2 texels around the point between them: w (0, 0), z (1, 0), x (0, 1), y (1, 1).
    float4 depths = shadow.GatherRed(gPointClamp, float3((corner + 1.0f) / size, uvLayer.z));
    float4 lit = select(depths > receiver, 0.0f, 1.0f);
    return lerp(lerp(lit.w, lit.z, f.x), lerp(lit.x, lit.y, f.x), f.y);
}

// How much of the sun's disc point p (geometric normal n) sees, or where rays should tell: kSunShadowUncovered
// (no map covers it) or kSunShadowEdge (it lies on a sharp shadow's edge).
float SunShadowMapVisibility(RasterData r, uint maps, float3 p, float3 n, float viewDistance, uint2 pixel, uint frame)
{
    uint c = 0u;
    while (c < r.cascadeCount && viewDistance > r.cascadeEnd[c])
    {
        ++c;
    }
    if (c >= r.cascadeCount)
    {
        return kSunShadowUncovered;
    }
    float texel = r.cascadeScale[c].x;      // metres per texel
    float depthScale = r.cascadeScale[c].y; // metres per unit of depth
    float size = r.cascadeScale[c].z;
    // Off the surface along its normal, against acne where the surface tilts away from the sun.
    float4 q = float4(p + n * (1.5f * texel), 1.0f);
    float3 uvz = float3(dot(r.cascadeRows[c * 3u], q), dot(r.cascadeRows[c * 3u + 1u], q), dot(r.cascadeRows[c * 3u + 2u], q));
    if (any(uvz.xy < 0.0f) || any(uvz.xy > 1.0f))
    {
        return kSunShadowUncovered;
    }
    Texture2DArray<float> shadow = ResourceDescriptorHeap[maps];
    // Depth grows towards the sun: a blocker lies deeper than the receiver, and than the bias of a texel and
    // a half plus how far apart the levels of detail of casters and receivers may lie here.
    float receiver = uvz.z + (1.5f * texel + r.casterError * viewDistance) / depthScale;
    float angle = InterleavedGradientNoise(pixel, frame) * 6.28318531f;
    float searchTexels = clamp(r.sunTanRadius * r.filterRadius / texel, 1.0f, 32.0f);
    // Blockers: the four texels around the point (a thin shadow the sparse disc below misses must not read as
    // lit), then a disc as wide as the farthest blocker's penumbra.
    float4 around = shadow.GatherRed(gPointClamp, float3(uvz.xy, float(c)));
    float4 aroundBlocks = select(around > receiver, 1.0f, 0.0f);
    float blockerSum = dot(around, aroundBlocks);
    float blockerCount = dot(aroundBlocks, 1.0f);
    [unroll]
    for (uint i = 0u; i < 16u; ++i)
    {
        float2 uv = uvz.xy + VogelDisc(i, 16u, angle) * (searchTexels / size);
        float d = shadow.SampleLevel(gPointClamp, float3(uv, float(c)), 0.0f);
        if (d > receiver)
        {
            blockerSum += d;
            blockerCount += 1.0f;
        }
    }
    if (blockerCount == 0.0f)
    {
        return 1.0f;
    }
    float distance = (blockerSum / blockerCount - uvz.z) * depthScale; // receiver to blockers, metres
    float penumbraTexels = clamp(r.sunTanRadius * distance / texel, 0.5f, 32.0f);
    float lit = 0.0f;
    [unroll]
    for (uint j = 0u; j < 24u; ++j)
    {
        float2 uv = uvz.xy + VogelDisc(j, 24u, angle + 1.5f) * (penumbraTexels / size);
        lit += ShadowTap(shadow, float3(uv, float(c)), size, receiver);
    }
    lit /= 24.0f;
    // A sharp edge: the maps place it to a texel at best, and filtering wide enough to hide their texels would
    // blur it. Rays across the sun's disc find where it lies and how much of the disc is hidden (the kernel's
    // SunDiscVisibility), and only these points pay for them: what is plainly lit or in shadow keeps the
    // maps' answer, free of noise, and so do wider penumbrae, which the filter draws smooth.
    if (r.cascadeScale[c].w > 0.0f && penumbraTexels < kTracedPenumbraTexels && lit > 0.0f && lit < 1.0f)
    {
        return kSunShadowEdge;
    }
    return lit;
}

#endif
