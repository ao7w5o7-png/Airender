// Probe GI: adds the GI to the frame (ProbeGiShared.h). The pixel's diffuse albedo times its irradiance / pi
// plus its specular albedo times its specular light (the split sum's albedo), exposed and dimmed by the air
// between it and the camera like the rest of what the path tracer resolved there; or a view of the GI alone.
// The irradiance is the texels' (GiTemporal), moved to the pixel's own normal by their gradient (kGiNormalDetail: a
// normal map's detail, which a texel per 2 x 2 or 4 x 4 pixels kept for one normal lost) and times what the
// pixel's surroundings leave of it (kGiOcclusion, GiOcclusion.hlsli: the probes' light was divided by theirs).
// Also keeps what each pixel's surface reflects (the lit frame without the air, without its emission), for
// next frame's screen traces.
//   GiConstants: output sceneColor, input0 view depth, input1 diffuse albedo, input2 specular albedo,
//   input3 irradiance, input4 specular, input5 emission (kInvalidIndex: none), input6 the surfaces' light
//   (RWTexture2D<float4>, nits times kHalfLightScale), input7 surface transmittance (Texture2D<float>, kInvalidIndex: 1),
//   rays this frame's irradiance before its history (Texture2D<float4>: a 1 where a probe fitted; view 8),
//   diffuseSignal / specularSignal the denoiser's signals (kInvalidIndex: none): the GI is added to them per
//   lobe, exposed and through the air but not the surface's transmittance, as the path tracer writes them;
//   counters the texels' surfaces (Texture2D<float4>: the surface's normal, view depth; GiTemporal.hlsl), probes
//   normal + roughness, input8 the pixels' visibility (Texture2D<float2>, GiOcclusion.hlsl; kInvalidIndex: none),
//   input9 the texels' gradient (Texture2D<float4>), input10 the pixels' irradiance as composed here
//   (RWTexture2D<float4>, times kHalfLightScale, for the feature that adds the specular light; kInvalidIndex: none),
//   input11 the air's light the frame holds in front of the surface (Texture2D<float4>, exposed, renderer::slots::
//   kAirLight: where the air is lit; kInvalidIndex: the tables' light).
//   With kGiHalfRes the irradiance, specular light, gradient, surfaces and `rays` have a texel per 2 x 2 pixels.

#include "GiOcclusion.hlsli"

[[vk::push_constant]] ConstantBuffer<GiConstants> g : register(b0);

static const float kSkyDepth = 65000.0f;

// A texel's irradiance, kept for its surface's normal, at normal n: by the gradient of its luminance over the normal.
float4 AtNormal(GiFrame f, float4 light, float3 gradient, float3 texelNormal, float3 n)
{
    if ((f.flags & kGiNormalDetail) == 0u)
    {
        return light;
    }
    return float4(IrradianceAtNormal(light.xyz, gradient, texelNormal, n), light.w);
}

// The 2 x 2 texels around a pixel (the pixel's own at the full size): their surfaces, light and gradients.
struct Texels
{
    float4 surface[4];
    float4 light[4];
    float3 gradient[4];
    float4 specular[4];
};

// Read before the pixel's depth is known, and whatever each texel's surface turns out to be: the reads then go out
// with the pixel's own (read where a texel fitted, each texel's light waited for its surface, and they for the
// depth: the pass waits for its longest chain of reads, not for their number).
Texels LoadTexels(GiFrame f, uint2 pixel)
{
    Texture2D<float4> irradiance = ResourceDescriptorHeap[g.input3];
    Texture2D<float4> specular = ResourceDescriptorHeap[g.input4];
    Texture2D<float4> gradients = ResourceDescriptorHeap[g.input9];
    Texture2D<float4> surfaces = ResourceDescriptorHeap[g.counters];
    bool lobe = (f.flags & kGiExternalSpecular) == 0u; // else another feature's (ssr): not read
    int2 last = int2(GiSize(f)) - 1;
    int2 base = int2(pixel / GiStep(f));
    Texels t = (Texels)0;
    uint count = GiStep(f) == 1u ? 1u : 4u; // at the full size the pixel's own texel alone
    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        if (k >= count)
        {
            break;
        }
        int2 texel = min(base + int2(k & 1u, k >> 1), last);
        t.surface[k] = surfaces.Load(int3(texel, 0));
        t.light[k] = irradiance.Load(int3(texel, 0));
        t.gradient[k] = gradients.Load(int3(texel, 0)).xyz;
        t.specular[k] = lobe ? specular.Load(int3(texel, 0)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    return t;
}

// A pixel's irradiance (for its own normal n) and specular light from the texels of half or a quarter of the size:
// bilinear over the 2 x 2 around it, each as far as the pixel lies in its surface's plane and faces its way; where
// none does (an edge, a thin object), the texel of the 3 x 3 around whose surface is nearest.
void Upsample(GiFrame f, Texels t, uint2 pixel, float z, float3 p, float3 n, out float4 e, out float4 s)
{
    Texture2D<float4> irradiance = ResourceDescriptorHeap[g.input3];
    Texture2D<float4> specular = ResourceDescriptorHeap[g.input4];
    Texture2D<float4> gradients = ResourceDescriptorHeap[g.input9];
    Texture2D<float4> surfaces = ResourceDescriptorHeap[g.counters];
    bool lobe = (f.flags & kGiExternalSpecular) == 0u;
    uint step = GiStep(f);
    if (step == 1u)
    {
        e = AtNormal(f, t.light[0], t.gradient[0], t.surface[0].xyz, n);
        s = t.specular[0];
        return;
    }
    int2 last = int2(GiSize(f)) - 1;
    float2 at = float2(pixel) / float(step);
    int2 base = int2(floor(at));
    float2 w1 = at - float2(base);
    float tolerance = 0.02f * z + 2.0f * float(step) * PixelFootprint(f, z);
    // In view space a texel's sample lies on the pixel's view ray moved by their distance in pixels (no position
    // rebuilt per texel: that was a quarter of the pass).
    float3 pv = ViewDirection(f, p - f.camera.position.xyz);
    float2 ray = pv.xy / z;
    float2 perPixel = float2(2.0f * f.camera.position.w * f.camera.forward.w / float(f.width),
                             -2.0f * f.camera.position.w / float(f.height));
    e = float4(0.0f, 0.0f, 0.0f, 0.0f);
    s = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float weight = 0.0f;
    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        int2 corner = int2(k & 1u, k >> 1);
        int2 texel = min(base + corner, last);
        float2 wc = select(corner != 0, w1, 1.0f - w1);
        float4 surface = t.surface[k];
        // The pixel's distance from the plane of the texel's surface, and how far its own normal (a normal map's)
        // leans from it: on the same surface it stays within a normal map's reach, around a corner it does not.
        float2 apart = float2(GiPixel(f, uint2(texel))) - float2(pixel);
        float3 tv = float3(ray + apart * perPixel, 1.0f) * surface.w;
        float plane = abs(dot(ViewDirection(f, surface.xyz), pv - tv));
        float facing = saturate((dot(surface.xyz, n) - 0.2f) * 2.5f);
        float w = surface.w > 0.0f ? (wc.x * wc.y + 1e-3f) * saturate(1.0f - plane / tolerance) * facing : 0.0f;
        e += AtNormal(f, t.light[k], t.gradient[k], surface.xyz, n) * w;
        s += t.specular[k] * w;
        weight += w;
    }
    if (weight > 1e-5f)
    {
        e /= weight;
        s /= weight;
        return;
    }
    float best = 1e30f;
    int2 nearest = min(base, last);
    float4 nearestSurface = float4(n, z);
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            int2 texel = clamp(base + int2(x, y), int2(0, 0), last);
            float4 surface = surfaces.Load(int3(texel, 0));
            float d = surface.w > 0.0f ? abs(surface.w - z) / tolerance + (1.0f - dot(surface.xyz, n)) : 1e20f;
            if (d < best)
            {
                best = d;
                nearest = texel;
                nearestSurface = surface;
            }
        }
    }
    e = irradiance.Load(int3(nearest, 0));
    // The nearest texel's surface may be another one's (the other side of an edge): its gradient only where it
    // faces the pixel's way.
    if (dot(nearestSurface.xyz, n) > 0.5f)
    {
        e = AtNormal(f, e, gradients.Load(int3(nearest, 0)).xyz, nearestSurface.xyz, n);
    }
    s = lobe ? specular.Load(int3(nearest, 0)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    GiFrame f = LoadFrame(g.frameData, g.frameOffset);
    if (id.x >= f.width || id.y >= f.height)
    {
        return;
    }
    gSkyTable = f.skyTable;
    RWTexture2D<float4> color = ResourceDescriptorHeap[g.output];
    RWTexture2D<float4> reflected = ResourceDescriptorHeap[g.input6];
    Texture2D<float> depth = ResourceDescriptorHeap[g.input0];
    Texture2D<float4> diffuseAlbedo = ResourceDescriptorHeap[g.input1];
    Texture2D<float4> specularAlbedo = ResourceDescriptorHeap[g.input2];
    Texture2D<float4> normalRoughness = ResourceDescriptorHeap[g.probes];
    // Everything the pixel reads, before the first of it is back: none of it depends on the rest (LoadTexels).
    float z = depth.Load(int3(id.xy, 0));
    float4 c = color[id.xy];
    float4 nr = normalRoughness.Load(int3(id.xy, 0));
    float3 albedo = diffuseAlbedo.Load(int3(id.xy, 0)).xyz;
    float3 specularColour = specularAlbedo.Load(int3(id.xy, 0)).xyz;
    float transmittance = 1.0f;
    if (g.input7 != kInvalidIndex)
    {
        Texture2D<float> surface = ResourceDescriptorHeap[g.input7];
        transmittance = surface.Load(int3(id.xy, 0));
    }
    float3 emitted = float3(0.0f, 0.0f, 0.0f);
    if (g.input5 != kInvalidIndex)
    {
        Texture2D<float4> emission = ResourceDescriptorHeap[g.input5];
        emitted = emission.Load(int3(id.xy, 0)).xyz;
    }
    Texels texels = LoadTexels(f, id.xy);
    bool occluded = (f.flags & kGiOcclusion) != 0u && g.input8 != kInvalidIndex;
    VisibilityTexels slices = (VisibilityTexels)0;
    if (occluded)
    {
        Texture2D<float2> occlusion = ResourceDescriptorHeap[g.input8];
        slices = LoadVisibility(f, occlusion, id.xy);
    }
    if (!(z < kSkyDepth) || z <= 0.0f)
    {
        reflected[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (g.input10 != kInvalidIndex)
        {
            RWTexture2D<float4> pixelIrradiance = ResourceDescriptorHeap[g.input10];
            pixelIrradiance[id.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (f.view != kGiViewLit)
        {
            color[id.xy] = float4(0.0f, 0.0f, 0.0f, c.w);
        }
        return;
    }
    float3 view;
    float3 p = PixelPosition(f, id.xy, z, view);
    float distance = z / max(dot(view, f.camera.forward.xyz), 1e-6f);
    Aerial air = AerialPerspective(f.sky, view, distance);
    if (g.input11 != kInvalidIndex)
    {
        Texture2D<float4> airLight = ResourceDescriptorHeap[g.input11];
        float4 lit = airLight.Load(int3(id.xy, 0));
        air.inscatter = lit.a > 0.0f ? lit.rgb / f.exposure : air.inscatter;
    }
    float3 n = dot(nr.xyz, nr.xyz) > 0.0f ? normalize(nr.xyz) : -view;
    float4 light;
    float4 lobe;
    Upsample(f, texels, id.xy, z, p, n, light, lobe);
    // What the pixel's surroundings leave of its light: the diffuse light with what they reflect themselves, the
    // specular light of a rough lobe as the diffuse, of a smooth one whole (its own rays see what is near).
    float visibility = 1.0f;
    float3 kept = float3(1.0f, 1.0f, 1.0f);
    if (occluded)
    {
        visibility = FilteredVisibility(f, slices, z);
        kept = MultiBounce(visibility, saturate(albedo + specularColour));
    }
    float3 e = light.xyz / kHalfLightScale * kept;
    // kGiExternalSpecular: another feature adds the specular light (the frame's, then).
    float3 s = (f.flags & kGiExternalSpecular) != 0u
                   ? float3(0.0f, 0.0f, 0.0f)
                   : lobe.xyz / kHalfLightScale * lerp(1.0f, visibility, saturate(nr.w * 2.0f));
    if (g.input10 != kInvalidIndex)
    {
        RWTexture2D<float4> pixelIrradiance = ResourceDescriptorHeap[g.input10];
        pixelIrradiance[id.xy] = float4(e * kHalfLightScale, 1.0f);
    }
    float3 diffuseGi = albedo * e * kInvPi;
    float3 specularGi = specularColour * s;
    float3 added = (diffuseGi + specularGi) * air.transmittance * (transmittance * f.exposure);
    if (g.diffuseSignal != kInvalidIndex)
    {
        RWTexture2D<float4> diffuseSignal = ResourceDescriptorHeap[g.diffuseSignal];
        RWTexture2D<float4> specularSignal = ResourceDescriptorHeap[g.specularSignal];
        diffuseSignal[id.xy] += float4(diffuseGi * air.transmittance * f.exposure, 0.0f);
        if ((f.flags & kGiExternalSpecular) == 0u)
        {
            specularSignal[id.xy] += float4(specularGi * air.transmittance * f.exposure, 0.0f);
        }
    }
    float3 direct = c.xyz;
    float3 lit = direct + added;
    switch (f.view)
    {
    case kGiViewGi: c.xyz = added; break;
    case kGiViewIrradiance: c.xyz = e * kInvPi * f.exposure; break;
    case kGiViewSpecular: c.xyz = s * f.exposure; break;
    case kGiViewProbes:
    {
        // Over the GI the pixels none of the 4 probes around fitted: yellow, the 4 x 4 search's; red, the cache's.
        Texture2D<float4> now = ResourceDescriptorHeap[g.rays];
        float fit = now.Load(int3(min(id.xy / GiStep(f), GiSize(f) - 1u), 0)).w;
        c.xyz = fit > 0.9f ? added : (fit > 0.5f ? float3(1.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f));
        break;
    }
    case kGiViewOcclusion: c.xyz = kept; break;
    default: c.xyz = lit; break;
    }
    color[id.xy] = c;
    // What the surface reflects towards the camera: the lit frame before the air, without its emission (with
    // kGiDirectVoxels, one bounce to check it, its direct light alone).
    float3 t = max(air.transmittance * transmittance, 1e-4f);
    float3 shown = (f.flags & kGiDirectVoxels) != 0u ? direct : lit;
    float3 surfaceLight = (shown / f.exposure - air.inscatter) / t - emitted / (f.exposure * t);
    reflected[id.xy] = float4(max(surfaceLight, 0.0f) * kHalfLightScale, 1.0f);
}
