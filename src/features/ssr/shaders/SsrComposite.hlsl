// Screen-space reflections: adds the first surface's specular indirect light to the frame: the specular albedo (the
// split sum's) times its light, the rays' (SsrTemporal.hlsl) on smooth surfaces fading into the fallback's (the GI's
// diffuse irradiance / pi) up to maxRoughness, the fallback's alone beyond; exposed and dimmed by the surface's
// transmittance like the rest of what the path tracer resolved there. Also to the denoiser's specular signal; or a
// view of the light alone, or of the rays' hits.
//   SsrConstants: color (RWTexture2D<float4>, sceneColor), depth, normalRoughness, irradiance, specularAlbedo,
//   transmittance, specularSignal, input0 the specular light (Texture2D<float4>, SsrTemporal's), input1 the rays'
//   light (Texture2D<float4>, half resolution).

#include "SsrCommon.hlsli"

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    SsrFrame f = LoadFrame();
    if (id.x >= f.width || id.y >= f.height)
    {
        return;
    }
    RWTexture2D<float4> color = ResourceDescriptorHeap[g.color];
    Texture2D<float> depth = ResourceDescriptorHeap[g.depth];
    float z = depth.Load(int3(id.xy, 0));
    float4 c = color[id.xy];
    if (!IsSurface(z))
    {
        if (f.view != kSsrViewLit)
        {
            color[id.xy] = float4(0.0f, 0.0f, 0.0f, c.w);
        }
        return;
    }
    Texture2D<float4> normalRoughness = ResourceDescriptorHeap[g.normalRoughness];
    Texture2D<float4> traced = ResourceDescriptorHeap[g.input0];
    Texture2D<float4> specularAlbedo = ResourceDescriptorHeap[g.specularAlbedo];
    float roughness = normalRoughness.Load(int3(id.xy, 0)).w;
    float w = TracedWeight(f, roughness);
    float3 light = Fallback(f, id.xy);
    if (w > 0.0f)
    {
        float4 t = traced.Load(int3(id.xy, 0));
        light = lerp(light, t.xyz / kSsrLightScale, t.w > 0.0f ? w : 0.0f);
    }
    float3 specular = specularAlbedo.Load(int3(id.xy, 0)).xyz * light * f.exposure;
    if (g.specularSignal != 0xFFFFFFFFu)
    {
        RWTexture2D<float4> signal = ResourceDescriptorHeap[g.specularSignal];
        signal[id.xy] += float4(specular, 0.0f);
    }
    float transmittance = 1.0f;
    if (g.transmittance != 0xFFFFFFFFu)
    {
        Texture2D<float> surface = ResourceDescriptorHeap[g.transmittance];
        transmittance = surface.Load(int3(id.xy, 0));
    }
    switch (f.view)
    {
    case kSsrViewSpecular: c.xyz = light * f.exposure; break;
    case kSsrViewHits:
    {
        Texture2D<float4> rays = ResourceDescriptorHeap[g.input1];
        float d = rays.Load(int3(id.xy / 2u, 0)).w;
        c.xyz = d < 0.0f ? float3(0.0f, 0.0f, 0.0f) : (d < kSsrFarHit ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f));
        break;
    }
    default: c.xyz += specular * transmittance; break;
    }
    color[id.xy] = c;
}
