// The hybrid's GI and reflections added to the frame (HybridIndirectShared.h, docs/architecture.md §8.35): per pixel
// its diffuse albedo times the GI's light (IndirectGi.hlsl, or IndirectUpsample.hlsl at a reduced rate) and its
// specular albedo times the specular light (IndirectReflect.hlsl), both kept divided by their albedos and exposed.
// Through the air and the real-time clouds in front like the kernel's own light, times the frame's sample count, into
// the accumulation (PathTracer.Resolve divides by the count and exposes);
// and per lobe into the denoisers' signals (exposed, per sample, a: the lobe's ray's length). In mode B's lit frame
// (kIndirectExport) each lobe's light goes to a part of its own instead (exposed, a: the ray's length; zero where the
// first surface is not the passes': the sky, water), which the hybrid's composition adds to both. The debug views
// (kIndirectView*) replace the frame with the GI's light over its albedo, the specular light over its albedo or where
// the specular light came from, accumulated across frames in a texture of their own while the path tracer accumulates.
//   IndirectConstants: primaryHits, diffuseAlbedo, specularAlbedo, light (the accumulation: RWTexture2D<float4>;
//   kInvalidIndex with kIndirectExport), input0 / input1 the diffuse / specular light, output0 the views' accumulation
//   or (kIndirectExport) the diffuse part, output1 the specular part (RWTexture2D<float4>), diffuseSignal /
//   specularSignal (kInvalidIndex: none).

#include "IndirectCommon.hlsli"

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    FrameData f = LoadFrame();
    IndirectFrame q = LoadIndirectFrame();
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    Texture2D<float4> diffuseIn = ResourceDescriptorHeap[g.input0];
    Texture2D<float4> specularIn = ResourceDescriptorHeap[g.input1];
    PrimaryHit h = LoadPrimaryHit(g.primaryHits, pixel.y * f.width + pixel.x);
    float4 diffuse = diffuseIn.Load(int3(pixel, 0));
    float4 specular = specularIn.Load(int3(pixel, 0));
    if (q.view != kIndirectViewLit)
    {
        float3 value = float3(0.0f, 0.0f, 0.0f);
        if (h.instance != kInvalidIndex || q.view == kIndirectViewSources)
        {
            float3 radiance = q.view == kIndirectViewGi ? diffuse.xyz : specular.xyz;
            value = q.view == kIndirectViewSources ? specular.xyz : radiance / max(f.exposure, 1e-30f);
        }
        RWTexture2D<float4> views = ResourceDescriptorHeap[g.output0];
        RWTexture2D<float4> shown = ResourceDescriptorHeap[g.light];
        float4 kept = (q.flags & kIndirectViewReset) != 0u ? float4(0.0f, 0.0f, 0.0f, 0.0f) : views[pixel];
        kept += float4(value, 1.0f);
        views[pixel] = kept;
        shown[pixel] = kept;
        return;
    }
    bool parts = (q.flags & kIndirectExport) != 0u;
    if (h.instance == kInvalidIndex)
    {
        if (parts)
        {
            RWTexture2D<float4> diffusePart = ResourceDescriptorHeap[g.output0];
            RWTexture2D<float4> specularPart = ResourceDescriptorHeap[g.output1];
            diffusePart[pixel] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            specularPart[pixel] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }
    Texture2D<float4> diffuseAlbedo = ResourceDescriptorHeap[g.diffuseAlbedo];
    Texture2D<float4> specularAlbedo = ResourceDescriptorHeap[g.specularAlbedo];
    float3 air = InFront(f, pixel, h.distance);
    float3 diffuseLight = diffuseAlbedo.Load(int3(pixel, 0)).xyz * diffuse.xyz * air; // exposed
    float3 specularLight = specularAlbedo.Load(int3(pixel, 0)).xyz * specular.xyz * air;
    if (parts)
    {
        RWTexture2D<float4> diffusePart = ResourceDescriptorHeap[g.output0];
        RWTexture2D<float4> specularPart = ResourceDescriptorHeap[g.output1];
        diffusePart[pixel] = float4(diffuseLight, diffuse.w);
        specularPart[pixel] = float4(specularLight, specular.w);
        return;
    }
    RWTexture2D<float4> accumulation = ResourceDescriptorHeap[g.light];
    float4 sum = accumulation[pixel];
    accumulation[pixel] =
        sum + float4((diffuseLight + specularLight) * (float(f.samplesPerPixel) / max(f.exposure, 1e-30f)), 0.0f);
    if (g.diffuseSignal != kInvalidIndex)
    {
        RWTexture2D<float4> diffuseSignal = ResourceDescriptorHeap[g.diffuseSignal];
        RWTexture2D<float4> specularSignal = ResourceDescriptorHeap[g.specularSignal];
        diffuseSignal[pixel] = float4(diffuseSignal[pixel].xyz + diffuseLight, diffuse.w);
        specularSignal[pixel] = float4(specularSignal[pixel].xyz + specularLight, specular.w);
    }
}
