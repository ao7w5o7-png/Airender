// The emissive triangles' light at the first surface in mode B without ReSTIR DI (HybridIndirectShared.h's
// kIndirectEmitterMis, docs/architecture.md §8.35): one light sample a pixel, as the hybrid's own (HybridSurfaces'),
// after the hybrid's surfaces and the water kernel's pixels and before PathTracer.HybridDirectLight, which takes it
// into the first surfaces' direct light. Its diffuse part counts whole (the GI's rays leave the emitters out); its
// specular part is weighed against the pixel's reflection ray (IndirectCommon.hlsli's LightSampleSpecularWeight: the
// power heuristic, 0 for a mirror, 1 where no ray goes), which adds the emitters it reaches with the other weight
// (IndirectReflect.hlsl; a plain water's mirror image shows them whole, IndirectReflectWater.hlsl). Through the air and
// the cloud layer in front, times the frame's sample count, into the frame's samples; its diffuse part, exposed, into
// the diffuse signal where the emitters' diffuse light goes to the denoisers (kFlagDirectSignals). One thread per
// pixel.
//   IndirectConstants: primaryHits, light (the frame's samples: RWTexture2D<float4>), diffuseSignal
//   (RWTexture2D<float4>, kInvalidIndex: none); the IndirectFrame's maxRoughness.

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
    PrimaryHit h = LoadPrimaryHit(g.primaryHits, pixel.y * f.width + pixel.x);
    IntegratorParams params = MakeParams(f);
    Receiver r = LoadReceiver(h, f.camera.position.xyz, params);
    if (!r.valid || params.lightCount == 0u || (params.flags & (kFlagNoNee | kFlagFurnace)) != 0u)
    {
        return;
    }
    uint seed = StreamSeed(pixel, f.frameIndex, kStreamLight);
    float uLight = Rand(seed);
    float uAlias = Rand(seed);
    float2 uPoint = Rand2(seed);
    LightTriangle light = LoadLight(0u); // the list has an entry even without lights
    float pmf = 0.0f;
    if (params.lightTreeBounces > 0u)
    {
        LightChoice choice = SampleLightTree(r.position, r.frame.n, uLight);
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
    float3 toLight = light.p0 + light.e1 * b.x + light.e2 * b.y - r.origin;
    float dist = length(toLight);
    float3 wi = toLight / dist;
    float cosLight = dot(-wi, normalize(cross(light.e1, light.e2)));
    if (!(pmf > 0.0f && cosLight > 0.0f && dot(wi, r.ng) > 0.0f))
    {
        return;
    }
    float3 wiLocal = ToLocal(r.frame, wi);
    BsdfEval e = EvaluateSurfaceBsdf(r.bsdf, r.ngLocal, wiLocal);
    float lightPdf = LightPdf(pmf, light.area, dist, cosLight);
    if (!any(e.fCos > 0.0f) || !(lightPdf > 0.0f) || !TraceVisible(r.origin, wi, dist * (1.0f - 1e-4f)))
    {
        return;
    }
    float3 arriving = light.radiance * (LightTransmittance(params, light, r.origin, wi, dist, seed) / lightPdf);
    arriving *= PaneFilter(params.flags, r.origin, wi, dist);
    float3 diffuseAlbedo;
    float3 specularAlbedo;
    GuideAlbedos(r.bsdf.material, r.bsdf.wo.z, diffuseAlbedo, specularAlbedo);
    uint kind = (h.flags & kPrimaryHitWater) != 0u ? kReflectionMirror : ReflectionKind(r, q, specularAlbedo);
    float specularWeight = LightSampleSpecularWeight(r, kind, wiLocal, lightPdf);
    float3 diffuse = e.fCosDiffuse * arriving;
    float3 reflected = diffuse + (e.fCos - e.fCosDiffuse) * arriving * specularWeight;
    float3 through = InFront(f, pixel, h.distance);
    RWTexture2D<float4> samples = ResourceDescriptorHeap[g.light];
    float4 sum = samples[pixel];
    samples[pixel] = float4(sum.rgb + reflected * through * float(f.samplesPerPixel), sum.a);
    if (g.diffuseSignal != kInvalidIndex && (f.flags & kFlagDirectSignals) != 0u)
    {
        RWTexture2D<float4> signal = ResourceDescriptorHeap[g.diffuseSignal];
        float4 d = signal[pixel];
        signal[pixel] = float4(d.rgb + diffuse * through * f.exposure, d.a);
    }
}
