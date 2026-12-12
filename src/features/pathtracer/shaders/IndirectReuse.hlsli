// The hybrid GI's sample reuse (docs/architecture.md §8.35): a sample's value at a surface, shared by
// PathTracer.Indirect.Reuse (IndirectReuse.hlsl) and PathTracer.Indirect.Resolve (IndirectResolve.hlsl). Needs
// IndirectCommon.hlsli before.
#ifndef AIR_PT_INDIRECT_REUSE_HLSLI
#define AIR_PT_INDIRECT_REUSE_HLSLI

// A sample's value at a surface: the GI's integrand (rgb, exposed), its diffuse lobe's part, and the target.
struct ReusePoint
{
    float3 value;
    float3 diffuse;
    float target;
};

// wholeBsdf: the surface's GI draws from its whole BSDF (else from its diffuse lobe alone). Zero for no sample, an x2
// below the surface's horizon, or a surface behind x2.
ReusePoint EvaluateReuse(Receiver r, bool wholeBsdf, IndirectSample y)
{
    ReusePoint p = (ReusePoint)0;
    float3 toX2 = y.position - r.origin;
    float dist2 = dot(toX2, toX2);
    if (!(y.W > 0.0f) || !(dist2 > 0.0f))
    {
        return p;
    }
    float3 wi = toX2 * rsqrt(dist2);
    float cos2 = -dot(wi, y.normal);
    if (dot(wi, r.ng) <= 0.0f || !(cos2 > 0.0f))
    {
        return p;
    }
    BsdfEval e = EvaluateSurfaceBsdf(r.bsdf, r.ngLocal, ToLocal(r.frame, wi));
    float3 arriving = y.radiance * (cos2 / dist2);
    p.diffuse = e.fCosDiffuse * arriving;
    p.value = wholeBsdf ? e.fCos * arriving : p.diffuse;
    p.target = Luminance(p.value);
    return p;
}

// The distance a sample's light comes from, as the GI's outputs have it (the sky's: kMissReflectionDistance).
float SampleDistance(Receiver r, IndirectSample y)
{
    return (y.flags & kReservoirSky) != 0u ? kMissReflectionDistance : length(y.position - r.origin);
}

#endif
