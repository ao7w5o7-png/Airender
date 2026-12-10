// The camera ray's hit from a rasterized first surface (PrimaryRaster, docs/architecture.md §8.23), shared by the
// trace kernel (kFlagRaster) and the hybrid frame's surface pass (§8.34). The includer defines, before including this
// file, push constants `g` with `rasterVisibility` (the visibility buffer's bindless index), `frameData` and
// `frameSlot`, SceneAccess.hlsli's hooks, GrassBlade.hlsli (grass blades' hits), and `static uint2 gPixel` (the pixel
// whose texel is read).
#ifndef AIR_PT_RASTER_HIT_HLSLI
#define AIR_PT_RASTER_HIT_HLSLI

// The camera ray's hit from the visibility buffer: the rasterized triangle (the raster took the ray's
// jitter), intersected with the ray for its distance and barycentrics. False where the ray runs along
// the triangle's plane: the caller traces it.
bool RasterHit(float3 origin, float3 direction, out HitInfo hit)
{
    hit.hit = false;
    hit.t = -1.0f;
    hit.instance = 0u;
    hit.primitive = 0u;
    hit.barycentrics = float2(0.0f, 0.0f);
    Texture2D<uint2> visibility = ResourceDescriptorHeap[g.rasterVisibility];
    uint2 v = visibility[gPixel];
    if (v.x == 0u)
    {
        return true; // nothing: the ray leaves the scene
    }
    float3 p[3];
    bool grass = IsGrassHit(v.x);
    if (grass)
    {
        // A grass blade's triangle, made again as GrassBlades.hlsl made it.
        StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
        float3 n[3];
        float2 uv[3];
        GrassBlade blade;
        GrassTriangle(frames[g.frameSlot].grass, v.x, v.y, false, p, n, uv, blade);
    }
    else
    {
        InstanceData instance = LoadInstance(v.x - 1u);
        Vertex v0;
        Vertex v1;
        Vertex v2;
        uint material;
        LoadTriangle(instance, v.y, v0, v1, v2, material);
        p[0] = v0.position;
        p[1] = v1.position;
        p[2] = v2.position;
        for (uint k = 0u; k < 3u; ++k)
        {
            float4 q = float4(p[k], 1.0f);
            p[k] = float3(dot(instance.objectToWorld0, q), dot(instance.objectToWorld1, q),
                          dot(instance.objectToWorld2, q));
        }
    }
    float3 e1 = p[1] - p[0];
    float3 e2 = p[2] - p[0];
    float3 pv = cross(direction, e2);
    float det = dot(e1, pv);
    if (det == 0.0f)
    {
        return false;
    }
    float inv = 1.0f / det;
    float3 tv = origin - p[0];
    float b1 = dot(tv, pv) * inv;
    float3 qv = cross(tv, e1);
    float b2 = dot(direction, qv) * inv;
    float t = dot(e2, qv) * inv;
    if (!(t > 0.0f))
    {
        return false;
    }
    // The pixel centre on the triangle's edge: the ray may pass just beside it. Keep the hit on it.
    b1 = saturate(b1);
    b2 = saturate(b2);
    if (b1 + b2 > 1.0f)
    {
        float s = 1.0f / (b1 + b2);
        b1 *= s;
        b2 *= s;
    }
    hit.hit = true;
    hit.t = t;
    hit.instance = grass ? v.x : v.x - 1u; // a blade keeps its ids (IsGrassHit)
    hit.primitive = v.y;
    hit.barycentrics = float2(b1, b2);
    return true;
}

#endif
