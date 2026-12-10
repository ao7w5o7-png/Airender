// Rays marched over a view depth buffer in screen space: the reflections of the ssr feature (docs/architecture.md
// §8.24) and of the path tracer's hybrid (§8.35). A ray's segment on screen runs from its origin to the near plane or
// far away, clipped to the image and to a reach; it is sampled with steps that grow towards its end (the jitter offsets
// them per ray), its depth interpolated as 1 / z. The first sample behind the depth buffer ends the march: within
// `thickness` (relative to the depth there) behind the surface it is a hit, refined by bisection between it and the
// last free sample; farther behind, the ray went behind something the depth buffer cannot see past (no answer).
// Samples in the ray's own pixel are skipped. GPU only.
#ifndef AIR_RENDERER_SCREEN_MARCH_HLSLI
#define AIR_RENDERER_SCREEN_MARCH_HLSLI

// A pinhole camera as both features keep it: position (w = tan(verticalFov / 2)), forward (w = aspect, width /
// height), right and up.
struct ScreenCamera
{
    float4 position;
    float4 forward;
    float4 right;
    float4 up;
};

static const uint kScreenRefineSteps = 5u;

// Pixel position of a world point (0 .. size, y down), and its view depth in .z (<= 0: behind the camera).
float3 ScreenProject(ScreenCamera c, float3 p, float2 size)
{
    float3 d = p - c.position.xyz;
    float z = dot(d, c.forward.xyz);
    float zc = max(z, 1e-6f);
    float tanHalf = c.position.w;
    float aspect = c.forward.w;
    float ndcX = dot(d, c.right.xyz) / (zc * tanHalf * aspect);
    float ndcY = dot(d, c.up.xyz) / (zc * tanHalf);
    return float3((ndcX + 1.0f) * 0.5f * size.x, (1.0f - ndcY) * 0.5f * size.y, z);
}

struct ScreenRay
{
    bool hit;        // met a surface's front within the thickness (the caller checks the surface's side)
    float2 position; // where, in pixels
    uint2 texel;
};

// Marches the ray from `origin` (a world point, off the surface) along `direction` from `pixel`, over `depth` (view
// depths; skyDepth and beyond: nothing). size: the depth buffer's; steps: samples; reach: of the image's width the
// segment may cross; jitter: a uniform number.
ScreenRay MarchScreen(ScreenCamera camera, Texture2D<float> depth, float3 origin, float3 direction, uint2 pixel,
                      float2 size, uint steps, float reach, float thickness, float skyDepth, float jitter)
{
    ScreenRay ray;
    ray.hit = false;
    ray.position = float2(0.0f, 0.0f);
    ray.texel = uint2(0u, 0u);
    float3 p0 = ScreenProject(camera, origin, size);
    float dz = dot(direction, camera.forward.xyz);
    float tMax = 1000.0f;
    const float kNear = 0.01f;
    if (dz < 0.0f)
    {
        tMax = min(tMax, (p0.z - kNear) / -dz);
    }
    float3 p1 = ScreenProject(camera, origin + direction * tMax, size);
    float2 delta = p1.xy - p0.xy;
    float s1 = 1.0f;
    float length2 = length(delta);
    float reachPixels = reach * size.x;
    if (length2 > reachPixels)
    {
        s1 = reachPixels / length2;
    }
    float2 dInv = 1.0f / select(abs(delta) > 1e-6f, delta, 1e-6f);
    float2 tExit = max(-p0.xy * dInv, (size - p0.xy) * dInv);
    s1 = min(s1, min(tExit.x, tExit.y));
    float invZ0 = 1.0f / p0.z;
    float invZ1 = 1.0f / p1.z;
    uint count = max(steps, 1u);
    float sFree = 0.0f;
    bool hit = false;
    float sHit = 0.0f;
    for (uint i = 1u; i <= count && s1 > 0.0f; ++i)
    {
        float u = (float(i) - 1.0f + jitter) / float(count);
        float s = s1 * u * u;
        uint2 texel = uint2(clamp(p0.xy + delta * s, 0.0f, size - 1.0f));
        if (all(texel == pixel))
        {
            sFree = s;
            continue;
        }
        float rayZ = 1.0f / lerp(invZ0, invZ1, s);
        float sceneZ = depth.Load(int3(texel, 0));
        if (rayZ > sceneZ && sceneZ > 0.0f && sceneZ < skyDepth)
        {
            hit = rayZ - sceneZ < thickness * sceneZ;
            sHit = s;
            break; // a hit, or behind something the depth buffer cannot see past: unknown
        }
        sFree = s;
    }
    if (hit)
    {
        // Bisection between the last free step and the hit.
        float lo = sFree;
        float hi = sHit;
        for (uint k = 0u; k < kScreenRefineSteps; ++k)
        {
            float mid = 0.5f * (lo + hi);
            uint2 texel = uint2(clamp(p0.xy + delta * mid, 0.0f, size - 1.0f));
            float rayZ = 1.0f / lerp(invZ0, invZ1, mid);
            float sceneZ = depth.Load(int3(texel, 0));
            if (rayZ > sceneZ && sceneZ > 0.0f && sceneZ < skyDepth)
            {
                hi = mid;
            }
            else
            {
                lo = mid;
            }
        }
        ray.hit = true;
        ray.position = clamp(p0.xy + delta * hi, 0.0f, size - 1.0f);
        ray.texel = uint2(ray.position);
    }
    return ray;
}

// How far a screen position lies from the image's border, 0 at the edge to 1 at `fade` of the image's height in:
// what the screen shows near its border is a guess at what lies beyond.
float ScreenBorderFade(float2 position, float2 size, float fade)
{
    float border = min(min(position.x, size.x - position.x), min(position.y, size.y - position.y));
    return saturate(border / (fade * size.y));
}

#endif
