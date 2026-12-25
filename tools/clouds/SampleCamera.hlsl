// Offline replacement for CloudReconstruct. Each thread records a camera ray,
// pairing two depth phases of the same pixel in adjacent strips of the PFM.
#define AIR_CLOUD_NEURAL 1
#define AIR_CLOUD_SEGMENT 1
#define AIR_CLOUD_CAPTURE_RAYS 1
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "air/renderer/shader/CloudMarchShared.h"
[[vk::push_constant]] ConstantBuffer<CloudMarchConstants> g : register(b0);
#include "atmosphere/CloudMarch.hlsli"

static const uint kIntervals = 32u;
static uint2 strip;
static uint written;

void StoreRecord(uint x, float3 value)
{
    RWTexture2D<float4> layer = ResourceDescriptorHeap[g.target];
    RWTexture2D<float> depth = ResourceDescriptorHeap[g.targetDepth];
    uint2 pixel = strip + uint2(x, 0u);
    // Duplicate rows to absorb the initial camera jitter before export.
    layer[pixel] = layer[pixel + uint2(0, 1)] = float4(value, 0.0f);
    depth[pixel] = depth[pixel + uint2(0, 1)] = 1.0f;
}

void RecordInterval(FrameData f, uint index, float3 o, float3 d, float endT, float len, float2 mean,
                    float2 slope, float3 response, float3 source, float3 sunlight, CloudAmbient ambient,
                    float mu, float phase, float rim, float farLight, CloudScatterBasis basis, float incoming)
{
    CloudData c = f.clouds;
    float3 luma = float3(0.2126f, 0.7152f, 0.0722f) * f.exposure;
    float trans = 1.0f;
    float light = 0.0f;
    float optical = len * c.extinction;
    [loop]
    for (uint i = 0; i < 8u; ++i)
    {
        float t = endT - len * ((7.5f - float(i)) / 8.0f);
        float3 p = o + d * t;
        float base;
        float density = CumulusDensity(c, p, response, base);
        if (density > 0.0f)
        {
            float mass = density * lerp(0.055f + 0.105f * density, 1.0f, smoothstep(0.0f, 1050.0f, t));
            float tr = exp(-optical * mass / 8.0f);
            float3 radiance = CumulusLight(c, p, density, base, f.sky.sunDirection, sunlight, ambient,
                                            mu, phase, rim, 8u, 0.5f, true, farLight, basis);
            light += trans * (1.0f - tr) * dot(luma, radiance);
            trans *= tr;
        }
    }
    float2 a = mean - 0.5f * slope;
    float2 b = mean + 0.5f * slope;
    float fade = smoothstep(0.0f, 1050.0f, endT - 0.5f * len);
    float square = mean.x * mean.x + 0.25f * slope.x * slope.x;
    float tau = optical * lerp(0.055f * mean.x + 0.105f * square, mean.x, fade);
    float scale = rcp(f.exposure);
    uint x = index * 6u;
    StoreRecord(x, float3(a.x, b.x, a.y) * scale);
    StoreRecord(x + 1u, float3(b.y, len / c.sliceHeight, optical) * scale);
    StoreRecord(x + 2u, float3(response.yz, fade) * scale);
    StoreRecord(x + 3u, float3(tau, dot(luma, source), 1.0f - trans) * scale);
    StoreRecord(x + 4u, float3(light, incoming, endT * 0.001f) * scale);
    StoreRecord(x + 5u, float3(0.5f * mu + 0.5f, farLight, 1.0f) * scale);
    written = index + 1u;
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    uint columns = g.layerWidth / (6u * kIntervals);
    if (id.x >= columns || id.y >= g.layerHeight / 2u)
        return;

    strip = uint2(id.x * (6u * kIntervals), id.y * 2u);
    written = 0u;
    uint ray = id.y * columns + id.x;
    uint pair = ray / 2u;
    uint seed = Pcg(pair);
    float u = Rand(seed);
    float2 grid = float2(96, 64);
    float2 uv = (float2(pair % 96u, pair / 96u) + float2(u, Rand(seed))) / grid;
    FrameData f = LoadFrame();
    f.clouds.cumulus = 1u;
    float2 size = float2(f.width, f.height);
    float3 d = CameraRayDirection(f.camera, uv * size, size);
    float offset = frac(Rand(seed) + 0.5f * float(ray & 1u));
    f.height = 720u + 360u * (pair % 3u);
    MarchClouds(f, Xyz(f.camera.position), d, 1e30f, offset, 0.5f, kIntervals, 8u);
    for (uint x = written * 6u; x < kIntervals * 6u; ++x)
        StoreRecord(x, 0.0f);
}
