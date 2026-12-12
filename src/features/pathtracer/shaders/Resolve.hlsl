// Accumulation buffer -> frame output: average and exposure (radiance views), or the display
// encoding of a debug view. Tonemapping is the separate `tonemap` feature.

#include "air/renderer/shader/SceneShared.h"
#include "PathTracerShared.h"
#include "FroxelFogShared.h"

[[vk::push_constant]] ConstantBuffer<ResolveConstants> g : register(b0);

SamplerState gLinearClamp : register(s0);

#include "Sampling.hlsli"
#include "Camera.hlsli"
#include "air/renderer/shader/FogShared.h"

float FogGridSample(FogMedium m, float3 uvw)
{
    return 0.0f; // the fog's closed forms here read the layer alone
}

#include "air/renderer/shader/FogLookup.hlsli"

// The froxels' light and transmittance in front of the pixel (FroxelFogShared.h): at its depth between the slices'
// boundaries, and beyond the froxels the layer's in closed form, lit as the column's farthest froxels are.
float4 FogInFront(FrameData f, uint2 pixel)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.fogData];
    FroxelFrame fr = data.Load<FroxelFrame>(g.fogOffset);
    Texture2D<float> viewDepth = ResourceDescriptorHeap[g.fogDepth];
    Texture3D<float4> fog = ResourceDescriptorHeap[g.fog];
    float depth = viewDepth[pixel];
    float2 uv = (float2(pixel) + 0.5f) / (float2(fr.gridX, fr.gridY) * float(fr.tile));
    float slice = float(fr.gridZ) * log(min(depth, fr.farDepth) / fr.nearDepth + 1.0f) / log(fr.depthRatio);
    float4 v = fog.SampleLevel(gLinearClamp, float3(uv, (max(slice, 1.0f) - 0.5f) / float(fr.gridZ)), 0.0f);
    if (slice < 1.0f)
    {
        v = lerp(float4(0.0f, 0.0f, 0.0f, 1.0f), v, slice);
    }
    if (depth > fr.farDepth && (fr.flags & kFroxelLayer) != 0u)
    {
        StructuredBuffer<FogMedium> media = ResourceDescriptorHeap[fr.mediaTable];
        FogMedium layer = media[0];
        Texture2D<float4> far = ResourceDescriptorHeap[g.fogFar];
        float3 direction = CameraRayDirection(f.camera, float2(pixel) + 0.5f + f.jitter, float2(f.width, f.height));
        float perDepth = 1.0f / max(dot(direction, f.camera.forward.xyz), 1e-4f);
        float y = f.camera.position.y + direction.y * fr.farDepth * perDepth;
        float length = depth >= 65000.0f ? 1e30f : (depth - fr.farDepth) * perDepth;
        float beyond = exp(-FogLayerOpticalDepth(layer, y, direction.y, length));
        float3 farLight = far.SampleLevel(gLinearClamp, uv, 0.0f).rgb;
        v.rgb += v.a * farLight * (1.0f - beyond);
        v.a *= beyond;
    }
    return v;
}

float3 SrgbToLinear(float3 c)
{
    c = saturate(c);
    return select(c <= 0.04045f, c / 12.92f, pow((c + 0.055f) / 1.055f, 2.4f));
}

// Turbo colormap (Mikhailov 2019), polynomial fit. x in [0, 1], returns sRGB-encoded color.
float3 Turbo(float x)
{
    x = saturate(x);
    const float4 kr = float4(0.13572138f, 4.61539260f, -42.66032258f, 132.13108234f);
    const float4 kg = float4(0.09140261f, 2.19418839f, 4.84296658f, -14.18503333f);
    const float4 kb = float4(0.10667330f, 12.64194608f, -60.58204836f, 110.36276771f);
    const float2 kr2 = float2(-152.94239396f, 59.28637943f);
    const float2 kg2 = float2(4.27729857f, 2.82956604f);
    const float2 kb2 = float2(-89.90310912f, 27.34824973f);
    float4 v4 = float4(1.0f, x, x * x, x * x * x);
    float2 v2 = v4.zw * v4.z;
    return float3(dot(v4, kr) + dot(v2, kr2), dot(v4, kg) + dot(v2, kg2), dot(v4, kb) + dot(v2, kb2));
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    if (id.x >= f.width || id.y >= f.height)
    {
        return;
    }
    Texture2D<float4> accumulation = ResourceDescriptorHeap[g.accumulation];
    RWTexture2D<float4> output = ResourceDescriptorHeap[g.output];

    float4 sum = accumulation[id.xy];
    float3 value = sum.a > 0.0f ? sum.rgb / sum.a : 0.0f;
    switch (f.debugView)
    {
    case kDebugNone:
    case kDebugDirect:
    case kDebugIndirect:
    case kDebugExternalGi:
    case kDebugGiIrradiance:
    case kDebugGiSpecular:
    case kDebugHybridDirect:
    case kDebugHybridGi:
    case kDebugHybridSpecular:
    case kDebugNrcCache: value *= f.exposure; break; // radiance -> scene-linear
    case kDebugBaseColor:                                  // already linear reflectance
    case kDebugAlphaTests: break;                          // counts, to measure
    case kDebugIntersections:
    case kDebugBounces:
    case kDebugVolumeSteps:
    case kDebugVolumeSegments: value = SrgbToLinear(Turbo(value.r)); break;
    default: value = SrgbToLinear(value); break; // normals and scalars are shown as raw values
    }
    if (g.fog != kInvalidIndex)
    {
        float4 fog = FogInFront(f, id.xy);
        if (f.debugView == kDebugNone)
        {
            value = value * fog.a + fog.rgb;
        }
        if (g.fogTransmittance != kInvalidIndex)
        {
            RWTexture2D<float> transmittance = ResourceDescriptorHeap[g.fogTransmittance];
            transmittance[id.xy] = (g.fogTransmittanceScale != 0u ? transmittance[id.xy] : 1.0f) * fog.a;
        }
    }
    output[id.xy] = float4(value, 1.0f);
    if (g.before != kInvalidIndex)
    {
        // The surfaces the march laid the volumes over, resolved as above (in real time, so sum.a is
        // also their sample count): equal to the output wherever no volume is in front.
        Texture2D<float4> surface = ResourceDescriptorHeap[g.surface];
        RWTexture2D<float4> before = ResourceDescriptorHeap[g.before];
        float3 alone = sum.a > 0.0f ? surface[id.xy].rgb / sum.a : 0.0f;
        before[id.xy] = float4(alone * f.exposure, 1.0f);
    }
    if (g.specularHitDistance != kInvalidIndex)
    {
        Texture2D<float4> specularSignal = ResourceDescriptorHeap[g.specularSignal];
        RWTexture2D<float> hitDistance = ResourceDescriptorHeap[g.specularHitDistance];
        hitDistance[id.xy] = specularSignal[id.xy].a;
    }
}
