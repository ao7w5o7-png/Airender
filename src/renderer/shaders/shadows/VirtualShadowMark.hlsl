// The pages the receivers need (VirtualShadowMaps, docs/architecture.md §8.32): a thread per pixel of the visibility
// buffer finds its surface from the depth (reversed infinite: the near plane over the view depth) and marks the
// pages its lookup reads (VsmMarkReceiver). The first group also starts the frame's counters (VsmStartCounters).

#include "VirtualShadowCommon.hlsli"
#include "air/renderer/shader/VirtualShadowReceivers.hlsli"

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID, uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
    VirtualShadowData d = LoadShadowData();
    if (groupId.x == 0u && groupId.y == 0u)
    {
        for (uint i = thread; i < kVsmCounterWords + kVsmHistogramWords; i += 64u)
        {
            VsmStartCounters(i);
        }
    }

    bool inside = id.x < g.width && id.y < g.height;
    Texture2D<float> depthTexture = ResourceDescriptorHeap[g.depth];
    float depth = inside ? depthTexture[min(id.xy, uint2(g.width - 1u, g.height - 1u))] : 0.0f;
    bool grass = false;
    if (inside && g.receivers != kInvalidIndex)
    {
        Texture2D<uint4> records = ResourceDescriptorHeap[g.receivers];
        grass = any(records[id.xy] != 0u);
    }
    depth = VsmReceives(g.flags, grass) ? depth : 0.0f;
    float viewDepth = d.cameraForward.w / max(depth, 1e-30f);
    float2 ndc = (float2(id.xy) + 0.5f) / float2(g.width, g.height) * 2.0f - 1.0f;
    float3 ray = d.cameraForward.xyz + d.cameraRight.xyz * ndc.x - d.cameraUp.xyz * ndc.y;
    VsmMarkReceiver(d, depth > 0.0f, VsmLightPosition(d, d.anchor.xyz + ray * viewDepth),
                    VsmReceiverDepth(viewDepth, grass) * d.anchor.w);
}
