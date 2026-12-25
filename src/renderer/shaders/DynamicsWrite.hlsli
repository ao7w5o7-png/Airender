// The write of a moved body's InstanceData and TLAS instance (docs/architecture.md §8.28), after DynamicsCommon.hlsli
// and DynamicsStep.hlsli.
#ifndef AIR_DYNAMICS_WRITE_HLSLI
#define AIR_DYNAMICS_WRITE_HLSLI

// A body's transform (rotation q, uniform scale, middle p) into its InstanceData and its TLAS instance (mask 0: out of
// sight). The transform it replaces becomes the frame before's, unless `still` (it did not move this frame, or jumped
// there): the frame before's then is this one less `way`, what it has moved since its birth.
void WriteInstance(uint index, float3 p, float4 q, float scale, uint mask, bool still, float3 way)
{
    RWStructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[f.instances];
    InstanceData d = instances[index];
    float3 x = QuatRotate(q, float3(1.0f, 0.0f, 0.0f));
    float3 y = QuatRotate(q, float3(0.0f, 1.0f, 0.0f));
    float3 z = QuatRotate(q, float3(0.0f, 0.0f, 1.0f));
    d.previousToWorld0 = d.objectToWorld0;
    d.previousToWorld1 = d.objectToWorld1;
    d.previousToWorld2 = d.objectToWorld2;
    d.objectToWorld0 = float4(float3(x.x, y.x, z.x) * scale, p.x);
    d.objectToWorld1 = float4(float3(x.y, y.y, z.y) * scale, p.y);
    d.objectToWorld2 = float4(float3(x.z, y.z, z.z) * scale, p.z);
    float inverse = 1.0f / scale;
    d.normalToWorld0 = float4(float3(x.x, y.x, z.x) * inverse, 0.0f);
    d.normalToWorld1 = float4(float3(x.y, y.y, z.y) * inverse, 0.0f);
    d.normalToWorld2 = float4(float3(x.z, y.z, z.z) * inverse, 0.0f);
    if (still)
    {
        d.previousToWorld0 = d.objectToWorld0 - float4(0.0f, 0.0f, 0.0f, way.x);
        d.previousToWorld1 = d.objectToWorld1 - float4(0.0f, 0.0f, 0.0f, way.y);
        d.previousToWorld2 = d.objectToWorld2 - float4(0.0f, 0.0f, 0.0f, way.z);
    }
    d.flags = (d.flags & ~kInstanceHidden) | kInstanceMoving | (mask == 0u ? kInstanceHidden : 0u);
    instances[index] = d;
    RWByteAddressBuffer descs = ResourceDescriptorHeap[f.descs];
    uint at = index * 64u;
    descs.Store4(at, asuint(d.objectToWorld0));
    descs.Store4(at + 16u, asuint(d.objectToWorld1));
    descs.Store4(at + 32u, asuint(d.objectToWorld2));
    uint word = descs.Load(at + 48u);
    descs.Store(at + 48u, (word & 0xFFFFFFu) | (mask << 24u));
}

#endif
