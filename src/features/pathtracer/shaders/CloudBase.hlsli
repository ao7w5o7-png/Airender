// Shared by the real-time passes and the path tracer. The page table indexes
// interpolation cells, so the two samples across a brick face are contiguous.
float CloudBaseSample(CloudData c, float3 uvw)
{
    Texture3D<float> base = ResourceDescriptorHeap[c.baseTexture];
#ifdef AIR_CLOUD_DIRECT_BASE
    return base.SampleLevel(gLinearWrap, uvw, 0.0f);
#else
    if (c.atlasInvDepth == 0.0f)
    {
        return base.SampleLevel(gLinearWrap, uvw, 0.0f);
    }
    float2 size = float2(c.gridX, c.gridZ);
    float3 p = float3(frac(uvw.xy - 0.5f / size) * size, uvw.z * float(c.gridY + 2u) - 0.5f);
    uint3 brick = min(uint3(p), uint3(c.gridX - 1u, c.gridZ - 1u, c.gridY)) / kCloudBrickSide;
    uint page = (brick.z * (c.gridZ / kCloudBrickSide) + brick.y) * (c.gridX / kCloudBrickSide) + brick.x;
    StructuredBuffer<float> table = ResourceDescriptorHeap[c.majorants];
    uint slot = uint(table[c.cellsX * c.cellsZ * c.cellsY + page]);
    if (slot == 0u)
    {
        return 0.0f;
    }
    --slot;
    uint3 block = uint3(slot % kCloudAtlasSide, (slot / kCloudAtlasSide) % kCloudAtlasSide,
                        slot / (kCloudAtlasSide * kCloudAtlasSide));
    float3 local = p - float3(brick * kCloudBrickSide);
    const float invSide = 1.0f / float(kCloudAtlasSide * kCloudBrickPitch);
    float3 at = (float3(block * kCloudBrickPitch) + local + 0.5f) * float3(invSide, invSide, c.atlasInvDepth);
    return base.SampleLevel(gLinearClamp, at, 0.0f);
#endif
}
