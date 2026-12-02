// air-shader-target: ps_6_6
// The visibility buffer of clustered instances (PrimaryRaster): the ids RasterClusters.hlsl gave the triangle.

struct RasterClusterIdsInput
{
    float4 position : SV_Position;
    nointerpolation uint instance : INSTANCE;
    nointerpolation uint primitive : PRIMITIVE;
};

uint2 Main(RasterClusterIdsInput input) : SV_Target0
{
    return uint2(input.instance, input.primitive);
}
