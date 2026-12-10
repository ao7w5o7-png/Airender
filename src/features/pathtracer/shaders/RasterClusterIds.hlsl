// air-shader-target: ps_6_6
// The visibility buffer of clustered instances (PrimaryRaster): the ids RasterClusters.hlsli gave the triangle.

// What it reads of RasterClusters.hlsli's outputs (and of GrassBlades.hlsl's, whose blades it draws too).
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
