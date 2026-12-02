// air-shader-target: vs_6_6
// A mesh instance's triangles into a raster view (PrimaryRaster): SV_VertexID walks its index buffer, the
// vertex comes from its vertex buffer (no input layout).

#include "RasterAccess.hlsli"

struct RasterInstanceVertex
{
    float4 position : SV_Position;
    nointerpolation uint instance : INSTANCE; // scene instance + 1
};

RasterInstanceVertex Main(uint vertex : SV_VertexID)
{
    InstanceData instance = LoadInstance(g.instance);
    Vertex v = LoadVertex(instance, LoadIndex(instance, vertex));
    RasterInstanceVertex o;
    o.position = RasterClip(RasterToWorld(instance, v.position));
    o.instance = g.instance + 1u;
    return o;
}
