// air-shader-target: vs_6_6
// A mesh instance's triangles into a raster view (PrimaryRaster): SV_VertexID walks its index buffer, the
// vertex comes from its vertex buffer (no input layout). A draw of several instances (a run of one mesh the
// dynamics move) draws the scene's instances from g.instance on (SV_InstanceID); one hidden (a ball not thrown)
// draws nothing.

#include "RasterAccess.hlsli"

struct RasterInstanceVertex
{
    float4 position : SV_Position;
    nointerpolation uint instance : INSTANCE; // scene instance + 1
};

RasterInstanceVertex Main(uint vertex : SV_VertexID, uint drawn : SV_InstanceID)
{
    uint index = g.instance + drawn;
    InstanceData instance = LoadInstance(index);
    RasterInstanceVertex o;
    o.instance = index + 1u;
    if ((instance.flags & kInstanceHidden) != 0u)
    {
        o.position = float4(2.0f, 2.0f, 2.0f, 1.0f); // outside every view, and every vertex the same
        return o;
    }
    Vertex v = LoadVertex(instance, LoadIndex(instance, vertex));
    o.position = RasterClip(RasterToWorld(instance, v.position));
    return o;
}
