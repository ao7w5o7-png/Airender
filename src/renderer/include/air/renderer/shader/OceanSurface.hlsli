// The ocean's surface vertices (docs/architecture.md §8.36), shared by C++ and HLSL: the cascades' fields summed at a
// grid point of a node, each read at the mip of the vertex's filter level with bilinear and linear filtering written
// out (texel loads and float arithmetic: the CPU twin, renderer::OceanSurface, makes the same vertices), each scaled by
// the shallow water's factors at the grid point. The includer defines, before including this file,
//   float4 OceanTexel(uint field, uint cascade, uint mip, uint x, uint z)
// the texel (x, z) of a cascade's mip of field 0 (displacement) or 1 (derivatives),
//   float OceanDepthTexel(uint level, uint x, uint z)
// the texel (x, z) of a level of the depth map (read only when there is one), and the frame's geomorph (OceanMorph):
//   float3 OceanMorphCamera()
//   float2 OceanMorphRange(uint level)
// the camera relative to the vertices' anchor and level's (start, end), (0, 0) where it does not morph.
#ifndef AIR_RENDERER_OCEAN_SURFACE_HLSLI
#define AIR_RENDERER_OCEAN_SURFACE_HLSLI

#include "air/renderer/shader/OceanShared.h"
#include "air/renderer/shader/TerrainShared.h"

AIR_INLINE float4 OceanMix(float4 a, float4 b, float t)
{
    return a + (b - a) * t;
}

// Field `field` of cascade `cascade` at mip `mip`, bilinear (wrapping), at (u, v) in texels of mip 0 within the tile:
// mip m's texel i holds mip 0's texels i 2^m to i 2^m + 2^m - 1 and stands at their middle.
float4 OceanBilinear(uint field, uint cascade, uint mip, uint resolution, float u, float v)
{
    float scale = 1.0f / float(1u << mip);
    uint size = resolution >> mip;
    float um = u * scale - 0.5f + 0.5f * scale;
    float vm = v * scale - 0.5f + 0.5f * scale;
    float fu = floor(um);
    float fv = floor(vm);
    float tu = um - fu;
    float tv = vm - fv;
    uint x0 = uint(int(fu) + int(size)) % size;
    uint z0 = uint(int(fv) + int(size)) % size;
    uint x1 = (x0 + 1u) % size;
    uint z1 = (z0 + 1u) % size;
    float4 bottom = OceanMix(OceanTexel(field, cascade, mip, x0, z0), OceanTexel(field, cascade, mip, x1, z0), tu);
    float4 top = OceanMix(OceanTexel(field, cascade, mip, x0, z1), OceanTexel(field, cascade, mip, x1, z1), tu);
    return OceanMix(bottom, top, tv);
}

// The seabed's depth at (x, z) (metres from the vertices' anchor) from the depth map's levels (bilinear, each giving
// way to the next at its edge), and how much of it the map knows (0 beyond it, or without one).
float OceanDepthAt(OceanShallowConstants s, float x, float z, AIR_OUT(float) known)
{
    known = 0.0f;
    if (s.depthMap == kOceanNoDepth)
    {
        return 0.0f;
    }
    float depth[2] = {0.0f, 0.0f};
    float cover[2] = {0.0f, 0.0f};
    for (uint level = 0u; level < 2u; ++level)
    {
        uint x0;
        uint z0;
        float tu;
        float tv;
        cover[level] = OceanDepthPlace(s, level, x, z, x0, z0, tu, tv);
        if (cover[level] > 0.0f)
        {
            depth[level] = OceanBilerp(OceanDepthTexel(level, x0, z0), OceanDepthTexel(level, x0 + 1u, z0),
                                       OceanDepthTexel(level, x0, z0 + 1u), OceanDepthTexel(level, x0 + 1u, z0 + 1u),
                                       tu, tv);
        }
    }
    known = cover[1];
    return depth[1] + (depth[0] - depth[1]) * cover[0];
}

// The fields summed over the cascades at (x, z) (metres from the vertices' anchor) for a vertex of filter level
// `level`, each cascade's scaled by its shallow water factors: displacement (Dx, Dy, Dz, Jxz) and derivatives (hx, hz,
// Jxx, Jzz).
void OceanSurfaceFields(OceanSurfaceConstants s, float4 vertical, float4 horizontal, float x, float z, uint level,
                        AIR_OUT(float4) displacement, AIR_OUT(float4) derivatives)
{
    displacement = float4(0.0f, 0.0f, 0.0f, 0.0f);
    derivatives = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float n = float(s.resolution);
    float inverse = 1.0f / n; // exact: a power of two
    for (uint c = 0u; c < s.cascades && level < s.flatLevel; ++c)
    {
        float mip = float(level) + OceanComponent(s.mipBias, c);
        if (mip >= float(s.mips - 1u))
        {
            continue;
        }
        mip = max(mip, 0.0f);
        uint m0 = uint(mip);
        float t = mip - float(m0);
        float u = OceanComponent(s.texelOffsetX, c) + x * OceanComponent(s.texelScale, c);
        float v = OceanComponent(s.texelOffsetZ, c) + z * OceanComponent(s.texelScale, c);
        u -= floor(u * inverse) * n;
        v -= floor(v * inverse) * n;
        float4 d = OceanBilinear(0u, c, m0, s.resolution, u, v);
        float4 g = OceanBilinear(1u, c, m0, s.resolution, u, v);
        if (t > 0.0f)
        {
            d = OceanMix(d, OceanBilinear(0u, c, m0 + 1u, s.resolution, u, v), t);
            g = OceanMix(g, OceanBilinear(1u, c, m0 + 1u, s.resolution, u, v), t);
        }
        float up = OceanComponent(vertical, c);
        float side = OceanComponent(horizontal, c);
        displacement += float4(d.x * side, d.y * up, d.z * side, d.w * side);
        derivatives += float4(g.x * up, g.y * up, g.z * side, g.w * side);
    }
}

// The filter level of a node's vertex (i, j) of its (kTerrainGrid + 1)^2 (OceanShared.h).
AIR_INLINE uint OceanVertexLevel(uint level, uint mask, uint corners, uint i, uint j)
{
    bool west = i == 0u;
    bool east = i == kTerrainGrid;
    bool south = j == 0u;
    bool north = j == kTerrainGrid;
    if ((west || east) && (south || north))
    {
        uint corner = (east ? 1u : 0u) + (north ? 2u : 0u);
        return level + ((corners >> (corner * kOceanCornerBits)) & 3u);
    }
    if (west)
    {
        return level + (mask & 1u);
    }
    if (east)
    {
        return level + ((mask >> 1u) & 1u);
    }
    if (south)
    {
        return level + ((mask >> 2u) & 1u);
    }
    if (north)
    {
        return level + ((mask >> 3u) & 1u);
    }
    return level;
}

// The grid point (x, z) (relative to the vertices' anchor) displaced as a vertex of filter level `level` shows it, and
// its normal (OceanNormal, not normalised).
void OceanSurfacePoint(OceanSurfaceConstants s, OceanShallowConstants shallow, float x, float z, uint level,
                       AIR_OUT(float3) position, AIR_OUT(float3) normal)
{
    float known = 0.0f;
    float depth = OceanDepthAt(shallow, x, z, known);
    float4 vertical;
    float4 horizontal;
    float surf;
    OceanLocalFactors(shallow, s.cascades, x, z, depth, known, vertical, horizontal, surf);
    float4 d;
    float4 g;
    OceanSurfaceFields(s, vertical, horizontal, x, z, level, d, g);
    position = float3(x + d.x, s.seaLevel + d.y, z + d.z);
    normal = OceanNormal(g.x, g.y, g.z, g.w, d.w);
}

// How far a vertex of filter level `level` at grid point (x, z) has moved towards level + 1's surface (OceanMorph).
float OceanMorphFactor(float seaLevel, uint level, float x, float z)
{
    float2 range = OceanMorphRange(level);
    if (!(range.y > 0.0f))
    {
        return 0.0f;
    }
    float3 d = float3(x, seaLevel, z) - OceanMorphCamera();
    return saturate((sqrt(d.x * d.x + d.y * d.y + d.z * d.z) - range.x) / (range.y - range.x));
}

// A node's vertex (i, j) relative to the vertices' anchor and its normal (not normalised), the node's first vertex at
// (originX, originZ), its spacing `spacing` and its place in its parent `child` (OceanVertexJob). Its filter level's
// geomorph (OceanMorph) moves it towards the parent level's surface: there a grid point of that level is displaced as
// it shows it, a point between two of its grid points lies in the middle of their edge, or of the diagonal its
// triangles share (TerrainTemplateTriangles: along x = z, but in the corner quads at (8, 0) and (0, 8)). Fully moved,
// the node's triangles lie on its parent's (but for two quads of the children, which cross those corner quads'
// diagonals). The two nodes sharing a vertex find it alike: their filter level there is the same (OceanVertexLevel),
// and so are the grid points beside it on the parent level's triangles (along the side between them).
void OceanSurfaceVertex(OceanSurfaceConstants s, OceanShallowConstants shallow, float originX, float originZ,
                        float spacing, uint level, uint mask, uint corners, uint child, uint i, uint j,
                        AIR_OUT(float3) position, AIR_OUT(float3) normal)
{
    float x = originX + float(i) * spacing;
    float z = originZ + float(j) * spacing;
    uint at = OceanVertexLevel(level, mask, corners, i, j);
    OceanSurfacePoint(s, shallow, x, z, at, position, normal);
    float morph = OceanMorphFactor(s.seaLevel, at, x, z);
    if (!(morph > 0.0f))
    {
        return;
    }
    // The vertex in its filter level's grid (sides stitched to a coarser node and corners: every 2nd or 4th vertex).
    uint e = at - level;
    float step = spacing * float(1u << e);
    bool oddX = ((i >> e) & 1u) != 0u;
    bool oddZ = ((j >> e) & 1u) != 0u;
    float3 target;
    float3 targetNormal;
    if (!oddX && !oddZ)
    {
        OceanSurfacePoint(s, shallow, x, z, at + 1u, target, targetNormal);
        targetNormal = normalize(targetNormal);
    }
    else
    {
        float ax = oddX ? -step : 0.0f;
        float az = oddZ ? -step : 0.0f;
        // Inside (oddX and oddZ: filter level `level`), the parent's quad holding it: its corner quads (7, 0) and
        // (0, 7) split along x = -z.
        uint quadX = (child & 1u) * 4u + (i >> 1u);
        uint quadZ = ((child >> 1u) & 1u) * 4u + (j >> 1u);
        if (oddX && oddZ && ((quadX == 7u && quadZ == 0u) || (quadX == 0u && quadZ == 7u)))
        {
            az = step;
        }
        float3 a;
        float3 b;
        float3 na;
        float3 nb;
        OceanSurfacePoint(s, shallow, x + ax, z + az, at + 1u, a, na);
        OceanSurfacePoint(s, shallow, x - ax, z - az, at + 1u, b, nb);
        target = (a + b) * 0.5f;
        targetNormal = normalize(normalize(na) + normalize(nb));
    }
    float3 own = normalize(normal);
    position = position + (target - position) * morph;
    normal = own + (targetNormal - own) * morph;
}

#endif
