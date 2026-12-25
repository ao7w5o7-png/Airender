// Cutouts (MaterialData::alphaCutoff, renderer::Material::alphaCutoff): where a material's colour
// texture has an alpha below its cutoff the surface is a hole, as for leaves, chains and decals. The
// instances of such materials are non-opaque in the acceleration structure (the others are forced
// opaque, so rays over them never stop for a candidate); every query that sees a non-opaque candidate
// asks AlphaCutsOut before committing it. A clustered instance's clusters of cutout materials are
// non-opaque the same way (ClusterShared.h, kClusterCutout), their hits' `primitive` ClusterHitPrimitive's.
// Shared by the GPU's queries (SceneAccess.hlsli, PathTracerKernel.hlsli), the raster's pixel shaders
// (RasterAccess.hlsli) and the CPU reference's BVH (ReferenceScene.h), through the hooks LoadInstance,
// LoadTriangle, LoadMaterial, LoadTextureSet and MaterialTextureSample. Plant cards (PlantCards.hlsli, through its hooks
// too) are holes where their micromaps are transparent: their instances are non-opaque, and where the device has opacity
// micromaps traversal reads them and never asks.
#ifndef AIR_PT_CUTOUT_HLSLI
#define AIR_PT_CUTOUT_HLSLI

#include "air/renderer/shader/PlantCards.hlsli"

// What AlphaCutsOut reads of an instance: its mesh, material and flags. LoadInstance unless the includer gives a hook
// that leaves the transforms out (SceneAccess.hlsli LoadInstanceMesh: a plant's needs none of its pose).
#ifndef AIR_PT_LOAD_INSTANCE_MESH
#define AIR_PT_LOAD_INSTANCE_MESH LoadInstance
#endif

// Whether material `material` is a hole at texture coordinates `uv` (before its uvScale); textureSets:
// IntegratorParams::textureSets. The raster's pixel shaders of clustered cutouts ask this with what their mesh shaders
// hand them, so that they read no cluster geometry (RasterClusters.hlsl, VirtualShadowDraw.hlsli).
bool MaterialCutsOut(uint textureSets, uint material, float2 uv)
{
    MaterialData m = LoadMaterial(material);
    if (!(m.alphaCutoff > 0.0f) || m.textureSet == kInvalidIndex)
    {
        return false;
    }
    TextureSetData set = LoadTextureSet(textureSets, m.textureSet);
    return MaterialTextureSample(set.color, uv * m.uvScale).w < m.alphaCutoff;
}

// MaterialCutsOut where the triangle may be a plant card's (its texture coordinates the card marker): then its micromap
// at `barycentrics` (of its vertices 1 and 2, in the mesh's order) decides.
bool MaterialCutsOut(uint textureSets, uint material, float2 uv, float2 barycentrics)
{
    if (IsPlantCardUv(uv))
    {
        MaterialData m = LoadMaterial(material);
        if (m.plantCards != kInvalidIndex)
        {
            return !PlantCardOpaque(m.plantCards, uint(floor(uv.x + 0.5f)), barycentrics);
        }
    }
    return MaterialCutsOut(textureSets, material, uv);
}

// Whether the ray passes through triangle `primitive` of `instance` at `barycentrics` (of vertices 1
// and 2); textureSets: IntegratorParams::textureSets.
bool AlphaCutsOut(uint textureSets, uint instance, uint primitive, float2 barycentrics)
{
    InstanceData data = AIR_PT_LOAD_INSTANCE_MESH(instance);
    Vertex v0;
    Vertex v1;
    Vertex v2;
    uint material = 0u;
    LoadTriangle(data, primitive, v0, v1, v2, material);
    float b0 = 1.0f - barycentrics.x - barycentrics.y;
    if (IsPlantCardUv(float2(v0.u, v0.v)))
    {
        return MaterialCutsOut(textureSets, material, float2(v0.u, v0.v), barycentrics);
    }
    float2 uv = float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * barycentrics.x + float2(v2.u, v2.v) * barycentrics.y;
    return MaterialCutsOut(textureSets, material, uv);
}

#endif
