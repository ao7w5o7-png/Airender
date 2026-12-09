// Cutouts (MaterialData::alphaCutoff, renderer::Material::alphaCutoff): where a material's colour
// texture has an alpha below its cutoff the surface is a hole, as for leaves, chains and decals. The
// instances of such materials are non-opaque in the acceleration structure (the others are forced
// opaque, so rays over them never stop for a candidate); every query that sees a non-opaque candidate
// asks AlphaCutsOut before committing it. A clustered instance's clusters of cutout materials are
// non-opaque the same way (ClusterShared.h, kClusterCutout), their hits' `primitive` ClusterHitPrimitive's.
// Shared by the GPU's queries (SceneAccess.hlsli, PathTracerKernel.hlsli), the raster's pixel shaders
// (RasterAccess.hlsli) and the CPU reference's BVH (ReferenceScene.h), through the hooks LoadInstance,
// LoadTriangle, LoadMaterial, LoadTextureSet and MaterialTextureSample.
#ifndef AIR_PT_CUTOUT_HLSLI
#define AIR_PT_CUTOUT_HLSLI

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

// Whether the ray passes through triangle `primitive` of `instance` at `barycentrics` (of vertices 1
// and 2); textureSets: IntegratorParams::textureSets.
bool AlphaCutsOut(uint textureSets, uint instance, uint primitive, float2 barycentrics)
{
    InstanceData data = LoadInstance(instance);
    Vertex v0;
    Vertex v1;
    Vertex v2;
    uint material = 0u;
    LoadTriangle(data, primitive, v0, v1, v2, material);
    float b0 = 1.0f - barycentrics.x - barycentrics.y;
    float2 uv = float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * barycentrics.x + float2(v2.u, v2.v) * barycentrics.y;
    return MaterialCutsOut(textureSets, material, uv);
}

#endif
