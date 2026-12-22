// Linear blend skinning (docs/architecture.md §8.40): a vertex moves by the blend of its four palette entries.
// Shared by Skinning.hlsl and the CPU (renderer::SkinVertices: the reference's poses, the tests), which so agree to
// rounding.
#ifndef AIR_RENDERER_SKINNING_HLSLI
#define AIR_RENDERER_SKINNING_HLSLI

#include "air/renderer/shader/SkinningShared.h"

#ifdef __cplusplus
namespace air::gpu
{
#endif

AIR_INLINE uint SkinJoint(SkinVertex v, uint influence)
{
    uint pair = influence < 2u ? v.joints01 : v.joints23;
    return (influence & 1u) != 0u ? pair >> 16u : pair & 0xFFFFu;
}

AIR_INLINE float4 SkinWeights(SkinVertex v)
{
    float scale = 1.0f / float(kSkinWeightOne);
    return float4(float(v.weights01 & 0xFFFFu) * scale, float(v.weights01 >> 16u) * scale,
                  float(v.weights23 & 0xFFFFu) * scale, float(v.weights23 >> 16u) * scale);
}

AIR_INLINE JointMatrix SkinBlend(JointMatrix m0, JointMatrix m1, JointMatrix m2, JointMatrix m3, float4 weights)
{
    JointMatrix m;
    m.row0 = m0.row0 * weights.x + m1.row0 * weights.y + m2.row0 * weights.z + m3.row0 * weights.w;
    m.row1 = m0.row1 * weights.x + m1.row1 * weights.y + m2.row1 * weights.z + m3.row1 * weights.w;
    m.row2 = m0.row2 * weights.x + m1.row2 * weights.y + m2.row2 * weights.z + m3.row2 * weights.w;
    return m;
}

AIR_INLINE float3 SkinPoint(JointMatrix m, float3 p)
{
    return float3(m.row0.x * p.x + m.row0.y * p.y + m.row0.z * p.z + m.row0.w,
                  m.row1.x * p.x + m.row1.y * p.y + m.row1.z * p.z + m.row1.w,
                  m.row2.x * p.x + m.row2.y * p.y + m.row2.z * p.z + m.row2.w);
}

// A normal under the blended matrix: by its cofactors (the inverse transpose times the determinant, whose sign a
// mirroring matrix flips back), so scaled and sheared blends keep it perpendicular to the surface. Normalized; `n`
// itself where the matrix has collapsed.
AIR_INLINE float3 SkinNormal(JointMatrix m, float3 n)
{
    float3 r0 = float3(m.row0.x, m.row0.y, m.row0.z);
    float3 r1 = float3(m.row1.x, m.row1.y, m.row1.z);
    float3 r2 = float3(m.row2.x, m.row2.y, m.row2.z);
    float3 c0 = cross(r1, r2);
    float3 c1 = cross(r2, r0);
    float3 c2 = cross(r0, r1);
    float3 skinned = float3(dot(c0, n), dot(c1, n), dot(c2, n));
    if (dot(r0, c0) < 0.0f)
    {
        skinned = float3(0.0f, 0.0f, 0.0f) - skinned;
    }
    float squared = dot(skinned, skinned);
    return squared > 1e-30f ? skinned * rsqrt(squared) : n;
}

#ifdef __cplusplus
} // namespace air::gpu
#endif

#endif // AIR_RENDERER_SKINNING_HLSLI
