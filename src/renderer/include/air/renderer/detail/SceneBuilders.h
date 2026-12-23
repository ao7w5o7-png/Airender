#pragma once

// Helpers for descriptions made in code: what an import or the dynamics add to a scene, and the built-in scenes
// (src/scenes). Not for games.

#include "air/renderer/SceneDesc.h"

#include <string>

namespace air::renderer::detail
{

u32 AddMaterial(SceneDesc& scene, Material material);
u32 AddMesh(SceneDesc& scene, Mesh mesh);
Instance& AddInstance(SceneDesc& scene, std::string name, u32 mesh, u32 material);

// Points the camera from `eye` at `target` (camera yaw 0 / pitch 0 looks down -z).
void LookAt(Camera& camera, float3 eye, float3 target);

// The physical sky with its sun at elevation / azimuth (degrees).
void SetSun(SceneDesc& scene, float elevation, float azimuth);

// Disc in the plane through `center` facing `normal`, as a triangle fan.
Mesh MakeDisc(std::string name, float3 center, float3 normal, float radius, u32 segments);

// Deterministic random numbers (PCG32): the same sequence on every compiler and standard library,
// so generated scenes, and the images rendered from them, match across platforms.
class Random
{
public:
    explicit Random(u64 seed) : mState(seed * 6364136223846793005ull + 1442695040888963407ull) {}
    u32 NextU32()
    {
        const u64 old = mState;
        mState = old * 6364136223846793005ull + 1442695040888963407ull;
        const u32 shifted = u32(((old >> 18u) ^ old) >> 27u);
        const u32 rotation = u32(old >> 59u);
        return (shifted >> rotation) | (shifted << ((32u - rotation) & 31u));
    }
    float Next() { return float(NextU32() >> 8) * (1.0f / 16777216.0f); } // [0, 1)
    float Range(float lo, float hi) { return lo + (hi - lo) * Next(); }

private:
    u64 mState;
};

// Linear RGB for a hue in [0, 1) at full saturation and value.
float3 Hue(float h);

} // namespace air::renderer::detail
