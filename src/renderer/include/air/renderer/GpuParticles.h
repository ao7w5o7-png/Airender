#pragma once

#include "air/renderer/RenderFeature.h"
#include "air/renderer/shader/GpuParticleShared.h"

#include <functional>
#include <vector>

namespace air::renderer
{
// Supply live bursts every frame, oldest or newest first as appropriate. A
// burst has a stable seed and a caller-controlled clock. No history to flush
// when a camera, replay or scene changes. One batch is one indirect dispatch.
class ParticleBatch
{
public:
    // Returns false for invalid/expired sources or a full batch. The renderer
    // never splits or silently truncates a source.
    bool Add(const gpu::ParticleEmitter& emitter);
    void Reset(); // retain allocation for the next frame

    hlsl::float3 cameraVelocity{};
    float shutter = 1.f / 420.f; // half of the simulated exposure, seconds
    float farLimit = 65.f;

    const std::vector<gpu::ParticleEmitter>& Emitters() const { return mEmitters; }

private:
    std::vector<gpu::ParticleEmitter> mEmitters;
};

using ParticleSource = std::function<void(const FrameContext&, ParticleBatch&)>;

// Register in Post after opaque reconstruction and before display mapping.
// The source is called once on the frame thread; simulated particles, visible
// tiles and indirect arguments never cross the GPU/CPU boundary.
std::unique_ptr<RenderFeature> MakeGpuParticles(ParticleSource source);
} // namespace air::renderer
