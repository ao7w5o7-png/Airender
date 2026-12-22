# GPU particles

Use [MakeGpuParticles](../src/renderer/include/air/renderer/GpuParticles.h) in the Post stage after scene reconstruction and before exposure or tone mapping. The feature consumes linear view depth and the frame's camera jitter.

## Emit a burst

The source callback runs once per rendered frame. Keep the seed, release origin, velocity and other initial conditions fixed for a burst. Submit its current age while it is alive. When the source moves during emission, set `sourceVelocity` in metres per second. Subtract the current scene origin from the release position before submitting it. Set `batch.cameraVelocity` to account for camera translation during shutter integration.

```cpp
auto particles = renderer::MakeGpuParticles(
    [&](const renderer::FrameContext& frame, renderer::ParticleBatch& batch)
    {
        gpu::ParticleEmitter e{};
        const auto& base = frame.scene.origin;
        e.origin = {float(release.x - base.x), float(release.y - base.y), float(release.z - base.z)};
        e.seed = burstId;
        e.count = 96;
        e.age = float(simulationTime - releaseTime);
        e.duration = .08f;
        e.lifetime = .55f;
        e.velocity = {0.f, 2.6f, 0.f};
        e.velocitySpread = {1.3f, .5f, 1.3f};
        e.gravity = 9.81f;
        e.drag = .9f;
        e.wind = {1.f, 0.f, 0.f};
        e.radiusMin = .003f;
        e.radiusMax = .012f;
        e.radiance = frame.scene.sky.meanRadiance;
        e.density = .85f;
        e.fadeIn = 30.f;
        e.fadeOut = 8.f;
        batch.Add(e);
    });
runner.AddFeature("particles", std::move(particles));
```

All durations are seconds. Lifetime includes the emission window. Fade rates are inverse seconds, with a value of 10 giving a 100 ms ramp. Density controls optical depth at the centre of the splat. Radiance is linear and unexposed. Wind and drag apply horizontally, gravity vertically. Positive growth expands the radius in metres per second. The renderer clamps projected half-length to 64 pixels.

For a breaking liquid sheet, set `strandSize` to the number of adjacent particles sharing an initial path. A value of 0 or 1 keeps independent trajectories. The extra radius fraction is `initialWidth * exp(-breakupRate * t)`, where `t` is the time since the individual particle left the source. Set `taper` from 0 to 1 to narrow the trailing edge along the direction of motion. Leave these fields zero for diffuse mist.

To open a strand into a fan, set `sheetTaper` to the fractional loss of width across the sheet and `sheetShear` to the velocity offset in metres per second at the outer edge. Each row shares one release time and initial radius. The root travels more slowly than the tip. Rows are independent so the sheet can break up as it rises.

## Budget and behavior

- Each emitter uses one 128-thread group. Submit 1–128 particles per emitter, at most 256 emitters per batch. `Add` returns false when a source is invalid, expired or over budget. Use distinct seeds when splitting a larger effect.
- The GPU evaluates deterministic trajectories from age, bins visible splats, and builds indirect dispatch arguments. Only occupied 16 × 16 tiles run the composite. Empty batches add no passes. A full batch uses about 11.7 MiB of transient storage at 1080p. Cost depends on projected area and overlap.
- Overlapping particles share an optical-depth-weighted radiance. Depth fades intersections with opaque surfaces. The simulation has no collision history or feedback to the fluid. This suits fine spray and drifting mist. Keep geometry for features that need to cast shadows.
- For capacity planning, 24 active sources with three emitters each use 72 of the 256 emitter slots. Each emitter submits one 176-byte descriptor and describes up to 128 particles. The GPU computes individual births, motion, visibility and shading.

## Verification

Run `air_tests GpuParticles_` for the shared integrator, capacity and render-graph checks. Build `air_particlecheck` on D3D12 and run `air_particlecheck build/shaders` for a pixel comparison of 32,768 particles, depth occlusion, a maximum-radius splat and an empty indirect dispatch. The dedicated test reads back the image. A real-time frame has no particle readback.
