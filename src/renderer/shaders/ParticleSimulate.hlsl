#include "air/renderer/shader/GpuParticleShared.h"

[[vk::push_constant]] ConstantBuffer<ParticleConstants> g : register(b0);

// Publish a tile once, even when many emitters touch it simultaneously.
// The indirect dispatch can roll onto a second row for large viewports.
void LinkTile(RWByteAddressBuffer arena, uint tile, uint node)
{
    uint previous;
    arena.InterlockedExchange(ParticleHeads() + tile * 4, node + 1, previous);
    arena.Store(ParticleNodes(g.tiles, g.capacity) + node * 4, previous);
    if (previous == 0)
    {
        uint index;
        arena.InterlockedAdd(12, 1, index);
        arena.Store(ParticleActive(g.tiles) + index * 4, tile);
        arena.InterlockedMax(0, min(index + 1, 65535u));
        if (index >= 65535u)
            arena.InterlockedMax(4, index / 65535u + 1);
    }
}

[numthreads(kParticleLanes, 1, 1)]
void Main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    ByteAddressBuffer upload = ResourceDescriptorHeap[g.upload];
    ParticleEmitter e = upload.Load<ParticleEmitter>(g.emitters + group.x * sizeof(ParticleEmitter));
    ParticleSample p = SampleParticle(e, lane);
    if (p.density <= 0.f || p.radius <= 0.f)
        return;
    float3 d = p.position - g.eye;
    float z = dot(d, g.forward);
    if (z <= .25f || z >= g.farLimit)
        return;
    float scale = g.focal / z;
    float2 xy = float2(dot(d, g.right), -dot(d, g.up));
    float2 pixel = xy * scale + .5f * float2(g.width, g.height);
    float3 v = p.velocity - g.cameraVelocity;
    float2 drift = (float2(dot(v, g.right), -dot(v, g.up)) - xy * (dot(v, g.forward) / z)) * scale;
    float speed = length(drift);
    float2 dir = speed > .001f ? drift / speed : float2(1, 0);
    float maxRadius = float(kParticleTile * kParticleRadiusTiles);
    float r = min(maxRadius, scale * p.radius);
    float tail = e.taper * (.64f + .36f * p.cohesion);
    // Separate the ligament's physical length from shutter integration.
    // Camera translation must not smear the entire fan along the view.
    uint seed = e.seed * kParticleLanes + lane;
    float stretch = 1.f + tail * (.68f + 1.66f * ParticleRandom(seed, 15));
    float minor = min(maxRadius, sqrt(r * r / stretch + 1.1f));
    float major = min(maxRadius, minor * stretch + min(1.8f * minor, speed * g.shutter));
    // Conserve integrated opacity for subpixel and shutter-filtered particles.
    float density = p.density * r * r / (minor * major);
    density *= saturate((g.farLimit - z) * .2f) * saturate((z - .25f) * 4.f);
    if (density < .001f || any(pixel + major < 0) || any(pixel - major >= float2(g.width, g.height)))
        return;

    RWByteAddressBuffer arena = ResourceDescriptorHeap[g.arena];
    uint id = group.x * kParticleLanes + lane;
    uint shape = uint(tail * 65535.f + .5f) | (uint(65536.f * ParticleRandom(seed, 16)) << 16);
    float scatter = 1.f + tail * (.64f * ParticleRandom(seed, 17) - .32f);
    ParticleSplat splat = {pixel, z, density, dir / major, major / minor, rcp(max(.04f, p.radius)),
                           e.radiance * (g.exposure * scatter), shape};
    arena.Store<ParticleSplat>(ParticleSplats(g.tiles) + id * sizeof(ParticleSplat), splat);

    // Bounding radius guarantees at most kParticleSpan tiles along either axis.
    // Each particle owns its links, with no contention for a global node pool.
    uint2 lo = uint2(max(0.f, pixel - major)) / kParticleTile;
    uint2 hi = min(uint2(pixel + major), uint2(g.width - 1, g.height - 1)) / kParticleTile;
    hi = min(hi, lo + kParticleSpan - 1);
    uint stride = (g.width + kParticleTile - 1) / kParticleTile;
    uint node = id * kParticleLinks;
    for (uint y = lo.y; y <= hi.y; ++y)
        for (uint x = lo.x; x <= hi.x; ++x)
            LinkTile(arena, y * stride + x, node++);
}
