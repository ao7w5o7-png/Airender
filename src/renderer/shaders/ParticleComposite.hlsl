#include "air/renderer/shader/GpuParticleShared.h"

[[vk::push_constant]] ConstantBuffer<ParticleConstants> g : register(b0);

[numthreads(kParticleTile, kParticleTile, 1)]
void Main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    ByteAddressBuffer arena = ResourceDescriptorHeap[g.arena];
    uint index = group.x + group.y * 65535u;
    if (index >= arena.Load(12))
        return;
    uint tile = arena.Load(ParticleActive(g.tiles) + index * 4);
    uint stride = (g.width + kParticleTile - 1) / kParticleTile;
    uint2 pixel = uint2(tile % stride, tile / stride) * kParticleTile + local.xy;
    if (pixel.x >= g.width || pixel.y >= g.height)
        return;

    Texture2D<float> depth = ResourceDescriptorHeap[g.depth];
    float2 p = float2(pixel) + .5f;
    int2 last = int2(round(float2(g.width, g.height) * g.scale)) - 1;
    float z = depth[clamp(int2(p * g.scale - g.jitter), 0, last)];
    // Accumulate thin scattering media in optical depth. Sorting by arrival
    // order would make overlapping droplets flicker as wave scheduling changes.
    float optical = 0.f;
    float3 scatter = 0.f;
    uint link = arena.Load(ParticleHeads() + tile * 4);
    while (link != 0)
    {
        uint node = link - 1;
        link = arena.Load(ParticleNodes(g.tiles, g.capacity) + node * 4);
        uint id = node / kParticleLinks;
        ParticleSplat s = arena.Load<ParticleSplat>(ParticleSplats(g.tiles) + id * sizeof(ParticleSplat));
        float2 d = p - s.pixel;
        float u = dot(d, s.major);
        float v = dot(d, float2(-s.major.y, s.major.x)) * s.aspect;
        // A rounded leading edge narrows into the tail along the projected velocity.
        float liquid = float(s.shape & 65535u) / 65535.f;
        float taper = liquid * saturate(.32f - u);
        // Curl and pinch each liquid strand in its own moving coordinates.
        // The envelope stays inside the tile bounds, including bent tips.
        float2 bend = float2((s.shape >> 16) & 255u, s.shape >> 24) / 127.5f - 1.f;
        if (liquid > 0.f && abs(u) < 1.f && abs(v) < 1.f)
        {
            v += liquid * bend.x * (.18f - 1.18f * u * u) * (1.f - abs(v));
            float neck = saturate(1.f - 4.f * abs(u - .56f * bend.y));
            v *= 1.f + liquid * (.93f * neck + .28f * bend.y * u * (1.f - abs(v)));
        }
        float w = saturate(1.f - u * u - v * v * (1.f + 3.f * taper * taper));
        float profile = w * w;
        float light = 1.f;
        // Keep mist and unresolved film soft. A resolved liquid edge has
        // a narrow transition, a translucent core and a sky-facing glint.
        if (liquid > 0.f && w > 0.f)
        {
            float invRadius = length(s.major) * s.aspect;
            float resolved = saturate(2.f * liquid) * saturate(1.3f - 2.f * invRadius);
            // Only resolve internal folds when the narrow axis spans enough
            // pixels. The phases ride with the filament, including in replay.
            float detail = 1.f - smoothstep(.057f, .22f, invRadius);
            float roll = sin(7.f * u + 4.f * v + 5.f * bend.y);
            float rib = sin(13.f * v - 3.f * u + 5.f * bend.x + 1.75f * roll);
            float film = saturate(.58f + .52f * rib + .38f * roll);
            w = saturate(w + detail * (.28f * film - .17f));
            float aa = clamp(1.18f * invRadius, .12f, .32f);
            float rim = smoothstep(.39f - aa, .39f + aa, w);
            profile = lerp(profile, rim * (.20f + .57f * w), .77f * resolved);
            profile *= lerp(1.f, .17f + 1.52f * film, detail);
            float up = -(u * s.major.y + v * s.major.x) * (s.aspect / invRadius);
            float glint = saturate(1.f - 4.5f * abs(w - .52f)) * saturate(2.4f * up);
            light += resolved * (.33f * up + .68f * glint - .09f + detail * (.31f * rib + .11f * roll));
        }
        float weight = profile * s.density * saturate((z - s.depth) * s.softness);
        optical += weight;
        scatter += weight * light * s.radiance;
    }
    if (optical > 0.f)
    {
        RWTexture2D<float4> output = ResourceDescriptorHeap[g.output];
        float4 frame = output[pixel];
        output[pixel] = float4(lerp(scatter / optical, frame.rgb, exp(-optical)), frame.a);
    }
}
