// The surface of running water (docs/architecture.md §8.43), shared by C++ and HLSL: the slopes that bend a river's
// shading normal and the foam on it, from the current at the place (FlowSample, of a renderer::FlowMap).
//
// Three kinds of waves, as in photographs of brooks. Those that stand: a current holds the waves in place whose own
// speed against it equals its speed, g / k tanh(k depth) = speed^2, 5 - 25 cm long where a brook runs at 0.3 - 0.6
// m/s, their crests across it; a wave at an angle to the current meets less of it and is shorter by the cosine's
// square, which weaves the lozenges of a riffle. Drawn as packets of two or three crests that stay where they are and
// swell and sink (sparse convolution noise, Lagae et al. 2009). Those the current carries: the dimples of its eddies,
// noise that goes along with it for kFlowCycle seconds at a time, two patterns taking turns so that the sum of their
// variances never changes. And the wind's (Ripples.hlsli), which the current breaks up as it quickens.
#ifndef AIR_RENDERER_FLOW_WAVES_HLSLI
#define AIR_RENDERER_FLOW_WAVES_HLSLI

#include "air/renderer/shader/FlowShared.h"
#include "air/renderer/shader/Ripples.hlsli"

struct FlowSample
{
    float2 velocity; // m/s along x and z
    float depth;     // metres
    float waves;     // the standing waves' root mean square slope
    float foam;      // its mean coverage
};

// The seconds a pattern is carried before another takes its place (kRipplePeriod a whole, even number of them).
AIR_CONST float kFlowCycle = 2.0f;
AIR_CONST uint kFlowCycles = 128u; // a kRipplePeriod
// The packets' lattices: cells of 10 cm, 20, 40 and 80, a packet's radius one cell.
AIR_CONST float kFlowLattice = 0.1f;
AIR_CONST uint kFlowPackets = 2u; // a cell

// The wave number (radians per metre) of the waves that stand in a current of `speed` over `depth`, those along it.
AIR_INLINE float FlowStandingNumber(float speed, float depth)
{
    float s = max(speed * speed, 0.04f);
    float froude = min(s / (9.81f * max(depth, 0.02f)), 0.97f); // its square
    return clamp(9.81f / s * sqrt(1.0f - froude * froude), 7.0f, 130.0f);
}

// The standing packets of one lattice at p, of root mean square slope 1 (each wave faded by the footprint); `kept`
// takes the share of the variance the footprint keeps.
AIR_INLINE float2 FlowPacketSlope(float2 p, float2 along, float k0, float time, uint level, float footprint,
                                  AIR_OUT(float) kept)
{
    float cell = kFlowLattice * float(1u << level);
    float2 q = float2(p.x / cell, p.y / cell);
    float bx = floor(q.x);
    float bz = floor(q.y);
    float span = footprint * k0 * (1.0f / kRippleTwoPi);
    float fade = exp(-2.0f * span * span);
    kept = fade * fade;
    float2 slope = float2(0.0f, 0.0f);
    if (fade < 1e-2f)
    {
        return slope;
    }
    for (uint i = 0u; i < 9u * kFlowPackets; ++i)
    {
        float cx = bx + float(i % 3u) - 1.0f;
        float cz = bz + float((i / 3u) % 3u) - 1.0f;
        uint h = RippleHash(uint(int(cx)), uint(int(cz)), 101u + 8u * level + i / 9u);
        float2 d = float2(q.x - cx - float(h & 255u) * (1.0f / 256.0f), q.y - cz - float((h >> 8u) & 255u) * (1.0f / 256.0f));
        float r = d.x * d.x + d.y * d.y;
        if (r < 1.0f)
        {
            uint g = RippleHash(h, level, 7u);
            float angle = 0.8f * (float((h >> 16u) & 255u) * (2.0f / 255.0f) - 1.0f);
            float c = cos(angle);
            float2 direction = RippleTurn(along, c, sin(angle));
            // It swells and sinks, and sways a little to and fro, some 0.4 - 1.2 times a second.
            float beat = kRippleTwoPi * frac(time * float(100u + (g & 127u) * 2u) * (1.0f / kRipplePeriod) +
                                             float((g >> 8u) & 255u) * (1.0f / 256.0f));
            float phase = kRippleTwoPi * float(h >> 24u) * (1.0f / 256.0f) + 0.5f * sin(beat);
            float window = (1.0f - r) * (1.0f - r) * (0.65f + 0.35f * cos(beat));
            float s = window * sin((direction.x * d.x + direction.y * d.y) * cell * k0 / (c * c) + phase);
            slope = float2(slope.x + direction.x * s, slope.y + direction.y * s);
        }
    }
    // The packets' variance: 2 a cell of integral pi / 5, half of it the sine's, 0.484 the swell's.
    float scale = 1.814f * fade;
    return float2(slope.x * scale, slope.y * scale);
}

// The slope of gradient noise at q (in cells), of root mean square about 1.
AIR_INLINE float2 FlowNoiseSlope(float2 q, uint seed)
{
    float ix = floor(q.x);
    float iy = floor(q.y);
    float fx = q.x - ix;
    float fy = q.y - iy;
    uint x0 = uint(int(ix));
    uint y0 = uint(int(iy));
    uint ha = RippleHash(x0, y0, seed);
    uint hb = RippleHash(x0 + 1u, y0, seed);
    uint hc = RippleHash(x0, y0 + 1u, seed);
    uint hd = RippleHash(x0 + 1u, y0 + 1u, seed);
    float a = RippleRamp(ha, fx, fy);
    float b = RippleRamp(hb, fx - 1.0f, fy);
    float c = RippleRamp(hc, fx, fy - 1.0f);
    float d = RippleRamp(hd, fx - 1.0f, fy - 1.0f);
    float ux = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    float uy = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);
    float dx = 30.0f * fx * fx * (fx * (fx - 2.0f) + 1.0f);
    float dy = 30.0f * fy * fy * (fy * (fy - 2.0f) + 1.0f);
    // The corners' own gradients, and the blend's.
    float gx = lerp(lerp(RippleRamp(ha, 1.0f, 0.0f), RippleRamp(hb, 1.0f, 0.0f), ux),
                    lerp(RippleRamp(hc, 1.0f, 0.0f), RippleRamp(hd, 1.0f, 0.0f), ux), uy) +
               dx * lerp(b - a, d - c, uy);
    float gy = lerp(lerp(RippleRamp(ha, 0.0f, 1.0f), RippleRamp(hb, 0.0f, 1.0f), ux),
                    lerp(RippleRamp(hc, 0.0f, 1.0f), RippleRamp(hd, 0.0f, 1.0f), ux), uy) +
               dy * lerp(c - a, d - b, ux);
    return float2(1.15f * gx, 1.15f * gy);
}

// Where the pattern of turn `i` (0, 1) that the current carries over p lies in its noise, and its weight: the squares
// of the two weights sum to 1.
AIR_INLINE float2 FlowCarried(float2 p, float2 velocity, float time, uint i, AIR_OUT(float) weight)
{
    float cycles = time * (1.0f / kFlowCycle) + 0.5f * float(i);
    float turn = floor(cycles);
    float age = cycles - turn;
    weight = sin(0.5f * kRippleTwoPi * age);
    uint h = RippleHash(uint(int(turn)) & (kFlowCycles - 1u), i, 77u);
    float back = (age - 0.5f) * kFlowCycle;
    return float2(p.x - velocity.x * back + 0.61f * float(h & 1023u),
                  p.y - velocity.y * back + 0.61f * float((h >> 10u) & 1023u));
}

// How far a current of `speed` makes waves of its own, and breaks up the wind's: 0 where it hardly moves, 1 from 0.3 m/s.
AIR_INLINE float FlowRun(float speed)
{
    float run = saturate((speed - 0.03f) * 4.0f);
    return run * run * (3.0f - 2.0f * run);
}

// The root mean square slope of what the current carries.
AIR_INLINE float FlowCarriedSlope(FlowSample flow, float run)
{
    return run * (0.012f + 0.45f * flow.waves);
}

// The variance of all the waves' slopes there, `wind` that of the ripples the wind raises: FlowSlope's with none of them
// resolved.
AIR_INLINE float FlowVariance(FlowSample flow, float wind)
{
    float run = FlowRun(sqrt(flow.velocity.x * flow.velocity.x + flow.velocity.y * flow.velocity.y));
    float calm = 1.0f - 0.8f * run;
    float carried = FlowCarriedSlope(flow, run);
    return wind * calm * calm + (run > 0.0f ? flow.waves * flow.waves : 0.0f) + carried * carried;
}

// The slope (dh/dx, dh/dz) of the water at p (metres along the river's x and z) in the current `flow`: `wind` the slope
// of the ripples the wind raises there and `unresolved` their variance the footprint averages away (RippleSlope), taken
// over and added to.
AIR_INLINE float2 FlowSlope(FlowSample flow, float2 p, float2 wind, float time, float footprint,
                            AIR_INOUT(float) unresolved)
{
    float speed = sqrt(flow.velocity.x * flow.velocity.x + flow.velocity.y * flow.velocity.y);
    float run = FlowRun(speed);
    float calm = 1.0f - 0.8f * run;
    float2 slope = float2(wind.x * calm, wind.y * calm);
    unresolved *= calm * calm;
    if (run <= 0.0f)
    {
        return slope;
    }
    float2 along = float2(flow.velocity.x / speed, flow.velocity.y / speed);
    if (flow.waves > 0.002f)
    {
        float k0 = FlowStandingNumber(speed, flow.depth);
        // The lattice whose packets hold two or three of these crests: between two of them, some of both.
        float level = clamp(log2(1.2f * kRippleTwoPi / (k0 * kFlowLattice)), 0.0f, 2.999f);
        uint low = uint(floor(level));
        float share = level - floor(level);
        for (uint i = 0u; i < 2u; ++i)
        {
            float part = i == 0u ? 1.0f - share : share; // of the variance
            if (part > 0.01f)
            {
                float kept;
                float2 s = FlowPacketSlope(p, along, k0, time, low + i, footprint, kept);
                float scale = flow.waves * sqrt(part);
                slope = float2(slope.x + s.x * scale, slope.y + s.y * scale);
                unresolved += scale * scale * (1.0f - kept);
            }
        }
    }
    // The eddies' dimples: cells of 40, 18 and 8 cm.
    float carried = FlowCarriedSlope(flow, run);
    for (uint turn = 0u; turn < 2u; ++turn)
    {
        float weight;
        float2 q = FlowCarried(p, flow.velocity, time, turn, weight);
        float size = 0.4f;
        for (uint octave = 0u; octave < 3u; ++octave)
        {
            float span = footprint / size;
            float fade = exp(-2.0f * span * span);
            float scale = 0.577f * carried * weight;
            if (fade > 0.01f)
            {
                float2 s = FlowNoiseSlope(float2(q.x / size, q.y / size), 11u + octave);
                slope = float2(slope.x + s.x * scale * fade, slope.y + s.y * scale * fade);
            }
            unresolved += scale * scale * (1.0f - fade * fade);
            size *= 0.45f;
        }
    }
    return slope;
}

// The foam's coverage at p: the current's mean coverage torn into flecks and streaks of bubbles that go along with it;
// over a footprint wider than they are, the mean.
AIR_INLINE float FlowFoam(FlowSample flow, float2 p, float time, float footprint)
{
    if (flow.foam <= 0.004f)
    {
        return 0.0f;
    }
    float covered = 0.0f;
    for (uint turn = 0u; turn < 2u; ++turn)
    {
        float weight;
        float2 q = FlowCarried(p, flow.velocity, time, turn, weight);
        float n = 0.0f;
        float kept = 0.0f; // of the octaves' variance, what the footprint resolves
        float size = 0.15f;
        float share = 1.0f;
        for (uint octave = 0u; octave < 4u; ++octave)
        {
            float span = footprint / size;
            float fade = exp(-2.0f * span * span);
            n += share * fade * RippleNoise(float2(q.x / size, q.y / size), 1u << 16u, 31u + octave);
            kept += share * share * fade * fade;
            size *= 0.42f;
            share *= 0.9f;
        }
        // The noise of spread 1, about normal: it covers where it exceeds a threshold that falls as the foam grows, over
        // an edge as soft as what is not resolved varies (the smooth step of a normal distribution's spread).
        n *= 1.0f / (kRippleNoiseSpread * 1.73f);
        float lost = saturate(1.0f - kept * (1.0f / 2.998f));
        float t = saturate(0.5f + 0.224f / sqrt(0.0196f + lost) * (n - 1.9f + 3.8f * flow.foam));
        covered += weight * weight * t * t * (3.0f - 2.0f * t);
    }
    return covered;
}

#endif
