// World-space patch that follows the hull. The outer cells absorb outgoing waves.
// All positions here are relative to the snapped centre, including on an origin shift.
#include "air/renderer/shader/WakeShared.h"
#include "air/renderer/shader/HullWave.h"

[[vk::push_constant]] ConstantBuffer<WakeConstants> g : register(b0);
SamplerState gLinearClamp : register(s0);

float4 Previous(int2 cell)
{
    Texture2D<float4> field = ResourceDescriptorHeap[g.history];
    if (g.reset != 0u || any(cell < 0) || any(cell >= int(kWakeSize)))
        return 0.0f;
    return field[cell];
}

// Smooth, compact support keeps the two jets separated where they leave the transom.
float Brush(float2 p)
{
    float t = saturate(1.0f - dot(p, p));
    return t * t;
}

// Bake a periodic, folded film once per scene. The two noise channels are
// independent. The last two store a perforated sheet and its eroded fringe.
float2 Rand2(int2 p, int n)
{
    uint2 i = uint2((p % n + n) % n);
    uint h = (i.x * 1664525u) ^ (i.y * 1013904223u) ^ (uint(n) * 2246822519u);
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return float2(h & 65535u, h >> 16) / 65535.0f;
}

float2 Noise(float2 p, int n)
{
    float2 u = p * n;
    int2 c = int2(floor(u));
    float2 t = smoothstep(0.0f, 1.0f, frac(u));
    return lerp(lerp(Rand2(c, n), Rand2(c + int2(1, 0), n), t.x),
                lerp(Rand2(c + int2(0, 1), n), Rand2(c + 1, n), t.x), t.y) - 0.5f;
}

// The union of irregularly sized voids in a draining film. A second,
// finer layer eats through the webs between larger pools of open water.
float Web(float2 p, int n)
{
    float2 u = p * n;
    int2 cell = int2(floor(u));
    float d = 1.0f;
    [unroll]
    for (int j = -1; j <= 1; ++j)
        [unroll]
        for (int i = -1; i <= 1; ++i)
        {
            int2 offset = int2(i, j);
            float2 seed = Rand2(cell + offset, n);
            float2 v = frac(u) - float2(offset) - (0.16f + 0.68f * seed);
            float radius = 0.14f + 0.49f * frac(dot(seed, float2(83.13f, 53.51f)));
            d = min(d, length(v) - radius);
        }
    return smoothstep(-0.20f, 0.31f, d);
}

float4 FoamDetail(float2 uv)
{
    float2 f = Noise(uv, 5) + 0.42f * Noise(uv, 12) + 0.21f * Noise(uv, 27);
    float2 p = uv + 0.085f * float2(f.y, -f.x);
    float2 roll = Noise(p, 9) + 0.65f * Noise(p, 19) + 0.35f * Noise(p, 39) +
                  0.22f * Noise(p, 79) + 0.14f * Noise(uv, 161);
    float2 grains = Noise(uv, 117);
    float2 v = uv + 0.033f * f + 0.016f * roll + 0.005f * grains;
    return saturate(float4(0.47f + 0.94f * roll + 0.17f * grains, Web(v, 21), Web(v, 51)));
}

// A one-cell pressure halo supplies both faces of every cell. Keep the two
// separable filters in group memory, with no extra persistent field or dispatch.
static const uint kPressureSide = kWakeGroup + 2u;
static const uint kTile = kPressureSide + 2u * kWakeRadius;
groupshared float heights[kTile][kTile];
groupshared float2 rows[kTile][kPressureSide];
groupshared float pressures[kPressureSide][kPressureSide];

void PressureTile(int2 first, uint lane)
{
    const uint lanes = kWakeGroup * kWakeGroup;
    for (uint i = lane; i < kTile * kTile; i += lanes)
    {
        uint x = i % kTile, y = i / kTile;
        int2 at = first + int2(x, y) - int(kWakeRadius + 1u);
        heights[y][x] = Previous(at).z;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint j = lane; j < kPressureSide * kTile; j += lanes)
    {
        uint x = j % kPressureSide, y = j / kPressureSide;
        uint cx = x + kWakeRadius;
        float2 bands = WakeWeight(0u) * heights[y][cx];
        [unroll]
        for (uint r = 1u; r <= kWakeRadius; ++r)
            bands += WakeWeight(r) * (heights[y][cx - r] + heights[y][cx + r]);
        rows[y][x] = bands;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint k = lane; k < kPressureSide * kPressureSide; k += lanes)
    {
        uint x = k % kPressureSide, y = k / kPressureSide;
        uint cy = y + kWakeRadius;
        float2 bands = WakeWeight(0u) * rows[cy][x];
        [unroll]
        for (uint r = 1u; r <= kWakeRadius; ++r)
            bands += WakeWeight(r) * (rows[cy - r][x] + rows[cy + r][x]);
        pressures[y][x] = WakePressure(heights[cy][x + kWakeRadius], bands);
    }
    GroupMemoryBarrierWithGroupSync();
}

[numthreads(kWakeGroup, kWakeGroup, 1)]
void Main(uint3 id : SV_DispatchThreadID, uint3 local : SV_GroupThreadID, uint lane : SV_GroupIndex)
{
    RWTexture2D<float4> outputField = ResourceDescriptorHeap[g.outputField];
    if (g.reset == kWakeBake)
    {
        outputField[id.xy] = FoamDetail((float2(id.xy) + 0.5f) / float(kWakeDetailSize));
        return;
    }
    RWTexture2D<float4> airOutput = ResourceDescriptorHeap[g.airOutput];
    int2 c = int2(id.xy) + int2(g.scroll);
    PressureTile(c - int2(local.xy), lane);
    uint x = local.x + 1u, y = local.y + 1u;
    float4 neighbours = float4(pressures[y][x - 1u], pressures[y][x + 1u],
                               pressures[y - 1u][x], pressures[y + 1u][x]);
    float4 s = Previous(c);
    float4 l = Previous(c - int2(1, 0)), r = Previous(c + int2(1, 0));
    float4 d = Previous(c - int2(0, 1)), u = Previous(c + int2(0, 1));
    float3 wave = WakeWave(s, l, r, d, u, pressures[y][x], neighbours, g.courant, g.drag);
    float2 here = float2(id.xy) + 0.5f - 0.5f * kWakeSize;
    float2 p = (here * g.cell - g.source) / g.hull;
    float feed = 0.0f;
    float entrain = 0.0f;
    [branch]
    if (dot(p, p) < 36.0f)
    {
        float2 beam = float2(-g.bow.y, g.bow.x);
        float along = dot(g.bow, p);
        float across = dot(beam, p);
        float side = across < 0.0f ? -1.0f : 1.0f;
        bool floats = g.floats != 0u;
        float speed = min(g.speed, 22.0f);
        float wash = smoothstep(1.2f, 9.5f, speed);
        float thrust = floats ? 0.0f : smoothstep(0.65f, 8.8f, g.advance);
        // The moving pressure footprint follows the wetted hull. The forward
        // shoulder parts the water. It closes again inboard of the transom.
        // A planing bow rides higher, shifting load towards the stern.
        float travel = g.advance < -0.25f ? -1.f : 1.f;
        float front = along * travel;
        float rise = dot(g.trim, float2(along, across));
        float load = clamp(1.0f - rise * 1.85f + 0.18f * g.slip * side, 0.28f, 1.54f);
        float planing = smoothstep(3.6f, 9.8f, abs(g.advance));
        float entry = 1.54f - 0.42f * planing - 0.95f * g.trim.x * travel;
        float width = floats ? 1.29f : 1.12f - 0.90f * smoothstep(0.48f, 2.94f, along);
        float gap = abs(across) - width;
        float shoulder = Brush(float2((front - entry) / 1.32f, gap / (floats ? 0.32f : 0.55f)));
        float stern = Brush(float2((front + 2.36f) / 0.87f, (gap - 0.12f) / 0.54f));
        float chine = Brush(float2((front + 0.48f) / 2.28f, gap / (floats ? 0.32f : 0.47f)));
        float push = speed * load * (floats ? 1.19f * shoulder + 0.28f * chine - 0.17f * stern
                                             : .51f * shoulder + .16f * chine - .11f * stern);
        float2 force = beam * (side * push + 2.55f * g.slip * chine);
        // A crest meets the immersed side before it spills. Keep the shoulder
        // mostly clear, allowing the moving front itself to produce white water.
        float2 gradient = float2(r.z - l.z, u.z - d.z);
        float face = -side * dot(beam, gradient);
        float burst = smoothstep(-0.13f, 0.48f, s.z + face * 0.74f - rise + 0.1f * g.impact);
        float run = 0.5f + 0.5f * sin(9.f * g.phase + side + sin(5.f * g.phase + side * 1.9f));
        float spreadSide = saturate((1.6f - front) * 0.25f);
        float shoulderLine = gap - 0.27f - (floats ? 0.14f : 0.40f + .41f * run) * spreadSide;
        float outer = Brush(float2((front + 0.31f) / 2.4f, shoulderLine / (0.36f + 0.22f * spreadSide)));
        force += beam * side * speed * (0.36f + 0.45f * burst) * outer * (floats ? 1.f : .48f);
        float slam = g.impact * (shoulder + stern + chine);
        float scale = g.dt / g.hull;
        if (!floats)
        {
            // Apply pressure only where the hull touches the surface. Each pulse
            // then propagates in world space, including after the helm turns.
            // The wetted length varies as the hull pitches. Modulate only the
            // pressure source, so waves already released retain their phase.
            float pulse = .5f + .5f * sin(14.f * g.phase + 1.7f * side + 2.3f * run);
            float packet = HullPacket(front, across, entry, planing, load) *
                           (.90f + .46f * run + .33f * pulse);
            float emit = abs(g.advance) * smoothstep(.6f, 4.6f, speed) * packet;
            force += beam * side * emit;
            wave.z += scale * emit;
        }
        wave.z += scale * (wash * load * (2.7f * outer - 2.7f * chine + 0.73f * stern) * (floats ? 1.f : .34f)
                           - 1.8f * slam);
        float spill = smoothstep(.03f, .64f, face + .48f * wave.z + .22f * run);
        feed = wash * load * ((2.4f + 5.8f * burst) * shoulder +
                              (.8f + spill * (1.8f + 10.f * run)) * outer + 1.5f * stern + .67f * chine) + 4.5f * slam;
        // The thin side sheet drains into separate pockets of suspended air.
        // Let the gaps between impacts show open water again.
        entrain = feed * (0.12f + 0.18f * burst);

        // Two counter-rotating propeller streams. The core draws water in
        // along each shaft, pushes it aft and rolls the outside edge up.
        if (thrust > 0.0f)
        {
            float aft = -along - lerp(2.90f, 2.65f, saturate(0.5f * (g.hull - 1.f)));
            float spread = saturate(0.5f * aft);
            float swirl = sin(2.8f * aft - 23.f * g.phase + 1.9f * side + 1.72f * run);
            float boil = sin(aft * 4.9f - 47.f * g.phase + 1.7f * swirl + side + 5.1f * across);
            float offset = abs(across) - (0.432f + 0.12f * spread + 0.118f * swirl);
            float core = offset / (0.39f + 0.41f * spread);
            float jet = Brush(float2((aft - 0.62f) / 1.14f, core));
            float churn = Brush(float2((aft - 1.61f) / 1.35f, across / 1.49f));
            // The reference hull's gear cases cross the surface at 3.05 m aft. Keep the
            // contact fixed at the legs while the jet downstream wanders.
            float leg = Brush(float2((aft - 0.10f) / 0.54f, (abs(across) - 0.432f) / 0.36f)) *
                        (1.f - smoothstep(1.f, 1.5f, g.hull));
            float roll = saturate(0.50f + 0.29f * boil + 0.26f * swirl + 0.17f * s.z);
            force += thrust * (jet * (-g.bow * (10.f + 7.f * roll) +
                                       beam * side * (3.2f + 6.f * core + 7.6f * swirl)) +
                               churn * (beam * (1.9f * side + 3.25f * boil) - g.bow * 1.4f));
            float eddy = smoothstep(.06f, .89f, roll + .23f * swirl);
            wave.z += thrust * scale * (5.f * leg + jet * (9.3f * roll - 5.4f) + churn * (6.8f * boil - .8f));
            // The two submerged slipstreams spread into one turbulent cloud
            // behind the legs. It remains visible through holes in the foam.
            float plume = Brush(float2((aft - 1.35f) / 1.66f,
                                       (across - .14f * boil) / (1.13f + .82f * spread)));
            entrain += thrust * (30.f * leg + (14.f + 22.f * eddy) * jet +
                                 (7.f + 11.f * eddy) * plume);
            feed += thrust * (47.f * leg + jet * (8.f + 32.f * eddy) + churn * (1.6f + 12.f * eddy));
        }
        wave.xy += force * (g.dt / g.hull);
    }

    // Advect the old film with cell-centred flow. Bilinear backtracing keeps concentration
    // bounded even for a fast jet. The history scroll itself is an exact integer copy.
    float foam = 0.0f;
    float3 air = 0.0f;
    float previousHeight = WakeHeight(s);
    if (g.reset == 0u && all(c >= 0) && all(c < int(kWakeSize)))
    {
        Texture2D<float4> field = ResourceDescriptorHeap[g.history];
        Texture2D<float4> airField = ResourceDescriptorHeap[g.airHistory];
        if (g.substep != 0u)
            previousHeight = airField[c].w;
        float2 current = 0.5f * (s.xy + float2(l.x, d.y)) + g.drift;
        // Roll the bubble cloud into the shear of the two jets. Advect the
        // film more strongly in vortices without dragging the free crests.
        float spin = (r.y - l.y) - (u.x - d.x);
        float2 shear = float2(u.w - d.w, l.w - r.w);
        current += 1.7f * shear * clamp(spin, -1.5f, 1.5f);
        float2 back = float2(c) + 0.5f - current * (g.dt / g.cell);
        float4 parcel = field.SampleLevel(gLinearClamp, back / float(kWakeSize), 0.0f);
        foam = parcel.w;
        air = airField.SampleLevel(gLinearClamp, back / float(kWakeSize), 0.0f).xyz;
        // Carry turbulent momentum along with the bubbles. The clear water
        // outside the wash keeps the dispersion of the pressure solve.
        float turbulence = saturate(0.52f * air.z + 0.61f * foam);
        wave.xy += (parcel.xy - s.xy) * (.46f * turbulence);
        wave.z *= exp(-g.dt * (.85f * turbulence + .47f * abs(wave.z)));
        // Advect a short memory of the parcel's displacement. The tile stretches
        // into streaks in shear and relaxes when the propeller has gone.
        air.xy = (air.xy + g.dt * current) * exp(-g.dt * (2.2f + length(current)));
        // Small bubbles below the surface linger after a crest opens.
        // A sparse cloud disperses more rapidly than a fresh shaft core.
        float loss = g.floats != 0u ? 1.68f + 1.4f * (1.f - air.z) : .42f + .58f * (1.f - air.z);
        air.z *= exp(-g.dt * loss);
        float mixing = 0.022f * g.courant;
        foam = lerp(foam, (l.w + r.w + u.w + d.w) * 0.25f, mixing) * g.drain;
        // Leave foam on converging, convex crests, then let it drift behind
        // the wave. A receding or flat face should not continuously re-whiten.
        float compression = l.x + d.y - s.x - s.y;
        float bend = 4.0f * s.z - (l.z + r.z + d.z + u.z);
        float breaking = smoothstep(.035f, .29f, compression) * smoothstep(.014f, .16f, bend) *
                         smoothstep(.14f, .68f, wave.z);
        feed += 12.f * breaking;
        entrain += 3.8f * breaking;
        // Concentrate rafts in closing eddies and drain them on the
        // expanding side. The band limit keeps short waves from flashing.
        float convergence = clamp(compression, -.23f, .23f) * g.dt / g.cell;
        foam *= exp(convergence * (1.f - foam));
        air.z *= exp(min(0.f, convergence) * (g.floats != 0u ? 1.f : .24f));
    }
    foam += (1.0f - foam) * (1.0f - exp(-feed * g.dt / g.hull));
    float edge = 0.5f * kWakeSize - max(abs(here.x), abs(here.y));
    float absorb = 1.0f - smoothstep(0.0f, 29.0f, edge);
    float trim = smoothstep(4.0f, 10.0f, edge) * exp(-absorb * 18.0f * g.dt);
    air.z += (1.0f - air.z) * (1.0f - exp(-entrain * g.dt / g.hull));
    outputField[id.xy] = float4(clamp(wave, -4.0f, 4.0f), saturate(foam)) * trim;
    airOutput[id.xy] = float4(air * trim, previousHeight);
}
