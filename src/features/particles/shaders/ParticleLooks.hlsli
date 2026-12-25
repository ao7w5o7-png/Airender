// What a splat is at a pixel (ParticleDrawShared.h, renderer::ParticleLook): how much of it there is along the view
// there, and the light that gives off. The including code defines the samplers gLinearWrap and gLinearClamp, `d`, the
// ParticleDrawFrame, and gSpacing, the pixels between the places it looks from.
#ifndef AIR_PARTICLES_LOOKS_HLSLI
#define AIR_PARTICLES_LOOKS_HLSLI

#include "ParticleDraw.hlsli"

struct SplatPixel
{
    float tau;   // optical depth
    float3 glow; // the light it would give off in all if nothing dimmed it (ParticleBlendAdd)
};

static const float kFoldShade = 6.0f;    // how much of the sun a crease holds back: optical depth per rise of the folds
static const float kBulge = 1.35f;       // how much fuller than a ball's a puff's middle is before the creases carve it
static const float kPuffLooks = 0.6667f; // of its half depth: how far before and behind the middle it is looked at

// A ball of smoke whose density heaps and creases carve, and what is the same all the way through it.
struct PuffView
{
    float3 middle; // of the way through it, from its own middle in radii
    float h2;      // half that way, squared
    float detail;
    float whole;     // the optical depth through its middle before the creases carve it
    float shade;     // what a crease that looks away from the sun takes of its light
    float sunMiddle; // how far towards the sun the middle lies, and how much farther with each step on
    float sunAlong;
    float fromMiddle; // the same for where the lamps' light comes from
    float fromAlong;
    float upAlong;
    float thick;  // 1: its middle sees nothing of what is around it
    float carved; // 1: nor do its creases
    float3 sunwards;
    float3 weights;
    bool burns;
};

// The shares of its light that reach the eye.
struct PuffLight
{
    float direct;
    float around;
    float above;
    float lamps;
    float3 fire;
    float left; // of the light from behind
    float tau;
};

// How much of it there is `z` before or behind the middle, by the folds there.
float PuffThere(PuffView v, float z, float heap)
{
    float full = v.h2 - z * z;
    return saturate(full * kBulge - v.detail * (1.0f - heap) * 1.05f);
}

// On through a part of it with the optical depth `there`, whose light is that of the place `z`.
void PuffThrough(PuffView v, float z, float4 fold, float there, inout PuffLight l)
{
    float heap = fold.a;
    float full = v.h2 - z * z;
    // How far the sun's light comes through it to here: the ball's chord that way, less where a heap's face looks at the
    // sun and more in the creases behind one.
    float b = v.sunMiddle + z * v.sunAlong;
    float chord = sqrt(max(b * b + full, 0.0f)) - b;
    float slope = dot(fold.rgb - 0.5f, v.sunwards);
    float fall = exp(-0.25f * max(v.whole * 0.28f * chord + v.shade * slope, 0.0f));
    float fall2 = fall * fall;
    // The middle of a thick puff, and its creases, see less of what is around it than its skin does.
    float open = lerp(1.0f, clamp(2.2f * heap - 0.2f, 0.1f, 1.5f), v.carved) *
                 lerp(1.0f, 0.55f + 0.45f * saturate(1.0f - full), v.thick);
    float gone = l.left * (1.0f - exp(-there));
    l.left -= gone;
    l.tau += there;
    l.direct += gone * dot(v.weights, float3(fall2 * fall2, fall2, fall));
    l.around += gone * open;
    l.above += gone * open * saturate(0.5f + 0.5f * (v.middle.y + z * v.upAlong));
    l.lamps += gone * open * saturate(v.fromMiddle + z * v.fromAlong);
    float3 glows = float3(1.0f, 1.0f, 1.0f);
    if (v.burns)
    {
        // What still burns glows out of its heaps, in the creases it has cooled to soot.
        float heat = saturate(1.9f * heap - 0.15f);
        glows = 2.2f * float3(pow(heat, 1.5f), pow(heat, 2.6f), pow(heat, 4.0f));
    }
    l.fire += gone * glows;
}

// `q`: from its middle in radii, y up. It is looked at in three depths along the view, a thin or a small one in its
// middle only: what differs between the three it hides in itself or cannot show.
SplatPixel PuffAt(ParticleSplat s, float detail, float2 q, float r2)
{
    Texture3D<float4> folds = ResourceDescriptorHeap[g.folds];
    float2 turnPhase = UnpackHalf2(s.turn);
    float sine;
    float cosine;
    sincos(turnPhase.x, sine, cosine);
    PuffView v;
    v.h2 = 1.0f - r2;
    v.detail = detail;
    v.middle = d.right.xyz * q.x + d.up.xyz * q.y;
    float h = sqrt(v.h2);
    float3 toSun = d.sky.sunDirection;
    // In the folds' coordinates, which are turned about the vertical: where the view goes through them, the way along it
    // and the way to the sun.
    float3 place = float3(cosine * v.middle.x + sine * v.middle.z, v.middle.y, cosine * v.middle.z - sine * v.middle.x) *
                       kFolds +
                   float3(ParticleRandom(s.seed, kParticleRandomLook + 2u),
                          ParticleRandom(s.seed, kParticleRandomLook + 3u) - turnPhase.y,
                          ParticleRandom(s.seed, kParticleRandomLook + 4u));
    float3 view = d.forward.xyz;
    float3 along = float3(cosine * view.x + sine * view.z, view.y, cosine * view.z - sine * view.x);
    v.sunwards = float3(cosine * toSun.x + sine * toSun.z, toSun.y, cosine * toSun.z - sine * toSun.x) *
                 (2.0f * kFoldRise);
    v.whole = s.opacity * lerp(1.0f, 1.9f, detail); // (what the creases take away on the whole)
    v.weights = float3(UnpackHalf2(s.sunWeights), UnpackHalf2(s.sunRest).x);
    v.burns = (s.kind & kSplatBurns) != 0u;
    v.shade = detail * kFoldShade * max(v.whole, 1.0f);
    v.sunMiddle = dot(v.middle, toSun);
    v.sunAlong = dot(view, toSun);
    float3 from = UnpackDirection(s.lightsFrom);
    v.fromMiddle = 1.0f + dot(v.middle, from);
    v.fromAlong = dot(view, from);
    v.upAlong = view.y;
    v.thick = saturate(0.35f * v.whole);
    v.carved = detail * saturate(v.whole);

    PuffLight l = (PuffLight)0;
    l.left = 1.0f;
    float level = log2(float(kPuffNoise) * kFolds * gSpacing / max(s.radius, 1.0f));
    float apart = saturate(min(2.5f * v.whole - 0.5f, 0.1f * s.radius / gSpacing - 0.4f)); // 0: once is enough
    float deep = kPuffLooks * h;
    float third = v.whole * h * 0.33333333f;
    if (apart > 0.0f)
    {
        float3 step = along * (apart * deep * kFolds);
        float4 looks[3];
        looks[0] = folds.SampleLevel(gLinearWrap, place - step, level);
        looks[1] = folds.SampleLevel(gLinearWrap, place, level);
        looks[2] = folds.SampleLevel(gLinearWrap, place + step, level);
        [unroll] for (uint i = 0u; i < 3u; ++i)
        {
            float z = (float(i) - 1.0f) * deep;
            float heap = looks[i].a;
            PuffThrough(v, z, looks[i], PuffThere(v, z, heap) * (1.0f + detail * (heap - 0.5f)) * third, l);
        }
    }
    else
    {
        float4 fold = folds.SampleLevel(gLinearWrap, place, level);
        float there = PuffThere(v, 0.0f, fold.a) + 2.0f * PuffThere(v, deep, fold.a);
        PuffThrough(v, 0.0f, fold, there * (1.0f + detail * (fold.a - 0.5f)) * third, l);
    }
    SplatPixel p;
    p.tau = l.tau;
    // As much light as if it were the same throughout.
    float3 light = UnpackColour(s.sun) * l.direct + UnpackColour(s.up) * l.above +
                   UnpackColour(s.down) * (l.around - l.above) + UnpackColour(s.lights) * l.lamps +
                   UnpackColour(s.glow) * l.fire;
    p.glow = l.tau > 1e-5f ? light * (l.tau / max(1.0f - l.left, 1e-6f)) : float3(0.0f, 0.0f, 0.0f);
    return p;
}

// A picture on a card that faces the camera. `q`: from its middle in half sides, y up.
SplatPixel ImageAt(ParticleSplat s, float2 q)
{
    StructuredBuffer<SplatPicture> pictures = ResourceDescriptorHeap[g.pictures];
    SplatPicture look = pictures[s.emitter];
    float2 turnPhase = UnpackHalf2(s.turn);
    float sine;
    float cosine;
    sincos(turnPhase.x, sine, cosine);
    float2 at = float2(cosine * q.x + sine * q.y, cosine * q.y - sine * q.x);
    SplatPixel p;
    p.tau = 0.0f;
    p.glow = float3(0.0f, 0.0f, 0.0f);
    if (any(abs(at) >= 1.0f))
    {
        return p;
    }
    float4 colour = float4(1.0f, 1.0f, 1.0f, saturate(4.0f - 4.0f * max(abs(at.x), abs(at.y))));
    float3 normal = float3(0.0f, 0.0f, 1.0f);
    float2 cells = float2(look.columns, look.rows);
    float2 uv = float2(at.x, -at.y) * 0.5f + 0.5f;
    if (look.colour != kInvalidIndex)
    {
        Texture2D<float4> picture = ResourceDescriptorHeap[NonUniformResourceIndex(look.colour)];
        float2 stepX = float2(cosine, sine) * (0.70710678f / s.radius) / cells;
        float2 stepY = float2(-sine, cosine) * (0.70710678f / s.radius) / cells;
        float number = turnPhase.y;
        uint cell = uint(number);
        uint count = look.columns * look.rows;
        float2 a = (float2(cell % look.columns, (cell / look.columns) % look.rows) + uv) / cells;
        colour = picture.SampleGrad(gLinearWrap, a, stepX, stepY);
        if (count > 1u)
        {
            uint next = (cell + 1u) % count;
            float2 b = (float2(next % look.columns, next / look.columns) + uv) / cells;
            colour = lerp(colour, picture.SampleGrad(gLinearWrap, b, stepX, stepY), number - float(cell));
        }
        if (look.surface != kInvalidIndex)
        {
            Texture2D<float4> surface = ResourceDescriptorHeap[NonUniformResourceIndex(look.surface)];
            float2 bent = surface.SampleGrad(gLinearWrap, a, stepX, stepY).xy * 2.0f - 1.0f;
            normal = float3(cosine * bent.x - sine * bent.y, sine * bent.x + cosine * bent.y,
                            sqrt(saturate(1.0f - dot(bent, bent))));
        }
    }
    float alpha = min(colour.a, 0.999f);
    if (alpha <= 0.0f)
    {
        return p;
    }
    // The picture's opacity is the particle's times its own: of a card with an optical depth, that much is left.
    p.tau = s.opacity * alpha + (s.opacity >= 1.0f ? -log(1.0f - alpha) : 0.0f);
    float3 n = d.right.xyz * normal.x + d.up.xyz * normal.y - d.forward.xyz * normal.z;
    float facing = dot(n, d.sky.sunDirection);
    float3 light = UnpackColour(s.sun) * (saturate(0.75f * facing + 0.25f) / 3.14159265f);
    light += lerp(UnpackColour(s.down), UnpackColour(s.up), saturate(0.5f + 0.5f * n.y));
    light += UnpackColour(s.lights) * (0.6f + 2.4f * saturate(dot(n, UnpackDirection(s.lightsFrom))));
    p.glow = p.tau * colour.rgb * (light + UnpackColour(s.glow));
    return p;
}

// Water thrown into the air: a strand along its way, curled, pinched and torn as it goes. `u` along it and `v` across it,
// in halves of its length and width, `pixels` its half width, `slender` its length to its width. `liquid` 0: a soft drop.
SplatPixel SprayAt(ParticleSplat s, float liquid, float u, float v, float pixels, float slender, float2 across)
{
    float2 bend = float2(ParticleRandom(s.seed, kParticleRandomLook + 2u),
                         ParticleRandom(s.seed, kParticleRandomLook + 3u)) *
                      2.0f -
                  1.0f;
    float shaped = 1.0f - abs(v);
    if (liquid > 0.0f && shaped > 0.0f)
    {
        // It curls, and thins to a neck here and there, where it is about to part.
        v += liquid * shaped *
             (bend.x * (0.18f - 1.0f * u * u) + 0.35f * bend.y * sin(slender * (2.1f * u + 3.0f * bend.x)));
        float neck = 0.5f + 0.5f * sin(slender * (2.6f * u + 5.0f * bend.y));
        v *= 1.0f + liquid * 1.1f * neck * neck * shaped;
    }
    float taper = liquid * saturate(0.32f - u); // a round head, a tail that thins out
    float out2 = v * v * (1.0f + 3.0f * taper * taper);
    float w = saturate(1.0f - u * u - out2);
    SplatPixel p;
    p.tau = w * w;
    float light = 1.0f;
    if (liquid > 0.0f && w > 0.0f)
    {
        // Where a strand is wide enough to be seen as one, it is clear: what is behind it shows through its middle, its
        // sides turn the sky towards the eye, and the light draws a line along either.
        float resolved = saturate(2.0f * liquid) * saturate(0.6f * pixels - 0.6f);
        float side = sqrt(saturate(out2 / max(1.0f - u * u, 1e-3f)));
        float ripple = 0.5f + 0.5f * sin(slender * 5.0f * u + 9.0f * bend.x + 2.0f * v);
        float rim = smoothstep(0.35f, 0.95f, side);
        float sharp = max(1.5f / pixels, 0.12f);
        float glint = saturate(1.0f - abs(side - lerp(0.5f, 0.78f, ripple)) / sharp) * (0.25f + 0.75f * ripple * ripple);
        float upper = v * across.y > 0.0f ? 1.0f : 0.45f;
        float edge = saturate((1.0f - side) * pixels * sqrt(saturate(1.0f - u * u)));
        p.tau = lerp(p.tau, edge * (0.22f + 0.75f * rim + 0.9f * glint), resolved);
        light = lerp(1.0f, 0.45f + 0.55f * rim * upper + 3.2f * glint * upper, resolved);
    }
    p.tau *= s.opacity;
    p.glow = UnpackColour(s.glow) * (p.tau * light);
    return p;
}

// A tongue of flame: glowing gas that rises, sways and tears. `u` along its way (-1 its foot, 1 its tip) and `v` across it,
// in halves of its length and width, `pixels` its half width, `aspect` its length to its width.
SplatPixel FlameAt(ParticleSplat s, float detail, float u, float v, float pixels, float aspect)
{
    Texture3D<float4> noise = ResourceDescriptorHeap[g.noise];
    float life = UnpackHalf2(s.turn).y;
    float3 own = float3(ParticleRandom(s.seed, kParticleRandomLook + 2u), ParticleRandom(s.seed, kParticleRandomLook + 3u),
                        ParticleRandom(s.seed, kParticleRandomLook + 4u));
    float height = 0.5f * (u + 1.0f);
    float level = log2(float(kPuffNoise) * 0.22f / max(pixels, 1.0f));
    // It sways the more the higher: that gas has come through more of the eddies. The folds run up it.
    float3 slowAt = float3(v * 0.09f, height * 0.13f * aspect - life * 0.6f, life * 0.3f) + own;
    float2 slow = noise.SampleLevel(gLinearWrap, slowAt, level).ba * 2.0f - 1.0f;
    v += detail * (slow.x * (0.3f + 1.3f * height) + slow.y * 0.35f);
    // Its outline: a foot, a belly, a long tip.
    float width = sqrt(saturate(height * 4.0f)) * (1.0f - height) * (1.0f + 0.9f * height);
    float body = 1.0f - abs(v) / max(width, 1e-3f);
    float3 fastAt = float3(v * 0.2f, height * 0.26f * aspect - life * 1.3f, life * 0.5f) + own.yzx;
    float4 heaps = noise.SampleLevel(gLinearWrap, fastAt, level);
    float torn = detail * (1.0f - 0.65f * heaps.r - 0.35f * heaps.g) * (0.3f + 0.7f * life + 0.7f * height);
    float inside = body - torn;
    float soft = 0.1f + clamp(1.5f / max(pixels, 1.0f), 0.0f, 0.6f);
    // (The gas catches fire on its way up: its foot is not seen, or a fire would stand on a row of them.)
    float there = smoothstep(0.0f, soft, inside) * smoothstep(0.0f, 0.4f, height);
    // Its light comes from thin sheets that the gas draws out as it rises: bright where one looks along them, and between
    // them one looks through.
    float3 sheetAt = float3(v * 0.34f, height * 0.11f * aspect - life * 0.8f, life * 0.7f) + own.zxy;
    float sheets = noise.SampleLevel(gLinearWrap, sheetAt, level + 0.6f).b;
    sheets = lerp(1.0f, saturate(1.2f - 4.0f * abs(2.0f * sheets - 1.0f)), 0.8f * detail);
    SplatPixel p;
    p.tau = s.opacity * there * lerp(0.25f, 1.0f, sheets);
    // The thin edges and the tip are the cooler gas: redder and darker.
    float heat = saturate(0.2f + 1.1f * inside + 0.45f * sheets - 0.35f * height);
    p.glow = UnpackColour(s.glow) * (p.tau * 2.2f * float3(pow(heat, 1.2f), pow(heat, 2.2f), pow(heat, 3.8f)));
    return p;
}

// What a splat is at a pixel `offset` from its middle (pixels, y down), a tau of 0 beside it, in three sets, a pass
// each: a shader that holds every look needs so many registers that few of its threads run at once, and looking through
// smoke with it took three times as long.

SplatPixel DiscAt(ParticleSplat s, float r2)
{
    float w = max(1.0f - r2, 0.0f);
    SplatPixel p;
    p.tau = s.opacity * w * w;
    p.glow = UnpackColour(s.glow) * p.tau;
    return p;
}

// The soft ones: a puff of smoke, a disc.
SplatPixel SoftAt(ParticleSplat s, float2 offset)
{
    float2 axis = UnpackHalf2(s.axis);
    float length2 = dot(axis, axis);
    float along = length2 > 1e-4f ? clamp(dot(offset, axis) / length2, -1.0f, 1.0f) : 0.0f;
    float2 q = (offset - axis * along) / s.radius;
    float r2 = dot(q, q);
    if (r2 < 1.0f && (s.kind & 0xFFu) == kParticleSmoke)
    {
        return PuffAt(s, f16tof32(s.kind >> 16u), float2(q.x, -q.y), r2);
    }
    return DiscAt(s, r2);
}

// The plain ones: a disc, a streak.
SplatPixel PlainAt(ParticleSplat s, float2 offset)
{
    float2 axis = UnpackHalf2(s.axis);
    float length2 = dot(axis, axis);
    if ((s.kind & 0xFFu) != kParticleStreak)
    {
        float along = length2 > 1e-4f ? clamp(dot(offset, axis) / length2, -1.0f, 1.0f) : 0.0f;
        float2 q = (offset - axis * along) / s.radius;
        return DiscAt(s, dot(q, q));
    }
    // A drop or a flake seen while it moved: towards the ends of its way it was there for less and less of the time.
    float half = sqrt(length2);
    float2 forth = length2 > 1e-4f ? axis / half : float2(1.0f, 0.0f);
    float way = half / s.radius;
    float v = dot(offset, float2(-forth.y, forth.x)) / s.radius;
    float chord2 = max(1.0f - v * v, 0.0f);
    float chord = sqrt(chord2);
    float end = abs(dot(offset, forth)) / s.radius - max(way - chord, 0.0f);
    end = saturate(end / max(chord + min(way, chord), 1e-4f));
    SplatPixel p;
    p.tau = s.opacity * chord2 * (1.0f - end * end);
    p.glow = UnpackColour(s.glow) * p.tau;
    return p;
}

// All but the puffs: those with a picture or a shape of their own as well.
SplatPixel RichAt(ParticleSplat s, float2 offset)
{
    uint look = s.kind & 0xFFu;
    float detail = f16tof32(s.kind >> 16u);
    float2 axis = UnpackHalf2(s.axis);
    if (look == kParticleImage)
    {
        float length2 = dot(axis, axis);
        float along = length2 > 1e-4f ? clamp(dot(offset, axis) / length2, -1.0f, 1.0f) : 0.0f;
        float2 q = (offset - axis * along) / s.radius;
        return ImageAt(s, float2(q.x, -q.y) * 1.41421356f); // (its radius reaches into its corners)
    }
    if (look == kParticleSpray || look == kParticleFlame)
    {
        SplatPixel p;
        p.tau = 0.0f;
        p.glow = float3(0.0f, 0.0f, 0.0f);
        float half = length(axis);
        float2 along = half > 0.01f ? axis / half : float2(1.0f, 0.0f);
        float2 across = float2(-along.y, along.x);
        across = across.y > 0.0f ? -across : across; // upwards on the screen
        float u = dot(offset, along) / (half + s.radius);
        float v = dot(offset, across) / s.radius;
        if (abs(u) < 1.0f && abs(v) < 1.0f)
        {
            if (look == kParticleFlame)
            {
                p = FlameAt(s, detail, u, v, s.radius, (half + s.radius) / s.radius);
            }
            else
            {
                p = SprayAt(s, detail, u, v, s.radius, (half + s.radius) / s.radius, -across);
            }
        }
        return p;
    }
    return PlainAt(s, offset);
}

#endif
