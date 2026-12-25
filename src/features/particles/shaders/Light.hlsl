// Particles.Light (ParticleDrawShared.h): a thread per splat, the light that reaches it. The sun's from its shadow maps
// where the frame has them (slots::kSunShadowAtlas), by a ray where it has none; a ray to one of the scene's lights, one
// into the directions around it: what that meets has the light the frame shows there, where the camera sees it. Each slot
// keeps what its particle's rays found so far, so that a ray a frame is enough; where there are more splats than rays to
// spend, they take turns. Then the fog and the air in front of it.
#include "ParticleDraw.hlsli"
#include "air/renderer/shader/ClusterShared.h"

SamplerState gLinearClamp : register(s0);
SamplerState gLinearWrap : register(s2);

static ParticleDrawFrame d;

// SkyLookup.hlsli's hooks.
float3 SkyTableLoad(uint texel)
{
    StructuredBuffer<float> table = ResourceDescriptorHeap[d.skyTable];
    return float3(table[texel * 3u], table[texel * 3u + 1u], table[texel * 3u + 2u]);
}

float4 AerialInscatterSample(SkyData sky, float3 uvw)
{
    Texture3D<float4> table = ResourceDescriptorHeap[sky.aerialInscatter];
    return table.SampleLevel(gLinearClamp, uvw, 0.0f);
}

float4 AerialTransmittanceSample(SkyData sky, float3 uvw)
{
    Texture3D<float4> table = ResourceDescriptorHeap[sky.aerialTransmittance];
    return table.SampleLevel(gLinearClamp, uvw, 0.0f);
}

#include "air/renderer/shader/SkyLookup.hlsli"

// CloudLookup.hlsli's and CloudMaps.hlsli's.
#include "air/renderer/shader/Sampling.hlsli"
#include "air/renderer/shader/CloudShared.h"
#include "air/renderer/shader/CloudBase.hlsli"

float CloudDetailSample(CloudData c, float3 uvw)
{
    Texture3D<float> detail = ResourceDescriptorHeap[c.detailTexture];
    return detail.SampleLevel(gLinearWrap, uvw, 0.0f);
}

float CloudMajorantLoad(CloudData c, uint cell)
{
    StructuredBuffer<float> majorants = ResourceDescriptorHeap[c.majorants];
    return max(majorants[cell], 0.0f);
}

float CloudShadowSample(CloudData c, float2 uv)
{
    Texture2D<float> map = ResourceDescriptorHeap[c.shadowMap];
    return map.SampleLevel(gLinearWrap, uv, 0.0f);
}

float4 CloudSkySample(CloudData c, float2 uv)
{
    Texture2D<float4> map = ResourceDescriptorHeap[c.skyMap];
    return map.SampleLevel(gLinearClamp, uv, 0.0f);
}

#include "air/renderer/shader/CloudLookup.hlsli"
#include "air/renderer/shader/CloudMaps.hlsli"

// The clouds of the frame; `enabled` 0: none, or none with maps.
CloudData LoadClouds()
{
    if (d.clouds == kInvalidIndex)
    {
        return (CloudData)0;
    }
    ByteAddressBuffer data = ResourceDescriptorHeap[d.clouds];
    return data.Load<CloudData>(d.cloudOffset);
}

#include "air/renderer/shader/ParticleShadeShared.h"

float2 ParticleShadeSample(ParticleShadeData s, float3 uvw)
{
    Texture3D<float2> depths = ResourceDescriptorHeap[s.depths];
    return depths.SampleLevel(gLinearClamp, uvw, 0.0f);
}

#include "air/renderer/shader/ParticleShade.hlsli"
#include "air/renderer/shader/ParticleShadeDeposit.hlsli"

#include "air/renderer/shader/RaytracerShared.h"

#include "air/renderer/shader/RasterShadows.hlsli"
#include "air/renderer/shader/VirtualShadowBall.hlsli"

static const uint kSceneMask = 0xFFu & ~(kInstanceMaskPane | kInstanceMaskWater); // glass and water let light through
static const float kAmbientReach = 200.0f; // metres: what is farther does not shade
static const uint kAmbientFrames = 24u;    // rays each half of the directions is a mean of, at most
static const float kUnseenAlbedo = 0.4f;   // of what the rays meet that the camera does not see
static const uint kSunFrames = 6u;
static const uint kLightFrames = 12u;

float Hg(float g, float cosine)
{
    float g2 = g * g;
    float base = max(1.0f + g2 - 2.0f * g * cosine, 1e-4f);
    return (1.0f - g2) / (4.0f * kSkyPi * base * sqrt(base));
}

LightGroup LoadLight(uint i)
{
    ByteAddressBuffer frameData = ResourceDescriptorHeap[g.frameData];
    return frameData.Load<LightGroup>(sizeof(ParticleDrawFrame) + kCrowdWords * 4u + i * sizeof(LightGroup));
}

// Whether something lies along the ray, how far, and which instance. A cutout's card (a leaf's) lets every other ray
// through.
bool Meets(float3 origin, float3 direction, float reach, bool any, uint random, out float t, out uint instance)
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[d.tlas];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = reach;
    AIR_RAYQUERY(RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
    query.TraceRayInline(scene, any ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE, kSceneMask, ray);
    while (query.Proceed())
    {
        if ((ParticleHash(random + query.CandidatePrimitiveIndex()) & 1u) != 0u)
        {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    t = reach;
    instance = kInvalidIndex;
    if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    {
        return false;
    }
    t = query.CommittedRayT();
    instance = query.CommittedInstanceID();
    return true;
}

// The light the frame shows at a point, nits; w: 1 where the camera sees that point.
float4 SeenAt(float3 p)
{
    float3 toView = p - d.position.xyz;
    float depth = dot(toView, d.forward.xyz);
    if (depth <= 0.01f)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float2 size = float2(d.width, d.height);
    float2 pixel = 0.5f * size + float2(dot(toView, d.right.xyz), -dot(toView, d.up.xyz)) * (d.right.w / depth);
    if (any(pixel < 0.0f) || any(pixel >= size))
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    Texture2D<float> viewDepth = ResourceDescriptorHeap[g.viewDepth];
    float2 guides = float2(d.depthWidth, d.depthHeight);
    float there = viewDepth[int2(clamp(pixel * guides / size - d.jitter, 0.0f, guides - 1.0f))];
    if (abs(there - depth) > 0.03f * depth + 0.02f)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    Texture2D<float4> frame = ResourceDescriptorHeap[g.output];
    return float4(max(frame[int2(pixel)].rgb, 0.0f) / d.exposure, 1.0f);
}

// What comes from a direction, nits; w: 0 where it is from a surface the camera does not see. `clouded`: what the clouds
// leave of the sun.
float4 LightFrom(float3 origin, float3 direction, uint random, CloudData clouds, float clouded)
{
    float t;
    uint instance;
    if ((d.flags & kDrawTrace) != 0u && Meets(origin, direction, kAmbientReach, false, random, t, instance))
    {
        float3 met = origin + direction * t;
        float4 seen = SeenAt(met);
        float3 view = normalize(met - d.position.xyz);
        for (uint i = 0u; i < d.lightCount; ++i)
        {
            LightGroup light = LoadLight(i);
            // What a lamp gives off is counted with the lamps (LightOf): it is taken from what the camera sees of it. (Of
            // a flat one from behind, it sees none.)
            float behind = light.area - length(light.normalArea);
            bool gives = light.instance == instance && dot(light.normalArea, view) <= behind;
            seen.rgb = gives ? max(seen.rgb - light.radiance, 0.0f) : seen.rgb;
        }
        return seen;
    }
    if (direction.y < 0.0f)
    {
        // Far below: the ground, as the sun and the sky light it.
        float3 light =
            d.sky.sunRadiance * (clouded * SunSolidAngle(d.sky) * max(d.sky.sunDirection.y, 0.0f) / kSkyPi);
        return float4(d.groundAlbedo * (light + d.sky.meanRadiance), 1.0f);
    }
    float4 layer = CloudSkyMapLookup(clouds, direction);
    return float4(SkyRadiance(d.sky, direction) * layer.a + layer.rgb, 1.0f);
}

// The frame around the splat, where nothing is known yet: rather that than black.
float3 LightAround(float2 centre, float radius)
{
    Texture2D<float4> frame = ResourceDescriptorHeap[g.output];
    float2 last = float2(d.width, d.height) - 1.0f;
    float reach = clamp(radius, 8.0f, 64.0f);
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    float weight = 0.0f;
    for (uint i = 0u; i < 4u; ++i)
    {
        float2 to = float2((i & 1u) != 0u ? reach : -reach, (i & 2u) != 0u ? reach : -reach);
        float3 c = max(frame[int2(clamp(centre + to, 0.0f, last))].rgb, 0.0f);
        float w = 1.0f / (1.0f + max(c.r, max(c.g, c.b))); // a lamp among them does not light them all
        sum += c * w;
        weight += w;
    }
    return sum / (weight * d.exposure);
}

float3 HalfSphere(float u, float v, bool below)
{
    float r = sqrt(max(1.0f - u * u, 0.0f));
    float around = kParticleTau * v;
    return float3(r * cos(around), below ? -u : u, r * sin(around));
}

// The scene's light groups as a particle at p sees them: what one of them sends it, unshaded, scattered towards the
// camera; which way it lies.
float3 LightOf(LightGroup light, float3 p, float3 view, float anisotropy, out float3 direction, out float distance)
{
    float3 to = light.centre - p;
    distance = max(length(to), 1e-3f);
    direction = to / distance;
    float flat = length(light.normalArea);
    float across = max(-dot(light.normalArea, direction), 0.0f) + 0.25f * max(light.area - flat, 0.0f);
    float angle = across / max(distance * distance, light.radius * light.radius + 1e-4f);
    return light.radiance * (min(angle, 2.0f * kSkyPi) * Hg(anisotropy, dot(direction, view)));
}

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    d = LoadDrawFrame();
    ByteAddressBuffer counters = ResourceDescriptorHeap[g.counters];
    uint splatCount = min(counters.Load(kCounterSplats * 4u), d.splatCapacity);
    if (id.x >= splatCount)
    {
        return;
    }
    RWStructuredBuffer<ParticleSplat> splats = ResourceDescriptorHeap[g.splats];
    ParticleSplat s = splats[id.x];
    ParticleTableData t = SceneTables(d);
    ParticleFrame f = ParticleLoadFrame(t);
    ParticleLookData look = ParticleLoadLook(t, f, s.emitter);
    StructuredBuffer<ParticleState> states = ResourceDescriptorHeap[g.states];
    float3 p = states[s.slot].position;
    float3 toView = p - d.position.xyz;
    float distance = max(length(toView), 1e-4f);
    float3 view = toView / distance;
    float depth = dot(toView, d.forward.xyz);
    // Its own, whomever it is drawn for (Particles.Project).
    float size = asfloat(s.up);
    float amount = asfloat(s.down);
    float inside = 0.5f * asfloat(s.lights);
    // Whether all together cost too much, and it is not drawn or drawn for others.
    float most = 0.0f;
    if (WaveIsFirstLane())
    {
        most = MostCost(counters.Load<CrowdCosts>(kCounterCosts * 4u), d.costShift, d.entryBudget);
    }
    most = WaveReadLaneFirst(most);
    float2 axis = UnpackHalf2(s.axis);
    float each;
    float cost = SplatCost(d, s, axis, each);
    float faint = float(counters.Load(kCounterFaint * 4u)) * float(1u << d.costShift);
    float thin = FaintShare(faint, d.faintBudget, s.opacity);
    float part = min(most / cost, 1.0f) * thin;
    if (part < 1.0f)
    {
        float drawn = DrawnOf(CrowdRandom(s, kRandomDrawn), part);
        if (drawn <= 0.0f)
        {
            // Into no list (Particles.Bin): its tiles do not count it any more.
            splats[id.x].opacity = 0.0f;
            RWStructuredBuffer<ParticleTile> tiles = ResourceDescriptorHeap[g.tiles];
            SplatTiles at = TilesOf(d, s.centre, axis, s.radius);
            for (int y = at.low.y; y <= at.high.y; ++y)
            {
                for (int x = at.low.x; x <= at.high.x; ++x)
                {
                    uint tile = TileIndex(d, at.level, uint2(x, y));
                    if (s.front < asfloat(tiles[tile].depth))
                    {
                        InterlockedAdd(tiles[tile].count, ~0u); // one less
                    }
                }
            }
            return;
        }
        // (No larger: it would go to more tiles. They cost too much only where a pixel has very many before it, which
        // hide everything without that.)
        Thicken(s.opacity, MeanDrawn(part));
        s.opacity *= drawn;
        // One for many that one looks through together is what they are on average: their heaps and creases even out.
        s.opacity *= PuffAsDisc(s.kind);
        s.kind = (s.kind & 0xFFFFu) | (f32tof16(f16tof32(s.kind >> 16u) * sqrt(thin)) << 16u);
        s.opacity /= PuffAsDisc(s.kind);
    }
    float3 own = UnpackColour(s.glow);
    bool puff = look.look == kParticleSmoke;
    if (puff && s.radius < kPuffFrom)
    {
        // Too small for its heaps to show: a disc, on the whole as opaque and as bright.
        own *= (s.kind & kSplatBurns) != 0u ? float3(1.6f, 1.3f, 1.0f) : float3(1.0f, 1.0f, 1.0f);
        s.opacity *= PuffAsDisc(s.kind);
        s.kind = (s.kind & kSplatSpread) | kParticleSoft;
        puff = false;
    }

    // The fog and the air in front of it: they dim what it sends and add their own light where it covers what is
    // behind.
    float3 through = float3(1.0f, 1.0f, 1.0f);
    float3 before = float3(0.0f, 0.0f, 0.0f);
    if ((d.flags & kDrawFog) != 0u)
    {
        Texture3D<float4> fog = ResourceDescriptorHeap[g.fogVolume];
        float slices = float(d.fogSlices);
        float slice = slices * log(min(depth, d.fogFar) / d.fogNear + 1.0f) / log(d.fogRatio);
        float4 v = fog.SampleLevel(gLinearClamp, float3(s.centre * d.fogScale, (max(slice, 1.0f) - 0.5f) / slices), 0.0f);
        v = slice < 1.0f ? lerp(float4(0.0f, 0.0f, 0.0f, 1.0f), v, max(slice, 0.0f)) : v;
        before = v.rgb;
        through *= v.a;
    }
    if (d.sky.aerialDistance > 0.0f)
    {
        Aerial air = AerialPerspective(d.sky, view, distance);
        before += through * air.inscatter * d.exposure;
        through *= air.transmittance;
    }
    float3 glow = own * through + before; // (its own light, and the exposure in it)
    float3 albedo = UnpackColour(s.sun);
    if (look.lit == 0u)
    {
        s.glow = PackColour(glow);
        s.sun = s.up = s.down = s.lights = 0u;
        splats[id.x] = s;
        return;
    }

    // What its rays have found so far.
    RWStructuredBuffer<SplatLight> kept = ResourceDescriptorHeap[g.light];
    SplatLight h = kept[s.slot];
    uint count = (h.state >> 8u) & 255u;
    if ((h.state >> 16u) != (s.seed & 0xFFFFu) || (d.flags & kDrawHistory) == 0u)
    {
        count = 0u;
    }
    float3 up = UnpackColour(h.up);
    float3 down = UnpackColour(h.down);
    float3 lights = UnpackColour(h.lights);
    float sunlit = float(h.state & 255u) / 255.0f;

    // One light of the scene's by how much each sends, and where all of them lie.
    uint turns = max((splatCount + d.lightBudget - 1u) / d.lightBudget, 1u);
    uint random = ParticleHash(s.seed + 0x9E3779B9u * (d.frame + 1u));
    float3 sent = float3(0.0f, 0.0f, 0.0f);
    float3 from = float3(0.0f, 0.0f, 0.0f);
    float all = 0.0f;
    float3 pickedDirection = float3(0.0f, 1.0f, 0.0f);
    float pickedReach = 0.0f;
    float pick = float(random >> 8u) * (1.0f / 16777216.0f);
    for (uint i = 0u; i < d.lightCount; ++i)
    {
        LightGroup light = LoadLight(i);
        float3 direction;
        float reach;
        float3 c = LightOf(light, p, view, look.anisotropy, direction, reach);
        float weight = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
        if (weight > 0.0f)
        {
            all += weight;
            from += direction * weight;
            float share = weight / all;
            if (pick < share)
            {
                pick /= share;
                sent = c / weight;
                pickedDirection = direction;
                pickedReach = reach - light.radius * 1.05f;
            }
            else
            {
                pick = (pick - share) / max(1.0f - share, 1e-6f);
            }
        }
    }
    sent *= all;
    from /= max(all, 1e-20f);

    bool sun = HasSun(d.sky);
    CloudData clouds = LoadClouds();
    float clouded = sun ? CloudShadowMapTransmittance(clouds, p, d.sky.sunDirection) : 1.0f;
    if (count == 0u || (s.slot + d.frame) % turns == 0u)
    {
        bool traces = (d.flags & kDrawTrace) != 0u;
        // From somewhere within it: a puff in the edge of a shadow is lit in part.
        float3 origin = p + HalfSphere(ParticleRandom(random, 0u), ParticleRandom(random, 1u), false) *
                                (0.7f * size * ParticleRandom(random, 2u));
        float t0;
        uint met;
        float lit = sun && d.sunShadows != kInvalidIndex
                        ? VirtualShadowBall(d.sunShadows, d.sunShadowOffset, p, size, depth,
                                            kParticleTau * ParticleRandom(s.seed, kParticleRandomLook + 14u))
                        : kSunShadowUncovered;
        if (lit >= 0.0f)
        {
            sunlit = lit;
        }
        else
        {
            lit = sun && !(traces && Meets(origin, d.sky.sunDirection, 1e30f, true, random, t0, met)) ? 1.0f : 0.0f;
            sunlit = lerp(sunlit, lit, 1.0f / float(min(count, kSunFrames - 1u) + 1u));
        }
        bool shaded =
            pickedReach > 0.0f && traces && Meets(origin, pickedDirection, pickedReach, true, random, t0, met);
        lights = lerp(lights, shaded ? float3(0.0f, 0.0f, 0.0f) : sent,
                      1.0f / float(min(count, kLightFrames - 1u) + 1u));

        // The directions around it, the upper and the lower half in turn, each evenly over time.
        uint turn = d.frame / turns;
        uint rays = count == 0u ? 4u : 1u;
        float3 found[2] = {float3(0.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, 0.0f)};
        // What a surface sends that the camera does not see: what lights the particle lights those around it too, the sun
        // and the lamps at a slant. (Smoke would get darker where the camera turns away from a bright wall.)
        float3 unseen = d.sky.sunRadiance * (SunSolidAngle(d.sky) * sunlit * clouded * (0.4f / kSkyPi)) + 2.0f * lights;
        unseen += count == 0u ? LightAround(s.centre, s.radius) : 0.5f * (up + down);
        unseen *= kUnseenAlbedo;
        for (uint ray = 0u; ray < rays; ++ray)
        {
            uint half = (turn + ray) & 1u;
            float k = float(((turn + ray) >> 1u) & 0xFFFFu);
            float u = frac(ParticleRandom(s.seed, kParticleRandomLook + 10u + half) + k * 0.754877666f);
            float v = frac(ParticleRandom(s.seed, kParticleRandomLook + 12u + half) + k * 0.569840291f);
            float4 light = LightFrom(p, HalfSphere(u, v, half != 0u), random + ray, clouds, clouded);
            found[half] += light.w > 0.0f ? light.rgb : unseen;
        }
        float blend = 1.0f / float(min(count / 2u + 1u, kAmbientFrames - 1u) + 1u);
        up = count == 0u ? 0.5f * found[0] : (turn & 1u) == 0u ? lerp(up, found[0], blend) : up;
        down = count == 0u ? 0.5f * found[1] : (turn & 1u) != 0u ? lerp(down, found[1], blend) : down;
        count = min(count + 1u, 255u);
        h.up = PackColour(up);
        h.down = PackColour(down);
        h.lights = PackColour(lights);
        h.state = uint(round(saturate(sunlit) * 255.0f)) | (count << 8u) | ((s.seed & 0xFFFFu) << 16u);
        kept[s.slot] = h;
    }

    through *= d.exposure;
    float3 sunlight = d.sky.sunRadiance * (SunSolidAngle(d.sky) * sunlit * clouded);
    // Light scattered more than once falls off more slowly inside and has forgotten where it came from.
    float cosine = dot(d.sky.sunDirection, view);
    float share = 0.8f * max(albedo.r, max(albedo.g, albedo.b));
    float3 weights = float3(Hg(look.anisotropy, cosine), share * Hg(0.5f * look.anisotropy, cosine),
                            share * share * Hg(0.25f * look.anisotropy, cosine));
    if (d.shade != kInvalidIndex)
    {
        // The other particles before the sun; and those close around it, which take from the light of everywhere else.
        ByteAddressBuffer data = ResourceDescriptorHeap[d.shade];
        ParticleShadeData shade = data.Load<ParticleShadeData>(0u);
        float3 axes = ParticleShadeAxes(shade, p);
        // (Of very many a part casts the shadows of all: one of it has cast as much more, the others none.)
        bool casts = ParticleRandom(s.seed, kParticleRandomLook + 8u) < d.shadeShare;
        float its = casts ? ParticleShadeOwn(shade, axes, size, amount / d.shadeShare) : 0.0f;
        float sunwards = max(ParticleShadeDepth(shade, axes) - its, 0.0f);
        weights *= exp(-sunwards * float3(1.0f, 0.5f, 0.25f));
        float3 reach = float3(0.0f, 0.0f, max(2.0f * size, shade.cell * kParticleShadeDeep));
        float around =
            max(ParticleShadeDepth(shade, axes - reach) - ParticleShadeDepth(shade, axes + reach) - 2.0f * its, 0.0f);
        float open = 1.0f / (1.0f + 0.4f * around);
        up *= open;
        down *= open;
        lights *= open;
    }
    if (puff || look.look == kParticleImage)
    {
        s.sun = PackColour(sunlight * albedo * through);
        s.sunWeights = PackHalf2(weights.x, weights.y);
        s.sunRest = PackHalf2(weights.z, 0.0f);
        s.up = PackColour(up * albedo * through);
        s.down = PackColour(down * albedo * through);
        s.lights = PackColour(lights * albedo * through);
        s.lightsFrom = PackDirection(from);
    }
    else
    {
        float3 light = sunlight * dot(weights, exp(-inside * float3(1.0f, 0.5f, 0.25f))) + 0.5f * (up + down) + lights;
        glow += light * albedo * through;
        s.sun = s.up = s.down = s.lights = 0u;
    }
    s.glow = PackColour(glow);
    splats[id.x] = s;
}
