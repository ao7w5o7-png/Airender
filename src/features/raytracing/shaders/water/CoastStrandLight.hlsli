#include "CoastStrandMask.hlsli"

// The grains stay fixed in sandbar metres. Each band fades to its mean
// before a display pixel spans the features along the receding beach.
float StrandGrain(float2 p, float frequency, float pixel)
{
    float weight = 1.f - smoothstep(.29f, .85f, pixel * frequency);
    return weight * (CoastNoise(p * frequency) - .5f);
}

// Occasional chips in the mineral deposits. The margin includes the
// antialiasing filter so no partial chip ever crosses its parent cell.
float3 StrandChips(float2 p, float pixel, float deposit)
{
    float2 uv = CoastTurn(p) * 6.4f;
    float4 h = CoastCorners(uv);
    float density = .10f + .45f * deposit;
    if (h.w >= density || pixel >= .023f)
        return 1.f;
    float2 q = frac(uv) - (.26f + .48f * h.xy);
    float2 axis = float2(cos(6.283f * h.z), sin(6.283f * h.z));
    float2 v = float2(dot(q, axis), dot(q, float2(-axis.y, axis.x)));
    float radius = .036f + .084f * h.y * h.y;
    float edge = 4.2f * pixel;
    float shell = length(float2(v.x, 1.45f * v.y)) + .31f * abs(v.x + .57f * v.y);
    float coverage = 1.f - smoothstep(radius - edge, radius + edge, shell);
    float relief = 1.f - smoothstep(radius, radius + edge + .034f, shell);
    float3 mineral = h.x < .53f ? float3(.40f, .35f, .32f) : float3(1.68f, 1.76f, 1.91f);
    float shade = clamp(q.y / radius, -.5f, .5f);
    float3 chip = lerp(1.f - .24f * relief, mineral * (1.f + .65f * shade), coverage);
    return lerp(chip, 1.f, smoothstep(.42f, 1.3f, edge / radius));
}

float3 WetSand(float3 color, float3 p, float3 ray, float t, float wind, out bool strand)
{
    float2 local = p.xz - float2(g.model.shoreX, g.model.shoreZ);
    float r2 = dot(local, local);
    CoastStrandSample sample = CoastSampleStrand(g.model, p.x, p.y, p.z, r2);
    strand = sample.strand;
    float d = sample.inland;
    float ground = p.y - g.model.seaLevel;
    float separation = sample.separation;
    float mask = sample.mask;
    if (mask <= 0.f)
        return color;
    float range = length(p - g.eyeTime.xyz);
    mask *= (1.f - smoothstep(10.f, 12.f, d)) * (1.f - smoothstep(46.f, 75.f, range));

    float2 outward = local * rsqrt(max(r2, 1e-12f));
    float cosine = saturate(-ray.y - .073f * dot(outward, ray.xz));
    // A jittered input depth can belong to a neighbouring display pixel.
    // Project its estimated point back to the local sloping beach along
    // the actual display ray. Fade out at silhouettes and grazing views.
    float along = dot(outward, ray.xz);
    float shift = clamp(separation / max(.10f, cosine), -.075f, .075f) *
                  smoothstep(.035f, .14f, cosine) * mask;
    p += shift * ray;
    local += shift * ray.xz;
    d -= shift * along;
    ground += shift * ray.y;
    float pixel = 2.f * g.forward.w * range / (float(g.height) * sqrt(max(.09f, cosine)));
    // Retreating water sorts heavy grains into thin, discontinuous seams.
    // Stretch patches across the slope and break them up along the bank.
    float2 q = local + .68f * outward * d;
    float bank = StrandGrain(CoastTurn(local), .64f, pixel);
    float runnel = StrandGrain(q, 3.2f, pixel);
    float tilt = d + 1.12f * bank + .18f * runnel;
    float seam = StrandGrain(float2(dot(local, float2(.38f, -.61f)), tilt), 2.8f, pixel);
    float dust = StrandGrain(CoastTurn(q), 12.f, pixel);
    float sand = StrandGrain(local, 68.f, pixel);
    float quartz = StrandGrain(CoastTurn(local), 194.f, pixel);
    float deposit = smoothstep(.04f, .55f, seam + .46f * dust + .21f * bank);

    // The high-water stain lasts longer than the glossy sheet. Wet the
    // actual relief, including capillary rise just ahead of the wash.
    float film = 0.f, rim = 0.f, stain = 0.f;
    float toe = ground + .014f * dust + .008f * sand;
    float fade = CoastRamp((11.f - d) / 7.f);
    [loop]
    for (int i = 0; i < 7; ++i)
    {
        float age = .06f + i * (.18f + .088f * i);
        CoastBreaker front = CoastFront(g.model, p.x, p.z, d, t - age, wind);
        float level = CoastBore(front, d, wind) * fade - toe;
        float reach = smoothstep(-.025f, .052f, level);
        film = max(film, reach * exp2(-.51f * age));
        stain = max(stain, smoothstep(-.093f, .012f, level) * exp2(-.15f * age));
        rim = max(rim, reach * front.strength * exp2(-2.8f * age));
    }
    float damp = max(stain, max(.74f * g.air.y, .54f * (1.f - smoothstep(.48f, 3.42f, tilt))));
    float border = smoothstep(.09f, .48f, stain) * (1.f - smoothstep(.18f, .67f, film));
    // Work with the shaded atlas so footprints, local occlusion and the
    // dry to damp quartz transition survive under the finer material.
    float3 base = color * float3(1.06f, 1.01f, .94f) * lerp(1.f, float3(.61f, .57f, .54f), damp);
    base *= 1.f + .21f * runnel + .12f * dust + (.30f * sand + .49f * quartz) * (1.f - .52f * film);
    base *= 1.f - deposit * float3(.17f, .19f, .21f) - border * (.065f + .07f * deposit);
    base *= StrandChips(local, pixel, deposit);

    // A rough sky reflection forms in the draining channels. The broad
    // sun lobe uses the same daylight and storm attenuation as the surf.
    float2 slope = outward * (.073f + .058f * bank + .083f * runnel) + .055f * float2(dust, sand);
    float3 n = normalize(float3(slope.x, 1.f, slope.y));
    float angle = saturate(-dot(n, ray));
    float sheen = saturate(film * (1.09f + .67f * runnel + .42f * dust) + .20f * g.air.y);
    float fresnel = .021f + .979f * pow(1.f - angle, 5.f);
    float cloud = smoothstep(.33f, .98f, g.air.x);
    float direct = g.direct * (1.f - .65f * cloud);
    float3 sky = lerp(float3(1.62f, 1.91f, 2.21f), float3(.65f, .84f, 1.13f), angle);
    sky = g.ambient * lerp(sky, float3(1.14f, 1.19f, 1.26f), cloud);
    if (g.mirror > 1u)
    {
        float alignment = saturate(dot(reflect(ray, n), CoastSun()));
        sky += direct * exp2((alignment - 1.f) * 75.f) * float3(2.7f, 2.5f, 2.2f);
    }
    float3 coated = lerp(base, sky, sqrt(fresnel) * sheen);
    float flecks = smoothstep(.31f, .60f, dust + .44f * runnel + .25f * sand) * rim;
    coated = lerp(coated, (g.ambient + direct).xxx, .48f * flecks);
    return lerp(color, coated, mask);
}
