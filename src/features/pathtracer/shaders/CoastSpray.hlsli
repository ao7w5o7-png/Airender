// Breaker spray lives on two narrow curtains along the moving crest.
// Intersect these in world space, including where they project above the
// sea silhouette. The first scene hit clips both curtains.
#ifndef AIR_COAST_SPRAY_HLSLI
#define AIR_COAST_SPRAY_HLSLI

float4 SprayFront(float2 q, float t, float wind)
{
    float2 v = q - float2(g.model.shoreX, g.model.shoreZ);
    float angle = atan2(v.y, v.x);
    float d = CoastRadius(g.model, angle) - length(v);
    CoastBreaker front = CoastFront(g.model, q.x, q.y, d, t, wind);
    // Arc length on a fixed reference circle follows the same beach
    // segment through run-up. atan2 wraps on the sheltered side.
    return float4(front.phase, front.strength, d, g.model.shoreRadius * angle);
}

// Flecks launched in small families. Advance each family under gravity
// and fade at splashdown before its hash changes for the next launch.
float SprayFlecks(float s, float h, float t, float lift, float pixel)
{
    float cell = floor(s * 7.f);
    float4 seed = CoastHash(asuint(int(cell)) * 0x8da6b343u + uint4(0, 93, 721, 4731));
    float launch = t * 1.7f + seed.x;
    float4 shot = CoastHash(asuint(int(floor(launch))) * 0x7feb352du +
                            asuint(int(cell)) * 0xd8163841u + uint4(0, 107, 702, 4089));
    float age = frac(launch) / 1.7f;
    float speed = min(2.7f, (1.25f + 1.15f * shot.x) * lift);
    float rise = age * (speed - 4.905f * age);
    float pulse = smoothstep(.0f, .035f, rise) * (1.f - smoothstep(.009f, .022f, pixel));
    if (pulse <= 0.f)
        return 0.f;
    float dx = (frac(s * 7.f) - .5f) / 7.f;
    float edge = 1.f - smoothstep(.050f, .071f, abs(dx));
    float2 p = float2(dx - (.036f + age * .07f) * (shot.y - .5f), h - rise);
    float radius = .003f + .004f * seed.y;
    float aa = max(pixel * .65f, .001f);
    float width = radius + aa;
    float density = 0.f;
    [unroll]
    for (uint k = 0; k < 3; ++k)
    {
        float2 offset = (shot.zw - .5f) * (.018f + age * .23f);
        float r = length((p - offset) * float2(1.f, .79f));
        density += 1.f - smoothstep(max(.0f, radius - aa), width, r);
        shot = shot.wxyz;
    }
    return pulse * edge * saturate(density) * min(1.f, radius / aa);
}

float3 CoastSpray(float3 color, float3 eye, float3 ray, float range, float t, float wind)
{
    float2 local = eye.xz - float2(g.model.shoreX, g.model.shoreZ);
    float height = eye.y - g.model.seaLevel;
    float top = .97f + .62f * wind * wind;
    float farLimit = min(kCoastSprayRange, range);
    if (!CoastSprayRegion(g.model, dot(local, local), farLimit) ||
        height < .02f || height > 9.f ||
        height + farLimit * min(ray.y, 0.f) >= top || abs(ray.y) > .76f)
        return color;

    float start = max(.1f, (height - top) / max(.0001f, -ray.y));
    float end = min(farLimit, (height - .02f) / max(.0001f, -ray.y));
    if (ray.y > 0.f)
        end = min(end, (top - height) / ray.y);
    if (end <= start)
        return color;

    float sunlight = g.direct * (1.f - .65f * smoothstep(.33f, .98f, g.air.x));
    float3 light = g.ambient * float3(.82f, .92f, 1.f) + sunlight * float3(.95f, .94f, .90f);
    float opacity = 0.f;
    // Bracket each crossing of the unwrapped incoming phase. No
    // sampling jitter, and density varies continuously across intervals.
    float4 a = SprayFront(eye.xz + ray.xz * start, t, wind);
    const float stepSize = 1.85f;
    [loop]
    for (float r = start; r < end; r += stepSize)
    {
        float4 b = SprayFront(eye.xz + ray.xz * (r + stepSize), t, wind);
        float crossing = round((a.x + b.x) / 12.5663706f) * 6.2831853f;
        float delta = b.x - a.x;
        if (abs(delta) > .07f && abs(a.x - crossing) < abs(delta) + .25f)
        {
            [unroll]
            for (int sheet = 0; sheet < 2; ++sheet)
            {
                // Lip and forward sheet thrown shoreward ahead of it.
                float phase = -.14f + .27f * sheet;
                float u = (crossing + phase - a.x) / delta;
                float dist = r + u * stepSize;
                if (u < 0.f || u >= 1.f || dist >= end)
                    continue;
                float4 at = lerp(a, b, u);
                float d = at.z;
                float activity = smoothstep(-kCoastSpraySeaward, -8.f, d) * (1.f - smoothstep(-5.f, -2.5f, d)) *
                                 smoothstep(.30f, .76f, at.y) * smoothstep(.07f, .33f, abs(delta));
                activity *= smoothstep(.3f, 1.8f, dist) * (1.f - smoothstep(15.f, kCoastSprayRange, dist)) *
                            smoothstep(0.f, .09f, end - dist);
                if (activity <= 0.f)
                    continue;
                CoastBreaker front;
                front.phase = phase;
                front.strength = at.y;
                float h = height + ray.y * dist - CoastBore(front, d, wind);
                if (h < -.11f || h > .50f)
                    continue;

                float s = at.w + 13.2f * sheet;
                float pixel = 2.f * g.forward.w * dist / g.height;
                float gust = CoastNoise(float2(s * 1.37f, t * 1.76f));
                float torn = CoastNoise(float2(s * 6.2f, t * 3.4f - h * 5.f));
                float energy = smoothstep(.28f, .81f, .62f * gust + .38f * torn);
                float lift = (.93f + .42f * wind) * (.55f + .45f * at.y);
                float2 pos = float2(s + .16f * h, h - .43f * t);
                float scallop = CoastNoise(pos * float2(17.f, 12.f));
                float foam = CoastNoise(CoastTurn(pos) * 48.f);
                float plume = lift * (.014f + energy * (.063f + .23f * scallop));
                float rim = h - plume + .041f * (.5f - foam);
                float cloud = 1.f - smoothstep(-.028f, .04f + pixel, rim);
                cloud *= (.27f + .86f * energy) * (.44f + .69f * foam) * smoothstep(-.11f, -.025f, h);
                float drops = SprayFlecks(s, h, t, lift, pixel) * (.24f + .76f * energy);
                float cover = saturate(cloud + drops) * activity * (1.f - .24f * sheet);
                opacity += (1.f - opacity) * cover;
            }
        }
        a = b;
    }
    float fade = (1.f - smoothstep(.56f, .76f, abs(ray.y))) * (1.f - smoothstep(7.f, 9.f, height));
    return lerp(color, light, opacity * fade * smoothstep(.02f, .26f, height));
}

#endif
