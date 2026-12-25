// Coastal squalls in exposed scene-linear light. Metres, fixed scene
// coordinates and the simulation clock keep the weather still on pause.
#ifndef AIR_COASTAL_WEATHER_HLSLI
#define AIR_COASTAL_WEATHER_HLSLI

float4 CoastHash(uint4 h)
{
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return float4(h >> 8) * (1.0f / 16777216.0f);
}

// Four corners of a lattice cell. Integer hashing keeps the cloud edge
// continuous at negative coordinates and avoids a repeating texture tile.
float4 CoastCorners(float2 p)
{
    uint2 cell = asuint(int2(floor(p)));
    return CoastHash((cell.x + uint4(0, 1, 0, 1)) * 0x8da6b343u + (cell.y + uint4(0, 0, 1, 1)) * 0xd8163841u);
}

float CoastNoise(float2 p)
{
    float4 n = CoastCorners(p);
    float2 s = frac(p);
    s = s * s * (3.0f - 2.0f * s);
    float2 rows = lerp(n.xz, n.yw, s.x);
    return lerp(rows.x, rows.y, s.y);
}

float2 CoastTurn(float2 p)
{
    return float2(0.8f * p.x + 0.6f * p.y, 0.8f * p.y - 0.6f * p.x);
}

// Sample a swept drop on a shell at a known range. Project onto two
// differently oriented planes so that streaks have parallax as the eye
// turns. The projected wind points downwind in both views.
float CoastDrops(float3 eye, float3 ray, float range, float time, float wind, float rain, float seed)
{
    float3 p = eye + ray * range - float3(g.model.waveOriginX, g.model.seaLevel, g.model.waveOriginZ);
    float tilt = (0.13f + wind * wind * 1.14f) * (0.76f + seed * 0.23f);
    float cell = 0.078f + 0.024f * range;
    float2 uv = float2((p.z + tilt * p.y) / cell, (p.x - 1.21f * tilt * p.y) / cell);
    float fall = (p.y + time * (7.2f + seed * 0.57f)) / (0.26f + 0.025f * range);
    float2 weights = ray.xz * ray.xz;
    weights *= weights;
    weights /= max(0.56f, weights.x + weights.y);
    float drops = 0.0f;
    [unroll]
    for (int i = 0; i < 2; ++i)
    {
        float column = uv[i] + seed * 17.0f;
        float phase = frac(floor(column) * 0.618034f);
        float2 coord = float2(column, fall + phase + 0.41f * seed);
        float4 jitter = CoastCorners(coord);
        float2 d = frac(coord) - (0.21f + 0.58f * jitter.xy);
        d.x += d.y * (frac(jitter.z * 13.71f) - 0.5f) * 1.06f;
        float width = (0.0024f + 0.00142f * range) * (0.74f + 0.58f * jitter.y) / cell;
        float edge = saturate(1.0f - abs(d.x) / width);
        float streak = saturate(1.0f - abs(d.y) / (0.038f + 0.12f * jitter.z));
        float wet = smoothstep(0.06f, 0.36f, rain - 0.72f * jitter.w);
        drops += weights[i] * edge * streak * wet * (0.31f + 0.69f * jitter.x);
    }
    return drops;
}

// The same seed holds through all return strokes. Coordinates are metres
// on a curtain through the cloud-to-sea discharge. Branches leave the
// channel at its actual lateral offset at their attachment height.
float CoastLeader(float y, float seed)
{
    // One linear lattice per scale preserves sharp changes of direction.
    float4 p = y * float4(0.028f, 0.081f, 0.235f, 0.72f);
    uint4 h = asuint(int4(floor(p))) * 0x8da6b343u + (asuint(int(seed)) * 4u + uint4(0, 1, 2, 3)) * 0xd8163841u;
    float4 bend = lerp(CoastHash(h), CoastHash(h + 0x8da6b343u), frac(p));
    return dot(bend - 0.5f, float4(29.0f, 12.0f, 5.0f, 1.8f));
}

float3 CoastBolt(float3 eye, float3 ray, float limit, float ceiling, float eventId)
{
    if (g.model.strikeSpanX <= 0.f || g.model.strikeSpanZ <= 0.f)
        return 0.f;
    float2 j = CoastCorners(float2(eventId, 96.0f)).xy;
    float2 strike = float2(g.model.strikeX + g.model.strikeSpanX * j.x, g.model.strikeZ + g.model.strikeSpanZ * j.y);
    float2 v = strike - eye.xz;
    float2 n = v * rsqrt(max(0.001f, dot(v, v)));
    float t = dot(n, v) / max(1e-5f, dot(n, ray.xz));
    if (t <= 0.0f || t > limit || t > 6000.0f)
        return 0.0f;
    float3 p = eye + ray * t;
    float y = p.y - g.model.seaLevel;
    float x = dot(p.xz - strike, float2(-n.y, n.x));
    if (y < 0.0f || y > ceiling * 1.55f || abs(x) > 230.0f)
        return 0.0f;
    float glow = exp2(-0.00020f * (x * x + (y - ceiling) * (y - ceiling)));
    // Finish fading inside the bolt evaluation volume so its ceiling
    // cannot cut a straight bright line across the cloud deck.
    glow *= (1.f - smoothstep(1.08f, 1.55f, y / ceiling)) * (1.f - smoothstep(160.f, 230.f, abs(x)));
    float seed = 1.0f + eventId;
    float w = max(0.40f, t * 0.0014f);
    float dx = abs(x - CoastLeader(y, seed)) / w;
    float plasma = 3.6f * exp2(-2.1f * dx) + 0.38f * exp2(-0.27f * dx);
    [unroll]
    for (int i = 0; i < 2; ++i)
    {
        float root = ceiling * (0.84f - 0.35f * float(i));
        float length = root - y;
        if (length > 0.0f && length < 77.0f)
        {
            float side = i == 0 ? 1.0f : -1.0f;
            float split = CoastLeader(root, seed) + length * side * 0.67f;
            float shape = CoastLeader(length, seed + side * 6.0f) - CoastLeader(0.0f, seed + side * 6.0f);
            float branch = abs(x - split - 0.7f * shape) / w;
            plasma += (1.0f - smoothstep(30.0f, 77.0f, length)) * 1.4f * exp2(-3.3f * branch);
        }
    }
    plasma *= 1.0f - smoothstep(0.92f * ceiling, 1.09f * ceiling, y);
    return float3(0.69f, 0.80f, 1.0f) * (plasma + 0.55f * glow);
}

// Volumetric waterspout. Clip the eye ray against both a cylinder and the
// opaque scene before integrating over the caller-defined radial extent.
float3 CoastSpout(float3 background, float3 eye, float3 ray, float limit, float time,
                  float ceiling, float strength, float flash)
{
    // Follow the descending cloud base through a weather transition.
    if (g.model.spoutRadius <= 0.f)
        return background;
    float height = ceiling + 5.0f;
    float2 centre = float2(g.model.spoutX, g.model.spoutZ) +
                    float2(g.model.spoutWanderX * sin(g.model.spoutFrequencyX * time),
                           g.model.spoutWanderZ * sin(g.model.spoutFrequencyZ * time));
    float3 o = eye - float3(centre.x, g.model.seaLevel, centre.y);
    float a = max(1e-8f, dot(ray.xz, ray.xz));
    float mid = -dot(o.xz, ray.xz) / a;
    float2 closest = o.xz + mid * ray.xz;
    float d2 = dot(closest, closest);
    float extent = sqrt(max(0.0f, (g.model.spoutRadius * g.model.spoutRadius - d2) / a));
    float invY = (ray.y < 0.0f ? -1.0f : 1.0f) / max(1e-6f, abs(ray.y));
    float2 slab = (float2(-1.0f, height * 1.11f) - o.y) * invY;
    float lo = max(max(mid - extent, 0.0f), min(slab.x, slab.y));
    float hi = min(min(mid + extent, limit), max(slab.x, slab.y));
    if (hi <= lo || lo > 3800.0f)
        return background;
    // Integrate the caller's whole cylinder. A fixed cone would clip a smaller
    // caller-defined radius without scaling the density's axis and skirt too.
    float ds = (hi - lo) / 18.0f;
    float transmission = 1.0f;
    float3 scatter = 0.0f;
    [loop]
    for (int i = 0; i < 18 && transmission > 0.02f; ++i)
    {
        float3 p = o + (lo + (float(i) + 0.5f) * ds) * ray;
        float h = saturate(p.y / height);
        float2 axis = float2(18.0f, -26.0f) * h + float2(4.6f * sin(10.0f * h + 0.9f * time),
                                                         8.0f * sin(6.0f * h - 0.62f * time));
        float2 r = p.xz - axis;
        float radius = length(r);
        float s, c;
        // A shared angular velocity within each slice avoids concentric
        // rings from winding the noise field too tightly at large radii.
        sincos(time * 0.74f - h * 1.75f, s, c);
        float2 spin = float2(c * r.x - s * r.y, s * r.x + c * r.y);
        float eddy = CoastNoise(spin * 0.041f + float2(h * 3.8f, h * 5.0f - time * 0.43f));
        float rope = CoastNoise(spin * 0.115f + float2(h * 6.2f - time, h * 10.5f) + eddy);
        float width = (9.0f + 5.0f * h + 67.0f * h * h * h * h) * (0.63f + 0.55f * eddy + 0.24f * rope);
        float core = (1.0f - smoothstep(0.28f, 1.29f, radius / width)) * (0.29f + 0.55f * eddy + 0.28f * rope);
        float skirt = saturate(1.0f - abs(radius - 21.0f) / 28.0f);
        float spray = skirt * (1.0f - smoothstep(0.0f, 5.0f + eddy * 24.0f, p.y)) * (0.15f + rope);
        float growth = smoothstep(0.0f, 0.47f, strength - 0.5f * (1.0f - h));
        float debris = 0.0f;
        if (p.y < 32.0f && skirt > 0.0f)
        {
            float2 lift = float2(0.57f, 0.83f) * (p.y - 5.2f * time);
            debris = skirt * smoothstep(0.79f, 0.97f, CoastNoise(spin * 0.46f + lift))
                   * (1.0f - smoothstep(13.0f, 32.0f, p.y));
        }
        float weight = (core * growth + (spray + debris) * strength) * (1.0f - smoothstep(0.69f, 1.08f, p.y / height));
        float opacity = 1.0f - exp2(-0.15f * ds * weight);
        float lit = saturate(0.48f + dot(r, float2(-0.40f, 0.32f)) / max(radius, 1.0f) + 0.28f * (eddy - 0.5f));
        float3 vapour = lerp(float3(0.021f, 0.029f, 0.036f), float3(0.096f, 0.12f, 0.14f), lit * lit);
        vapour *= 0.66f + 0.43f * eddy + 0.25f * rope;
        vapour = lerp(vapour, background, smoothstep(0.72f, 1.06f, h + (eddy - 0.5f) * 0.16f));
        vapour += (0.24f * spray + 0.12f * flash) * float3(0.81f, 0.91f, 1.0f);
        vapour = lerp(vapour, float3(0.036f, 0.033f, 0.028f), debris);
        scatter += transmission * opacity * vapour;
        transmission *= 1.0f - opacity;
    }
    float influence = strength * exp2(-0.00083f * lo) * (1.0f - smoothstep(2500.0f, 3800.0f, lo));
    return lerp(background, scatter + transmission * background, influence);
}

// air = overcast, rain, wind, electrical activity
// storm = waterspout, typhoon, flash envelope, strike id
float3 CoastalWeather(float3 color, float3 eye, float3 ray, float distance, float time, float4 air, float4 storm,
                       bool waterHit)
{
    float cover = smoothstep(0.33f, 0.94f, air.x);
    float rain = saturate(air.y);
    float gale = saturate(storm.y);
    float severity = saturate(max(max(air.w, storm.x), gale));
    if (cover + rain + severity <= 0.0f)
        return color;

    float flash = saturate(storm.z) * saturate(air.w);
    float ceiling = lerp(570.0f, 167.0f, severity);
    float3 weatherEye = eye - float3(g.model.waveOriginX, g.model.seaLevel, g.model.waveOriginZ);
    float under = 1.0f - smoothstep(ceiling, ceiling + 230.0f, weatherEye.y);
    float path = min(distance, 8000.0f);
    float3 end = weatherEye + path * ray;
    float stormShade = cover * under;
    float luma = dot(color, float3(0.2126f, 0.7152f, 0.0722f));
    float3 muted = lerp(color, luma.xxx, 0.35f + 0.23f * severity);
    // Suppress the blue of the clear sky through gaps in thick overcast.
    float sky = smoothstep(1200.f, 4100.f, path);
    muted = lerp(muted, luma.xxx, sky * .84f * cover);
    color = lerp(color, muted * float3(.69f, .76f, .83f) * (1.f - .48f * severity), stormShade);

    // Integrate rain only over the part of the ray inside the squall.
    // A sky miss is a long ray, but most of that ray lies above the rain.
    // The maritime volume supplies the cloud base, lighting and parallax.
    float2 drift = time * float2(12.0f, -5.0f);
    float layerPath = min(path, max(0.f, ceiling + 160.f - weatherEye.y) / max(.001f, ray.y));
    float bands = CoastNoise(CoastTurn((weatherEye.xz + min(layerPath, 620.f) * ray.xz + drift) * .006f)
                             * float2(.53f, 1.73f));
    float extinction = .00009f * cover + rain * (.00012f + .00039f * bands)
                     + gale * (.00035f + .00084f * bands * bands);
    float mist = 1.f - exp2(-extinction * layerPath);
    float3 horizon = lerp(float3(.26f, .32f, .39f), float3(.105f, .134f, .165f), severity);
    float curtain = cover * smoothstep(460.f, 2250.f, layerPath) * (1.f - smoothstep(.01f, .17f, ray.y));
    mist += (1.f - mist) * curtain * (.37f + .35f * rain);
    horizon *= 1.f + .24f * curtain * (bands - .5f);
    color = lerp(color, horizon, under * mist);

    if (flash > 0.0f)
    {
        color *= 1.0f + 0.62f * under * flash;
        color += flash * under * CoastBolt(eye, ray, distance, ceiling, storm.w);
    }
    if (storm.x > 0.0f)
        color = CoastSpout(color, eye, ray, distance, time, ceiling, saturate(storm.x), flash);

    if (rain > 0.001f && under > 0.0f)
    {
        // Wind tears spindrift off the surface in travelling gusts.
        if (waterHit && gale > 0.0f && end.y < 7.0f && path > 5.0f && path < 230.0f)
        {
            float spray = CoastNoise((end.xz + drift * 1.72f) * float2(0.094f, 0.34f));
            float crest = smoothstep(.48f, .90f, spray) * smoothstep(-.73f, -.13f, end.y);
            float wisps = CoastNoise(CoastTurn(end.xz + drift * .74f) * float2(.54f, 1.82f));
            crest *= (1.f - smoothstep(55.f, 200.f, path)) * smoothstep(.24f, .81f, wisps);
            color = lerp(color, float3(.28f, .34f, .37f), .45f * gale * crest * smoothstep(4.f, 20.f, path));
        }
        float streaks = 0.0f;
        [unroll]
        for (int layer = 0; layer < 3; ++layer)
        {
            float range = 2.1f + 1.6f * float(layer * layer) + 0.84f * float(layer);
            float fade = smoothstep(0.75f * range, 1.25f * range, path);
            streaks += fade * CoastDrops(eye, ray, range, time, air.z, rain, float(layer));
        }
        float3 rainLight = float3(0.42f, 0.51f, 0.61f) * (1.0f + flash);
        color = lerp(color, rainLight, saturate(streaks * under * (0.18f + 0.12f * rain)));
    }
    return color;
}

#endif
