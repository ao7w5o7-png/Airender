// Inputs are exposed scene-linear radiance. The traced mirror already
// includes dielectric reflection, transmission and the water volume.
float3 CoastSkyLight()
{
    return g.ambient * lerp(float3(.58f, .79f, 1.10f), float3(.88f, .94f, 1.f), g.air.x);
}

float3 CoastSkyline(float3 ray)
{
    float3 sun = CoastSun();
    float incidence = saturate(dot(ray.xz, sun.xz));
    float haze = smoothstep(.32f, .9f, g.air.x);
    float3 sky = g.ambient * lerp(float3(1.21f, 1.43f, 1.82f), float3(1.35f, 1.44f, 1.56f), haze);
    return sky + g.direct * float3(.042f, .035f, .029f) * incidence * incidence * (1.f - haze);
}

// The traced ripple spectrum ends at 5.2 cm. For closer water integrate
// the leading Fresnel change of a few shorter gravity-capillary waves at
// display resolution. Waves along the line of sight disappear first.
float CoastCapillary(float2 position, float3 view, float range, float mu, float wind)
{
    position -= float2(g.model.waveOriginX, g.model.waveOriginZ);
    float pixel = 2.f * g.forward.w * range / g.height;
    if (pixel > .021f || mu < .075f || mu > .85f)
        return 0.f;
    float3 kx = float3(-132.f, -175.f, -99.f);
    float3 kz = float3(64.f, -67.f, 238.f);
    float3 k2 = kx * kx + kz * kz;
    float3 k = sqrt(k2);
    float3 along = view.x * kx + view.z * kz;
    float3 footprint = pixel * sqrt(k2 + along * along / max(.003f, mu * mu));
    float3 keep = 1.f - smoothstep(1.05f, 2.8f, footprint);
    if (!any(keep > 0.f))
        return 0.f;
    float3 omega = sqrt(k * (9.81f + .000074f * k2));
    float2 uv = float2(dot(position, float2(-.907f, .421f)), dot(position, float2(.421f, .907f)));
    float2 gust = uv * float2(1.1f, 2.4f) - float2(.49f * g.eyeTime.w, 0.f);
    float shelter = CoastNoise(gust);
    float3 phase = kx * position.x + kz * position.y - omega * g.eyeTime.w;
    phase += float3(5.1f, -8.7f, 9.3f) * shelter;
    float3 slope = keep * (along / k) * cos(phase);
    float change = dot(slope, float3(.015f, .012f, .009f)) * (.26f + 1.24f * shelter);
    float grazing = (1.f - mu) * (1.f - mu);
    return -4.9f * grazing * grazing * change * smoothstep(.075f, .22f, mu) * smoothstep(.03f, .32f, wind);
}

float3 CoastWaveLight(float3 water, float3 position, float3 view, float3 normal, float range, float wind,
                      float sun, float exposed, float crest)
{
    if (g.mirror == 0u || exposed <= .001f || g.eyeTime.y <= g.model.seaLevel)
        return water;

    // At grazing angles the reflected ray sees a distribution of facets.
    // As their projected area shrinks, their visible slopes mask one
    // another. Use the Smith visibility of unresolved facets to estimate
    // the share filled by neighbouring waves, without a second Fresnel.
    float slope = (.096f + .080f * wind) * smoothstep(1.f, 16.f, range);
    float mu = max(.016f, -dot(normal, view));
    float shadow = sqrt(mu * mu + slope * slope * saturate(1.f - mu * mu));
    float masked = (shadow - mu) / (shadow + mu);
    float3 sky = CoastSkyLight();
    float3 deep = (g.ambient + sun) * float3(.00392f, .02421f, .03176f);
    float3 diffuse = lerp(deep, sky, .14f + .30f * masked);
    float3 result = lerp(water, diffuse, .86f * masked);
    // The long projected footprint crosses several short crests. Fill
    // the light lost between them with light scattered out of the water.
    float oblique = smoothstep(2.f, 8.f, range) * (1.f - smoothstep(.08f, .44f, abs(view.y)));
    result = lerp(result, lerp(deep, sky, .11f), .39f * oblique);
    // The slope of even the longer waves is lost close to the horizon.
    // Integrate those unresolved facets into the low-frequency component
    // of the reflected sky, keeping the mid-distance crests distinct.
    float unresolved = smoothstep(7.f, 60.f, range) * (1.f - smoothstep(.025f, .23f, abs(view.y)));
    result = lerp(result, diffuse, .65f * unresolved);
    float air = 1.f - exp(-.0055f * max(0.f, range - 40.f));
    result = lerp(result, CoastSkyline(view) * float3(.43f, .52f, .57f), air);

    // In the lee of the crest the sky is partially blocked. A low sun
    // shining through a steepening wave illuminates a short optical path.
    // Keep the troughs and the distant unresolved ocean out of this term.
    float3 light = CoastSun();
    float slopeSun = dot(normal.xz, light.xz);
    float shoulder = smoothstep(.015f, .22f, length(normal.xz));
    float backlit = saturate(dot(view.xz, light.xz));
    float thin = crest * (.19f + .81f * shoulder) * (1.f - smoothstep(28.f, 108.f, range));
    float through = (.24f + .76f * backlit * backlit) * smoothstep(-.13f, .23f, -slopeSun);
    float3 absorption = exp(-float3(.323f, .057f, .053f) * lerp(8.f, 3.8f, thin));
    float3 scatter = (sky * .085f + sun * through * .074f) * absorption * float3(.28f, .90f, .94f);
    result += scatter * thin * smoothstep(.02f, .35f, mu);
    float capillary = CoastCapillary(position.xz, view, range, mu, wind);
    result += capillary * (sky - deep);
    return lerp(water, result, exposed);
}

// At a level sea horizon a pixel can alternate between sky and water
// samples as the projection jitters. Integrate the plane over an unjittered
// display pixel. Only use it where a distant sea sample supports the edge.
float3 CoastHorizon(float3 color, float3 ray, float range, Texture2D<float4> layer,
                    int2 at, int2 last, bool waterHit)
{
    float elevation = g.eyeTime.y - g.model.seaLevel;
    float pixel = 2.f * g.forward.w / g.height * max(.01f, dot(ray, g.forward.xyz));
    float y = ray.y / pixel;
    if (g.mirror == 0u || elevation < .45f || elevation > 18.f ||
        abs(y) >= 3.f || range < 160.f || (!waterHit && range < 5000.f))
        return color;
    int2 down = int2(round(float2(-g.right.y, g.up.y) * 4.f));
    float4 sea = layer[clamp(at + down, int2(0, 0), last)];
    if (sea.a < .25f)
        return color;
    float3 air = CoastSkyline(ray);
    float3 distant = air * float3(.43f, .52f, .57f);
    float3 edge = lerp(distant, air, smoothstep(-.93f, .93f, y));
    float visibility = 1.f - smoothstep(1.4f, 3.f, abs(y));
    visibility *= smoothstep(.45f, 1.f, elevation) * (1.f - smoothstep(8.f, 18.f, elevation));
    return lerp(color, edge, visibility);
}
