// The mirror layer is already restored. Breakers belong to this frame's
// sea hits only. Rain and the squall then occlude both sea and solid objects.
#include "air/renderer/shader/CoastWaves.h"
#include "CoastShared.h"

[[vk::push_constant]] ConstantBuffer<CoastPush> push : register(b0);
CoastFrame CoastLoadFrame()
{
    ByteAddressBuffer data = ResourceDescriptorHeap[push.buffer];
    return data.Load<CoastFrame>(push.offset);
}
#define g CoastLoadFrame()

#include "CoastalWeather.hlsli"

// The host packs daylight XZ in the two high fields of the mirror flag.
// The direct term is zero below the horizon.
float3 CoastSun()
{
    float2 xz = float2((g.mirror >> 1u) & 32767u, (g.mirror >> 16u) & 32767u) * (2.f / 32767.f) - 1.f;
    return float3(xz.x, sqrt(saturate(1.f - dot(xz, xz))), xz.y);
}

#include "CoastStrandLight.hlsli"
#include "CoastSpray.hlsli"

// Quadratic B-spline on the three closest sample centres. The outer
// weight reaches zero exactly when jitter changes the nearest texel.
float3 CoastWeights(float f)
{
    float a = .5f - f;
    float b = .5f + f;
    return float3(.5f * a * a, .75f - f * f, .5f * b * b);
}

// The liquid between merging bubbles collects at their boundaries. Follow
// two nearest centres in the same advected sheet, keeping the thin walls
// only while a projected pixel resolves the cells.
float FoamWalls(float2 pos, float footprint)
{
    float2 cell = floor(pos);
    float2 local = pos - cell;
    float2 nearest = 5.f;
    [unroll]
    for (int j = -1; j <= 1; ++j)
    {
        [unroll]
        for (int i = -1; i <= 1; ++i)
        {
            float2 step = float2(i, j);
            uint2 index = asuint(int2(cell + step));
            float2 jitter = CoastHash(index.x * 0x8da6b343u + index.y * 0xd8163841u +
                                      uint4(0u, 0x94d049bbu, 0u, 0u)).xy;
            float2 delta = step + .18f + .64f * jitter - local;
            float r = dot(delta, delta);
            nearest.y = min(nearest.y, max(nearest.x, r));
            nearest.x = min(nearest.x, r);
        }
    }
    float2 radius = sqrt(nearest);
    float width = .085f + .65f * footprint;
    return (1.f - smoothstep(0.f, width, radius.y - radius.x)) * (.085f / width);
}

#include "CoastWhitecaps.hlsli"

// Local height gradient for the rounded folds of white water.
float2 FrothGradient(float2 p)
{
    float4 n = CoastCorners(p);
    float2 a = frac(p);
    float2 s = a * a * (3.f - 2.f * a);
    float2 difference = float2(lerp(n.y - n.x, n.w - n.z, s.y),
                               lerp(n.z - n.x, n.w - n.y, s.x));
    return 6.f * a * (1.f - a) * difference;
}

#include "CoastWaterLight.hlsli"

float3 Surf(float3 color, float3 p, float range, float t, float wind, float edge, float3 normal, float3 view)
{
    float2 q = p.xz;
    float2 local = q - float2(g.model.shoreX, g.model.shoreZ);
    float dist2 = dot(local, local);
    float foam = 0.f;
    float foamLight = 1.f;
    float openSea = 1.f;
    float aeration = 0.f;
    float exposed = CoastOffshore(g.model, q.x, q.y, wind);
    float sunlight = g.direct * (1.f - .65f * smoothstep(.33f, .98f, g.air.x));
    float slant = abs(p.y - g.eyeTime.y) / max(range, .01f);
    // Area-equivalent footprint. The full grazing stretch along the view
    // would also erase the fine threads across it.
    float pixel = 2.f * g.forward.w * range / (g.height * sqrt(max(.09f, slant)));
    float crest = smoothstep(.022f, .37f + .30f * wind * wind, p.y - g.model.seaLevel);
    if (CoastSurfRegion(g.model, dist2) && range < 600.f)
    {
        float d = CoastInland(g.model, q.x, q.y);
        CoastBreaker front = CoastFront(g.model, q.x, q.y, d, t, wind);
        float phase = front.phase;
        float group = smoothstep(.21f, .81f, front.strength);
        float column = p.y - g.model.seaLevel - CoastStrand(g.model, q.x, q.y, d);
        openSea = 1.f - smoothstep(-12.f, -4.f, d);
        exposed *= smoothstep(.03f, .76f, column);
        // Advect one patch of foam across the beach. Rotate and scale the
        // noise coordinates only after this displacement, so small bubbles
        // and their parent streak reverse together on the backwash.
        float2 slope = float2(CoastInland(g.model, q.x + .25f, q.y), CoastInland(g.model, q.x, q.y + .25f)) - d;
        float2 outward = -slope * rsqrt(max(dot(slope, slope), .001f));
        float runup = smoothstep(-5.f, -.5f, d);
        float stroke = phase - runup * (.58f * (d + 2.f) + 1.08f);
        float reach = lerp(.46f, 1.05f, runup) * (.42f + .58f * front.strength);
        float2 uv = local - outward * (reach * sin(stroke));
        uv += .13f * float2(sin(.7f * uv.y), cos(.85f * uv.x));
        float shoal = smoothstep(-kCoastSurfSeaward, -6.f, d) * (1.f - smoothstep(200.f, 600.f, range));
        // The leading face rolls down in tongues. Stretch the eddies
        // offshore into filaments, then tear them apart as the sheet drains.
        float2 bend = float2(CoastNoise(uv * 2.1f), CoastNoise(CoastTurn(uv) * 2.67f)) - .5f;
        float2 flow = uv + .19f * bend;
        float coarse = CoastNoise(flow * 1.43f);
        float eddy = CoastNoise(CoastTurn(flow) * .84f + .48f * bend);
        float2 curl = float2(CoastNoise(flow * 8.1f), CoastNoise(CoastTurn(flow) * 6.8f));
        flow += .061f * (curl - .5f);
        float mid = CoastNoise(CoastTurn(flow) * 5.1f);
        float detail = lerp(CoastNoise(flow * 22.7f), .5f, smoothstep(.012f, .041f, pixel));
        float grain = lerp(CoastNoise(CoastTurn(flow) * 65.f), .5f, smoothstep(.004f, .019f, pixel));
        float lace = .28f * coarse + .31f * mid + .25f * detail + .16f * grain;
        float2 crossFlow = flow + outward * ((coarse - .5f) * .17f + runup * .62f * sin(stroke));
        float fingers = CoastNoise(crossFlow * 4.7f);
        float lumps = .37f * coarse + .26f * fingers + .21f * curl.y + .16f * detail;
        float rolling = smoothstep(.31f, .72f, .45f * eddy + .55f * lumps);
        float broken = phase - .79f * rolling + .32f + 1.42f * (.5f - lace);
        float collapse = smoothstep(-4.f, -.8f, d);
        float lip = smoothstep(.83f, .995f, cos(broken + .09f));
        float trail = smoothstep(-.25f, .99f, cos(broken + .78f));
        float rim = smoothstep(-2.7f, .9f, d + 2.f * (coarse - .5f));
        float wash = (1.f - smoothstep(.03f, .43f, abs(column))) * rim;
        float contact = 1.f - smoothstep(.008f, .09f, abs(column) + .052f * (detail - .5f));
        contact = max(contact * rim, edge * (1.f - smoothstep(.05f, .24f, abs(column))));
        // Farther out, white water starts only where the wave height
        // approaches the local breaking depth.
        float height = (.41f + .40f * wind * wind) * front.strength;
        float depth = max(.01f, column - (p.y - g.model.seaLevel));
        float breaking = smoothstep(.24f, .82f, 2.f * height / depth);
        float breaker = group * (1.f - collapse) * smoothstep(-23.f, -8.f, d) * breaking;
        float crestFoam = breaker * (lip * (.59f + .67f * rolling) + .78f * trail * rolling);
        float froth = smoothstep(.33f, .71f, lace + .14f * lip);
        float cells = .12f;
        if (pixel < .042f && d > -18.f && (lip + trail + rim) > .01f)
        {
            // Nested sizes in isolated pockets. Rotate the small bubbles
            // with the current and let their walls dissolve into the froth.
            float2 warped = CoastTurn(flow) * float2(11.f, 15.f) + 1.17f * float2(mid, coarse);
            warped += .39f * float2(detail, curl.x);
            float walls = FoamWalls(warped, 13.f * pixel);
            float pinholes = FoamWalls(flow * 39.f + .42f * curl, 39.f * pixel);
            float flecks = smoothstep(.29f, .63f, .66f * detail + .34f * grain);
            cells = lerp(walls * (.16f + .93f * flecks) + pinholes * .82f, cells, smoothstep(.008f, .042f, pixel));
        }
        // Channels of dark water with ragged, thickened white borders.
        // Widen the solid core on steep faces but leave gaps between spills.
        float pore = .45f * mid + .25f * fingers + .19f * detail + .11f * grain;
        float strands = 1.f - smoothstep(.017f, .091f, abs(pore - .51f));
        float fragments = saturate(.67f * strands + 1.14f * cells + .20f * froth);
        float frothCore = smoothstep(.09f, .95f, crestFoam + .45f * (lace - .5f));
        float sheet = smoothstep(.42f, .69f, pore + .20f * contact + .11f * (eddy - .5f));
        float receding = wash * (.14f + .63f * group) + .49f * contact;
        float residue = receding * (.041f + .50f * sheet + .97f * fragments);
        float density = frothCore * (.30f + .28f * froth + .39f * cells) +
                        fragments * (.55f * crestFoam + .31f * breaker * trail) + residue;
        // The spray has finite optical thickness even where folds overlap.
        // Transmitted light still carries the dark creases through the lip.
        float bubbles = .46f * detail + .32f * grain + .22f * curl.x;
        float extinction = density * (.46f + 1.29f * bubbles) * (.58f + .82f * lumps);
        extinction *= .84f + .32f * (curl.y - .5f) + .31f * (detail - .5f);
        foam = shoal * (1.f - exp2(-1.88f * extinction));
        // The foamy lip has small rounded folds lit on one side, with
        // pockets of blue sky light where the next fold occludes the sun.
        foamLight = .88f;
        if (foam > .001f && pixel < .072f)
        {
            float2 relief = FrothGradient(flow * 14.7f) * .56f + (curl - .5f) * .72f;
            relief += FrothGradient(flow * 38.f) * .43f * (1.f - smoothstep(.009f, .027f, pixel));
            float3 fold = normalize(normal + float3(relief.x, 0.f, relief.y));
            float lighting = g.mirror > 1u ? saturate(dot(fold, CoastSun())) : .6f;
            float scatter = .55f + .68f * lighting + .46f * (detail - .5f) + .63f * (grain - .5f);
            foamLight = lerp(clamp(scatter, .38f, 1.37f), .88f, smoothstep(.018f, .072f, pixel));
        }
        // The bubble cloud extends down the face and outlasts the surface lip.
        // Leave the last centimetres of swash transparent to the refracted bed.
        float plume = smoothstep(-.74f, .93f, cos(phase - .61f + .52f * (eddy - .5f)));
        aeration = shoal * group * smoothstep(.06f, .66f, column) *
                   (.16f + .69f * crest) * (.31f + .69f * plume) * (.43f + .88f * lace);
    }
    if (openSea * exposed > 0.f && range < 135.f)
    {
        float plume;
        float cap = CoastWhitecaps(g.model, p, normal, t, wind, pixel, range, plume);
        aeration += openSea * exposed * plume;
        float facing = g.mirror > 1u ? saturate(dot(normal, CoastSun())) : .6f;
        foamLight = lerp(foamLight, .55f + .49f * facing, openSea);
        foam += (1.f - saturate(foam)) * cap * openSea * exposed;
    }
    color = CoastWaveLight(color, p, view, normal, range, wind, sunlight, exposed, crest * openSea);
    // Entrained bubbles return light through a column of shelf water.
    // Approximate its two-way absorption using the water medium, before
    // mixing the nearly neutral surface foam. Keep grazing highlights.
    if (aeration > 0.f)
    {
        float3 path = exp(-float3(.323f, .057f, .053f) * lerp(6.5f, 3.7f, saturate(aeration)));
        path *= lerp(float3(.86f, .78f, 1.f), 1.f, saturate(2.f * aeration));
        float3 irradiance = g.ambient * float3(.74f, .91f, 1.f) + sunlight * float3(1.f, .98f, .90f);
        path *= lerp(1.f, float3(.76f, .88f, .98f), openSea);
        float volume = saturate(aeration) * smoothstep(.015f, .19f, slant);
        color = lerp(color, irradiance * path * .40f, .43f * volume);
    }
    // Match froth to the incident daylight. White water in shade receives
    // mostly sky light. The squall pass below then attenuates the whole coast.
    float coverage = saturate(foam);
    float3 white = g.ambient * float3(.80f, .90f, 1.00f) + sunlight * float3(.90f, .89f, .85f);
    return lerp(color, white * foamLight, coverage);
}

// Filter only current mirror samples at the same depth. A second wave
// can be visible one pixel behind a crest, especially at the waterline.
float3 MirrorSurf(Texture2D<float4> sea, Texture2D<float> depth, int2 at, int2 last, float2 offset,
                  float3 color, float3 ray, float range, float z, bool waterHit)
{
    // Reconstruct on the display pixel, without feeding nearest-
    // neighbour mirror rays back into the filtered distant sea.
    float3 wx = CoastWeights(offset.x);
    float3 wy = CoastWeights(offset.y);
    float3 average = 0.f;
    float weight = 0.f;
    float depthSum = 0.f;
    float3 dwx = float3(offset.x - .5f, -2.f * offset.x, offset.x + .5f);
    float3 dwy = float3(offset.y - .5f, -2.f * offset.y, offset.y + .5f);
    float2 depthDerivative = 0.f;
    float2 weightDerivative = 0.f;
    float mask = 0.f;
    float edge = 0.f;
    float threshold = waterHit ? (.05f * z + .04f) : (.009f * z + .035f);
    [unroll]
    for (int i = 0; i < 9; ++i)
    {
        int2 step = int2(i % 3, i / 3) - 1;
        int2 tap = clamp(at + step, int2(0, 0), last);
        float4 hit = sea[tap];
        float next = depth[tap];
        float spatial = wx[i % 3] * wy[i / 3];
        if (hit.a == 0.f && isfinite(next))
            edge += spatial * saturate(1.f - abs(next - z) / (.035f + .009f * z));
        float confidence = hit.a > 0.f && isfinite(next) ? saturate(1.f - abs(next - z) / threshold) : 0.f;
        float w = spatial * confidence;
        float3 rgb = hit.rgb / max(hit.a, .01f);
        average += w * rgb;
        float2 tent = saturate(1.f - abs(float2(step) - offset));
        mask += hit.a > 0.f ? tent.x * tent.y : 0.f;
        float2 dw = confidence * float2(dwx[i % 3] * wy[i / 3], wx[i % 3] * dwy[i / 3]);
        depthDerivative += confidence > 0.f ? dw * (next - z) : 0.f;
        weightDerivative += dw;
        weight += w;
        depthSum += w > 0.f ? next * w : 0.f;
    }
    if (weight <= .001f || z <= 0.f)
        return color;

    // MirrorSea already reconstructed the radiance. Only estimate pure
    // water for evaluating the surf correction at a mixed silhouette.
    float coverage = saturate(mask);
    float3 water = lerp(average / weight, color, smoothstep(.64f, 1.f, coverage));
    float3 incident = water;

    // Depth is measured along camera forward. Reconstruct tangents using
    // the input projection, and reject silhouettes without solid support.
    uint rw, rh;
    depth.GetDimensions(rw, rh);
    float texel = 2.f * z * g.forward.w / float(rh);
    float3 dir = ray * (range / z);
    // Differentiate the same normalized depth spline as the position.
    // Subtract the central depth before summing to retain distant slopes.
    float surfaceDepth = depthSum / weight;
    float2 gradient = (depthDerivative - (surfaceDepth - z) * weightDerivative) / weight;
    float3 tx = texel * g.right.xyz + gradient.x * dir;
    float3 ty = -texel * g.up.xyz + gradient.y * dir;
    float3 n = cross(tx, ty);
    n *= (n.y < 0.f ? -1.f : 1.f) * rsqrt(max(dot(n, n), 1e-18f));
    float reliability = smoothstep(.52f, .96f, weight) * smoothstep(.36f, .73f, n.y);
    // At a grazing angle even adjacent depths can lie on different
    // crests. Stop using their slope before it can sparkle at the horizon.
    reliability *= smoothstep(.035f, .15f, abs(ray.y));
    n = normalize(lerp(float3(0.f, 1.f, 0.f), n, reliability));
    float3 p = g.eyeTime.xyz + ray * (range * surfaceDepth / max(.001f, z));
    // Apply only the change due to surf. Compositing the whole water
    // colour again would turn a fractional shoreline back into a step.
    float3 wash = Surf(water, p, range, g.eyeTime.w, g.air.z, saturate(4.f * edge), n, ray);
    color = max(0.f, color + coverage * (wash - incident));
    // Oblique white flashes at sea pick up a narrow path of light
    // below the strike. The mirror history remains untouched.
    if (g.storm.z > .01f && range > 8.f && g.model.strikeSpanX > 0.f && g.model.strikeSpanZ > 0.f)
    {
        float2 j = CoastCorners(float2(g.storm.w, 96.f)).xy;
        float2 strike = float2(g.model.strikeX + g.model.strikeSpanX * j.x,
                               g.model.strikeZ + g.model.strikeSpanZ * j.y);
        float2 direction = strike - g.eyeTime.xz;
        direction *= rsqrt(max(.001f, dot(direction, direction)));
        float spread = dot(ray.xz, float2(-direction.y, direction.x));
        float glint = exp2(-420.f * spread * spread) * saturate(dot(ray.xz, direction));
        float2 wavePosition = p.xz - float2(g.model.waveOriginX, g.model.waveOriginZ);
        float breaks = CoastNoise(wavePosition * float2(.85f, .22f) + g.eyeTime.w * .33f);
        color += float3(.24f, .32f, .52f) * glint * g.storm.z * coverage *
                 smoothstep(8.f, 46.f, range) * smoothstep(.32f, .87f, breaks);
    }
    return color;
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.width || id.y >= g.height)
        return;
    float2 size = float2(g.width, g.height);
    float2 uv = (float2(id.xy) + .5f) / size;
    Texture2D<float> depth = ResourceDescriptorHeap[g.depth];
    uint renderWidth, renderHeight;
    depth.GetDimensions(renderWidth, renderHeight);
    int2 last = int2(renderWidth, renderHeight) - 1;
    float2 pixel = uv * float2(renderWidth, renderHeight) - float2(g.right.w, g.up.w);
    int2 at = clamp(int2(floor(pixel)), int2(0, 0), last);
    float z = depth[at];
    float2 ndc = float2(2.f * uv.x - 1.f, 1.f - 2.f * uv.y);
    float3 ray = normalize(g.forward.xyz + (g.right.xyz * (ndc.x * size.x / size.y) + g.up.xyz * ndc.y) * g.forward.w);
    float range = z > 0.f ? min(z / max(.001f, dot(ray, g.forward.xyz)), 65000.f) : 65000.f;
    float3 eye = g.eyeTime.xyz;
    float3 p = eye + ray * range;
    RWTexture2D<float4> output = ResourceDescriptorHeap[g.output];
    float4 pixelColor = output[id.xy];
    bool waterHit = false;
    if (g.layer != 0xffffffffu)
    {
        Texture2D<float4> sea = ResourceDescriptorHeap[g.layer];
        // Rough water carries its mask in the negative diffuse guide alpha: -1 less its foam (-2.75: other water, shown
        // as a mirror image).
        waterHit = g.mirror != 0u ? sea[at].a > 0.f : sea[at].a < 0.f && sea[at].a > -2.5f;
        if (waterHit && range >= 600.f)
        {
            // Continue the unresolved sky lobe to the horizon. Reverting
            // to a pure mirror at the end of the near field leaves a stripe.
            float sun = g.direct * (1.f - .65f * smoothstep(.33f, .98f, g.air.x));
            pixelColor.rgb = CoastWaveLight(pixelColor.rgb, p, ray, float3(0.f, 1.f, 0.f), range,
                                             g.air.z, sun, CoastOffshore(g.model, p.x, p.z, g.air.z), 0.f);
        }
        else if (waterHit && g.mirror == 0u)
            pixelColor.rgb = Surf(pixelColor.rgb, p, range, g.eyeTime.w, g.air.z, 0.f, float3(0.f, 1.f, 0.f), ray);
        else
        {
            bool strand = false;
            if (!waterHit && range < 75.f)
                pixelColor.rgb = WetSand(pixelColor.rgb, p, ray, g.eyeTime.w, g.air.z, strand);
            [branch]
            if (waterHit || (strand && g.mirror != 0u))
            {
                float2 offset = clamp(pixel - (float2(at) + .5f), -.5f, .5f);
                pixelColor.rgb = MirrorSurf(sea, depth, at, last, offset, pixelColor.rgb, ray, range, z, waterHit);
            }
        }
        pixelColor.rgb = CoastHorizon(pixelColor.rgb, ray, range, sea, at, last, waterHit);
    }
    pixelColor.rgb = CoastSpray(pixelColor.rgb, eye, ray, range, g.eyeTime.w, g.air.z);
    pixelColor.rgb = CoastalWeather(pixelColor.rgb, eye, ray, range, g.eyeTime.w, g.air, g.storm, waterHit);
    output[id.xy] = pixelColor;
}
