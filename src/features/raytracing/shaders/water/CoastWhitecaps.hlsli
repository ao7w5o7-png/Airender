#include "air/renderer/shader/CoastParameters.h"
#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::hlsl
{
using coast::CoastParameters;
#endif

// CoastNoise and CoastTurn are supplied by the weather shader or CPU test.
// Advect the material more slowly than the waves. The surface sheet and
// the submerged plume share a source, but the plume survives the thin lip.
AIR_INLINE float CoastWhitecaps(CoastParameters model, float3 p, float3 n, float t, float wind, float pixel,
                                float range, AIR_OUT(float) entrained)
{
    entrained = 0.f;
    float height = (p.y - model.seaLevel) / (.21f + .16f * wind + .47f * wind * wind);
    if (height < -.37f || range >= 135.f)
        return 0.f;

    // The two strongest short trains in CoastHeightFiltered. At an
    // interference crest the weighted cosine passes through zero. Use
    // this signed phase to separate a narrow moving lip from its wake.
    float2 position = float2(p.x - model.waveOriginX, p.z - model.waveOriginZ);
    float2 phase = float2(dot(position, float2(-.69f, .32f)), dot(position, float2(-.49f, -.75f)))
                 - t * float2(2.73f, 2.96f);
    float2 rise, fall;
    sincos(phase, rise, fall);
    float2 weight = float2(.64f, .36f);
    float ridge = dot(weight, rise);
    float face = dot(weight, fall);
    float2 axis = float2(-.907f, .421f);
    float tilt = smoothstep(-.12f, .23f, dot(float2(n.x, n.z), axis));
    float breeze = smoothstep(.075f, .29f, wind);
    float storm = smoothstep(.27f, .92f, wind);
    float crest = smoothstep(.06f - .12f * storm, 1.04f, height);
    float breaking = crest * smoothstep(.21f, .97f, ridge + .10f * tilt + .13f * crest);
    // Phase decreases with time. The positive shift samples the ridge
    // about half a second earlier, after the active front has moved on.
    float wake = smoothstep(-.36f, .62f, height) * smoothstep(.18f, .89f, .23f * ridge + .97f * face);
    if (breaking + wake < .003f)
        return 0.f;

    float swell = dot(position, float2(-.135f, .061f)) - 1.205f * t;
    float2 uv = float2(dot(position, axis), dot(position, float2(-axis.y, axis.x)));
    uv.x -= .34f * t + .15f * cos(swell);
    float2 curl = float2(CoastNoise(uv * .94f), CoastNoise(CoastTurn(uv) * 1.28f)) - .5f;
    float2 flow = uv + curl * .36f;
    float patch = CoastNoise(flow * float2(1.56f, .46f));
    float streak = CoastNoise(flow * float2(.74f, 3.14f));
    float fade = 1.f - smoothstep(28.f, 135.f, range);
    float strength = .075f + .91f * breeze + .39f * storm;

    // The broadest, low-contrast part is below the surface. Return it
    // separately so absorption and sky lighting can colour the bubbles.
    float plume = breaking * (.16f + .32f * patch) + wake * (.08f + .37f * streak);
    entrained = saturate(plume * strength * fade * .61f);

    // Front-facing spills break along the ridge. The thinning remnants
    // behind them stretch downwind. Perturb both with the same curl.
    float bend = .31f * curl.x + .19f * (streak - .5f);
    float lip = 1.f - smoothstep(.04f, .59f + .13f * storm, abs(face + .08f + bend));
    float source = breaking * lip * smoothstep(.21f - .09f * storm, .81f, patch + .05f * tilt);
    float trail = wake * smoothstep(.34f - .10f * storm, .87f, streak + .20f * curl.y);
    if (source + trail < .003f)
        return 0.f;

    // Filter each octave before it becomes smaller than the footprint.
    // Rip the sheet into filaments, preserving transparent lanes between
    // them. The finest visible bubbles thicken only fragments of a strand.
    float resolved = 1.f - smoothstep(.033f, .14f, pixel);
    float ribbon = (CoastNoise(flow * float2(6.8f, 2.9f)) - .5f) * resolved;
    float pulled = (CoastNoise(CoastTurn(flow * float2(2.8f, 8.1f))) - .5f) * resolved;
    float detail = 0.f;
    float cells = 0.f;
    if (pixel < .048f)
    {
        float2 filaments = uv + .18f * curl + .047f * float2(pulled, ribbon);
        detail = (CoastNoise(filaments * float2(19.f, 13.f)) - .5f) * (1.f - smoothstep(.012f, .048f, pixel));
        if (pixel < .026f)
        {
            // Detached bubbles and holes within the filaments. A second
            // orientation breaks up the edges without a visible cell grid.
            float2 eddy = CoastTurn(uv + .13f * curl) + float2(detail, ribbon) * .018f;
            float flecks = CoastNoise(eddy * float2(39.f, 51.f));
            float pores = CoastNoise(CoastTurn(eddy) * 74.f + .29f * float2(flecks, pulled));
            float inner = 1.f - smoothstep(.003f, .014f, pixel);
            cells = smoothstep(.54f, .86f, flecks) * (1.f - smoothstep(.005f, .022f, pixel));
            detail += (.51f * (flecks - .5f) + .81f * (pores - .5f) * inner)
                    * (1.f - smoothstep(.006f, .026f, pixel));
        }
    }
    float film = lerp(pulled, ribbon, lip) + .52f * detail;
    float threads = 1.f - smoothstep(.012f, .118f, abs(film + .12f * curl.x));
    float fragments = smoothstep(-.09f, .32f, film - .54f * pulled + .47f * detail);
    float web = threads * (.24f + .76f * fragments) + .79f * cells;
    float folds = smoothstep(.08f, .40f, ribbon + .39f * detail);
    float white = source * (.064f + .54f * folds + .73f * web);
    float residual = trail * (.017f + .17f * fragments + .55f * web);
    float cover = lerp(.10f * source + .039f * trail, max(0.f, white + residual), resolved);
    return fade * (1.f - exp2(-1.57f * strength * cover));
}

#ifdef __cplusplus
} // namespace air::hlsl
#endif
