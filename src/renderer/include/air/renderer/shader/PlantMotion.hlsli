// How a clustered plant that sways (kInstanceSways, renderer::PlantSway) stands in the wind and gives way to what walks
// through it (docs/architecture.md §8.31): the motion alone, which the CPU's tests compile as well. PlantSway.hlsli
// feeds it with the frame's wind. Where a point goes depends on where it rests and on its plant's foot and height
// alone: a plant's meshes, clusters and levels of detail stay together.
#ifndef AIR_PT_PLANT_MOTION_HLSLI
#define AIR_PT_PLANT_MOTION_HLSLI

#include "air/renderer/shader/PlantSwayShared.h"

struct PlantStand
{
    float3 foot;  // world
    float height; // metres
    float give;   // metres its top yields per metre of its height and m/s of wind
    float phase;  // 0 - 1, its own
    float tree;   // 1: a stem with branches and leaves that move on it; 0: a patch of stems, which can be trodden down
};

// A beam held at its foot under an even load: how far it bends at `x` of its height, 1 at its top.
AIR_INLINE float PlantCurve(float x)
{
    return x * x * (6.0f + x * (x - 4.0f)) * (1.0f / 3.0f);
}

// A sine of `cycles` (whole) turns in kGrassTimeWrap, `phase` turns on.
AIR_INLINE float PlantSine(float cycles, float time, float phase)
{
    return sin(6.2831853f * (frac(cycles * time * (1.0f / kGrassTimeWrap)) + phase));
}

// How far from where it rests the wind (m/s along x and z; no more of it than windMost, which PlantReach counts on) and
// what pressed the plants to `pressed` (0 - 1 long) hold the point at `time`, metres.
AIR_INLINE float3 PlantOffset(PlantStand s, float3 rest, float2 wind, float2 pressed, float time, float windMost)
{
    float3 p = rest - s.foot;
    float h = max(p.y, 0.0f);
    float x = min(h / s.height, 1.2f);
    float speed = length(wind);
    float2 along = speed > 1e-4f ? wind / speed : float2(1.0f, 0.0f);
    speed = min(speed, windMost);

    // The stem swings about where the wind holds it, a tall one slowly; a patch's stems each a little out of step.
    float cycles = floor(kGrassTimeWrap * clamp(1.3f * pow(s.height, -0.6f), 0.15f, 2.2f));
    float beat = sin(4.1f * p.x + 1.7f * p.z) + sin(5.3f * p.z - 2.3f * p.x);
    float phase = s.phase + 0.25f * beat * (1.0f - s.tree);
    float push = speed * s.give * s.height * PlantCurve(x);
    float with = push * (1.0f + 0.35f * PlantSine(cycles, time, phase));
    float across = push * 0.25f * PlantSine(floor(0.8f * cycles), time, 3.0f * phase);
    float2 lean = float2(along.x * with - along.y * across, along.y * with + along.x * across);
    float reach = length(lean);
    lean = lean * (reach > 0.9f * h ? 0.9f * h / reach : 1.0f);
    float drop = (lean.x * lean.x + lean.y * lean.y) / max(2.0f * h, 1e-3f); // about as long as before
    float3 offset = float3(lean.x, -drop, lean.y);

    // A tree's branches, each at its own pace, the more the further from the stem; and leaves flutter.
    float outer = saturate(length(float2(p.x, p.z)) / (0.12f * s.height)) * saturate(h);
    float branches = 0.014f * speed * s.tree * outer;
    float sideways =
        0.5f * branches * PlantSine(35.0f, time, dot(p, float3(0.23f, 0.11f, -0.17f)) + 5.0f * s.phase);
    float up = 0.8f * branches * PlantSine(45.0f, time, dot(p, float3(-0.19f, 0.13f, 0.26f)) + 7.0f * s.phase);
    offset = offset + float3(along.x * sideways, up, along.y * sideways);
    float flutter = 0.0035f * speed * lerp(x, outer, s.tree);
    float turn = dot(p, float3(3.1f, 1.7f, -2.3f));
    offset = offset + float3(PlantSine(141.0f, time, turn), PlantSine(167.0f, time, 0.4f + 1.3f * turn),
                             PlantSine(197.0f, time, 0.3f - 0.8f * turn)) *
                          flutter;

    // What walked over low plants laid their stems down.
    float down = length(pressed);
    float flat = saturate(down) * (1.0f - s.tree);
    if (flat > 0.0f)
    {
        float over = 1.4f * flat;
        float3 laid = float3(pressed.x / down * sin(over), cos(over) - 1.0f, pressed.y / down * sin(over)) * h;
        offset = lerp(offset, laid, flat);
    }
    return offset;
}

// The farthest any of the plant's points up to `top` metres above its foot goes (PlantOffset's terms at their largest).
AIR_INLINE float PlantReach(PlantStand s, float top, float windMost, bool trodden)
{
    float h = max(top, 0.0f);
    float push = windMost * s.give * s.height * PlantCurve(min(h / s.height, 1.2f));
    float reach = min(1.54f * push, h) + (0.0133f * s.tree + 0.0073f) * windMost;
    return trodden ? max(reach, 1.3f * h * (1.0f - s.tree)) : reach;
}

#endif
