// Probe GI: the pixels' short-range occlusion (GiOcclusion.hlsli, kGiOcclusion): per 2 x 2 pixels one slice a frame
// of the hemisphere of their top left one, around the normal of the surface the depth buffer shows (a normal map's
// would count the surface's own plane as an occluder). The slices' directions and their samples' offsets come from
// a 4 x 4 pattern, turned every frame, and a texel's visibility is its slices' over frames: this frame's blended into
// what the texel kept (kOcclusionBlend; the texel the pixel was in last frame, where it held this surface, else the
// four around it there). A pixel takes the four texels around it when its light is composed (FilteredVisibility).
// One slice a frame alone, left to what filters the frame over time (dlss, taa), was a visibility of 0 or 1 by the
// frame: the diffuse light they average, but not the specular light that takes the pixels' irradiance (ssr's
// fallback) on the gold thread of sponza's banners (a still camera through dlss, `aircli flicker`, the pixels
// that change from frame to frame or slowly: 1400 of a banner's, 49 with the texels' visibility kept over frames,
// none without the occlusion; the image's 2683 -> 1596).
//   GiConstants: input0 view depth, input1 normal + roughness, input2 motion vectors, input3 last frame's output
//   (Texture2D<float4>, kInvalidIndex: none), output (RWTexture2D<float4>, a texel per 2 x 2 pixels: r the
//   visibility, 1: nothing near; g the view depth it was taken at, -1: the sky; b the frames in a row the texel has
//   kept a surface its sample no longer shows).

#include "GiOcclusion.hlsli"

[[vk::push_constant]] ConstantBuffer<GiConstants> g : register(b0);

// Bayer's 4 x 4 order: neighbouring texels take directions far apart.
static const uint kPattern[16] = {0u, 8u, 2u, 10u, 12u, 4u, 14u, 6u, 3u, 11u, 1u, 9u, 15u, 7u, 13u, 5u};
// The weight of a frame's slice in a texel's visibility: the 16 directions pass in 16 frames.
static const float kOcclusionBlend = 0.125f;
// Frames in a row a still texel keeps the surface it held while its sample shows another (the jitter's cycle).
static const float kHeldFrames = 32.0f;

// This frame's slices of the group's 8 x 8 texels (-1: none) and their view depths: a texel with no history of its
// surface takes those of the 3 x 3 around it on its surface (each another direction of the pattern).
groupshared float gSlices[64];
groupshared float gDepths[64];

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID, uint3 local : SV_GroupThreadID)
{
    GiFrame f = LoadFrame(g.frameData, g.frameOffset);
    // Every thread reaches the group's barrier below: those past the image only share nothing.
    bool valid = all(id.xy < OcclusionSize(f));
    uint2 pixel = min(id.xy * 2u, uint2(f.width, f.height) - 1u);
    Texture2D<float> depth = ResourceDescriptorHeap[g.input0];
    Texture2D<float4> normalRoughness = ResourceDescriptorHeap[g.input1];
    Texture2D<float2> motion = ResourceDescriptorHeap[g.input2];
    RWTexture2D<float4> output = ResourceDescriptorHeap[g.output];
    uint cell = (id.x & 3u) + (id.y & 3u) * 4u;
    // Every frame a texel takes the next of the 16 directions (7 steps on: each in 16 frames, far from the last),
    // turned within its sixteenth (the golden ratio's sequence). With the directions fixed to the texels, each pixel
    // kept the four of its own for good, and the pattern showed along every corner (cornell_box's walls dotted).
    float turn = frac(float(f.frameIndex & 63u) * 0.618034f);
    float phi = kPi * (float((kPattern[cell] + f.frameIndex * 7u) & 15u) + turn) / 16.0f;
    float offset = frac((float(kPattern[15u - cell]) + 0.5f) / 16.0f + float(f.frameIndex & 63u) * 0.754878f);
    float2 direction = float2(cos(phi), sin(phi));
    // The pixel's reads, all before the first is back (GiOcclusion.hlsli's LoadSlice): its depth, normal and
    // motion, its four neighbours' depths (the surface's normal), the slice's.
    int2 at = int2(pixel);
    float z = depth.Load(int3(at, 0));
    float3 shading = normalRoughness.Load(int3(at, 0)).xyz;
    float2 moved = motion.Load(int3(at, 0));
    float4 neighbours = NeighbourDepths(f, depth, at);
    SliceSamples samples = LoadSlice(f, depth, at, direction, offset);
    bool history = (f.flags & kGiHistory) != 0u && g.input3 != kInvalidIndex;
    // The texel the pixel was in last frame: by its motion alone (the texels keep their places under the frame's
    // jitter: a still camera's texel takes its own, not a blend of those around, which would spread the visibility
    // a texel further every frame).
    float2 previous = float2(pixel) + moved;
    int2 texel = int2(floor(previous * 0.5f + 0.5f));
    bool inside = all(texel >= 0) && all(texel < int2(OcclusionSize(f)));
    float4 keptTexel = float4(1.0f, -1.0f, 0.0f, 0.0f);
    if (history && inside)
    {
        Texture2D<float4> pastTexels = ResourceDescriptorHeap[g.input3];
        keptTexel = pastTexels.Load(int3(texel, 0));
    }
    // A still texel that held another surface last frame keeps it, and its visibility, this frame's slice left
    // out: at an edge the frame's jitter moves the texel's sample from one surface to the other and back, and the
    // pixels of the surface it left found no texel of theirs on those phases (GiTemporal.hlsl keeps the texels'
    // light so). For kHeldFrames frames in a row at most: then the surface has gone, and the texel takes the new.
    // Under a camera that stands still only: one that moves slowly left the surfaces it uncovers with the
    // visibility of what stood before them for those frames (sponza, a camera moving 1 cm a frame against a still
    // one at its place: the irradiance's error over 8 x 8 blocks 0.22 -> 0.25).
    bool still = dot(moved, moved) < 0.25f && all(f.camera.position.xyz == f.previousCamera.position.xyz) &&
                 all(f.camera.forward.xyz == f.previousCamera.forward.xyz);
    bool sky = !(z < kOcclusionSkyDepth) || z <= 0.0f;
    float2 screen = float2(f.width, f.height);
    float3 p = ViewPosition(f, float2(pixel), sky ? 1.0f : z);
    float expected = sky ? -1.0f : CameraProject(f.previousCamera, f.camera.position.xyz + WorldDirection(f, p), screen).z;
    bool same = !sky && keptTexel.y > 0.0f &&
                abs(keptTexel.y - expected) <= 0.02f * expected + 4.0f * PixelFootprint(f, expected);
    bool held = history && inside && still && keptTexel.y > 0.0f && !same && keptTexel.z < kHeldFrames;
    bool sliced = valid && !held && !sky;
    float visible = 1.0f;
    float sliceVisible = -1.0f;
    bool blended = false;
    if (sliced)
    {
        float3 towards = normalize(-p);
        float3 n = ViewSurfaceNormal(f, float2(pixel), p, z, neighbours,
                                     dot(shading, shading) > 0.0f ? ViewDirection(f, normalize(shading)) : towards);
        SliceVisibility slice = OcclusionSlice(f, samples, p, n, direction);
        sliceVisible = slice.weight > 0.0f ? slice.visible : 1.0f;
        visible = sliceVisible;
        if (history && inside && expected > 0.0f)
        {
            float weight = 1.0f;
            float past = keptTexel.x;
            if (!same)
            {
                // The texel held another surface: the four around the pixel's place that hold this one.
                Texture2D<float2> around = ResourceDescriptorHeap[g.input3];
                uint2 place = uint2(clamp(previous + 0.5f, float2(0.0f, 0.0f), screen - 1.0f));
                past = FilteredVisibility(f, LoadVisibility(f, around, place), expected, weight);
                // Only texels of this surface count: the filter's stand-in where none is (the others') does not.
                weight = weight > 0.05f ? weight : 0.0f;
            }
            if (weight > 0.0f)
            {
                visible = lerp(past, visible, kOcclusionBlend);
                blended = true;
            }
        }
    }
    uint slot = local.x + local.y * 8u;
    gSlices[slot] = sliced ? sliceVisible : -1.0f;
    gDepths[slot] = z;
    GroupMemoryBarrierWithGroupSync();
    if (!valid)
    {
        return;
    }
    if (held)
    {
        output[id.xy] = float4(keptTexel.xy, keptTexel.z + 1.0f, 0.0f);
        return;
    }
    if (sky)
    {
        output[id.xy] = float4(1.0f, -1.0f, 0.0f, 0.0f);
        return;
    }
    if (!blended)
    {
        // No history of this surface: this frame's slices of the 3 x 3 texels around on it, one direction each. Its
        // own slice alone, one direction of 16, was as often dark as not, and where texels start over every frame
        // (leaves, what comes into view as the camera moves) the light went dark and back by the frame (sponza's
        // potted plant moving sideways 1.2 cm a frame, the irradiance view: 16 x 16 blocks that changed by more than
        // a level over 8 frames 143 -> 129, pixels that jumped by 16 levels three times or more 3175 -> 2967;
        // GiOcclusionFilter.hlsl does the rest). (Starting it from nothing hidden
        // instead, the slices taken in at kOcclusionBlend, faded the occlusion in over some 16 frames wherever
        // something came into view: a moving camera's 16 x 16 blocks that changed by more than a level over 8 frames
        // 12 -> 26.)
        float tolerance = 0.02f * z + 4.0f * PixelFootprint(f, z);
        float sum = 0.0f;
        float count = 0.0f;
        for (int y = -1; y <= 1; ++y)
        {
            for (int x = -1; x <= 1; ++x)
            {
                int2 q = int2(local.xy) + int2(x, y);
                if (any(q < 0) || any(q > 7))
                {
                    continue;
                }
                uint k = uint(q.x) + uint(q.y) * 8u;
                float s = gSlices[k];
                if (s >= 0.0f && abs(gDepths[k] - z) <= tolerance)
                {
                    sum += s;
                    count += 1.0f;
                }
            }
        }
        visible = count > 0.0f ? sum / count : visible;
    }
    output[id.xy] = float4(visible, z, 0.0f, 0.0f);
}
