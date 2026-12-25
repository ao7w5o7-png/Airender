// Probe GI, the voxels from what the camera sees (Observe.hlsli): the bricks of a cascade this frame's observation
// passes over (ObserveUpdate, ObserveSurface: one group per listed brick). A voxel no view holds keeps its state,
// its slot and its distance: the observation changes nothing there but whether a view shows its surface this frame,
// which only ObserveSurface reads, for the same bricks. So the bricks of a cascade built anew or moved into, those
// around the camera and those a view may show are listed, and only theirs: in a view's frustum and not wholly
// behind what it shows there (its tiles' farthest depth, ObserveTiles.hlsl): a voxel far behind the surface a view
// shows only learns that it is hidden, which changes nothing it holds (fog and hidden alike stop rays; its check
// point still holds). The camera's frustum and a cube face hold a third of a cascade or less; the view towards the
// sun, which spans the finer cascades whole, hides most of them under the roofs and the ground. Listed bricks'
// occupancy starts over (ObserveSurface sets it again), the others keep theirs. One thread per brick; the first also
// resets the counters, as the observation starts.

#include "Observe.hlsli"

// Whether a box may hold points a view shows (Observe.hlsli OnScreen): it is not wholly outside one of the planes of
// the view's frustum (the near one and the four sides).
bool BoxInView(ObserveView view, float3 lo, float3 hi)
{
    GiCamera camera = view.camera;
    float tx = camera.position.w * camera.forward.w; // tan(horizontal fov / 2)
    float ty = camera.position.w;
    float3 forward = camera.forward.xyz;
    float3 normals[5] = {forward, forward * tx - camera.right.xyz, forward * tx + camera.right.xyz,
                         forward * ty - camera.up.xyz, forward * ty + camera.up.xyz};
    for (uint k = 0u; k < 5u; ++k)
    {
        float3 n = normals[k];
        float3 farthest = select(n > 0.0f, hi, lo); // the box's corner farthest along n
        if (dot(farthest - camera.position.xyz, n) < (k == 0u ? kNearDepth : 0.0f))
        {
            return false;
        }
    }
    return true;
}

// Whether a box in a view's frustum may hold a point not far behind what the view shows: its nearest view depth
// within `margin` of the farthest of the tiles it covers, or too near or too large to tell.
bool BoxShown(ObserveView view, float3 lo, float3 hi, float margin)
{
    if (view.depthTiles == kInvalidIndex)
    {
        return true;
    }
    float2 low = float2(1e30f, 1e30f);
    float2 high = float2(-1e30f, -1e30f);
    float nearest = 1e30f;
    for (uint k = 0u; k < 8u; ++k)
    {
        float3 corner = select(uint3(k & 1u, (k >> 1) & 1u, k >> 2) != 0u, hi, lo);
        float3 s = ViewProject(view, corner);
        if (s.z <= kNearDepth)
        {
            return true; // its projection spans the view's edge
        }
        low = min(low, s.xy);
        high = max(high, s.xy);
        nearest = min(nearest, s.z);
    }
    uint tile = view.depthTile;
    int2 last = int2((uint2(view.width, view.height) + tile - 1u) / tile) - 1;
    // A pixel wider each way: the samples sit off the pixels' centres by the jitter.
    int2 first = clamp(int2(floor((low - 1.0f) / float(tile))), int2(0, 0), last);
    int2 end = clamp(int2(floor((high + 1.0f) / float(tile))), int2(0, 0), last);
    if ((end.x - first.x + 1) * (end.y - first.y + 1) > 64)
    {
        return true;
    }
    Texture2D<float> tiles = ResourceDescriptorHeap[view.depthTiles];
    float farthest = 0.0f;
    for (int y = first.y; y <= end.y; ++y)
    {
        for (int x = first.x; x <= end.x; ++x)
        {
            farthest = max(farthest, tiles.Load(int3(x, y, 0)));
        }
    }
    return nearest <= farthest + margin;
}

[numthreads(4, 4, 4)]
void Main(uint3 thread : SV_DispatchThreadID)
{
    // z: the cascade's slot in the table, kBrickResolution bricks each.
    uint slot = thread.z / kBrickResolution;
    uint3 id = uint3(thread.xy, thread.z % kBrickResolution); // the brick (storage coordinates)
    UseCascade(slot);
    GiFrame f = LoadFrame(g.frameData, g.frameOffset);
    CascadeData c = f.cascades[g.cascade];
    if (all(id == 0u))
    {
        RWByteAddressBuffer counters = ResourceDescriptorHeap[g.counters];
        counters.Store(kCounterVoxelOverflow, 0u);
        if (g.incremental == 0u)
        {
            counters.Store(kCounterVoxels, 0u);
            counters.Store(kCounterFreeHead, 0u);
            counters.Store(kCounterFreeTail, 0u);
        }
        else
        {
            // ObserveSurface may have taken the free ring's head past its tail.
            counters.Store(kCounterFreeHead, min(counters.Load(kCounterFreeHead), counters.Load(kCounterFreeTail)));
        }
    }
    if (any(id >= kBrickResolution))
    {
        return;
    }
    int3 origin = CascadeOrigin(c);
    // The brick's voxels lie side by side in the cascade too (its origin is a multiple of kCascadeSnap, 8 voxels).
    int3 first = LocalOf(id * kVoxelBrick, origin);
    int3 last = first + int(kVoxelBrick) - 1;
    float a = c.voxelSize;
    // The box of its voxels' centres, a voxel wider: a voxel beside a view's edge may have its check point in view.
    float3 lo = (float3(origin + first) + 0.5f) * a - a;
    float3 hi = (float3(origin + last) + 0.5f) * a + a;
    float3 camera = f.camera.position.xyz;
    bool listed = !Kept(first) || !Kept(last) ||
                  (all(camera > lo - kCameraClearance * a) && all(camera < hi + kCameraClearance * a));
    // Within the thickness taken as solid behind a surface, and a remembered check point's reach nearer.
    float margin = (g.thickness + kObservePointRange + 1.0f) * a;
    for (uint i = 0u; i < g.viewCount && !listed; ++i)
    {
        ObserveView view = LoadView(i);
        listed = BoxInView(view, lo, hi) && BoxShown(view, lo, hi, margin);
    }
    if (!listed)
    {
        return;
    }
    RWTexture3D<uint> occupancy = ResourceDescriptorHeap[g.occupancy];
    occupancy[id] = 0u;
    RWStructuredBuffer<uint> list = ResourceDescriptorHeap[gTable.brickList];
    RWByteAddressBuffer args = ResourceDescriptorHeap[gTable.brickArgs];
    uint count = WaveActiveCountBits(true);
    uint start = 0u;
    if (WaveIsFirstLane())
    {
        args.InterlockedAdd(0u, count, start);
    }
    list[WaveReadLaneFirst(start) + WavePrefixCountBits(true)] = (slot << 15) | id.x | (id.y << 5) | (id.z << 10);
}
