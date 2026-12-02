// Probe GI, the voxels from what the camera sees (Observe.hlsli): per voxel of the cascade, what this frame's views
// say of it merged with what it knew, its distance, fog and surface slot. One thread per voxel of the bricks
// ObserveSelect.hlsl listed (a group per brick).

#include "Observe.hlsli"

// What the view says of the voxel at `centre` (projected to `s`): its state and the nearest surface point found.
Geometry Observe(ObserveView view, float3 centre, float a, float3 s, uint seed)
{
    Geometry o = MakeGeometry(kStateFog);
    int2 pixel = PixelOf(view, s.xy);
    float depth = LoadDepth(view, pixel);
    if (!(depth > 0.0f))
    {
        return o; // nothing rendered there: no observation (the remembered state stays)
    }
    o.state = kStateObserved;
    if (depth >= kSkyDepth)
    {
        return o; // the sky: nothing along the ray
    }
    float3 camera = view.camera.position.xyz;
    float3 surface = SurfaceOnRay(view, centre, depth);
    // Voxels the centre lies in front of the surface along its ray (negative: behind it).
    float ahead = (length(surface - camera) - length(centre - camera)) / a;
    // The check point is the nearest of the surface points found: the pixel's sample, and where the view has the
    // surface's normal there, points of its tangent plane through the sample, which stands for the surface over the
    // pixel. So every voxel near a surface an auxiliary view shows (its pixels a voxel wide) gets a point of it, not
    // only those its samples fall in, and on the surface: the point at the pixel's depth on the centre's ray lay off
    // a sloped one by up to half a pixel times its slope (and the camera's view took it away again).
    float3 pixelPoint = PixelSurface(view, pixel, depth);
    float3 best = pixelPoint - centre;
    float bestDistance = length(best);
    Texture2D<float4> normals = ResourceDescriptorHeap[view.normal];
    float3 n = normals.Load(int3(pixel, 0)).xyz;
    if (dot(n, n) > 0.25f)
    {
        n = normalize(n);
        // Where the centre's ray meets the plane, within the pixel's patch of it.
        float3 ray = normalize(centre - camera);
        float cosine = dot(ray, n);
        if (abs(cosine) > 1e-3f)
        {
            float3 crossing = camera + ray * (dot(pixelPoint - camera, n) / cosine);
            float d = length(crossing - centre);
            if (length(crossing - pixelPoint) < 1.5f * ViewFootprint(view, depth) && d < bestDistance)
            {
                best = crossing - centre;
                bestDistance = d;
            }
        }
        // The foot of the perpendicular on the plane, where the view shows the surface there: the nearest point of
        // the plane (a voxel beside a wall seen at a grazing angle is near it, though far along its ray).
        float3 foot = centre - n * dot(centre - pixelPoint, n);
        float3 sf = ViewProject(view, foot);
        if (OnScreen(view, sf))
        {
            int2 footPixel = PixelOf(view, sf.xy);
            float footDepth = LoadDepth(view, footPixel);
            if (footDepth > 0.0f && footDepth < kSkyDepth)
            {
                float3 shown = PixelSurface(view, footPixel, footDepth);
                float d = length(foot - centre);
                if (length(shown - foot) < 0.5f * a + ViewFootprint(view, sf.z) && d < bestDistance)
                {
                    best = foot - centre;
                    bestDistance = d;
                }
            }
        }
    }
    // A ray through a random spot of the voxel: a surface crossing it away from the centre's ray.
    float3 spot = centre + (float3(Rand(seed), Rand(seed), Rand(seed)) - 0.5f) * a;
    float3 ss = ViewProject(view, spot);
    if (OnScreen(view, ss))
    {
        int2 spotPixel = PixelOf(view, ss.xy);
        float spotDepth = LoadDepth(view, spotPixel);
        if (spotDepth > 0.0f && spotDepth < kSkyDepth)
        {
            float3 shown = PixelSurface(view, spotPixel, spotDepth);
            float d = length(shown - centre);
            if (InCube((shown - centre) / a, 0.0f) && d < bestDistance)
            {
                best = shown - centre;
                bestDistance = d;
            }
        }
    }
    float3 offset = best / a;
    bool near = all(abs(offset) < kObservePointRange);
    bool crossed = near && InCube(offset, 0.0f);
    if (ahead < 0.0f && -ahead > g.thickness && !crossed)
    {
        return MakeGeometry(kStateOccluded); // far behind what the view shows: unknown
    }
    o.inside = ahead < 0.0f;
    o.hasPoint = near;
    o.offset = offset;
    return o;
}

// The more trusted of the remembered and the observed state, the nearer surface between equals (the observation
// on a tie: it is this frame's).
Geometry Merge(Geometry remembered, Geometry observed)
{
    uint r = Rank(remembered);
    uint o = Rank(observed);
    if (o != r)
    {
        if (o > r)
        {
            return observed;
        }
        return remembered;
    }
    if (o < 2u || PointDistance(observed) <= PointDistance(remembered))
    {
        return observed;
    }
    return remembered;
}

// A voxel of a cascade that moved, not covered before: empty where the next coarser cascade saw no surface within
// 1.5 of its voxels (3 of these), else fog.
Geometry FromCoarser(GiFrame f, float3 centre)
{
    Geometry v = MakeGeometry(kStateFog);
    if (g.coarse == kInvalidIndex || g.cascade + 1u >= f.cascadeCount)
    {
        return v;
    }
    CascadeData coarse = f.cascades[g.cascade + 1u];
    if (!InCascade(coarse, centre, 1.0f))
    {
        return v;
    }
    RWTexture3D<uint> geometry = ResourceDescriptorHeap[g.coarse]; // observed in the same dispatch, maybe
    Geometry c = UnpackGeometry(geometry[VoxelStorage(int3(floor(centre / coarse.voxelSize)))]);
    if (Rank(c) == 2u && !c.inside && PointDistance(c) > 1.5f)
    {
        v.state = kStatePropagated;
    }
    return v;
}

void FreeSlot(uint slot)
{
    RWByteAddressBuffer counters = ResourceDescriptorHeap[g.counters];
    RWStructuredBuffer<uint> freeSlots = ResourceDescriptorHeap[g.freeSlots];
    RWStructuredBuffer<SurfaceVoxel> voxels = ResourceDescriptorHeap[g.voxels];
    uint freed = WaveActiveCountBits(true);
    uint first = 0u;
    if (WaveIsFirstLane())
    {
        counters.InterlockedAdd(kCounterFreeTail, freed, first);
    }
    uint tail = WaveReadLaneFirst(first) + WavePrefixCountBits(true);
    freeSlots[tail % g.voxelCapacity] = slot;
    voxels[slot].coord = 0u; // no faces: unlit, untraced
}

static const int3 kNeighbours[6] = {int3(1, 0, 0), int3(-1, 0, 0), int3(0, 1, 0),
                                    int3(0, -1, 0), int3(0, 0, 1),  int3(0, 0, -1)};

[numthreads(4, 4, 4)]
void Main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint3 id = ListedVoxel(group.x, thread);
    GiFrame f = LoadFrame(g.frameData, g.frameOffset);
    CascadeData c = f.cascades[g.cascade];
    RWTexture3D<uint> geometry = ResourceDescriptorHeap[g.geometry];
    RWTexture3D<uint> voxelIndex = ResourceDescriptorHeap[g.voxelIndex];
    RWTexture3D<float> sdf = ResourceDescriptorHeap[g.sdf];
    int3 origin = CascadeOrigin(c);
    int3 local = LocalOf(id, origin);
    float a = c.voxelSize;
    float3 centre = (float3(origin + local) + 0.5f) * a;
    uint stored = geometry[id];
    uint slot = voxelIndex[id];
    bool owned = slot != 0u && slot < kVoxelFog; // 1 + a slot of the pool
    Geometry v = UnpackGeometry(stored);
    if (!Kept(local))
    {
        if (g.incremental != 0u && owned)
        {
            FreeSlot(slot - 1u); // left behind by the move
        }
        slot = 0u;
        owned = false;
        stored = ~0u; // written below
        v = FromCoarser(f, centre);
    }
    v.seen = false;
    // The camera is never inside a surface: the voxels around it (the apex of the view, where their centres fall
    // outside it) are empty unless they saw better.
    if (Rank(v) < 2u && all(abs(centre - f.camera.position.xyz) < kCameraClearance * a))
    {
        v = MakeGeometry(kStatePropagated);
    }

    uint seed = Pcg(asuint(origin.x + local.x) * 73856093u ^ asuint(origin.y + local.y) * 19349663u ^
                    asuint(origin.z + local.z) * 83492791u ^ Pcg(f.frameIndex));
    bool inView = false;
    // The first view (the camera's) resolves what it observes best: the auxiliary views, whose pixels are larger, only
    // tell of the voxels it does not observe (outside it, far behind its surfaces).
    bool cameraObserved = false;
    for (uint i = 0u; i < g.viewCount && !cameraObserved; ++i)
    {
        ObserveView view = LoadView(i);
        float3 s = ViewProject(view, centre);
        if (!OnScreen(view, s))
        {
            continue;
        }
        inView = true;
        Geometry o = Observe(view, centre, a, s, seed);
        // The remembered check point must still hold, and a voxel the view shows in front of every surface cannot be
        // inside one (a mesh seen from one side only looked thick).
        if (Rank(v) == 2u && ((v.hasPoint && !PointHolds(view, centre + v.offset * a, a)) ||
                              (v.inside && SeesPast(view, centre, a, 0.0f, 1.0f))))
        {
            v = o;
        }
        bool seen = o.hasPoint && InCube(o.offset, 0.0f);
        bool wasSeen = v.seen;
        uint seenBy = v.view;
        v = Merge(v, o);
        // A surface is taken from the first view that shows it.
        v.seen = (wasSeen || seen) && v.hasPoint && InCube(v.offset, 0.0f);
        v.view = wasSeen ? seenBy : i;
        cameraObserved = i == 0u && o.state == kStateObserved;
    }
    // One step of the flood: a neighbour's check point when it is nearer (and holds), where the views see.
    if (inView && Rank(v) == 2u && !v.inside)
    {
        float bestDistance = PointDistance(v);
        float3 best = float3(0.0f, 0.0f, 0.0f);
        bool found = false;
        for (uint k = 0u; k < 6u; ++k)
        {
            int3 neighbour = local + kNeighbours[k];
            if (any(neighbour < 0) || any(neighbour >= int(kVoxelResolution)))
            {
                continue;
            }
            Geometry n = UnpackGeometry(geometry[VoxelStorage(origin + neighbour)]);
            if (Rank(n) != 2u || !n.hasPoint)
            {
                continue;
            }
            float3 offset = n.offset + float3(kNeighbours[k]);
            float d = length(offset);
            if (d < bestDistance - 0.05f && all(abs(offset) < kObservePointRange))
            {
                bestDistance = d;
                best = offset;
                found = true;
            }
        }
        if (found && PointHoldsInViews(centre + best * a, a))
        {
            v.offset = best;
            v.hasPoint = true;
            v.state = kStatePropagated;
            v.seen = false;
        }
    }
    // A surface in the voxel that none of its own candidates showed (a neighbour's check point, a remembered one) is
    // shown all the same where a view's pixel at the check point shows the surface there: its faces take the material
    // there. Taken only from the voxels' own candidates, the surfaces a view saw at a grazing angle, whose voxels mostly
    // hold their neighbours' points, had no material in whole patches (sponza along an aisle wall: 4% of the camera's
    // rays hit a surface no voxel around had faces for).
    if (Rank(v) == 2u && !v.seen && v.hasPoint && InCube(v.offset, 0.0f))
    {
        float3 checkPoint = centre + v.offset * a;
        for (uint i = 0u; i < g.viewCount && !v.seen; ++i)
        {
            ObserveView view = LoadView(i);
            float3 s = ViewProject(view, checkPoint);
            if (!OnScreen(view, s))
            {
                continue;
            }
            int2 pixel = PixelOf(view, s.xy);
            float depth = LoadDepth(view, pixel);
            if (depth > 0.0f && depth < kSkyDepth && InCube((PixelSurface(view, pixel, depth) - centre) / a, 0.25f))
            {
                v.seen = true;
                v.view = i;
            }
        }
    }
    uint packed = PackGeometry(v);
    if (packed == stored)
    {
        return; // nothing changed (the distance, fog and slot follow from the state; a change of fog starts over)
    }
    geometry[id] = packed;

    // What the traces see: the distance, fog, and whether a surface voxel holds it.
    float distance = kVoxelBand;
    uint index = 0u;
    if (Rank(v) < 2u)
    {
        if (g.fog != 0u)
        {
            distance = 0.0f;
            index = kVoxelFog;
        }
    }
    else
    {
        distance = min(PointDistance(v), kVoxelBand);
        // A surface in the voxel: its slot stays; a new one once a view shows that surface (its faces need it).
        if (v.hasPoint && InCube(v.offset, 1.0f / 64.0f))
        {
            index = owned ? slot : (v.seen ? kVoxelMarked : 0u);
        }
    }
    if (owned && index != slot)
    {
        FreeSlot(slot - 1u);
    }
    if (index != voxelIndex[id])
    {
        voxelIndex[id] = index;
    }
    if ((packed ^ stored) & ~(kObserveSeen | (3u << kObserveSeenView)))
    {
        sdf[id] = distance / kVoxelBand;
    }
}
