// Probe GI, the voxels from what the camera sees (Observe.hlsli): a slot for every marked voxel (a free one while
// the ring of free slots holds any, else a new one), lit first while young (the ring of new voxels); the faces of
// the voxels whose surface a view shows (the camera's first) take its albedo, normal, plane and direct light (the frame before the
// GI, without its emission and the air in front: what the surface reflects of the sun and the emitters, their
// shadows as the frame has them); the bricks rays must look into (surfaces, fog, insides). One thread per voxel of
// the bricks ObserveSelect.hlsl listed (a group per brick).

#include "Observe.hlsli"

uint Allocate(uint3 id)
{
    RWByteAddressBuffer counters = ResourceDescriptorHeap[g.counters];
    RWStructuredBuffer<uint> freeSlots = ResourceDescriptorHeap[g.freeSlots];
    uint marked = WaveActiveCountBits(true);
    uint first = 0u;
    if (WaveIsFirstLane())
    {
        counters.InterlockedAdd(kCounterFreeHead, marked, first);
    }
    uint head = WaveReadLaneFirst(first) + WavePrefixCountBits(true);
    bool reuse = head < counters.Load(kCounterFreeTail);
    uint fresh = WaveActiveCountBits(!reuse);
    uint freshIndex = WavePrefixCountBits(!reuse);
    uint firstFresh = 0u;
    if (WaveIsFirstLane() && fresh > 0u)
    {
        counters.InterlockedAdd(kCounterVoxels, fresh, firstFresh);
    }
    firstFresh = WaveReadLaneFirst(firstFresh);
    uint slot = reuse ? freeSlots[head % g.voxelCapacity] : firstFresh + freshIndex;
    if (slot >= g.voxelCapacity)
    {
        counters.InterlockedAdd(kCounterVoxelOverflow, 1u);
        return ~0u;
    }
    return slot;
}

[numthreads(4, 4, 4)]
void Main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint3 id = ListedVoxel(group.x, thread);
    GiFrame f = LoadFrame(g.frameData, g.frameOffset);
    CascadeData c = f.cascades[g.cascade];
    RWTexture3D<uint> voxelIndex = ResourceDescriptorHeap[g.voxelIndex];
    Texture3D<uint> geometry = ResourceDescriptorHeap[g.geometry];
    uint index = voxelIndex[id];
    Geometry v = UnpackGeometry(geometry[id]);
    if (index != 0u || v.inside)
    {
        RWTexture3D<uint> occupancy = ResourceDescriptorHeap[g.occupancy];
        occupancy[id / kVoxelBrick] = 1u;
    }
    if (index == 0u || index == kVoxelFog)
    {
        return;
    }
    RWStructuredBuffer<SurfaceVoxel> voxels = ResourceDescriptorHeap[g.voxels];
    uint slot;
    SurfaceVoxel s;
    if (index == kVoxelMarked)
    {
        slot = Allocate(id);
        if (slot == ~0u)
        {
            voxelIndex[id] = 0u;
            return;
        }
        voxelIndex[id] = slot + 1u;
        s = (SurfaceVoxel)0;
        s.coord = id.x | (id.y << 8) | (id.z << 16);
        // New: lit first (kFreshFrames).
        RWByteAddressBuffer counters = ResourceDescriptorHeap[g.counters];
        uint count = WaveActiveCountBits(true);
        uint first = 0u;
        if (WaveIsFirstLane())
        {
            counters.InterlockedAdd(kCounterFreshHead, count, first);
        }
        uint head = WaveReadLaneFirst(first) + WavePrefixCountBits(true);
        RWStructuredBuffer<uint2> fresh = ResourceDescriptorHeap[g.fresh];
        fresh[head % kFreshCapacity] = uint2(slot, f.frameIndex);
    }
    else
    {
        slot = index - 1u;
        if (!v.seen)
        {
            return;
        }
        s = voxels[slot];
    }
    float a = c.voxelSize;
    int3 origin = CascadeOrigin(c);
    float3 centre = (float3(origin + LocalOf(id, origin)) + 0.5f) * a;
    // The surface the frame shows at the check point, if it lies in the voxel.
    bool shown = false;
    float3 n = float3(0.0f, 1.0f, 0.0f);
    float3 albedo = float3(0.0f, 0.0f, 0.0f);
    float3 direct = float3(0.0f, 0.0f, 0.0f);
    float3 p = centre;
    if (v.seen && v.view < g.viewCount)
    {
        ObserveView ov = LoadView(v.view);
        float3 at = ViewProject(ov, centre + v.offset * a);
        int2 pixel = PixelOf(ov, at.xy);
        float depth = LoadDepth(ov, pixel);
        float3 view = CameraRay(ov.camera, float2(pixel) + 0.5f + ov.jitter, ViewSize(ov));
        p = ov.camera.position.xyz + view * (depth / max(dot(view, ov.camera.forward.xyz), 1e-6f));
        Texture2D<float4> normals = ResourceDescriptorHeap[ov.normal];
        n = normals.Load(int3(pixel, 0)).xyz;
        if (depth > 0.0f && depth < kSkyDepth && InCube((p - centre) / a, 0.25f) && dot(n, n) > 0.25f)
        {
            shown = true;
            n = normalize(n);
            Texture2D<float4> diffuse = ResourceDescriptorHeap[ov.diffuse];
            Texture2D<float4> specular = ResourceDescriptorHeap[ov.specular];
            albedo = saturate(diffuse.Load(int3(pixel, 0)).xyz + specular.Load(int3(pixel, 0)).xyz);
            // What the surface reflects towards the camera of the frame's direct light, as GiComposite keeps it.
            Texture2D<float4> color = ResourceDescriptorHeap[ov.color];
            float distance = depth / max(dot(view, ov.camera.forward.xyz), 1e-6f);
            Aerial air = AerialPerspective(f.sky, view, distance);
            float transmittance = 1.0f;
            if (ov.transmittance != kInvalidIndex)
            {
                Texture2D<float> surface = ResourceDescriptorHeap[ov.transmittance];
                transmittance = surface.Load(int3(pixel, 0));
            }
            if (ov.airLight != kInvalidIndex)
            {
                Texture2D<float4> airLight = ResourceDescriptorHeap[ov.airLight];
                float4 lit = airLight.Load(int3(pixel, 0));
                air.inscatter = lit.a > 0.0f ? lit.rgb / ov.exposure : air.inscatter;
            }
            float3 t = max(air.transmittance * transmittance, 1e-4f);
            direct = (color.Load(int3(pixel, 0)).xyz / ov.exposure - air.inscatter) / t;
            if (ov.emission != kInvalidIndex)
            {
                Texture2D<float4> emission = ResourceDescriptorHeap[ov.emission];
                direct -= emission.Load(int3(pixel, 0)).xyz / (ov.exposure * t);
            }
            direct = max(direct, 0.0f);
            if ((f.flags & kGiFurnace) != 0u)
            {
                albedo = float3(1.0f, 1.0f, 1.0f);
                direct = float3(0.0f, 0.0f, 0.0f);
            }
        }
    }
    if (shown)
    {
        uint mask = s.coord >> 24;
        uint seed = Pcg(slot ^ Pcg(f.frameIndex));
        for (uint face = 0u; face < 6u; ++face)
        {
            float facing = dot(n, kFaceAxes[face]);
            if (facing <= kFaceThreshold)
            {
                continue;
            }
            bool has = (mask & (1u << face)) != 0u;
            float w = has ? g.blend : 1.0f;
            float4 oldAlbedo = UnpackUnorm4(s.albedo[face]);
            float oldOffset;
            float3 oldNormal = UnpackNormalOffset(s.normal[face], oldOffset);
            float offset = clamp(dot(p - centre, n) / a, -1.0f, 1.0f);
            float3 normal = has ? normalize(lerp(oldNormal, n, w) + 1e-6f) : n;
            s.albedo[face] = PackUnorm4(lerp(oldAlbedo, float4(albedo, facing), w));
            s.normal[face] = PackNormalOffset(normal, lerp(oldOffset, offset, w));
            float3 oldDirect = UnpackRadiance(s.direct[face]);
            float3 indirect = has ? max(UnpackRadiance(s.radiance[face]) - oldDirect, 0.0f) : 0.0f;
            float3 newDirect = has ? lerp(oldDirect, direct, g.directBlend) : direct;
            uint packed = PackRadiance(newDirect, Rand(seed));
            s.direct[face] = packed;
            s.radiance[face] = PackRadiance(UnpackRadiance(packed) + indirect, Rand(seed));
            if (!has)
            {
                s.age &= ~(15u << (face * 4u)); // its indirect light is a first guess
            }
            mask |= 1u << face;
        }
        s.coord = (s.coord & 0x00FFFFFFu) | (mask << 24);
    }
    voxels[slot] = s;
}
