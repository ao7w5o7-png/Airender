// A caster drawn into a page's tile (VirtualShadowMaps, docs/architecture.md §8.32): thread group i draws the
// frame's i-th pair (VirtualShadowCull.hlsl), a cluster of the shadow cut (its vertices from the geometry pool, its
// triangles from their 8-bit indices), a slot of the terrain's cut (its 81 vertices from the vertex pool, its
// triangles from its template: TerrainAccess.hlsli; never a cutout) or a chunk of a mesh instance's triangles (vertex
// pulling, three vertices a triangle), projected along the sun onto the page's texels in the atlas: depth grows
// towards the sun (the
// reversed depth test keeps the nearest to it), the clip distances keep it inside the tile (the page and the ring
// of its neighbours' texels around it). With AIR_VSM_CUTOUT the cutout pairs, with the ids, texture coordinates and
// material the cutout test reads (VirtualShadowCutout.hlsl: its pixel shader reads no cluster data, whose geometry
// pool stays in the state of non-pixel shaders while DirectStorage writes into it, docs/architecture.md §8.33).

#include "VirtualShadowCommon.hlsli"

struct VirtualShadowVertex
{
    float4 position : SV_Position;
    float4 clip : SV_ClipDistance0; // the tile's four sides
#ifdef AIR_VSM_CUTOUT
    float2 uv : TEXCOORD0;
#endif
};

struct VirtualShadowPrimitive
{
    uint instance : INSTANCE;   // scene instance
    uint primitive : PRIMITIVE; // the mesh's triangle; a cluster's: its slot << kClusterTriangleBits | triangle
    uint material : MATERIAL;   // the scene's
};

// Where a caster's data lies: a cluster's slot, a terrain slot's, or a chunk's triangles.
struct Caster
{
    uint instance;
    uint vertexCount;
    uint triangleCount;
    uint slot;  // a cluster's, a terrain's
    uint first; // a chunk's first triangle
    uint mask;  // a terrain slot's template
    bool chunk;
    bool terrain;
};

Caster LoadCaster(uint item)
{
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
    Caster c;
    c.chunk = (item & kVsmItemChunk) != 0u;
    c.terrain = !c.chunk && (item & kVsmItemTerrain) != 0u;
    c.mask = 0u;
    [branch]
    if (c.chunk)
    {
        StructuredBuffer<VirtualShadowChunk> chunks = ResourceDescriptorHeap[g.chunks];
        VirtualShadowChunk chunk = chunks[item & ~kVsmItemChunk];
        c.instance = chunk.instance & kVsmChunkInstance;
        c.triangleCount = chunk.triangles & 127u;
        c.vertexCount = c.triangleCount * 3u;
        c.first = chunk.triangles >> 7u;
        c.slot = 0u;
    }
    else if (c.terrain)
    {
        StructuredBuffer<uint2> list = ResourceDescriptorHeap[g.terrain];
        uint2 entry = list[item & ~kVsmItemTerrain];
        ByteAddressBuffer info = ResourceDescriptorHeap[instances[entry.x].indexBuffer];
        c.mask = TerrainSlotMask(info.Load(kTerrainSlotOffset + entry.y * 4u));
        c.instance = entry.x;
        c.triangleCount = 128u - 4u * countbits(c.mask);
        c.vertexCount = kTerrainNodeVertices;
        c.first = 0u;
        c.slot = entry.y;
    }
    else
    {
        StructuredBuffer<uint2> list = ResourceDescriptorHeap[g.list];
        uint2 entry = list[item];
        InstanceData instance = instances[entry.x];
        StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[instance.vertexBuffer];
        uint counts = slots[entry.y].counts;
        c.instance = entry.x;
        c.triangleCount = ClusterTriangleCount(counts);
        c.vertexCount = ClusterVertexCount(counts);
        c.first = 0u;
        c.slot = entry.y;
    }
    return c;
}

float3 ToWorld(InstanceData instance, float3 p)
{
    float4 q = float4(p, 1.0f);
    return float3(dot(instance.objectToWorld0, q), dot(instance.objectToWorld1, q), dot(instance.objectToWorld2, q));
}

[outputtopology("triangle")]
[numthreads(128, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex,
          out vertices VirtualShadowVertex vertices[kClusterMaxVertices],
          out indices uint3 triangles[kClusterMaxTriangles]
#ifdef AIR_VSM_CUTOUT
          ,
          out primitives VirtualShadowPrimitive primitives[kClusterMaxTriangles]
#endif
)
{
    // The rows' last groups lie beyond the pairs: they read the last one and output nothing (no early return before
    // SetMeshOutputCounts: the compiler would copy the call into both sides, which the validator rejects).
    ByteAddressBuffer state = ResourceDescriptorHeap[g.state];
    VirtualShadowData d = LoadShadowData();
#ifdef AIR_VSM_CUTOUT
    uint count = state.Load(kVsmCounterCutoutPairs * 4u);
#else
    uint count = state.Load(kVsmCounterPairs * 4u);
#endif
    uint index = groupId.y * kVsmGroupsX + groupId.x;
    bool active = index < count;
    uint at = min(index, max(count, 1u) - 1u);
#ifdef AIR_VSM_CUTOUT
    at = g.pairCapacity - 1u - at;
#endif
    StructuredBuffer<uint2> pairs = ResourceDescriptorHeap[g.pairs];
    uint2 pair = pairs[at];

    // The page: its tile, and its texels in light space (a tile texel per page texel, the page a texel in).
    uint level = pair.y >> kVsmLevelShift;
    VirtualShadowLevel window = VsmLoadLevel(level);
    int pageX;
    int pageY;
    VsmEntryWindowPage(window, pair.y, pageX, pageY);
    float2 page = float2(pageX, pageY);
    uint physical = state.Load(d.tableOffset + pair.y * 8u) & kVsmPhysicalMask;
    float scale = 1.0f / VsmTexel(d.right.w, level);
    float2 offset = float2(window.anchorX, window.anchorY) * scale - page * float(kVsmPageTexels) + 1.0f;
    float2 tile = float2(VsmTileX(physical), VsmTileY(physical));

    Caster caster = LoadCaster(pair.x);
    SetMeshOutputCounts(active ? caster.vertexCount : 0u, active ? caster.triangleCount : 0u);
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
    InstanceData instance = instances[caster.instance];
    for (uint v = thread; v < caster.vertexCount && active; v += 128u)
    {
        float3 p;
        float2 uv = float2(0.0f, 0.0f);
        if (caster.chunk)
        {
            StructuredBuffer<uint> indexBuffer = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
            StructuredBuffer<Vertex> vertexBuffer =
                ResourceDescriptorHeap[NonUniformResourceIndex(instance.vertexBuffer)];
            Vertex corner = vertexBuffer[indexBuffer[(caster.first + v / 3u) * 3u + v % 3u]];
            p = corner.position;
            uv = float2(corner.u, corner.v);
        }
        else if (caster.terrain)
        {
            ByteAddressBuffer pool = ResourceDescriptorHeap[instance.vertexBuffer];
            p = asfloat(pool.Load3((caster.slot * kTerrainNodeVertices + v) * 16u)); // TerrainVertex::position
        }
        else
        {
            StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[instance.vertexBuffer];
            ByteAddressBuffer pool = ResourceDescriptorHeap[instance.indexBuffer];
            ClusterSlotData s = slots[caster.slot];
            p = asfloat(pool.Load3((s.vertexOffset + v) * 16u)); // ClusterVertex::position
#ifdef AIR_VSM_CUTOUT
            uv = ClusterVertexUv(pool, s, v);
#endif
        }
        float3 world = ToWorld(instance, p);
        float2 texel = VsmLightPosition(d, world) * scale + offset; // in the tile
        float2 atlas = (tile + texel) * float2(d.atlasTexelX, d.atlasTexelY);
        VirtualShadowVertex o;
        o.position = float4(atlas.x * 2.0f - 1.0f, 1.0f - atlas.y * 2.0f, LightDepth(d, world), 1.0f);
        o.clip = float4(texel.x, float(kVsmTileTexels) - texel.x, texel.y, float(kVsmTileTexels) - texel.y);
#ifdef AIR_VSM_CUTOUT
        o.uv = uv;
#endif
        vertices[v] = o;
    }
    if (thread < caster.triangleCount && active)
    {
        if (caster.chunk)
        {
            triangles[thread] = uint3(thread * 3u, thread * 3u + 1u, thread * 3u + 2u);
        }
        else if (caster.terrain)
        {
            ByteAddressBuffer info = ResourceDescriptorHeap[instance.indexBuffer];
            triangles[thread] = TerrainTemplateTriangle(info, caster.mask, thread);
        }
        else
        {
            StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[instance.vertexBuffer];
            ByteAddressBuffer pool = ResourceDescriptorHeap[instance.indexBuffer];
            triangles[thread] = ClusterTriangleVertices(pool, slots[caster.slot], thread);
        }
#ifdef AIR_VSM_CUTOUT
        VirtualShadowPrimitive primitive;
        primitive.instance = caster.instance;
        primitive.primitive = caster.chunk ? caster.first + thread : (caster.slot << kClusterTriangleBits) | thread;
        primitive.material = instance.materialIndex;
        if (!caster.chunk && !caster.terrain)
        {
            StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[instance.vertexBuffer];
            primitive.material = slots[caster.slot].material;
        }
        primitives[thread] = primitive;
#endif
    }
}
