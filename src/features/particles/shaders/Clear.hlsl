// Particles.Clear (ParticleDrawShared.h): empties the tiles' lists and the counters, and looks up the pictures the
// emitters' materials wear.
#include "ParticleDraw.hlsli"

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    ParticleDrawFrame d = LoadDrawFrame();
    if (id.x <= d.tileCount) // (with Particles.Sort's counts behind them)
    {
        RWStructuredBuffer<ParticleTile> tiles = ResourceDescriptorHeap[g.tiles];
        tiles[id.x] = (ParticleTile)0;
    }
    if (id.x < kCounterWords)
    {
        // (The dispatches' sizes: none wide, one high and deep.)
        RWByteAddressBuffer counters = ResourceDescriptorHeap[g.counters];
        bool one = id.x == kCounterSplatArgs + 1u || id.x == kCounterSplatArgs + 2u || id.x == kCounterTileArgs + 2u;
        counters.Store(id.x * 4u, one ? 1u : 0u);
    }
    if (id.x < kStages)
    {
        RWByteAddressBuffer stages = ResourceDescriptorHeap[g.stages];
        stages.Store4(id.x * kStageWords * 4u, uint4(0u, 0u, 1u, 0u));
    }
    ParticleTableData t = SceneTables(d);
    ParticleFrame f = ParticleLoadFrame(t);
    if (id.x < f.emitterCount)
    {
        ParticleLookData look = ParticleLoadLook(t, f, id.x);
        SplatPicture p;
        p.colour = kInvalidIndex;
        p.surface = kInvalidIndex;
        p.columns = max(look.frames & 0xFFFFu, 1u);
        p.rows = max(look.frames >> 16u, 1u);
        if (look.material != kParticleNone)
        {
            StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[d.materials];
            uint set = materials[look.material].textureSet;
            if (set != kInvalidIndex)
            {
                StructuredBuffer<TextureSetData> sets = ResourceDescriptorHeap[d.textureSets];
                p.colour = sets[set].color;
                p.surface = sets[set].surface;
            }
        }
        RWStructuredBuffer<SplatPicture> pictures = ResourceDescriptorHeap[g.pictures];
        pictures[id.x] = p;
    }
}
