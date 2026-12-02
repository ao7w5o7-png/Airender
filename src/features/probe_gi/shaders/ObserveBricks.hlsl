// Probe GI, the voxels from what the camera sees (Observe.hlsli): one axis of the bricks' distances (as
// VoxelizeBricks.hlsl: the Chebyshev distance in bricks to the nearest brick rays must look into, separable, x from
// the occupancy, then y and z from the axis before) of every cascade observed this frame in one dispatch (z: the
// cascade's slot, kBrickResolution bricks each). A dispatch per cascade and axis was twelve passes a frame, each too
// small to fill the GPU.
//   GiConstants: input0 the axis, input1 ByteAddressBuffer of uint4 per slot from byte input2: the cascade, its input
//   (Texture3D<uint>) and its output (RWTexture3D<uint>).

#include "GiCommon.hlsli"

[[vk::push_constant]] ConstantBuffer<GiConstants> g : register(b0);

[numthreads(4, 4, 4)]
void Main(uint3 thread : SV_DispatchThreadID)
{
    uint slot = thread.z / kBrickResolution;
    uint3 id = uint3(thread.xy, thread.z % kBrickResolution);
    ByteAddressBuffer table = ResourceDescriptorHeap[g.input1];
    uint4 job = table.Load4(g.input2 + slot * 16u);
    GiFrame f = LoadFrame(g.frameData, g.frameOffset);
    CascadeData c = f.cascades[job.x];
    int3 firstBrick = int3(c.originX, c.originY, c.originZ) / int(kVoxelBrick);
    Texture3D<uint> input = ResourceDescriptorHeap[job.y];
    RWTexture3D<uint> output = ResourceDescriptorHeap[job.z];
    uint axisIndex = g.input0;
    int3 axis = int3(axisIndex == 0u ? 1 : 0, axisIndex == 1u ? 1 : 0, axisIndex == 2u ? 1 : 0);
    int position = int(dot(int3(id), axis));
    uint best = kBrickDistanceMax;
    // Unrolled: the reads go out together.
    [unroll] for (int offset = -int(kBrickDistanceMax); offset <= int(kBrickDistanceMax); ++offset)
    {
        int at = position + offset;
        if (at < 0 || at >= int(kBrickResolution))
        {
            continue; // outside the cascade nothing is occupied
        }
        int3 cell = int3(id) + axis * offset;
        uint value = input.Load(int4(uint3((firstBrick + cell) & int(kBrickResolution - 1u)), 0));
        uint candidate = axisIndex == 0u ? (value != 0u ? uint(abs(offset)) : kBrickDistanceMax) // occupancy
                                         : max(uint(abs(offset)), value);
        best = min(best, candidate);
    }
    output[uint3((firstBrick + int3(id)) & int(kBrickResolution - 1u))] = best;
}
