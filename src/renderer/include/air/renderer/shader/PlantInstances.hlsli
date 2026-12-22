// The InstanceData of a forest's plant instances (ForestShared.h, kInstancePlant), made from the plants' tables.
#ifndef AIR_RENDERER_PLANT_INSTANCES_HLSLI
#define AIR_RENDERER_PLANT_INSTANCES_HLSLI

#include "air/renderer/shader/ForestShared.h"
#include "air/renderer/shader/SceneShared.h"

// A part's pose in its plant (ForestShared.h, "The wind"): its bone's turn under every moving bone's above it.
PlantPose PlantPartPose(StructuredBuffer<PlantBoneData> bones, StructuredBuffer<uint> parents, PlantPartData part,
                        PlantWind wind, uint seed)
{
    PlantPose pose = PlantPoseIdentity();
    uint b = part.bone;
    for (uint i = 0u; i < kPlantMaxChain && b != kPlantNoBone; ++i)
    {
        PlantBoneData bone = bones[b];
        pose = PlantPoseCompose(PlantBonePose(bone, bone.phase, seed, wind.direction, wind.load, wind.time), pose);
        b = part.parents == kPlantNoBone ? bone.parent : parents[part.parents + b - part.boneBase];
    }
    return pose;
}

// PlantPartPose under two winds at once (this frame's and the frame before's: Forest.Collect), in one walk of the chain.
// A wind without load leaves its pose the identity.
void PlantPartPoses(StructuredBuffer<PlantBoneData> bones, StructuredBuffer<uint> parents, PlantPartData part,
                    PlantWind now, PlantWind before, uint seed, out PlantPose poseNow, out PlantPose poseBefore)
{
    poseNow = PlantPoseIdentity();
    poseBefore = PlantPoseIdentity();
    uint b = part.bone;
    for (uint i = 0u; i < kPlantMaxChain && b != kPlantNoBone; ++i)
    {
        PlantBoneData bone = bones[b];
        poseNow = PlantPoseCompose(PlantBonePose(bone, bone.phase, seed, now.direction, now.load, now.time), poseNow);
        poseBefore = PlantPoseCompose(
            PlantBonePose(bone, bone.phase, seed, before.direction, before.load, before.time), poseBefore);
        b = part.parents == kPlantNoBone ? bone.parent : parents[part.parents + b - part.boneBase];
    }
}

// What the shading reads of plant instance `id` (kInstancePlant | its slot) but its transforms (left zero), from the
// tables whose header is the last of `instances`: its part's mesh and material, and its flags. A slot given back is
// hidden (kInstanceHidden): a sample of a frame before may name it (ReSTIR), never a ray of this one. What the alpha
// test needs (Cutout.hlsli).
InstanceData PlantInstanceMesh(StructuredBuffer<InstanceData> instances, uint id)
{
    uint count;
    uint stride;
    instances.GetDimensions(count, stride);
    InstanceData header = instances[count - 1u];
    StructuredBuffer<PlantSlot> slots = ResourceDescriptorHeap[header.materialIndex];
    StructuredBuffer<PlantPartData> parts = ResourceDescriptorHeap[header.indexBuffer];
    PlantSlot slot = slots[id & (kInstancePlant - 1u)];
    PlantPartData part = parts[slot.part];
    InstanceData d = (InstanceData)0;
    d.vertexBuffer = part.vertexBuffer;
    d.indexBuffer = part.indexBuffer;
    d.materialIndex = part.materialIndex;
    d.flags = part.flags | (slot.plant == kPlantSlotFree ? kInstanceHidden : 0u);
    return d;
}

// The InstanceData of plant instance `id` (PlantInstanceMesh's, and its transforms): its part's transform under its
// plant's (PlantInstanceRows) less the render origin, or where the wind moves it (in this frame or the frame before) the
// rows Forest.Collect wrote with its TLAS instance (PlantPosedRows: this frame's pose, the frame before's for
// previousToWorld).
InstanceData PlantInstanceData(StructuredBuffer<InstanceData> instances, uint id)
{
    uint count;
    uint stride;
    instances.GetDimensions(count, stride);
    InstanceData header = instances[count - 1u];
    StructuredBuffer<PlantSlot> slots = ResourceDescriptorHeap[header.materialIndex];
    StructuredBuffer<PlantData> plants = ResourceDescriptorHeap[header.vertexBuffer];
    StructuredBuffer<PlantPartData> parts = ResourceDescriptorHeap[header.indexBuffer];
    uint s = id & (kInstancePlant - 1u);
    PlantSlot slot = slots[s];
    bool free = slot.plant == kPlantSlotFree;
    PlantPartData part = parts[slot.part];
    PlantData plant = plants[free ? 0u : slot.plant];
    float3 origin = float3(header.objectToWorld0.w, header.objectToWorld1.w, header.objectToWorld2.w);
    PlantPartData now = part;
    PlantPartData before = part;
    uint flags = part.flags | (free ? kInstanceHidden : 0u);
    if (part.bone != kPlantNoBone)
    {
        StructuredBuffer<PlantWindFrame> winds = ResourceDescriptorHeap[asuint(header.normalToWorld0.z)];
        PlantWindFrame wind = winds[0];
        if (wind.strength > 0.0f || wind.previousStrength > 0.0f) // (else Forest.Collect wrote none)
        {
            StructuredBuffer<uint> posed = ResourceDescriptorHeap[asuint(header.normalToWorld0.w)];
            uint at = posed[s];
            if (at != kPlantNoBone)
            {
                StructuredBuffer<PlantPosedRows> table = ResourceDescriptorHeap[asuint(header.normalToWorld1.x)];
                PlantPosedRows r = table[at];
                now.rest0 = r.rest0;
                now.rest1 = r.rest1;
                now.rest2 = r.rest2;
                now.normal0 = r.normal0;
                now.normal1 = r.normal1;
                now.normal2 = r.normal2;
                before.rest0 = r.previous0;
                before.rest1 = r.previous1;
                before.rest2 = r.previous2;
                flags |= kInstanceMoving; // (motion vectors from previousToWorld)
            }
        }
    }
    PlantRows rows = PlantInstanceRows(plant, now, origin);
    InstanceData d;
    d.vertexBuffer = part.vertexBuffer;
    d.indexBuffer = part.indexBuffer;
    d.materialIndex = part.materialIndex;
    d.flags = flags;
    d.objectToWorld0 = rows.object0;
    d.objectToWorld1 = rows.object1;
    d.objectToWorld2 = rows.object2;
    d.normalToWorld0 = rows.normal0;
    d.normalToWorld1 = rows.normal1;
    d.normalToWorld2 = rows.normal2;
    PlantRows previous = PlantInstanceRows(plant, before, origin);
    d.previousToWorld0 = previous.object0;
    d.previousToWorld1 = previous.object1;
    d.previousToWorld2 = previous.object2;
    return d;
}

#endif
