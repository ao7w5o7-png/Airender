#ifndef AIR_PT_GLASS_LAYER_SHARED_H
#define AIR_PT_GLASS_LAYER_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
#endif

struct GlassConstants
{
    uint frameData;
    uint frameSlot;
    uint tlas;
    uint instances;
    uint materials;
    uint lights;
    uint instanceLights;
    uint lightTree;
    uint skyTable;
    uint bsdfLut;
    uint accumulation;
    uint diffuseAlbedo;
    uint specularAlbedo;
    uint normalRoughness;
    uint viewDepth;
    uint motionVectors;
    uint diffuseSignal;
    uint specularSignal;
    uint emission;
    uint glassView;
};

#ifdef __cplusplus
static_assert(sizeof(GlassConstants) == 80);
} // namespace air::pt::gpu
#endif
#endif
