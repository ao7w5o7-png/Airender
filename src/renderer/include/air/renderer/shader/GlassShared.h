#ifndef AIR_RENDERER_GLASS_SHARED_H
#define AIR_RENDERER_GLASS_SHARED_H

#include "air/renderer/shader/SceneShared.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

// The frame draws panes of glass (kInstanceMaskPane) as a layer of its own.
AIR_CONST uint kFlagGlassLayer = 0x80000000u;

#ifdef __cplusplus
} // namespace air::gpu
#endif
#endif
