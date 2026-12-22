#ifndef AIR_RENDERER_GLASS_SHARED_H
#define AIR_RENDERER_GLASS_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

// A single interface representing a complete pane. Its own ray mask lets the hybrid
// frame draw the scene behind it and query its transport along the view and sun rays.
AIR_CONST uint kInstanceMaskPane = 0x20u;
AIR_CONST uint kFlagGlassLayer = 0x80000000u;

#ifdef __cplusplus
} // namespace air::gpu
#endif
#endif
