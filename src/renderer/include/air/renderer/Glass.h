#pragma once

#include "air/renderer/SceneDesc.h"

#include <cmath>

namespace air::renderer
{

// A pane occupies no medium. Keep the material layout stable for existing scenes and kernels:
// positive waterIor tags water on the GPU, zero an ordinary surface, negative a two-interface pane.
// Its unused absorption slot holds the share covered by glass. The base colour tints the transmitted light.
inline bool IsThinGlass(const Material& m)
{
    return !m.water && m.waterIor < 0.0f;
}

// Only fully transmitting single sheets have their own real-time layer. Partial
// coverage stays in the ordinary draw list so the solid fraction cannot disappear.
inline bool IsLayerPane(const Material& m)
{
    return IsThinGlass(m) && m.waterAbsorption.x == 1.0f && !m.IsCutout();
}

// Leave unsupported or invalid materials unchanged.
inline bool SetThinGlass(Material& m, float ior = 1.5f, float transmission = 1.0f)
{
    if (!std::isfinite(ior) || ior < 1.0f || !(transmission > 0.0f && transmission <= 1.0f) || m.water ||
        m.emissionNits > 0.0f)
    {
        return false;
    }
    m.waterIor = -ior;
    m.waterAbsorption = {transmission, 0.0f, 0.0f};
    return true;
}

} // namespace air::renderer
