#pragma once

#include "air/gameplay/Stage.h"
#include "air/renderer/SceneDesc.h"

namespace air::stage
{

// A shape that fills a box of `size` around the origin, a millimetre thick at least; capsules and cylinders stand
// along y.
renderer::Mesh MakeShape(std::string name, gameplay::Shape shape, physics::Vec3 size);

} // namespace air::stage
