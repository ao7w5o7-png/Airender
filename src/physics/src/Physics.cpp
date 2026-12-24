#include "air/physics/Physics.h"

namespace air::physics
{

int Version()
{
    // 2: a height field of one surface has it (it was concrete).
    // 3: the principal moments of lopsided bodies are found in 64 bits; what no body can bear is bounded.
    return 3;
}

} // namespace air::physics
