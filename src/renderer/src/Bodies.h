#pragma once

// The instances of the particles that are bodies (ParticleLook::Mesh, docs/architecture.md §8.44). An emitter's bodies
// wear instances of the scene: those its description placed (ParticleEmitter::instanceCount), or hidden ones that Scene
// appends when it is made, one for each slot of the emitter. Internal to the renderer.

#include "air/renderer/SceneDesc.h"
#include "air/renderer/shader/BodyShared.h"

#include <limits>
#include <string>
#include <vector>

namespace air::renderer
{

// So many bodies in new places make it worth to build the TLAS anew (ParticleScene).
constexpr u32 kScatteredBodies = 8;

// An emitter's instances. Those of one of its meshes lie side by side (raster views draw them at once), the first
// `count % meshes` meshes having one more than the others.
struct BodyBlock
{
    u32 first = 0;
    u32 count = 0;
    u32 meshes = 1;      // 1 where the description placed them: each says what it wears
    bool placed = false; // the description placed them
    bool operator==(const BodyBlock&) const = default;
};

// What is wrong with the bodies the description placed and with what the emitters' bodies wear were `particles` the
// description's, empty when nothing is (ValidateSceneParticles asks; ValidateParticles has passed).
std::string ValidateBodies(const SceneDesc& desc, const Particles& particles);

// Appends hidden instances for the emitters whose bodies the description did not place (SceneDesc::firstBody,
// bodyCount), in the place of those another Scene appended to it. Returns every emitter's block of instances, in the
// emitters' order, those without meshes left out.
std::vector<BodyBlock> AppendBodies(SceneDesc& desc);

// Whether emitters fit the blocks of instances a scene was made with: as many with meshes, of the same meshes, the
// placed ones at the same instances. `made`: the particles the scene was made with.
bool FitsBodies(const Particles& particles, const Particles& made, const std::vector<BodyBlock>& blocks);

// Whether an instance of a body is out of sight until a frame steps it: an unborn one, or one still to be laid on the
// ground (ParticleEmitter::dropped).
bool StartsHidden(const SceneDesc& desc, u32 instance);

// A transform without shear whose axes have one length: what the steps write back for a body or a ball.
bool IsUniform(const float m[3][4]);

// What a body wears as its step sees it.
gpu::BodyShape BodyShapeOf(const Mesh& mesh, const Material& material);

// Finds out when many bodies that lay have taken off, as in a blast: the TLAS that holds them has to be built anew
// then, as for births.
class TakeOffs
{
public:
    // `airborne`: how many were in the air at the end of a frame; `born`: how many had been born by then, ever, which
    // are no take-offs. True where half of those in the air took off since it last was, and enough of them to matter.
    bool Note(u32 airborne, u64 born);

private:
    i64 mLeast = std::numeric_limits<i64>::max(); // that the air has held since, less those born
};

} // namespace air::renderer
