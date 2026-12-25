#include "Bodies.h"

#include "DynamicScene.h"
#include "air/renderer/Dynamics.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace air::renderer
{

namespace
{

constexpr u32 kMaxBodies = 1u << 18; // of an emitter: each is an instance of the scene

bool IsMesh(const ParticleEmitter& e)
{
    return e.look == ParticleLook::Mesh;
}

bool IsPlaced(const ParticleEmitter& e)
{
    return IsMesh(e) && e.instanceCount > 0;
}

} // namespace

bool SceneDesc::IsBody(size_t i) const
{
    return (i >= firstBody && i - firstBody < bodyCount) ||
           std::ranges::any_of(particles.emitters,
                               [i](const ParticleEmitter& e) {
                                   return IsPlaced(e) && i >= e.firstInstance && i - e.firstInstance < e.instanceCount;
                               });
}

bool SceneDesc::HasBodies() const
{
    return std::ranges::any_of(particles.emitters, IsMesh);
}

std::string ValidateBodies(const SceneDesc& desc, const Particles& particles)
{
    std::vector<u8> checked(desc.meshes.size(), 0);
    // A plate's mesh once: it must be one to lie on.
    const auto plate = [&](u32 mesh) -> std::string
    {
        if (checked[mesh])
        {
            return {};
        }
        checked[mesh] = 1;
        const gpu::LeafShape shape = LeafShapeOf(desc.meshes[mesh]);
        if (!(shape.halfLength > 0.0f && shape.halfWidth > 0.0f && shape.area > 0.0f))
        {
            return std::format("mesh '{}' must lie in the x-z plane around its middle", desc.meshes[mesh].name);
        }
        return {};
    };
    const std::vector<u32> capacities = ParticleCapacities(particles);
    for (size_t j = 0; j < particles.emitters.size(); ++j)
    {
        const ParticleEmitter& e = particles.emitters[j];
        if (!IsMesh(e))
        {
            continue;
        }
        const auto wrong = [&](std::string_view what)
        { return std::format("the bodies of particle emitter {} ('{}'): {}", j, e.name, what); };
        const auto wears = [&](u32 mesh, u32 material) -> std::string
        {
            const Material& m = desc.materials[material];
            if (m.water || m.emissionNits > 0.0f)
            {
                return std::format("material '{}' must neither emit nor be water", m.name);
            }
            return e.body == ParticleBody::Plate ? plate(mesh) : std::string{};
        };
        if (!IsPlaced(e))
        {
            if (capacities[j] > kMaxBodies)
            {
                return wrong(std::format("at most {} (give it a capacity)", kMaxBodies));
            }
            for (const ParticleMesh& m : e.meshes)
            {
                if (const std::string problem = wears(m.mesh, m.material); !problem.empty())
                {
                    return wrong(problem);
                }
            }
            continue;
        }
        if (u64(e.firstInstance) + e.instanceCount > desc.instances.size())
        {
            return wrong("they must be instances of the scene");
        }
        for (u32 i = e.firstInstance; i < e.firstInstance + e.instanceCount; ++i)
        {
            const Instance& instance = desc.instances[i];
            const bool ball = i >= desc.dynamics.firstBall && i - desc.dynamics.firstBall < desc.dynamics.ballCount;
            const bool others =
                std::any_of(particles.emitters.begin(), particles.emitters.begin() + std::ptrdiff_t(j),
                            [i](const ParticleEmitter& o)
                            { return IsPlaced(o) && i >= o.firstInstance && i - o.firstInstance < o.instanceCount; });
            if (ball || others || desc.IsMover(i))
            {
                return wrong("they overlap balls, movers or another emitter's");
            }
            if (!IsUniform(instance.transform))
            {
                return wrong(
                    std::format("'{}' must be placed by a rotation, a uniform scale and a translation", instance.name));
            }
            if (const std::string problem = wears(instance.mesh, instance.material); !problem.empty())
            {
                return wrong(problem);
            }
        }
        if (!e.dropped.empty() && e.body != ParticleBody::Plate)
        {
            return wrong("only plates are laid on the ground (dropped); chunks fall");
        }
        for (size_t i = 0; i < e.dropped.size(); ++i)
        {
            if (e.dropped[i] >= e.instanceCount || (i > 0 && e.dropped[i] <= e.dropped[i - 1]))
            {
                return wrong("the dropped must be their numbers, sorted, each once");
            }
        }
        if (e.reach.size() > e.dropped.size() || !std::ranges::all_of(e.reach, [](float r) { return r > 0.0f; }))
        {
            return wrong("a dropped one's reach must be > 0 (one per dropped at most)");
        }
    }
    return {};
}

std::vector<BodyBlock> AppendBodies(SceneDesc& desc)
{
    if (desc.bodyCount > 0) // the description of a scene already made
    {
        const u32 first = desc.firstBody;
        const u32 count = desc.bodyCount;
        desc.instances.erase(desc.instances.begin() + first, desc.instances.begin() + first + count);
        const auto close = [&](u32& index) { index -= index >= first + count ? count : 0u; };
        close(desc.dynamics.firstBall);
        close(desc.firstMover);
        for (ParticleEmitter& e : desc.particles.emitters)
        {
            close(e.firstInstance);
        }
    }
    desc.firstBody = u32(desc.instances.size());
    const std::vector<u32> capacities = ParticleCapacities(desc.particles);
    std::vector<BodyBlock> blocks;
    for (u32 i = 0; i < u32(desc.particles.emitters.size()); ++i)
    {
        const ParticleEmitter& e = desc.particles.emitters[i];
        if (!IsMesh(e))
        {
            continue;
        }
        if (IsPlaced(e))
        {
            blocks.push_back({.first = e.firstInstance, .count = e.instanceCount, .meshes = 1, .placed = true});
            continue;
        }
        const BodyBlock block{
            .first = u32(desc.instances.size()), .count = capacities[i], .meshes = u32(e.meshes.size())};
        blocks.push_back(block);
        for (u32 m = 0; m < block.meshes; ++m)
        {
            Instance in;
            in.mesh = e.meshes[m].mesh;
            in.material = e.meshes[m].material;
            SetTransform(in, e.position, 0.0f, 1e-3f); // until its slot has a body: out of sight
            desc.instances.insert(desc.instances.end(),
                                  block.count / block.meshes + (m < block.count % block.meshes ? 1u : 0u), in);
        }
    }
    desc.bodyCount = u32(desc.instances.size()) - desc.firstBody;
    return blocks;
}

bool FitsBodies(const Particles& particles, const Particles& made, const std::vector<BodyBlock>& blocks)
{
    size_t next = 0;
    size_t before = 0;
    for (const ParticleEmitter& e : particles.emitters)
    {
        if (!IsMesh(e))
        {
            continue;
        }
        while (before < made.emitters.size() && !IsMesh(made.emitters[before]))
        {
            ++before;
        }
        if (next >= blocks.size() || before >= made.emitters.size())
        {
            return false;
        }
        const ParticleEmitter& was = made.emitters[before++];
        const BodyBlock& block = blocks[next++];
        const bool same = block.placed ? e.firstInstance == block.first && e.instanceCount == block.count
                                       : e.instanceCount == 0 && e.meshes == was.meshes;
        if (!same || e.body != was.body)
        {
            return false;
        }
    }
    return next == blocks.size();
}

bool StartsHidden(const SceneDesc& desc, u32 instance)
{
    if (instance >= desc.firstBody && instance - desc.firstBody < desc.bodyCount)
    {
        return true;
    }
    return std::ranges::any_of(desc.particles.emitters,
                               [instance](const ParticleEmitter& e)
                               {
                                   return IsPlaced(e) && instance >= e.firstInstance &&
                                          std::ranges::binary_search(e.dropped, instance - e.firstInstance);
                               });
}

bool IsUniform(const float m[3][4])
{
    const float3 x(m[0][0], m[1][0], m[2][0]);
    const float3 y(m[0][1], m[1][1], m[2][1]);
    const float3 z(m[0][2], m[1][2], m[2][2]);
    const float lx = hlsl::dot(x, x);
    const float ly = hlsl::dot(y, y);
    const float lz = hlsl::dot(z, z);
    const float largest = std::max({lx, ly, lz});
    const float tolerance = 0.04f * largest;
    return largest > 0.0f && std::abs(lx - ly) <= tolerance && std::abs(lx - lz) <= tolerance &&
           std::abs(hlsl::dot(x, y)) <= tolerance && std::abs(hlsl::dot(x, z)) <= tolerance &&
           std::abs(hlsl::dot(y, z)) <= tolerance && hlsl::dot(hlsl::cross(x, y), z) > 0.0f;
}

gpu::BodyShape BodyShapeOf(const Mesh& mesh, const Material& material)
{
    gpu::BodyShape shape{};
    shape.leaf = LeafShapeOf(mesh);
    shape.mask = MoverMask(material);
    for (const gpu::Vertex& v : mesh.vertices)
    {
        const float3 p(std::abs(v.position.x), std::abs(v.position.y), std::abs(v.position.z));
        shape.halfExtent = hlsl::max(shape.halfExtent, p);
    }
    return shape;
}

bool TakeOffs::Note(u32 airborne, u64 born)
{
    const i64 others = i64(airborne) - i64(born);
    mLeast = std::min(mLeast, others);
    const i64 rose = others - mLeast;
    if (rose < i64(kScatteredBodies) || 2 * rose < i64(airborne))
    {
        return false;
    }
    mLeast = others;
    return true;
}

} // namespace air::renderer
