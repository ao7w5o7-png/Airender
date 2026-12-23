// The mirror feature (docs/architecture.md §8.26): its passes where the scene has mirror materials, none where it
// has not or where it is switched off; the material's flag on the GPU.

#include "TestHelpers.h"
#include "air/scenes/Scenes.h"

using namespace airtest;

namespace
{

// The Cornell box with one of its materials a mirror.
void MirrorScene(Headless& h)
{
    air::renderer::SceneDesc desc = air::scenes::MakeCornellBox();
    desc.materials.back().mirror = true;
    h.scene = std::make_unique<air::renderer::Scene>(*h.device, std::move(desc));
}

} // namespace

TEST(Mirror_ReflectsAfterTheDenoiser)
{
    Headless h({"pathtracer", "mirror", "tonemap"});
    MirrorScene(h);
    EXPECT(h.scene->Get().mirrorMaterials);
    auto result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(ContainsLine(result.commands, "BeginEvent 'Mirror.Copy'"));
    EXPECT(ContainsLine(result.commands, "BeginEvent 'Mirror.Reflect'"));
    EXPECT(h.runner->SetParameter("mirror.view", "2"));
    EXPECT(h.Frame().validationErrors.empty());
}

TEST(Mirror_StandsAsideWithoutMirrors)
{
    Headless h({"pathtracer", "mirror", "tonemap"});
    EXPECT(!h.scene->Get().mirrorMaterials); // the plain Cornell box
    auto result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(!ContainsLine(result.commands, "BeginEvent 'Mirror.Reflect'"));
    MirrorScene(h);
    EXPECT(h.runner->SetParameter("mirror.enabled", "false"));
    result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(!ContainsLine(result.commands, "BeginEvent 'Mirror.Reflect'"));
}

// A coat or light beneath the surface keeps the path tracer's own reflection.
TEST(Mirror_MaterialFlag)
{
    air::renderer::Material m;
    m.mirror = true;
    EXPECT(m.ToGpu().mirror == 1u);
    m.coat = true;
    EXPECT(m.ToGpu().mirror == 0u);
    m.coat = false;
    m.subsurfaceRadius = {0.01f, 0.01f, 0.01f};
    EXPECT(m.ToGpu().mirror == 0u);
}
