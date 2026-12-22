#include "TestHelpers.h"

#include "../shaders/NrdShared.h"

using namespace airtest;

TEST(Nrd_SeaFoamAndRefractedBedDoNotLightExposedSand)
{
    using air::nrdf::gpu::NrdMaterial;
    const float land = NrdMaterial(1.0f);
    const float bed = NrdMaterial(0.5f);
    const float sea = NrdMaterial(-1.0f);
    EXPECT(land != bed && land != sea && bed != sea);
    EXPECT(sea == NrdMaterial(-1.25f));
    EXPECT(sea == NrdMaterial(-2.0f));
    EXPECT(land == NrdMaterial(0.0f));
}

// NRD runs on D3D12 only: elsewhere the feature refuses to run and says why, not crash.
TEST(Nrd_RefusesOnNullDevice)
{
    auto device = air::rhi::CreateDevice({.backend = air::rhi::Backend::Null});
    air::TaskSystem tasks(1);
    air::renderer::FeatureRegistry registry;
    air::renderer::RegisterBuiltinFeatures(registry);
    EXPECT(registry.Find("nrd") != nullptr);
    air::renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 32});
    EXPECT(!runner.AddFeature("nrd", registry.Create("nrd")));
    EXPECT(runner.FindFeature("nrd") == nullptr);
}
