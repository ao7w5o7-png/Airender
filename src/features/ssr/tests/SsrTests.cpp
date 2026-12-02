#include "TestHelpers.h"

using namespace airtest;

namespace
{

bool StatusFlag(const air::renderer::FrameRunner& runner, const char* key)
{
    const air::renderer::RenderFeature* feature = runner.FindFeature("ssr");
    if (!feature)
    {
        return false;
    }
    const air::json::Value status = feature->GetStatus();
    const air::json::Value* value = status.Find(key);
    return value && value->AsBool();
}

// Stands in for a denoiser of the surfaces' signals (nrd, which needs D3D12).
class SignalReader final : public air::renderer::RenderFeature
{
public:
    bool Initialize(const air::renderer::FeatureInitContext&) override { return true; }
    void AddPasses(air::renderer::FrameContext&) override {}
    std::vector<std::string_view> ConsumedSlots() const override
    {
        namespace slots = air::renderer::slots;
        return {slots::kDiffuseAlbedo, slots::kSpecularAlbedo, slots::kNormalRoughness, slots::kViewDepth,
                slots::kMotionVectors, slots::kDiffuseSignal,  slots::kSpecularSignal,  slots::kSurfaceTransmittance};
    }
};

} // namespace

// Behind probe_gi the reflections take over its specular lobe: no reflection rays of its own, the rays marched over
// the depth buffer instead, with probe_gi's irradiance as the fallback; and the history from the second frame on.
TEST(Ssr_TakesTheSpecularLightFromProbeGi)
{
    Headless h({"pathtracer", "probe_gi", "ssr"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    auto first = h.Frame();
    EXPECT(first.validationErrors.empty());
    EXPECT(!ContainsLine(first.commands, "BeginEvent 'ProbeGi.Reflections.Trace'"));
    EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Composite'"));
    for (const char* pass : {"Ssr.Trace", "Ssr.Resolve", "Ssr.Temporal", "Ssr.Composite"})
    {
        EXPECT(ContainsLine(first.commands, std::string("BeginEvent '") + pass + "'"));
    }
    EXPECT(StatusFlag(*h.runner, "active"));
    EXPECT(StatusFlag(*h.runner, "fallback"));
    EXPECT(first.graphText.find("Ssr.History[1]") == std::string::npos);
    auto second = h.Frame();
    EXPECT(second.validationErrors.empty());
    EXPECT(second.graphText.find("Ssr.History[0]") != std::string::npos);
    EXPECT(second.graphText.find("Ssr.History[1]") != std::string::npos);
    for (const char* view : {"1", "2"})
    {
        EXPECT(h.runner->SetParameter("ssr.view", view));
        EXPECT(h.Frame().validationErrors.empty());
    }
    // Switched off, probe_gi takes its specular lobe back.
    EXPECT(h.runner->SetParameter("ssr.enabled", "0"));
    auto off = h.Frame();
    EXPECT(off.validationErrors.empty());
    EXPECT(ContainsLine(off.commands, "BeginEvent 'ProbeGi.Reflections.Trace'"));
    EXPECT(!ContainsLine(off.commands, "BeginEvent 'Ssr.Trace'"));
}

// Where probe_gi shows a view of its light (the irradiance) the reflections add nothing over it, but keep their
// history; a view of their own still shows.
TEST(Ssr_AddsNothingOverAViewOfTheGi)
{
    Headless h({"pathtracer", "probe_gi", "ssr"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("probe_gi.view", "2"));
    auto first = h.Frame();
    EXPECT(first.validationErrors.empty());
    EXPECT(ContainsLine(first.commands, "BeginEvent 'Ssr.Temporal'"));
    EXPECT(!ContainsLine(first.commands, "BeginEvent 'Ssr.Composite'"));
    EXPECT(h.runner->SetParameter("ssr.view", "1"));
    auto own = h.Frame();
    EXPECT(own.validationErrors.empty());
    EXPECT(ContainsLine(own.commands, "BeginEvent 'Ssr.Composite'"));
    EXPECT(h.runner->SetParameter("ssr.view", "0"));
    EXPECT(h.runner->SetParameter("probe_gi.view", "0"));
    auto lit = h.Frame();
    EXPECT(lit.validationErrors.empty());
    EXPECT(ContainsLine(lit.commands, "BeginEvent 'Ssr.Composite'"));
}

// Without a GI that leaves its specular light out, the frame has it already: nothing to add.
TEST(Ssr_StandsAsideWithoutAnExternalGi)
{
    Headless h({"pathtracer", "ssr"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    auto result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(!ContainsLine(result.commands, "BeginEvent 'Ssr.Trace'"));
    EXPECT(!StatusFlag(*h.runner, "active"));
}

// Under a denoiser of the surfaces' signals the specular light joins the specular signal (probe_gi's composite then
// adds only the diffuse one).
TEST(Ssr_AddsToTheDenoisersSpecularSignal)
{
    Headless h({"pathtracer", "probe_gi", "ssr"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->AddFeature("denoiser", std::make_unique<SignalReader>()));
    auto result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(result.graphText.find("write PathTracer.SpecularSignal") != std::string::npos);
}
