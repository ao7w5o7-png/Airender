// The exposure feature (docs/architecture.md §8.27): its passes in the Post stage before tonemap, what it
// leaves out with a part switched off, and the frames it stands aside for.

#include "TestHelpers.h"

using namespace airtest;

namespace
{

bool HasPass(const air::renderer::FrameResult& result, std::string_view pass)
{
    return ContainsLine(result.commands, std::string("BeginEvent '") + std::string(pass) + "'");
}

} // namespace

TEST(Exposure_RunsBeforeTonemap)
{
    Headless h({"pathtracer", "exposure", "tonemap"});
    // More frames than the readback ring holds: its slots are read back while new ones are written.
    for (int i = 0; i < 8; ++i)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        for (const char* pass : {"Exposure.Measure", "Exposure.Adapt", "Exposure.Readback", "Exposure.BlurXY",
                                 "Exposure.BlurZ", "Exposure.Apply"})
        {
            EXPECT(HasPass(result, pass));
        }
        const size_t apply = result.graphText.find("Exposure.Apply (");
        const size_t tonemap = result.graphText.find("Tonemap (");
        EXPECT(apply != std::string::npos && tonemap != std::string::npos && apply < tonemap);
    }
    air::json::Value status = h.runner->FindFeature("exposure")->GetStatus();
    EXPECT(status["applied"].AsBool());
}

TEST(Exposure_LeavesOutWhatIsSwitchedOff)
{
    Headless h({"pathtracer", "exposure", "tonemap"});
    EXPECT(h.runner->SetParameter("exposure.local", "0"));
    auto result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(HasPass(result, "Exposure.Adapt") && HasPass(result, "Exposure.Apply"));
    EXPECT(!HasPass(result, "Exposure.BlurXY") && !HasPass(result, "Exposure.BlurZ"));

    EXPECT(h.runner->SetParameter("exposure.autoExposure", "0"));
    result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(!ContainsLine(result.commands, "BeginEvent 'Exposure."));

    // Local exposure alone keeps the camera's exposure but still measures the frame.
    EXPECT(h.runner->SetParameter("exposure.local", "1"));
    result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(HasPass(result, "Exposure.Measure") && HasPass(result, "Exposure.BlurZ") &&
           HasPass(result, "Exposure.Apply"));
}

// Highlight protection is part of the metering (Adapt), not a pass: switched off (8 stops) or at its tightest
// (0), the frame keeps its passes, and the parameter keeps its range.
TEST(Exposure_HighlightProtectionKeepsThePasses)
{
    Headless h({"pathtracer", "exposure", "tonemap"});
    air::json::Value parameters = h.runner->FindFeature("exposure")->Parameters().ToJson();
    EXPECT(parameters["highlightStops"]["value"].AsNumber() == 1.0);
    for (const char* stops : {"8", "0"})
    {
        EXPECT(h.runner->SetParameter("exposure.highlightStops", stops));
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(HasPass(result, "Exposure.Measure") && HasPass(result, "Exposure.Adapt") &&
               HasPass(result, "Exposure.Apply"));
    }
    EXPECT(!h.runner->SetParameter("exposure.highlightStops", "-1"));
    EXPECT(!h.runner->SetParameter("exposure.highlightStops", "9"));
}

TEST(Exposure_StandsAsideForDisplayViewsAndTheFurnace)
{
    Headless h({"pathtracer", "exposure", "tonemap"});
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "1")); // normals: display-referred
    auto result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(!ContainsLine(result.commands, "BeginEvent 'Exposure."));

    EXPECT(h.runner->SetParameter("pathtracer.debugView", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.furnace", "1")); // its 0.18 must show as rendered
    result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(!ContainsLine(result.commands, "BeginEvent 'Exposure."));
    EXPECT(!h.runner->FindFeature("exposure")->GetStatus()["applied"].AsBool());

    EXPECT(h.runner->SetParameter("pathtracer.furnace", "0"));
    result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(HasPass(result, "Exposure.Apply"));
}

TEST(Exposure_ViewsAtAnyOutputSize)
{
    // A height that is no multiple of the grid's rows, and a grid cell the image's edge cuts.
    Headless h({"pathtracer", "exposure", "tonemap"}, 100, 37);
    for (const char* view : {"1", "2", "0"})
    {
        EXPECT(h.runner->SetParameter("exposure.view", view));
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(HasPass(result, "Exposure.Apply") && HasPass(result, "Tonemap"));
    }
    // Without a producer of slots::kExposure it takes the camera's.
    Headless alone({"exposure"});
    EXPECT(alone.Frame().validationErrors.empty());
}
