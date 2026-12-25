// The particles feature (docs/architecture.md §8.44): what a pixel gets through overlapping particles
// (ParticleBlend.hlsli) and what is drawn of a crowd (ParticleCrowd.hlsli) against numbers, and its passes on the Null
// backend.

#include "../shaders/ParticleDrawShared.h"
#include "TestHelpers.h"
#include "air/renderer/shader/HlslCompat.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <random>
#include <vector>

using namespace airtest;

namespace air::particles_test
{
using namespace air::hlsl;
#include "../shaders/ParticleBlend.hlsli"
#include "../shaders/ParticleCrowd.hlsli"
} // namespace air::particles_test

namespace
{

using air::u32;
using air::u64;
using air::hlsl::float3;
using namespace air::particles_test;

// A particle as a pixel sees it: where along the view it begins and ends, its optical depth and its light.
struct Range
{
    float front = 0.0f;
    float end = 0.0f;
    float tau = 0.0f;
    float3 glow;
};

struct Seen
{
    double light = 0.0; // (the green)
    double transmittance = 1.0;
};

Seen Blend(std::vector<Range> ranges, float surface)
{
    std::stable_sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.front < b.front; });
    ParticleBlend b = ParticleBlendBegin();
    for (const Range& r : ranges)
    {
        if (r.front >= surface)
        {
            break;
        }
        ParticleBlendTo(b, r.front);
        ParticleBlendAdd(b, r.end, r.tau, r.glow);
    }
    ParticleBlendTo(b, surface);
    return {b.light.y, b.transmittance};
}

// The same summed over small steps of depth.
Seen Sum(const std::vector<Range>& ranges, float surface, u32 steps = 8000)
{
    Seen s;
    const double dx = double(surface) / steps;
    for (u32 i = 0; i < steps; ++i)
    {
        const double x = (i + 0.5) * dx;
        double extinction = 0.0;
        double light = 0.0;
        for (const Range& r : ranges)
        {
            if (x >= r.front && x < r.end)
            {
                extinction += r.tau / double(r.end - r.front);
                light += r.glow.y / double(r.end - r.front);
            }
        }
        s.light += s.transmittance * light * dx * (1.0 - 0.5 * extinction * dx);
        s.transmittance *= std::exp(-extinction * dx);
    }
    return s;
}

std::vector<Range> Crowd(std::mt19937& random, u32 count, float thickest)
{
    const auto between = [&random](float a, float b) { return std::uniform_real_distribution<float>(a, b)(random); };
    std::vector<Range> ranges(count);
    for (Range& r : ranges)
    {
        r.front = between(5.0f, 8.0f);
        r.end = r.front + between(0.5f, 2.0f);
        r.tau = between(0.05f, thickest);
        const float albedo = between(0.1f, 1.0f);
        r.glow = float3(albedo * 0.5f, albedo, albedo * 2.0f) * r.tau;
    }
    return ranges;
}

} // namespace

// The integral over depth, exactly for as many at once as it keeps apart, all but for a crowd, also where a surface
// stands among them.
TEST(Particles_BlendIsTheIntegralOverDepth)
{
    std::mt19937 random(7);
    for (const u32 count : {1u, 2u, 5u, 16u, 64u})
    {
        double worst = 0.0;
        for (u32 trial = 0; trial < 20; ++trial)
        {
            const std::vector<Range> ranges = Crowd(random, count, count < 16 ? 1.2f : 0.4f);
            for (const float surface : {7.0f, 20.0f})
            {
                const Seen exact = Sum(ranges, surface);
                const Seen seen = Blend(ranges, surface);
                worst = std::max({worst, std::abs(seen.light - exact.light) / std::max(exact.light, 0.02),
                                  std::abs(seen.transmittance - exact.transmittance)});
            }
        }
        EXPECT(worst < (count <= 5 ? 0.004 : 0.025));
    }
}

// Behind all of them what is left is their optical depth's, however many there are.
TEST(Particles_BlendKeepsTheOpacity)
{
    std::mt19937 random(11);
    for (const u32 count : {3u, 9u, 40u})
    {
        const std::vector<Range> ranges = Crowd(random, count, 0.3f);
        float tau = 0.0f;
        for (const Range& r : ranges)
        {
            tau += r.tau;
        }
        const double left = std::exp(-double(tau));
        EXPECT(std::abs(Blend(ranges, 30.0f).transmittance - left) < 1e-4 + 1e-3 * left);
    }
}

// Nothing pops: which of two that begin together comes first is all the same, and one that passes through a crowd, or
// that a surface passes through, changes the pixel no faster than it moves.
TEST(Particles_BlendDoesNotPop)
{
    std::mt19937 random(3);
    std::vector<Range> pair = Crowd(random, 2, 1.0f);
    pair[1].front = pair[0].front;
    const Seen one = Blend(pair, 20.0f);
    std::swap(pair[0], pair[1]);
    const Seen other = Blend(pair, 20.0f);
    EXPECT(std::abs(one.light - other.light) < 1e-5 && std::abs(one.transmittance - other.transmittance) < 1e-5);

    for (const u32 count : {4u, 24u})
    {
        std::vector<Range> ranges = Crowd(random, count, 0.4f);
        const float moving = ranges[0].end - ranges[0].front;
        const u32 steps = 4000;
        const float step = 6.0f / float(steps);
        // An optical depth of 0.4 over half a metre, of 0.8 nits per unit: no more than this per metre.
        const double fastest = 0.4 / 0.5 * 2.0;
        const double pop = count <= 5 ? 0.0 : 0.01; // (two joined that were others before)
        double before = 0.0;
        for (u32 i = 0; i <= steps; ++i)
        {
            ranges[0].front = 4.0f + float(i) * step;
            ranges[0].end = ranges[0].front + moving;
            const double light = Blend(ranges, 20.0f).light;
            EXPECT(i == 0 || std::abs(light - before) < fastest * step + pop + 1e-5);
            before = light;
        }
        for (u32 i = 0; i <= steps; ++i)
        {
            const double light = Blend(ranges, 4.0f + float(i) * step).light;
            EXPECT(i == 0 || std::abs(light - before) < double(count) * fastest * step + pop + 1e-5);
            before = i == 0 ? light : before;
            before = light;
        }
    }
}

// A splat drawn for others hides as much as all of them would: by the measure the shaders go by, and nearly so by the
// profile a disc has (ParticleLooks.hlsli). Thicker does where that is enough, larger for the rest.
TEST(Particles_DrawnForOthersHidesAsMuch)
{
    const auto disc = [](float tau)
    {
        double sum = 0.0;
        constexpr u32 kRings = 1000;
        for (u32 i = 0; i < kRings; ++i)
        {
            const double w = 1.0 - (i + 0.5) / kRings; // evenly over the area
            sum += 1.0 - std::exp(-double(tau) * w * w);
        }
        return sum / kRings;
    };
    for (const float tau : {0.002f, 0.009f, 0.011f, 0.1f, 0.5f, 1.0f, 2.0f, 3.0f, 8.0f})
    {
        EXPECT(std::abs(DepthOfCover(CoverOf(tau)) / tau - 1.0f) < (tau <= 3.0f ? 0.012f : 0.03f));
        for (const float share : {0.95f, 0.5f, 0.25f, 0.05f})
        {
            float thicker = tau;
            const float larger = Thicken(thicker, share);
            EXPECT(thicker >= 0.99f * tau && larger >= 1.0f && (larger == 1.0f || thicker >= 2.9f));
            EXPECT(std::abs(CoverOf(thicker) * larger * share / CoverOf(tau) - 1.0f) < 0.012f);
            EXPECT(std::abs(disc(thicker) * double(larger * share) / disc(tau) - 1.0) < 0.12);
        }
    }
}

// Of more particles than there is room for, as many are drawn as there is, beside the others that are all drawn.
TEST(Particles_ThereIsRoomForACrowd)
{
    for (const u32 capacity : {1024u, 1u << 20})
    {
        for (const u32 others : {0u, 700u, capacity / 2})
        {
            const u32 room = RoomBeside(others, capacity);
            for (const u32 seen : {room, room + 1, room * 3, capacity * 9})
            {
                const double drawn = double(seen) * double(SeenShare(seen, room));
                EXPECT(others + drawn + 3.9 * std::sqrt(drawn) <= capacity && drawn > 0.77 * room);
            }
            // One more of either and nothing jumps.
            const u32 most = u32(MostSeen(room));
            EXPECT(SeenShare(most, room) == 1.0f && SeenShare(most + 1, room) > 1.0f - 2.0f / float(most));
            for (const u32 seen : {most, most + 40})
            {
                const float jump = SeenShare(seen, room) - SeenShare(seen, RoomBeside(others + 1, capacity));
                EXPECT(jump >= 0.0f && jump < 2.0f / float(most));
            }
        }
        EXPECT(RoomBeside(capacity * 2, capacity) == 1);
    }
    // Where there is hardly any (many small emitters beside them) a few are, not all of them.
    for (const u32 capacity : {1u, 8u, 17u})
    {
        const float share = SeenShare(capacity * 4, capacity);
        EXPECT(share > 0.0f && share <= 0.25f && DrawnOf(0.99f, share) == 0.0f && MeanDrawn(share) > 0.0f);
    }
    // As the share changes none comes or goes at once, and what is drawn of them on average is what it is drawn for.
    for (const float share : {0.02f, 0.3f, 0.7f, 0.999f})
    {
        double sum = 0.0;
        constexpr u32 kSteps = 100000;
        for (u32 i = 0; i < kSteps; ++i)
        {
            sum += double(DrawnOf((float(i) + 0.5f) / kSteps, share)) / kSteps;
        }
        EXPECT(std::abs(sum / double(MeanDrawn(share)) - 1.0) < 1e-3);
        EXPECT(DrawnOf(0.0f, share) == 1.0f && DrawnOf(share, share) == 0.0f);
    }
    EXPECT(DrawnOf(0.9999f, 1.0f) == 1.0f && MeanDrawn(1.0f) == 1.0f);
}

// By chance more of them are drawn than on average: their tiles' lists hold those as well, also in a small frame.
TEST(Particles_ThereIsRoomForChance)
{
    std::mt19937 random(7);
    for (const u32 budget : {600u, 5632u, 100000u})
    {
        const u32 splats = budget * 2 / 9; // nine entries each, of which every other one is drawn
        u32 most = 0;
        for (u32 frame = 0; frame < 300; ++frame)
        {
            u32 entries = 0;
            for (u32 i = 0; i < splats; ++i)
            {
                entries += (random() & 1u) != 0 ? 9 : 0;
            }
            most = std::max(most, entries);
        }
        EXPECT(most > budget && float(most) <= RoomFor(float(budget)));
    }
}

namespace
{

// A splat by what the shaders weigh it by (ParticleDraw.hlsli, SplatCost).
struct Weighed
{
    float cost = 0.0f;
    float takes = 0.0f; // of that: a part of it is hidden
    float touched = 0.0f;
    float opacity = 0.0f;
};

Weighed Weigh(float across, float opacity, bool soft, float seen = 1.0f)
{
    const float tiles = (across + 1.0f) * (across + 1.0f);
    const float each = CostOfEntry(opacity, soft ? 1.0f : 0.0f, across);
    return {tiles * each, tiles * each * seen, tiles * seen, opacity};
}

// What of a frame's splats is drawn: how many entries they take, and what is drawn of the first of them.
struct Drawn
{
    double entries = 0.0;
    float share = 1.0f;
};

Drawn Draw(const std::vector<Weighed>& splats, u32 shift, float budget, float faintBudget)
{
    CrowdCosts costs{};
    double faint = 0.0;
    std::mt19937 random(3);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    for (const Weighed& s : splats)
    {
        const u32 bin = std::min(u32(std::bit_width(std::max(u32(s.cost), 1u))) - 1, kCostBins - 1);
        costs.entries[bin] += u32(s.takes / float(1u << shift) + uniform(random));
        costs.parts[bin] += u32(s.takes / s.cost * kCostParts + uniform(random));
        faint += s.opacity < kFaint ? double(s.touched) : 0.0;
    }
    const float most = MostCost(costs, shift, budget);
    Drawn d;
    for (const Weighed& s : splats)
    {
        const float share = std::min(most / s.cost, 1.0f) * FaintShare(float(faint), faintBudget, s.opacity);
        d.entries += double(share) * double(s.touched);
        d.share = &s == &splats.front() ? share : d.share;
    }
    return d;
}

} // namespace

// Every tile has room for all that its nodes note of the smoke in it, however many others need as much: a frame full of
// smoke and snow is as fine in the last of them as in the first.
TEST(Particles_EveryTileHasRoomForItsNotes)
{
    using air::particles::gpu::DepthCells;
    using air::particles::gpu::kDepthNotes;
    for (u32 cells = air::particles::gpu::kNodeCells; cells > 1; cells /= 2)
    {
        for (u32 depths = 0; depths <= air::particles::gpu::kNodeDepths; ++depths)
        {
            const u32 noting = DepthCells(cells, depths);
            EXPECT((noting + 1) * (noting + 1) * depths <= kDepthNotes);
            EXPECT(noting > 1 && cells % noting == 0);
            EXPECT(depths > 3 || noting == cells); // a surface or two amid the smoke: as finely as behind it
        }
    }
}

// Where splats cost too much, they are thinned out until they take what there is room for: the large ones, whose crowd
// it is, and not the few small ones among them; of faint ones only so many that those drawn are no longer faint.
TEST(Particles_TheLargeOnesOfACrowdThinOut)
{
    constexpr float kBudget = 2.0e6f;
    constexpr float kFaintBudget = 1.0e6f;
    std::mt19937 random(11);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    const auto crowd = [&](u32 count, float from, float to, float opacity, bool soft)
    {
        std::vector<Weighed> splats = {Weigh(0.5f, 1.0f, false)}; // a spark
        for (u32 i = 0; i < count; ++i)
        {
            splats.push_back(Weigh(from * std::pow(to / from, uniform(random)), opacity, soft, uniform(random)));
        }
        return splats;
    };
    // As many as there is room for are all drawn: small ones by the million, and ones that hide each other.
    EXPECT(Draw(crowd(300000, 0.1f, 1.0f, 0.6f, false), 0, kBudget, kFaintBudget).share == 1.0f);
    Drawn d = Draw(crowd(20000, 10.0f, 20.0f, 1.0f, true), 3, kBudget, kFaintBudget);
    EXPECT(d.share == 1.0f && d.entries > 2.0 * kBudget / 2.5);
    // Pictures that fill the view: they are cut down to the budget, the spark stays.
    for (const u32 shift : {0u, 3u})
    {
        d = Draw(crowd(20000, 20.0f, 90.0f, 1.0f, false), shift, kBudget, kFaintBudget);
        EXPECT(d.share == 1.0f && d.entries < 1.01 * kBudget && d.entries > 0.8 * kBudget);
    }
    // Faint ones: down to their own budget on top of what they cost, or until they are not faint any more.
    for (const float opacity : {0.001f, 0.02f, 0.09f})
    {
        d = Draw(crowd(20000, 20.0f, 90.0f, opacity, true), 3, kBudget, kFaintBudget);
        EXPECT(d.share == 1.0f && d.entries < 1.01 * double(kBudget + kFaintBudget));
        EXPECT(d.entries > 0.4 * kFaintBudget);
    }
    EXPECT(FaintShare(kFaintBudget, kFaintBudget, 0.01f) == 1.0f && FaintShare(1e9f, 1.0f, kFaint) == 1.0f);
    EXPECT(FaintShare(1e9f, 1.0f, 0.25f * kFaint) == 0.25f);
    EXPECT(MostCost(CrowdCosts{}, 0, kBudget) >= 1e30f); // nothing there
    // Those around the eye do not hide each other, and as it comes out of them their cost does not jump.
    EXPECT(CostOfEntry(1.0f, Hidden(-0.02f, 2.0f), 30.0f) == 1.0f);
    EXPECT(CostOfEntry(1.0f, Hidden(0.5f, 2.0f), 30.0f) == CostOfEntry(1.0f, 1.0f, 30.0f));
    float before = 1.0f;
    for (float away = 0.0f; away < 0.6f; away += 0.01f)
    {
        const float cost = CostOfEntry(1.0f, Hidden(away, 2.0f), 30.0f);
        EXPECT(cost <= before && cost > before - 0.02f);
        before = cost;
    }
}

namespace
{

// A scene, the Cornell box, with an emitter of every look a sprite has.
void ParticleScene(Headless& h, air::renderer::SceneDesc desc = air::scenes::MakeCornellBox())
{
    using air::renderer::ParticleLook;
    for (const ParticleLook look : {ParticleLook::Soft, ParticleLook::Image, ParticleLook::Smoke, ParticleLook::Streak,
                                    ParticleLook::Spray, ParticleLook::Flame})
    {
        air::renderer::ParticleEmitter e;
        e.look = look;
        e.position = {0.0f, 0.5f, 0.0f};
        e.rate = 100.0f;
        e.speed = 1.0f;
        e.warmUp = 0.5f;
        e.material = look == ParticleLook::Image ? 0 : -1;
        desc.particles.emitters.push_back(e);
    }
    h.scene = std::make_unique<air::renderer::Scene>(*h.device, std::move(desc));
    h.scene->SetTimeStep(1.0f / 60.0f);
}

constexpr const char* kPasses[] = {"Clear", "TileDepth", "Project", "Light", "Lists",
                                   "Bin",   "Sort",      "Soft",    "Plain", "Rich"};

} // namespace

// A scene's sprites take their passes after the frame was resolved, in order; the folds' noise once. A scene without
// particles, or with the feature off, takes none and asks for nothing.
TEST(Particles_DrawnOverTheFrame)
{
    Headless h({"raytracing", "particles", "tonemap"});
    auto result = h.Frame(); // the plain Cornell box
    EXPECT(result.validationErrors.empty());
    EXPECT(!ContainsLine(result.commands, "BeginEvent 'Particles."));
    EXPECT(result.graphText.find("Frame.ViewDepth") == std::string::npos);

    ParticleScene(h);
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "false"));
    result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(ContainsLine(result.commands, "BeginEvent 'Particles.Noise'"));
    result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(!ContainsLine(result.commands, "BeginEvent 'Particles.Noise'"));
    size_t at = 0;
    const auto next = [&](const std::string& what)
    {
        while (at < result.commands.size() && result.commands[at].find(what) == std::string::npos)
        {
            ++at;
        }
        return at < result.commands.size();
    };
    EXPECT(next("BeginEvent 'Frame.Resolve'"));
    for (const char* pass : kPasses)
    {
        EXPECT(next(std::string("BeginEvent 'Particles.") + pass + "'"));
    }
    EXPECT(next("BeginEvent 'Tonemap"));
    // Whatever looks a size up in the emitters' curves waits for their upload.
    const size_t project = result.graphText.find("Particles.Project");
    EXPECT(project != std::string::npos &&
           result.graphText.find("Particles.Curves", project) < result.graphText.find("Particles.Lists", project));

    // Paused they are still there.
    h.scene->SetTimeStep(0.0f);
    result = h.Frame();
    EXPECT(result.validationErrors.empty() && ContainsLine(result.commands, "BeginEvent 'Particles.Rich'"));
    EXPECT(h.runner->SetParameter("particles.enabled", "false"));
    result = h.Frame();
    EXPECT(result.validationErrors.empty() && !ContainsLine(result.commands, "BeginEvent 'Particles.Rich'"));
}

// Where there may be more than are drawn at once, those of the emitters with the most that the camera sees are counted
// first, for a share of them to be drawn for all.
TEST(Particles_CountedWhereThereAreTooMany)
{
    Headless h({"raytracing", "particles", "tonemap"});
    air::renderer::SceneDesc desc = air::scenes::MakeCornellBox();
    desc.particles.emitters.resize(3);
    desc.particles.emitters[0].bursts = {{.count = 3000}};
    desc.particles.emitters[2].bursts = {{.count = 400}}; // a fire beside the storm
    h.scene = std::make_unique<air::renderer::Scene>(*h.device, std::move(desc));
    h.scene->SetTimeStep(1.0f / 60.0f);
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "false"));
    const auto counts = [&]
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty() && ContainsLine(result.commands, "BeginEvent 'Particles.Project'"));
        return ContainsLine(result.commands, "BeginEvent 'Particles.Count'");
    };
    const auto crowds = [&] { return h.runner->FindFeature("particles")->GetStatus()["crowds"].AsNumber(); };
    EXPECT(!counts() && crowds() == 0);
    EXPECT(h.runner->SetParameter("particles.maxSplats", "1024"));
    EXPECT(counts() && crowds() == 1); // the fire is all drawn
    EXPECT(h.runner->SetParameter("particles.maxSplats", "4096"));
    EXPECT(!counts() && crowds() == 0);
    EXPECT(h.runner->SetParameter("particles.maxSplats", "3500")); // all would fit: they thin out before they do not
    EXPECT(counts() && crowds() == 1);
}

// The sun of a hybrid frame reaches them as far as its shadow maps say: they ask for the pages they lie in, after the
// pixels did, and their light reads them. Under a camera that stands, for which the maps have nothing left to render,
// they ask every fourth frame. No other frame has maps for them.
TEST(Particles_LitFromTheShadowMaps)
{
    Headless h({"raytracing", "particles", "tonemap"});
    ParticleScene(h, BuiltinScene("sunset"));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "false"));
    EXPECT(h.runner->SetParameter("raytracing.hybrid", "true"));
    auto result = h.Frame();
    for (const std::string& e : result.validationErrors)
    {
        std::fprintf(stderr, "  %s\n", e.c_str());
    }
    EXPECT(result.validationErrors.empty());
    const size_t mark = result.graphText.find("VirtualShadow.MarkParticles");
    EXPECT(mark != std::string::npos && mark < result.graphText.find("VirtualShadow.Update"));
    const auto lightReads = [&](const char* what)
    {
        const size_t light = result.graphText.find("Particles.Light");
        const size_t end = result.graphText.find("Particles.Bin", light);
        return result.graphText.substr(light, end - light).find(what) != std::string::npos;
    };
    EXPECT(lightReads("VirtualShadow.Atlas") && lightReads("VirtualShadow.State"));
    EXPECT(result.graphText.find("Particles.Curves", mark) < result.graphText.find("VirtualShadow.Update"));
    u32 asked = 0;
    for (u32 i = 0; i < 32; ++i)
    {
        result = h.Frame();
        EXPECT(result.validationErrors.empty());
        asked += i >= 16 && ContainsLine(result.commands, "BeginEvent 'VirtualShadow.MarkParticles'") ? 1u : 0u;
        EXPECT(lightReads("VirtualShadow.Atlas"));
    }
    EXPECT(asked == 4);
    EXPECT(h.runner->SetParameter("particles.enabled", "false"));
    h.camera.position.x += 0.5f;
    result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(ContainsLine(result.commands, "BeginEvent 'VirtualShadow.Mark'"));
    EXPECT(!ContainsLine(result.commands, "BeginEvent 'VirtualShadow.MarkParticles'"));
    EXPECT(h.runner->SetParameter("particles.enabled", "true"));
    EXPECT(h.runner->SetParameter("raytracing.hybrid", "false"));
    result = h.Frame();
    EXPECT(result.validationErrors.empty() && !lightReads("VirtualShadow"));
}

// Under clouds a particle gets as much of the sun and the sky as they leave, from the maps the frame made of them.
TEST(Particles_LitThroughTheClouds)
{
    Headless h({"raytracing", "particles", "tonemap"});
    air::renderer::SceneDesc desc = BuiltinScene("sunset");
    ParticleScene(h, desc);
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "false"));
    air::renderer::FrameResult result;
    const auto lightReads = [&](const char* what)
    {
        result = h.Frame();
        EXPECT(result.validationErrors.empty());
        const size_t light = result.graphText.find("Particles.Light");
        const size_t end = result.graphText.find("Particles.Bin", light);
        return result.graphText.substr(light, end - light).find(what) != std::string::npos;
    };
    EXPECT(!lightReads("Clouds."));
    desc.clouds.enabled = true;
    h.device->WaitIdle();
    ParticleScene(h, desc);
    EXPECT(lightReads("Clouds.ShadowMap") && lightReads("Clouds.SkyMap"));
    // Also over an accumulated image that is complete: those of the last frame that traced.
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "true"));
    EXPECT(h.runner->SetParameter("raytracing.cloudMarch", "2"));
    EXPECT(h.runner->SetParameter("raytracing.targetSamples", "2"));
    for (u32 i = 0; i < 6; ++i)
    {
        EXPECT(lightReads("Clouds.ShadowMap") && lightReads("Clouds.SkyMap"));
    }
    EXPECT(h.runner->FindFeature("raytracing")->GetStatus()["converged"].AsBool());
}

// Over an accumulated image that is complete, and gives no view depth any more, they go on with the last one it gave.
TEST(Particles_DrawnOverAFinishedImage)
{
    Headless h({"raytracing", "particles", "tonemap"});
    ParticleScene(h);
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "true"));
    EXPECT(h.runner->SetParameter("raytracing.targetSamples", "2"));
    EXPECT(h.runner->SetParameter("raytracing.spp", "1"));
    const auto drawn = [&h]
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        return ContainsLine(result.commands, "BeginEvent 'Particles.Rich'");
    };
    for (u32 i = 0; i < 6; ++i)
    {
        EXPECT(drawn());
    }
    // Turned on over a complete image that never gave any: it starts again, once.
    EXPECT(h.runner->SetParameter("particles.enabled", "false"));
    h.camera.position.x += 0.1f;
    for (u32 i = 0; i < 6; ++i)
    {
        EXPECT(!drawn());
    }
    const auto complete = [&h] { return h.runner->FindFeature("raytracing")->GetStatus()["converged"].AsBool(); };
    EXPECT(complete());
    EXPECT(h.runner->SetParameter("particles.enabled", "true"));
    EXPECT(drawn() && !complete());
    for (u32 i = 0; i < 6; ++i)
    {
        EXPECT(drawn());
    }
    EXPECT(complete());
    // Without guides it gives none however often it is traced, and is finished all the same: the depth it gave before
    // does until the camera moves.
    EXPECT(h.runner->SetParameter("raytracing.guides", "false"));
    EXPECT(drawn());
    h.camera.position.x += 0.1f;
    for (u32 i = 0; i < 8; ++i)
    {
        EXPECT(!drawn());
        EXPECT(complete() == (i > 0));
    }
    EXPECT(h.runner->SetParameter("raytracing.guides", "true"));

    // Born over a complete image, they find the depth it gave before there were any.
    air::renderer::SceneDesc desc = air::scenes::MakeCornellBox();
    air::renderer::ParticleEmitter late;
    late.rate = 0.0f;
    late.bursts = {{.at = 0.2f, .count = 100}};
    desc.particles.emitters.push_back(late);
    h.device->WaitIdle();
    h.scene = std::make_unique<air::renderer::Scene>(*h.device, std::move(desc));
    h.scene->SetTimeStep(1.0f / 60.0f);
    for (u32 i = 0; i < 10; ++i)
    {
        EXPECT(!drawn());
    }
    EXPECT(complete());
    bool seen = false;
    for (u32 i = 0; i < 10; ++i)
    {
        seen = drawn() || seen;
        EXPECT(complete());
    }
    EXPECT(seen);
}

// The fog that lies in front of them dims them: its froxels come over the blackboard.
TEST(Particles_InTheFog)
{
    Headless h({"raytracing", "particles", "tonemap"});
    air::renderer::SceneDesc desc = air::scenes::MakeCornellBox();
    desc.fog.layer = {.enabled = true, .density = 0.05f};
    air::renderer::ParticleEmitter e;
    e.rate = 50.0f;
    desc.particles.emitters.push_back(e);
    h.scene = std::make_unique<air::renderer::Scene>(*h.device, std::move(desc));
    h.scene->SetTimeStep(1.0f / 60.0f);
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "false"));
    for (u32 i = 0; i < 2; ++i)
    {
        auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        const size_t light = result.graphText.find("Particles.Light");
        EXPECT(light != std::string::npos && result.graphText.find("Fog.Light", light) != std::string::npos);
    }
}
