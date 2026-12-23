#include "TestFramework.h"

#include "Play.h"

namespace
{

constexpr game::Tuning kTuning{.walkSpeed = 2.0, .goalDistance = 10.0, .timeLimit = 8.0, .coins = 5};

air::json::Value Play(const char* text)
{
    return game::RunPlay(*air::json::Parse(text), kTuning);
}

} // namespace

TEST(Simulation_TheSameSeedAndInputGiveTheSameGame)
{
    game::Simulation first(kTuning, 7), second(kTuning, 7), other(kTuning, 8);
    bool differs = false;
    for (int step = 0; step < 240; ++step)
    {
        const game::Input input{.move = step % 50 < 40 ? 1.0 : -0.5};
        first.Step(input);
        second.Step(input);
        other.Step(input);
        EXPECT(first.Values() == second.Values());
        differs = differs || first.Values() != other.Values();
    }
    EXPECT(differs); // the seed places the coins
}

TEST(Simulation_TheTuningNamesTheNumberThatIsMissing)
{
    std::string error;
    const auto design = air::json::Parse(R"({"walker": {"speed": 1}, "course": {"length": "far"}})");
    EXPECT(!game::Tuning::Load(*design, error));
    EXPECT(error == "course.length is missing or not a number");
}

TEST(Play_ExpectationsHoldAtByAndAlways)
{
    const air::json::Value report = Play(R"({"seconds": 6, "input": [{"from": 0, "move": 1}], "expect": [
        {"at": 1, "value": "position", "min": 1.99, "max": 2.01},
        {"by": 5.1, "value": "won", "min": 1},
        {"always": true, "value": "lost", "max": 0}]})");
    EXPECT(report.Find("ok")->AsBool());
    EXPECT(report.Find("final")->Find("coins")->AsNumber() == 5.0);
    EXPECT(report.Find("timeline")->AsArray().size() == 6);
}

TEST(Play_AFailureSaysWhatItWasAndWhen)
{
    const air::json::Value report = Play(R"({"seconds": 9, "expect": [{"always": true, "value": "lost", "max": 0},
        {"by": 3, "value": "position", "min": 1}, {"at": 1, "value": "speed", "min": 0}]})");
    const auto& failures = report.Find("failures")->AsArray();
    EXPECT(!report.Find("ok")->AsBool() && failures.size() == 3);
    EXPECT(failures.size() == 3 && failures[0].AsString() == "the game has no value \"speed\"");
    EXPECT(failures.size() == 3 && failures[1].AsString() == "position >= 1 by 3 s: it was 0 at 3 s");
    EXPECT(failures.size() == 3 && failures[2].AsString() == "lost <= 0 always: it was 1 at 8 s");
}

TEST(Play_AMistakeInThePlayIsAFailure)
{
    for (const char* text :
         {R"({"seconds": 1})", R"({"seconds": 1, "expects": []})", R"({"expect": [{}]})",
          R"({"seconds": 1, "expect": [{"value": "won", "min": 1}]})",
          R"({"seconds": 1, "expect": [{"at": 1, "value": "won"}]})",
          R"({"seconds": 1, "expect": [{"at": 2, "value": "won", "min": 1}]})",
          R"({"seconds": 1, "input": [{"mvoe": 1}], "expect": [{"at": 1, "value": "won", "max": 0}]})"})
    {
        EXPECT(!Play(text).Find("ok")->AsBool());
    }
}
