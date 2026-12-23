#include "Play.h"

#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>

namespace game
{

namespace
{

using air::json::Value;

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kLongestPlay = 3600.0; // s

struct Span
{
    double from = 0.0;
    double to = 0.0;
    Input input;
};

// One expectation: the value lies between `min` and `max` at a time, at some time until then, or always.
struct Expectation
{
    enum class When
    {
        At,
        By,
        Always
    };
    When when = When::Always;
    double time = 0.0;
    std::string value;
    double min = -kInfinity;
    double max = kInfinity;
    bool settled = false; // nothing left to look at
};

double Number(const Value& object, const char* name, double fallback)
{
    const Value* value = object.Find(name);
    return value ? value->AsNumber(fallback) : fallback;
}

std::string Text(double value)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.4g", value);
    return text;
}

std::string Describe(const Expectation& expectation)
{
    std::string text = expectation.value;
    text += std::isfinite(expectation.min) ? " >= " + Text(expectation.min) : "";
    text += std::isfinite(expectation.max) ? " <= " + Text(expectation.max) : "";
    switch (expectation.when)
    {
    case Expectation::When::At: return text + " at " + Text(expectation.time) + " s";
    case Expectation::When::By: return text + " by " + Text(expectation.time) + " s";
    case Expectation::When::Always: break;
    }
    return text + " always";
}

// An unknown key is an error: a misspelt one would otherwise make a play that tests nothing.
bool OnlyKeys(const Value& object, std::initializer_list<const char*> known, const char* where, std::string& error)
{
    for (const auto& [key, value] : object.AsObject())
    {
        bool found = false;
        for (const char* name : known)
        {
            found = found || key == name;
        }
        if (!found)
        {
            error = std::string(where) + ": unknown key \"" + key + "\"";
            return false;
        }
    }
    return true;
}

bool Read(const Value& play, std::vector<Span>& spans, std::vector<Expectation>& expectations, double& seconds,
          std::string& error)
{
    if (!OnlyKeys(play, {"schema", "about", "seed", "seconds", "input", "expect"}, "play", error))
    {
        return false;
    }
    seconds = Number(play, "seconds", 0.0);
    if (!(seconds > 0.0) || seconds > kLongestPlay)
    {
        error = "\"seconds\" must lie between 0 and " + Text(kLongestPlay);
        return false;
    }
    if (const Value* input = play.Find("input"))
    {
        for (const Value& entry : input->AsArray())
        {
            if (!OnlyKeys(entry, {"from", "to", "move"}, "input", error))
            {
                return false;
            }
            spans.push_back({Number(entry, "from", 0.0), Number(entry, "to", seconds), {Number(entry, "move", 0.0)}});
        }
    }
    const Value* expect = play.Find("expect");
    if (!expect || expect->AsArray().empty())
    {
        error = "\"expect\" is empty: a play states what must come of it";
        return false;
    }
    for (const Value& entry : expect->AsArray())
    {
        if (!OnlyKeys(entry, {"at", "by", "always", "value", "min", "max"}, "expect", error))
        {
            return false;
        }
        Expectation expectation;
        const Value* at = entry.Find("at");
        const Value* by = entry.Find("by");
        const Value* value = entry.Find("value");
        expectation.when = at ? Expectation::When::At : by ? Expectation::When::By : Expectation::When::Always;
        expectation.time = at ? at->AsNumber() : by ? by->AsNumber() : seconds;
        expectation.value = value ? value->AsString() : "";
        expectation.min = Number(entry, "min", -kInfinity);
        expectation.max = Number(entry, "max", kInfinity);
        if (int(at != nullptr) + int(by != nullptr) + int(entry.Find("always") != nullptr) != 1)
        {
            error = "an expectation has one of \"at\", \"by\" and \"always\"";
            return false;
        }
        if (!std::isfinite(expectation.min) && !std::isfinite(expectation.max))
        {
            error = "an expectation of \"" + expectation.value + "\" has neither \"min\" nor \"max\"";
            return false;
        }
        if (expectation.time > seconds)
        {
            error = Describe(expectation) + ": the play ends before that";
            return false;
        }
        expectations.push_back(expectation);
    }
    return true;
}

const double* Find(const std::vector<std::pair<std::string, double>>& values, const std::string& name)
{
    for (const auto& [key, value] : values)
    {
        if (key == name)
        {
            return &value;
        }
    }
    return nullptr;
}

Value ToJson(const std::vector<std::pair<std::string, double>>& values)
{
    Value object = Value::MakeObject();
    for (const auto& [key, value] : values)
    {
        object[key] = value;
    }
    return object;
}

} // namespace

Value RunPlay(const Value& play, const Tuning& tuning)
{
    Value report = Value::MakeObject();
    Value failures = Value::MakeArray();
    std::vector<Span> spans;
    std::vector<Expectation> expectations;
    double seconds = 0.0;
    std::string error;
    if (!Read(play, spans, expectations, seconds, error))
    {
        failures.Push(error);
        report["ok"] = false;
        report["failures"] = failures;
        return report;
    }

    Simulation simulation(tuning, air::u64(Number(play, "seed", 1.0)));
    Value timeline = Value::MakeArray();
    const auto steps = air::u64(std::llround(seconds / kStepSeconds));
    const auto stepsASecond = air::u64(std::llround(1.0 / kStepSeconds));
    for (air::u64 step = 1; step <= steps; ++step)
    {
        const double begin = double(step - 1) * kStepSeconds;
        Input input;
        for (const Span& span : spans)
        {
            if (begin >= span.from && begin < span.to)
            {
                input = span.input;
            }
        }
        simulation.Step(input);
        const auto values = simulation.Values();
        for (Expectation& expectation : expectations)
        {
            if (expectation.settled)
            {
                continue;
            }
            const double* value = Find(values, expectation.value);
            if (!value)
            {
                failures.Push("the game has no value \"" + expectation.value + "\"");
                expectation.settled = true;
                continue;
            }
            const bool due = step >= air::u64(std::llround(expectation.time / kStepSeconds));
            const bool holds = *value >= expectation.min && *value <= expectation.max;
            const bool judged = expectation.when == Expectation::When::At   ? due
                                : expectation.when == Expectation::When::By ? due || holds
                                                                            : !holds;
            if (judged && !holds)
            {
                failures.Push(Describe(expectation) + ": it was " + Text(*value) + " at " +
                              Text(double(step) * kStepSeconds) + " s");
            }
            expectation.settled = judged;
        }
        if (step % stepsASecond == 0)
        {
            timeline.Push(ToJson(values));
        }
    }
    report["ok"] = failures.AsArray().empty();
    report["failures"] = failures;
    report["final"] = ToJson(simulation.Values());
    report["timeline"] = timeline;
    return report;
}

} // namespace game
