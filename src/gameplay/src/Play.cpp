#include "air/gameplay/Play.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <initializer_list>
#include <limits>

namespace air::gameplay
{

namespace
{

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kLongestPlay = 3600.0; // s
constexpr size_t kMostFailures = 20;    // more say nothing new

// The value lies between `min` and `max` at a time, at some time until then, or always.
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

    std::string Describe() const
    {
        std::string text = !std::isfinite(max)   ? std::format("{} >= {:.4g}", value, min)
                           : !std::isfinite(min) ? std::format("{} <= {:.4g}", value, max)
                                                 : std::format("{:.4g} <= {} <= {:.4g}", min, value, max);
        return text + (when == When::At   ? std::format(" at {:.4g} s", time)
                       : when == When::By ? std::format(" by {:.4g} s", time)
                                          : " always");
    }
};

u64 StepAt(double seconds)
{
    return u64(std::llround(seconds / Session::kStep));
}

double Number(const json::Value& object, const char* name, double fallback)
{
    const json::Value* value = object.Find(name);
    return value ? value->AsNumber(fallback) : fallback;
}

// An unknown key is an error: a misspelt one would make a play that tests nothing. Empty: all are known.
std::string FindUnknown(const json::Value& object, std::initializer_list<std::string_view> known,
                        std::string_view where)
{
    for (const auto& [key, value] : object.AsObject())
    {
        if (std::find(known.begin(), known.end(), key) == known.end())
        {
            return std::format("{}: unknown key \"{}\"", where, key);
        }
    }
    return {};
}

std::string ReadSpan(const json::Value& entry, PlayInput::Span& span)
{
    if (!entry.Find("from") || !entry.Find("to") || !(Number(entry, "to", 0.0) > Number(entry, "from", 0.0)))
    {
        return "input: an entry lasts `from` one time `to` a later one";
    }
    span.from = Number(entry, "from", 0.0);
    span.to = Number(entry, "to", 0.0);
    for (const auto& [name, value] : entry.AsObject())
    {
        if (name == "from" || name == "to")
        {
            continue;
        }
        const json::Value::Array& axes = value.AsArray();
        if (axes.size() == 2 && axes[0].IsNumber() && axes[1].IsNumber())
        {
            span.actions[name] = {float(axes[0].AsNumber()), float(axes[1].AsNumber())};
        }
        else if (value.IsNumber() || value.IsBool())
        {
            span.actions[name] = {value.IsBool() ? float(value.AsBool()) : float(value.AsNumber()), 0.0f};
        }
        else
        {
            return std::format("input: {} is a number, true or [x, y]", name);
        }
    }
    return {};
}

std::string ReadExpectation(const json::Value& entry, double seconds, Expectation& expectation)
{
    if (std::string unknown = FindUnknown(entry, {"at", "by", "always", "value", "min", "max"}, "expect");
        !unknown.empty())
    {
        return unknown;
    }
    const json::Value* at = entry.Find("at");
    const json::Value* by = entry.Find("by");
    const json::Value* value = entry.Find("value");
    if (int(at != nullptr) + int(by != nullptr) + int(entry.Find("always") != nullptr) != 1)
    {
        return "expect: an entry has one of \"at\", \"by\" and \"always\"";
    }
    expectation.when = at ? Expectation::When::At : by ? Expectation::When::By : Expectation::When::Always;
    expectation.time = at ? at->AsNumber() : by ? by->AsNumber() : seconds;
    expectation.value = value ? value->AsString() : "";
    expectation.min = Number(entry, "min", -kInfinity);
    expectation.max = Number(entry, "max", kInfinity);
    if (!std::isfinite(expectation.min) && !std::isfinite(expectation.max))
    {
        return std::format("expect: \"{}\" has neither \"min\" nor \"max\"", expectation.value);
    }
    if (expectation.time > seconds)
    {
        return expectation.Describe() + ": the play ends before that";
    }
    return {};
}

// These say what is wrong with the play; empty: nothing.
std::string ReadInput(const json::Value& play, PlayInput& input)
{
    std::string fault = play.IsObject()
                            ? FindUnknown(play, {"schema", "about", "seed", "seconds", "input", "expect"}, "play")
                            : "a play is an object";
    if (!fault.empty())
    {
        return fault;
    }
    input.seed = u32(Number(play, "seed", 1.0));
    input.seconds = Number(play, "seconds", 0.0);
    if (!(input.seconds > 0.0) || input.seconds > kLongestPlay)
    {
        return std::format("\"seconds\" lies between 0 and {}", kLongestPlay);
    }
    if (const json::Value* entries = play.Find("input"))
    {
        for (const json::Value& entry : entries->AsArray())
        {
            if (fault = ReadSpan(entry, input.spans.emplace_back()); !fault.empty())
            {
                return fault;
            }
        }
    }
    return {};
}

std::string ReadExpectations(const json::Value& play, double seconds, std::vector<Expectation>& expectations)
{
    const json::Value* expect = play.Find("expect");
    if (!expect || expect->AsArray().empty())
    {
        return "\"expect\" is empty: a play says what must come of it";
    }
    for (const json::Value& entry : expect->AsArray())
    {
        if (std::string fault = ReadExpectation(entry, seconds, expectations.emplace_back()); !fault.empty())
        {
            return fault;
        }
    }
    return {};
}

json::Value ToJson(const std::map<std::string, double>& values)
{
    json::Value object = json::Value::MakeObject();
    for (const auto& [name, value] : values)
    {
        object[name] = value;
    }
    return object;
}

} // namespace

void PlayInput::Fill(u64 step, const Input& input, Actions& actions) const
{
    actions.assign(input.GetNames().size(), Axes{});
    for (const Span& span : spans)
    {
        const u64 first = StepAt(span.from);
        if (step <= first || step > std::max(StepAt(span.to), first + 1)) // a tap lasts a step at least
        {
            continue;
        }
        for (const auto& [name, value] : span.actions)
        {
            if (const int action = input.Find(name); action >= 0)
            {
                actions[action] = value;
            }
        }
    }
}

std::optional<PlayInput> ReadPlayInput(const json::Value& play, std::string& error)
{
    PlayInput input;
    error = ReadInput(play, input);
    return error.empty() ? std::optional(std::move(input)) : std::nullopt;
}

json::Value RunPlay(const json::Value& play, const SessionDesc& given)
{
    std::vector<std::string> failures;
    const auto fail = [&](std::string failure)
    {
        if (failures.size() < kMostFailures && std::find(failures.begin(), failures.end(), failure) == failures.end())
        {
            failures.push_back(std::move(failure));
        }
    };
    json::Value report = json::Value::MakeObject();
    const auto finish = [&]
    {
        report["ok"] = failures.empty();
        report["failures"] = json::Value::MakeArray();
        for (const std::string& failure : failures)
        {
            report["failures"].Push(failure);
        }
        return report;
    };

    PlayInput player;
    std::vector<Expectation> expectations;
    std::string fault = ReadInput(play, player);
    fault = fault.empty() ? ReadExpectations(play, player.seconds, expectations) : fault;
    if (!fault.empty())
    {
        fail(std::move(fault));
        return finish();
    }
    SessionDesc desc = given;
    desc.seed = player.seed;
    desc.onError = [&](const script::Error& error) { fail(error.message); };
    Session session(desc);
    if (!session.Start())
    {
        fail("the game does not start");
        return finish();
    }
    const Input& input = session.GetServices().GetInput();
    for (const PlayInput::Span& span : player.spans)
    {
        for (const auto& [name, value] : span.actions)
        {
            if (input.Find(name) < 0)
            {
                fail(std::format("input: no action is called \"{}\"", name));
                return finish();
            }
        }
    }

    json::Value timeline = json::Value::MakeArray();
    std::map<std::string, double> values;
    const u64 steps = StepAt(player.seconds);
    Actions actions;
    for (u64 step = 1; step <= steps; ++step)
    {
        player.Fill(step, input, actions);
        session.Step(actions);
        if (!session.IsRunning()) // it took too long, and has said so
        {
            break;
        }
        values = session.GetValues();
        for (Expectation& expectation : expectations)
        {
            if (expectation.settled)
            {
                continue;
            }
            const auto value = values.find(expectation.value);
            if (value == values.end())
            {
                fail(std::format("the game has no value \"{}\"", expectation.value));
                expectation.settled = true;
                continue;
            }
            const bool due = step >= StepAt(expectation.time);
            const bool holds = value->second >= expectation.min && value->second <= expectation.max;
            const bool judged = expectation.when == Expectation::When::At   ? due
                                : expectation.when == Expectation::When::By ? due || holds
                                                                            : !holds;
            if (judged && !holds)
            {
                fail(std::format("{}: it was {:.4g} at {:.4g} s", expectation.Describe(), value->second,
                                 session.GetTime()));
            }
            expectation.settled = judged;
        }
        if (step % StepAt(1.0) == 0)
        {
            timeline.Push(ToJson(values));
        }
    }
    report["final"] = ToJson(values);
    report["timeline"] = std::move(timeline);
    report["hash"] = session.GetHash();
    return finish();
}

} // namespace air::gameplay
