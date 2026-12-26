#include "air/gameplay/Tool.h"

#include "Bench.h"

#include "air/core/Json.h"
#include "air/core/TaskSystem.h"
#include "air/gameplay/Play.h"
#include "air/script/Check.h"
#include "air/script/Tests.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace air::gameplay
{

namespace
{

namespace fs = std::filesystem;

constexpr int kExitOk = 0;
constexpr int kExitFailed = 1;
constexpr int kExitUsage = 2;
constexpr double kLongestCall = 30.0; // s: an endless loop in a test or a play ends as an error

struct Request
{
    const script::Api& api;
    std::vector<std::string_view> plain; // DIR and what follows it
    std::map<std::string_view, std::string_view> options;
    std::map<std::string, fs::path> aliases;
    LevelLoader level;

    std::string_view Get(std::string_view option) const
    {
        const auto found = options.find(option);
        return found == options.end() ? std::string_view() : found->second;
    }
    std::shared_ptr<const script::Source> OpenScripts() const { return script::OpenFolder(plain[0], aliases); }
    SessionDesc GetSession(std::shared_ptr<const script::Source> scripts) const
    {
        return {.scripts = std::move(scripts),
                .assets = Get("--assets"),
                .level = level,
                .api = &api,
                .callLimit = kLongestCall};
    }
};

void Print(std::string_view text)
{
    std::fwrite(text.data(), 1, text.size(), stdout);
}

int Fail(const std::string& message)
{
    std::fputs((message + "\n").c_str(), stderr);
    return kExitUsage;
}

int WriteFile(const fs::path& path, std::string_view text)
{
    std::ofstream file(path, std::ios::binary);
    file.write(text.data(), std::streamsize(text.size()));
    file.close();
    return file ? kExitOk : Fail(std::format("{}: cannot be written", path.generic_string()));
}

double MillisecondsSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

std::string Count(size_t count, std::string_view what)
{
    return std::format("{} {}{}", count, what, count == 1 ? "" : "s");
}

// Checks, prints what was found and the line that sums it up.
script::CheckResult CheckAndPrint(const script::Source& scripts, const script::Api& api)
{
    const auto start = std::chrono::steady_clock::now();
    script::CheckResult result = script::CheckScripts(scripts, api);
    size_t errors = 0;
    for (const script::Finding& finding : result.findings)
    {
        errors += finding.error;
        Print(std::format("{}:{}:{}: {}: {}\n", finding.file, finding.line, finding.column,
                          finding.error ? "error" : "warning", finding.message));
    }
    const size_t warnings = result.findings.size() - errors;
    Print(errors ? std::format("FAIL ({}, {})\n", Count(errors, "error"), Count(warnings, "warning"))
                 : std::format("ok ({}, {}{:.0f} ms)\n", Count(result.files, "file"),
                               warnings ? Count(warnings, "warning") + ", " : "", MillisecondsSince(start)));
    return result;
}

int Check(const Request& request)
{
    const std::shared_ptr<const script::Source> scripts = request.OpenScripts();
    if (!scripts)
    {
        return kExitUsage;
    }
    const script::CheckResult result = CheckAndPrint(*scripts, request.api);
    if (const std::string_view file = request.Get("--json"); !file.empty())
    {
        json::Value report;
        report["passed"] = result.Passed();
        report["files"] = result.files;
        report["findings"] = json::Value::MakeArray();
        for (const script::Finding& finding : result.findings)
        {
            json::Value entry;
            entry["file"] = finding.file;
            entry["line"] = finding.line;
            entry["column"] = finding.column;
            entry["severity"] = finding.error ? "error" : "warning";
            entry["message"] = finding.message;
            report["findings"].Push(std::move(entry));
        }
        if (WriteFile(file, report.Dump() + "\n") != kExitOk)
        {
            return kExitUsage;
        }
    }
    return result.Passed() ? kExitOk : kExitFailed;
}

// Reads the level of the game in main.luau, before plays or tests that run side by side would each do it.
void ReadLevel(const Request& request, const std::shared_ptr<const script::Source>& scripts)
{
    SessionDesc desc = request.GetSession(scripts);
    desc.onError = [](const script::Error&) {}; // whoever plays it says so
    Session session(desc);
    const std::optional<StageSetup> setup = request.level ? session.ReadSetup() : std::nullopt;
    if (setup && setup->solidLevel && !setup->level.empty())
    {
        physics::World world;
        request.level(*setup, world);
    }
}

int Test(const Request& request)
{
    const std::shared_ptr<const script::Source> scripts = request.OpenScripts();
    if (!scripts)
    {
        return kExitUsage;
    }
    const auto start = std::chrono::steady_clock::now();
    ReadLevel(request, scripts);
    const std::vector<script::TestResult> results =
        script::RunTests({.vm = {.api = &request.api, .callLimit = kLongestCall},
                          .scripts = scripts,
                          .filter = std::string(request.plain.size() > 1 ? request.plain[1] : ""),
                          .prepare = PrepareTests({.assets = request.Get("--assets"), .level = request.level})});
    size_t failed = 0;
    std::set<std::string> files;
    for (const script::TestResult& result : results)
    {
        files.insert(result.file);
        if (!result.ok)
        {
            ++failed;
            Print(std::format("FAIL {}{}{}\n  {}\n", result.file, result.name.empty() ? "" : ": ", result.name,
                              result.error.message));
            Print(result.error.trace);
            Print(result.error.trace.empty() || result.error.trace.ends_with('\n') ? "" : "\n");
        }
    }
    const std::string where = std::format("{} in {}, {:.0f} ms", Count(results.size(), "test"),
                                          Count(files.size(), "file"), MillisecondsSince(start));
    Print(results.empty() ? "FAIL (no test found)\n"
          : failed        ? std::format("FAIL ({} of {})\n", failed, where)
                          : std::format("ok ({})\n", where));
    return failed || results.empty() ? kExitFailed : kExitOk;
}

// The plays of a folder in the order of their names; a file is itself.
void AddPlays(const fs::path& path, std::vector<fs::path>& plays)
{
    std::error_code error;
    if (!fs::is_directory(path, error))
    {
        plays.push_back(path);
        return;
    }
    const auto first = std::ptrdiff_t(plays.size());
    for (const auto& entry : fs::directory_iterator(path, error))
    {
        if (entry.path().extension() == ".json")
        {
            plays.push_back(entry.path());
        }
    }
    std::sort(plays.begin() + first, plays.end());
}

// The play in a file. Null and a report that says why: there is none.
json::Value ReadPlay(const fs::path& path)
{
    std::ifstream file(path, std::ios::binary);
    std::string problem = "cannot be read";
    std::optional<json::Value> play;
    if (file)
    {
        play = json::Parse(std::string(std::istreambuf_iterator<char>(file), {}), &problem);
    }
    return play ? std::move(*play) : json::Value(std::format("{}: {}", path.generic_string(), problem));
}

int Play(const Request& request)
{
    const std::shared_ptr<const script::Source> scripts = request.OpenScripts();
    if (!scripts)
    {
        return kExitUsage;
    }
    std::vector<fs::path> plays;
    std::for_each(request.plain.begin() + 1, request.plain.end(),
                  [&](std::string_view path) { AddPlays(fs::path(path), plays); });
    ReadLevel(request, scripts);
    std::vector<json::Value> reports(plays.size());
    TaskSystem::Current().ParallelFor(u32(plays.size()),
                                      [&](u32 i)
                                      {
                                          const json::Value play = ReadPlay(plays[i]);
                                          if (play.IsString())
                                          {
                                              reports[i]["ok"] = false;
                                              reports[i]["failures"].Push(play);
                                              return;
                                          }
                                          reports[i] = RunPlay(play, request.GetSession(scripts));
                                      });
    size_t failed = 0;
    json::Value all = json::Value::MakeObject();
    for (size_t i = 0; i < plays.size(); ++i)
    {
        const bool ok = reports[i].Find("ok")->AsBool();
        failed += !ok;
        Print(std::format("[ {} ] {}\n", ok ? " OK " : "FAIL", plays[i].generic_string()));
        for (const json::Value& failure : reports[i].Find("failures")->AsArray())
        {
            Print(std::format("         {}\n", failure.AsString()));
        }
        all[plays[i].generic_string()] = std::move(reports[i]);
    }
    Print(std::format("{}, {} failed\n", Count(plays.size(), "play"), failed));
    if (const std::string_view file = request.Get("--report");
        !file.empty() && WriteFile(file, all.Dump() + "\n") != kExitOk)
    {
        return kExitUsage;
    }
    return failed || plays.empty() ? kExitFailed : kExitOk;
}

int Bench(const Request& request)
{
    const std::string_view given = request.Get("--seconds");
    const double seconds = given.empty() ? 10.0 : std::atof(std::string(given).c_str());
    json::Value report;
    if (request.plain.empty())
    {
        report = BenchMachine(request.api);
    }
    else if (const std::shared_ptr<const script::Source> scripts = request.OpenScripts(); scripts && seconds > 0.0)
    {
        report = BenchGame(request.GetSession(scripts), seconds);
    }
    if (report.IsNull())
    {
        return kExitUsage;
    }
    const std::string_view file = request.Get("--report");
    return file.empty() ? kExitOk : WriteFile(file, report.Dump() + "\n");
}

int Types(const Request& request)
{
    const fs::path folder(request.Get("--out"));
    std::error_code error;
    fs::create_directories(folder / "air", error);
    int code = WriteFile(folder / "air.d.luau", request.api.WriteDefinitions());
    const script::Source& library = request.api.GetLibrary();
    for (const script::SourceFile& file : library.List())
    {
        const std::optional<std::string> text = library.Read(file.name); // "@air/world.luau"
        code = std::max(code, text ? WriteFile(folder / file.name.substr(1), *text) : kExitFailed);
    }
    Print(code == kExitOk
              ? std::format("ok ({} in {})\n", Count(library.List().size() + 1, "file"), folder.generic_string())
              : "FAIL\n");
    return code;
}

int Pack(const Request& request)
{
    const std::shared_ptr<const script::Source> scripts = request.OpenScripts();
    if (!scripts)
    {
        return kExitUsage;
    }
    if (!CheckAndPrint(*scripts, request.api).Passed())
    {
        return kExitFailed;
    }
    const std::string errors = script::WritePack(*scripts, fs::path(request.Get("--out")));
    std::fputs(errors.c_str(), stderr);
    return errors.empty() ? kExitOk : kExitFailed;
}

struct Command
{
    std::string_view name;
    size_t least, most;        // plain arguments
    std::string_view options;  // each with a value
    std::string_view required; // one of them
    int (*run)(const Request&);
};

constexpr Command kCommands[] = {
    {"check", 1, 1, "--json --alias", "", Check},
    {"test", 1, 2, "--assets --alias", "", Test},
    {"play", 2, 1000, "--assets --alias --report", "", Play},
    {"bench", 0, 1, "--assets --alias --report --seconds", "", Bench},
    {"types", 0, 0, "--out", "--out", Types},
    {"pack", 1, 1, "--out --alias", "--out", Pack},
};

int Usage()
{
    return Fail(std::format("usage:\n{}", kToolUsage));
}

} // namespace

int RunTool(std::span<const std::string_view> args, const script::Api& api, const LevelLoaderMaker& levels)
{
    const auto* command = std::ranges::find(kCommands, args.empty() ? "" : args[0], &Command::name);
    if (command == std::end(kCommands))
    {
        return Usage();
    }
    Request request{.api = api};
    for (size_t i = 1; i < args.size(); ++i)
    {
        if (!args[i].starts_with("--"))
        {
            request.plain.push_back(args[i]);
            continue;
        }
        const std::string_view option = args[i];
        if (std::format("{} ", command->options).find(std::format("{} ", option)) == std::string::npos ||
            ++i == args.size())
        {
            return Usage();
        }
        if (option != "--alias")
        {
            request.options[option] = args[i];
            continue;
        }
        const size_t split = args[i].find('=');
        if (split == std::string_view::npos)
        {
            return Usage();
        }
        request.aliases[std::string(args[i].substr(0, split))] = fs::path(args[i].substr(split + 1));
    }
    if (request.plain.size() < command->least || request.plain.size() > command->most ||
        (!command->required.empty() && request.Get(command->required).empty()))
    {
        return Usage();
    }
    request.level = levels ? levels(request.Get("--assets")) : LevelLoader();
    return command->run(request);
}

} // namespace air::gameplay
