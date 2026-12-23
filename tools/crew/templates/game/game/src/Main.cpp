// {{title}}: the game's command line.
//   game --check DESIGN                                    reads the design data the way the game does
//   game --play DESIGN PLAY|FOLDER... [--report FILE]      runs plays headless: a line each, exit code 1 if one fails
#include "Play.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string_view>

namespace
{

std::optional<air::json::Value> ReadJson(const char* path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        std::fprintf(stderr, "game: cannot open %s\n", path);
        return std::nullopt;
    }
    std::stringstream text;
    text << file.rdbuf();
    std::string error;
    std::optional<air::json::Value> data = air::json::Parse(text.str(), &error);
    if (!data || !data->IsObject())
    {
        std::fprintf(stderr, "game: %s: %s\n", path, data ? "the top level must be an object" : error.c_str());
        return std::nullopt;
    }
    return data;
}

std::optional<game::Tuning> ReadTuning(const char* path)
{
    const std::optional<air::json::Value> design = ReadJson(path);
    if (!design)
    {
        return std::nullopt;
    }
    std::string error;
    const std::optional<game::Tuning> tuning = game::Tuning::Load(*design, error);
    if (!tuning)
    {
        std::fprintf(stderr, "game: %s: %s\n", path, error.c_str());
    }
    return tuning;
}

// The files of a folder in the order of their names; a file is itself.
void AddPlays(const char* path, std::vector<std::string>& plays)
{
    std::error_code error;
    if (!std::filesystem::is_directory(path, error))
    {
        plays.push_back(path);
        return;
    }
    const auto first = std::ptrdiff_t(plays.size());
    for (const auto& entry : std::filesystem::directory_iterator(path, error))
    {
        if (entry.path().extension() == ".json")
        {
            plays.push_back(entry.path().generic_string());
        }
    }
    std::sort(plays.begin() + first, plays.end());
}

int Play(int argc, char** argv)
{
    const std::optional<game::Tuning> tuning = ReadTuning(argv[2]);
    if (!tuning)
    {
        return 1;
    }
    std::vector<std::string> plays;
    const char* reportPath = nullptr;
    for (int i = 3; i < argc; ++i)
    {
        if (std::string_view(argv[i]) == "--report" && i + 1 < argc)
        {
            reportPath = argv[++i];
            continue;
        }
        AddPlays(argv[i], plays);
    }
    air::json::Value reports = air::json::Value::MakeObject();
    int failed = 0;
    for (const std::string& path : plays)
    {
        const std::optional<air::json::Value> play = ReadJson(path.c_str());
        const air::json::Value report = play ? game::RunPlay(*play, *tuning) : air::json::Value::MakeObject();
        const air::json::Value* ok = report.Find("ok");
        const bool passed = ok && ok->AsBool();
        failed += passed ? 0 : 1;
        std::printf("[ %s ] %s\n", passed ? " OK " : "FAIL", path.c_str());
        if (const air::json::Value* failures = report.Find("failures"))
        {
            for (const air::json::Value& failure : failures->AsArray())
            {
                std::printf("         %s\n", failure.AsString().c_str());
            }
        }
        reports[path] = report;
    }
    std::printf("%d plays, %d failed\n", int(plays.size()), failed);
    if (reportPath && !(std::ofstream(reportPath, std::ios::binary) << reports.Dump() << '\n'))
    {
        std::fprintf(stderr, "game: cannot write %s\n", reportPath);
        return 1;
    }
    return failed == 0 && !plays.empty() ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    const std::string_view command = argc > 1 ? argv[1] : "";
    if (command == "--check" && argc == 3)
    {
        const bool ok = ReadTuning(argv[2]).has_value();
        std::printf("%s: %s\n", argv[2], ok ? "ok" : "FAIL");
        return ok ? 0 : 1;
    }
    if (command == "--play" && argc > 3)
    {
        return Play(argc, argv);
    }
    std::printf("{{title}}\n  game --check DESIGN\n  game --play DESIGN PLAY|FOLDER... [--report FILE]\n");
    return command.empty() ? 0 : 2;
}
