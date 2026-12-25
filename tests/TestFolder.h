#pragma once

// A temporary folder of one test, gone afterwards. Its name is this run's own: other trees run the same tests on this
// machine at the same time.

#include "air/core/Types.h"

#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>

struct TestFolder
{
    explicit TestFolder(std::string_view name)
    {
        static const air::u64 run = air::u64(std::chrono::steady_clock::now().time_since_epoch().count());
        path = std::filesystem::temp_directory_path() / "airender-tests" / std::format("{}_{:x}", name, run);
        std::error_code error;
        std::filesystem::remove_all(path, error);
        std::filesystem::create_directories(path);
    }
    ~TestFolder()
    {
        std::error_code error; // a virus scanner may hold a file for a moment: no reason to fail
        std::filesystem::remove_all(path, error);
    }
    TestFolder(const TestFolder&) = delete;
    TestFolder& operator=(const TestFolder&) = delete;

    void Write(std::string_view name, std::string_view text) const
    {
        std::filesystem::create_directories((path / name).parent_path());
        std::ofstream(path / name, std::ios::binary) << text;
    }
    std::string At(std::string_view name) const { return (path / name).generic_string(); }

    std::filesystem::path path;
};
