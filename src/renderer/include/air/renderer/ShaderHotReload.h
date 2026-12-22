#pragma once

// The development manifest describes the configured source directories as well as current
// outputs. Watch for new files, removal and renames without requiring another CMake run.
//
// Background validation and compilation share the build cache. Only changed outputs require
// pipeline recreation. Older manifests without the cache tool use the original direct DXC path.
// With no development manifest (e.g. an installed shader pack), no background work is started.
//
// Headers named *Shared.h are also compiled into C++: a struct layout change needs a rebuild of the
// application, which the result reports (sharedHeaderChanged).
//
// Poll runs on the frame thread. At most one background task owns the file observations or
// compile result at a time. Completion hands that state back to Poll without a lock.

#include "air/core/TaskSystem.h"

#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace air::renderer
{

struct ShaderCompileResult
{
    bool success = false;
    size_t cacheHits = 0;
    size_t compiled = 0;
    size_t restored = 0;
    std::vector<std::string> shaders; // "<feature>/<output file>" of each changed output
    std::vector<std::string> removed; // no longer part of the active inventory
    std::string log;                  // compiler output (errors and warnings), empty when clean
    double milliseconds = 0.0;
    bool sharedHeaderChanged = false; // a *Shared.h changed: rebuild C++ if a struct layout changed
};

class ShaderHotReload
{
public:
    explicit ShaderHotReload(const std::filesystem::path& shaderRoot);
    ~ShaderHotReload(); // waits for a running compile

    ShaderHotReload(const ShaderHotReload&) = delete;
    ShaderHotReload& operator=(const ShaderHotReload&) = delete;

    // False when there is no manifest (e.g. no dxc at configure time) or its compiler is missing.
    bool IsAvailable() const { return mUnavailableReason.empty(); }
    const std::string& GetUnavailableReason() const { return mUnavailableReason; }
    size_t GetShaderCount() const { return mCatalog.shaders.size(); }
    size_t GetWatchedFileCount() const { return mCatalog.files.size(); }

    // Call every frame. Checks file times at most every `kCheckInterval`, starts compiling what
    // changed once the files have been quiet for `kSettleTime` (editors save in several steps), and
    // returns the result of a compile that finished since the last call.
    std::optional<ShaderCompileResult> Poll();
    // Queues every shader for compilation (picked up by the next Poll()).
    void RecompileAll();
    bool IsCompiling() const { return mCompile.IsValid() && !mCompile.IsCompleted(); }

    static constexpr std::chrono::milliseconds kCheckInterval{250};
    static constexpr std::chrono::milliseconds kSettleTime{150};

private:
    struct Shader
    {
        std::string name; // "<feature>/<output file>"
        std::filesystem::path compiler;
        std::filesystem::path source;
        std::filesystem::path output;
        std::vector<std::string> arguments;
        std::filesystem::file_time_type outputTime{};
        std::filesystem::file_time_type observedTime{};
        std::vector<size_t> files; // indices into mCatalog.files
    };
    struct WatchedFile
    {
        std::filesystem::path path;
        std::filesystem::file_time_type time;
        size_t fingerprint = 0;
        bool shared = false; // *Shared.h: compiled into C++ as well
    };

    struct Catalog
    {
        std::filesystem::path python;
        std::filesystem::path cacheTool;
        std::filesystem::file_time_type stamp{};
        std::vector<std::filesystem::path> roots;
        std::vector<Shader> shaders;
        std::vector<WatchedFile> files;
    };

    std::string ReadCatalog(Catalog& catalog) const;
    void RefreshCatalog(ShaderCompileResult& result);
    void StartCompile();
    void Scan(bool audit);
    void Compile(std::vector<size_t> shaders, bool sharedChanged, bool force);
    void CompileCached(const std::vector<size_t>& shaders, bool force, ShaderCompileResult& result);

    std::filesystem::path mManifest;
    Catalog mCatalog;
    std::optional<Catalog> mNextCatalog;
    std::vector<std::pair<std::filesystem::path, std::filesystem::file_time_type>> mSourcePaths;
    std::filesystem::file_time_type mObservedStamp{};
    bool mLayoutChanged = false;
    bool mDiscover = false;
    std::vector<std::filesystem::path> mExtraFiles;
    std::vector<size_t> mChanges;
    bool mSharedChange = false;
    bool mForce = false;
    bool mRetryBatch = false;
    TaskHandle mScan;
    std::chrono::steady_clock::time_point mLastAudit{};

    std::string mUnavailableReason;

    std::chrono::steady_clock::time_point mLastCheck{};
    std::chrono::steady_clock::time_point mLastChange{};
    std::vector<bool> mDirty; // per shader, waiting to be compiled
    bool mDirtyShared = false;

    TaskHandle mCompile;                // the running compile, until Poll() took its result
    ShaderCompileResult mCompileResult; // written by the compile task, read once it completed
};

} // namespace air::renderer
