#include "air/renderer/ShaderHotReload.h"

#include "air/core/Json.h"
#include "air/core/Process.h"

#include <algorithm>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <utility>

namespace air::renderer
{

namespace fs = std::filesystem;

namespace
{

fs::file_time_type WriteTime(const fs::path& path)
{
    std::error_code error;
    const fs::file_time_type time = fs::last_write_time(path, error);
    return error ? fs::file_time_type::min() : time; // a file being saved may briefly be missing
}

// The build tool makes the authoritative content comparison. This inexpensive second check
// catches edits made by tools that preserve file times, without launching a process on a timer.
size_t Fingerprint(const fs::path& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto length = file.tellg();
    if (length < 0)
    {
        return 0;
    }
    std::string bytes(static_cast<size_t>(length), '\0');
    file.seekg(0);
    return file.read(bytes.data(), std::streamsize(bytes.size())) ? std::hash<std::string>{}(bytes) : 0;
}

bool EndsWith(const std::string& text, std::string_view suffix)
{
    return text.size() >= suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string Extension(const fs::path& path)
{
    auto ext = path.extension().string();
    for (char& c : ext)
    {
        if (c >= 'A' && c <= 'Z')
        {
            c = char(c + ('a' - 'A'));
        }
    }
    return ext;
}

// A sorted snapshot also sees case-only renames and new subdirectories. Only the background
// scan enumerates at runtime. The cache tool resolves the actual profiles and include rules.
auto SourcePaths(const std::vector<fs::path>& roots)
{
    std::vector<std::pair<fs::path, fs::file_time_type>> paths;
    for (const auto& root : roots)
    {
        std::error_code error;
        fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, error);
        for (; !error && it != fs::recursive_directory_iterator(); it.increment(error))
        {
            const auto ext = Extension(it->path());
            if ((ext == ".hlsl" || ext == ".hlsli" || ext == ".inc" || ext == ".h" || ext == ".hpp") &&
                it->is_regular_file(error))
            {
                // A new entry has no file watch until the first result is consumed. Observe
                // its time here too, so fixing a syntax error during that first compile is seen.
                std::error_code stampError;
                const auto stamp = ext == ".hlsl" ? it->last_write_time(stampError) : fs::file_time_type::min();
                paths.emplace_back(it->path(), stamp);
            }
        }
    }
    std::sort(paths.begin(), paths.end());
    return paths;
}

} // namespace

std::string ShaderHotReload::ReadCatalog(Catalog& catalog) const
{
    const fs::path& manifestPath = mManifest;
    catalog.stamp = WriteTime(manifestPath);
    std::ifstream file(manifestPath, std::ios::binary);
    if (!file)
    {
        return std::format("no {} (configure with dxc available)", manifestPath.generic_string());
    }
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    std::string error;
    const std::optional<json::Value> manifest = json::Parse(text, &error);
    if (!manifest)
    {
        return std::format("{}: {}", manifestPath.generic_string(), error);
    }
    // Each entry names its compiler (Shader Model 6.10 shaders use the preview one); the top-level
    // one is the default.
    const json::Value* defaultCompiler = manifest->Find("compiler");
    const fs::path fallback = defaultCompiler ? fs::path(defaultCompiler->AsString()) : fs::path();

    if (const auto* tool = manifest->Find("cacheTool"); tool && manifest->Find("python"))
    {
        catalog.python = manifest->Find("python")->AsString();
        catalog.cacheTool = tool->AsString();
        if (!fs::exists(catalog.cacheTool) || !fs::exists(catalog.python))
        {
            return "shader cache tool or Python missing; reconfigure the build";
        }
    }
    if (const auto* groups = manifest->Find("registry"); groups && !catalog.cacheTool.empty())
    {
        for (const auto& group : groups->AsArray())
        {
            if (const auto* path = group.Find("directory"); path && !path->AsString().empty())
            {
                catalog.roots.emplace_back(path->AsString());
            }
            if (const auto* watch = group.Find("watchDirs"))
            {
                for (const auto& directory : watch->AsArray())
                {
                    if (!directory.AsString().empty())
                    {
                        catalog.roots.emplace_back(directory.AsString());
                    }
                }
            }
        }
        std::sort(catalog.roots.begin(), catalog.roots.end());
        catalog.roots.erase(std::unique(catalog.roots.begin(), catalog.roots.end()), catalog.roots.end());
    }
    std::map<std::string, size_t> fileIndex;
    const json::Value* shaders = manifest->Find("shaders");
    for (const json::Value& entry : shaders ? shaders->AsArray() : json::Value::Array{})
    {
        auto field = [&](const char* name) -> const json::Value&
        {
            static const json::Value kNull;
            const json::Value* value = entry.Find(name);
            return value ? *value : kNull;
        };
        Shader shader;
        const std::string& compiler = field("compiler").AsString();
        shader.compiler = compiler.empty() ? fallback : fs::path(compiler);
        if (shader.compiler.empty() || !fs::exists(shader.compiler))
        {
            return std::format("shader compiler '{}' not found", shader.compiler.generic_string());
        }
        shader.source = field("source").AsString();
        shader.output = field("output").AsString();
        shader.observedTime = shader.outputTime = WriteTime(shader.output);
        shader.name = std::format("{}/{}", field("name").AsString(), shader.output.filename().string());
        for (const json::Value& argument : field("args").AsArray())
        {
            shader.arguments.push_back(argument.AsString());
        }
        for (const json::Value& watched : field("watch").AsArray())
        {
            const std::string& path = watched.AsString();
            auto [it, inserted] = fileIndex.try_emplace(path, catalog.files.size());
            if (inserted)
            {
                catalog.files.push_back({path, WriteTime(path), Fingerprint(path), EndsWith(path, "Shared.h")});
            }
            shader.files.push_back(it->second);
        }
        if (!shader.source.empty() && !shader.output.empty())
        {
            catalog.shaders.push_back(std::move(shader));
        }
    }
    if (catalog.shaders.empty() && catalog.roots.empty())
    {
        return std::format("{} lists no shaders", manifestPath.generic_string());
    }
    return {};
}

ShaderHotReload::ShaderHotReload(const fs::path& shaderRoot) : mManifest(fs::absolute(shaderRoot / "manifest.json"))
{
    mUnavailableReason = ReadCatalog(mCatalog);
    mObservedStamp = mCatalog.stamp;
    mSourcePaths = SourcePaths(mCatalog.roots);
    mDiscover = !mCatalog.roots.empty();
    // Validate edits made while the application was closed. Cache hits never invoke DXC.
    mDirty.assign(mCatalog.shaders.size(), !mCatalog.cacheTool.empty());
    mLastAudit = std::chrono::steady_clock::now();
}

ShaderHotReload::~ShaderHotReload()
{
    mScan.Wait();
    mCompile.Wait();
}

void ShaderHotReload::RecompileAll()
{
    mForce = true;
    mDiscover = !mCatalog.roots.empty();
    mDirty.assign(mCatalog.shaders.size(), true);
    mLastChange = std::chrono::steady_clock::now() - kSettleTime; // no need to wait for quiet files
}

void ShaderHotReload::Scan(bool audit)
{
    if (!mCatalog.roots.empty())
    {
        auto paths = SourcePaths(mCatalog.roots);
        const auto stamp = WriteTime(mManifest);
        mLayoutChanged = stamp != mObservedStamp || paths != mSourcePaths;
        mObservedStamp = stamp;
        mSourcePaths = std::move(paths);
    }
    for (size_t f = 0; f < mCatalog.files.size(); ++f)
    {
        auto& file = mCatalog.files[f];
        const auto time = WriteTime(file.path);
        if (!audit && time == file.time)
        {
            continue;
        }
        const size_t fingerprint = Fingerprint(file.path);
        if (time == file.time && fingerprint == file.fingerprint)
        {
            continue;
        }
        file.time = time;
        file.fingerprint = fingerprint;
        mSharedChange |= file.shared;
        // An edit to an entry point may also change its target or available backends.
        mLayoutChanged |= !mCatalog.roots.empty() && (Extension(file.path) == ".hlsl" || mCatalog.shaders.empty());
        for (size_t s = 0; s < mCatalog.shaders.size(); ++s)
        {
            const auto& files = mCatalog.shaders[s].files;
            if (std::find(files.begin(), files.end(), f) != files.end())
            {
                mChanges.push_back(s);
            }
        }
    }
    // A concurrent build may already have published the edit before our cache check.
    if (!mCatalog.cacheTool.empty())
    {
        for (size_t s = 0; s < mCatalog.shaders.size(); ++s)
        {
            const auto time = WriteTime(mCatalog.shaders[s].output);
            if (time != mCatalog.shaders[s].observedTime)
            {
                mCatalog.shaders[s].observedTime = time;
                mChanges.push_back(s);
            }
        }
    }
}

std::optional<ShaderCompileResult> ShaderHotReload::Poll()
{
    if (!IsAvailable() || IsCompiling() || (mScan.IsValid() && !mScan.IsCompleted()))
    {
        return {};
    }
    const auto now = std::chrono::steady_clock::now();
    std::optional<ShaderCompileResult> finished;
    if (mCompile.IsValid())
    {
        finished = std::move(mCompileResult);
        mCompileResult = {};
        mCompile = {};
        mRetryBatch = !finished->success;
        if (mNextCatalog)
        {
            mCatalog = std::move(*mNextCatalog);
            mNextCatalog.reset();
            mObservedStamp = mCatalog.stamp;
            // A force request submitted while the background process ran still applies.
            mDirty.assign(mCatalog.shaders.size(), mForce);
        }
        // Includes introduced after configure also need to trigger the next cache validation.
        for (const auto& path : mExtraFiles)
        {
            const auto existing = std::find_if(mCatalog.files.begin(), mCatalog.files.end(),
                                               [&](const WatchedFile& f) { return f.path == path; });
            if (existing != mCatalog.files.end() && Extension(path) == ".hlsl")
            {
                continue; // the registry already tracks this source and its own dependents
            }
            const size_t index = size_t(existing - mCatalog.files.begin());
            if (existing == mCatalog.files.end())
            {
                mCatalog.files.push_back(
                    {path, WriteTime(path), Fingerprint(path), EndsWith(path.string(), "Shared.h")});
            }
            for (auto& shader : mCatalog.shaders)
            {
                if (std::find(shader.files.begin(), shader.files.end(), index) == shader.files.end())
                {
                    shader.files.push_back(index);
                }
            }
        }
        mExtraFiles.clear();
    }
    if (mScan.IsValid())
    {
        mScan = {};
        if (mLayoutChanged || !mChanges.empty())
        {
            mLastChange = now;
            mDirtyShared |= mSharedChange;
            mDiscover |= mLayoutChanged;
            if (mRetryBatch || mDiscover)
            {
                mDirty.assign(mCatalog.shaders.size(), true);
            }
            for (size_t index : mChanges)
            {
                mDirty[index] = true;
            }
        }
        mLayoutChanged = false;
        mSharedChange = false;
        mChanges.clear();
    }
    const bool anyDirty = std::find(mDirty.begin(), mDirty.end(), true) != mDirty.end();
    if ((mDiscover || anyDirty) && now - mLastChange >= kSettleTime)
    {
        StartCompile();
    }
    else if (now - mLastCheck >= kCheckInterval)
    {
        mLastCheck = now;
        const bool audit = now - mLastAudit >= std::chrono::seconds(2);
        if (audit)
        {
            mLastAudit = now;
        }
        mScan = TaskSystem::Global().Launch(
            "ShaderHotReload.Scan", [this, audit] { Scan(audit); }, {}, TaskPriority::Background);
    }
    return finished;
}

void ShaderHotReload::StartCompile()
{
    std::vector<size_t> shaders;
    for (size_t s = 0; s < mCatalog.shaders.size(); ++s)
    {
        if (mDirty[s])
        {
            shaders.push_back(s);
            mDirty[s] = false;
        }
    }
    mDiscover = false;
    const bool force = std::exchange(mForce, false);
    const bool shared = std::exchange(mDirtyShared, false);
    // Background: never in the way of frame work; the compiles inside run on the background workers.
    mCompile = TaskSystem::Global().Launch(
        "ShaderHotReload.Compile", [this, shaders = std::move(shaders), shared, force]() mutable
        { Compile(std::move(shaders), shared, force); }, {}, TaskPriority::Background);
}

void ShaderHotReload::CompileCached(const std::vector<size_t>& shaders, bool force, ShaderCompileResult& result)
{
    std::vector<std::string> args{"-I",    mCatalog.cacheTool.string(), "--manifest", mManifest.string(), "--jobs", "2",
                                  "--json"};
    if (force)
    {
        args.emplace_back("--force");
    }
    if (shaders.size() != mCatalog.shaders.size())
    {
        for (size_t index : shaders)
        {
            args.insert(args.end(), {"--shader", mCatalog.shaders[index].name});
        }
    }
    const auto process = RunProcess(mCatalog.python, args);
    const auto report = json::Parse(process.output);
    if (!report || !report->Find("success") || !report->Find("log"))
    {
        result.log = "shader cache failed: " + process.output;
        return;
    }
    result.log = report->Find("log")->AsString();
    if (const auto* watch = report->Find("watch"))
    {
        for (const auto& path : watch->AsArray())
        {
            mExtraFiles.emplace_back(path.AsString());
        }
    }
    if (process.exitCode != 0 || !report->Find("success")->AsBool())
    {
        return;
    }
    result.success = true;
    auto count = [&](const char* field)
    {
        const auto* value = report->Find(field);
        return value ? size_t(value->AsNumber()) : size_t(0);
    };
    result.compiled = count("compiled");
    result.cacheHits = count("hits");
    result.restored = count("restored");
    if (const auto* changed = report->Find("changed"))
    {
        for (const auto& name : changed->AsArray())
        {
            result.shaders.push_back(name.AsString());
        }
    }
    if (!mCatalog.roots.empty() && (WriteTime(mManifest) != mCatalog.stamp ||
                                    (report->Find("registryChanged") && report->Find("registryChanged")->AsBool())))
    {
        RefreshCatalog(result);
        return;
    }
    for (size_t index : shaders)
    {
        auto& shader = mCatalog.shaders[index];
        const auto time = WriteTime(shader.output);
        if (time != shader.outputTime &&
            std::find(result.shaders.begin(), result.shaders.end(), shader.name) == result.shaders.end())
        {
            result.shaders.push_back(shader.name);
        }
        shader.observedTime = shader.outputTime = time;
    }
}

void ShaderHotReload::RefreshCatalog(ShaderCompileResult& result)
{
    Catalog update;
    const auto error = ReadCatalog(update);
    if (!error.empty())
    {
        result.success = false;
        result.log += error;
        return;
    }

    // Compare against the inventory actually loaded by this process. A separate build may
    // have published the new manifest and outputs before our own content check started.
    std::map<std::string, fs::file_time_type> previous;
    for (const auto& shader : mCatalog.shaders)
    {
        previous.emplace(shader.name, shader.outputTime);
    }
    for (const auto& shader : update.shaders)
    {
        const auto it = previous.find(shader.name);
        if ((it == previous.end() || it->second != shader.outputTime) &&
            std::find(result.shaders.begin(), result.shaders.end(), shader.name) == result.shaders.end())
        {
            result.shaders.push_back(shader.name);
        }
        if (it != previous.end())
        {
            previous.erase(it);
        }
    }
    for (const auto& [name, _] : previous)
    {
        result.removed.push_back(name);
    }

    // Do not swallow a second save that raced compilation or manifest parsing.
    std::map<fs::path, const WatchedFile*> observed;
    for (const auto& file : mCatalog.files)
    {
        observed.emplace(file.path, &file);
    }
    for (auto& file : update.files)
    {
        if (const auto it = observed.find(file.path); it != observed.end())
        {
            file = *it->second;
        }
    }
    mNextCatalog = std::move(update);
}

void ShaderHotReload::Compile(std::vector<size_t> shaders, bool sharedChanged, bool force)
{
    const auto start = std::chrono::steady_clock::now();
    ShaderCompileResult result;
    result.sharedHeaderChanged = sharedChanged;
    if (!mCatalog.cacheTool.empty())
    {
        CompileCached(shaders, force, result);
        result.milliseconds =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        mCompileResult = std::move(result);
        return;
    }
    result.compiled = shaders.size();
    // Every shader compiles at once, each into its own slot (no lock); the log keeps their order.
    struct Outcome
    {
        fs::path temporary;
        std::string log;
        bool failed = false;
    };
    std::vector<Outcome> outcomes(shaders.size());
    TaskSystem::Current().ParallelFor(
        u32(shaders.size()),
        [&](u32 i)
        {
            const Shader& shader = mCatalog.shaders[shaders[i]];
            Outcome& outcome = outcomes[i];
            outcome.temporary = shader.output;
            outcome.temporary += ".tmp";
            std::error_code error;
            fs::create_directories(shader.output.parent_path(), error);
            std::vector<std::string> arguments = shader.arguments;
            arguments.insert(arguments.end(), {shader.source.string(), "-Fo", outcome.temporary.string()});
            const ProcessResult process = RunProcess(shader.compiler, arguments);
            outcome.log = process.output;
            if (!outcome.log.empty() && outcome.log.back() != '\n')
            {
                outcome.log += '\n';
            }
            if (process.exitCode != 0)
            {
                outcome.failed = true;
                if (process.exitCode == -1)
                {
                    outcome.log += std::format("{}: could not start {}\n", shader.name, shader.compiler.string());
                }
            }
        },
        1);
    bool failed = false;
    std::vector<fs::path> temporaries;
    for (size_t i = 0; i < shaders.size(); ++i)
    {
        result.shaders.push_back(mCatalog.shaders[shaders[i]].name);
        result.log += outcomes[i].log;
        failed = failed || outcomes[i].failed;
        temporaries.push_back(std::move(outcomes[i].temporary));
    }
    // All or nothing: a failed compile keeps every previous output.
    for (size_t i = 0; i < temporaries.size(); ++i)
    {
        std::error_code error;
        if (!failed)
        {
            fs::rename(temporaries[i], mCatalog.shaders[shaders[i]].output, error);
            if (error)
            {
                failed = true;
                result.log += std::format("{}: cannot replace {}: {}\n", mCatalog.shaders[shaders[i]].name,
                                          mCatalog.shaders[shaders[i]].output.string(), error.message());
            }
        }
        fs::remove(temporaries[i], error);
    }
    result.success = !failed;
    result.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    mCompileResult = std::move(result); // published by the task's completion
}

} // namespace air::renderer
