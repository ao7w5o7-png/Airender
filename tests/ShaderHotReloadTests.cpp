// Shader hot reload with the build's real compiler (skipped when the build has no dxc), plus the
// JSON parser and process runner it is built on.

#include "TestFolder.h"
#include "TestHelpers.h"

#include "air/core/Json.h"
#include "air/core/Process.h"
#include "air/renderer/ShaderHotReload.h"

#include <fstream>
#include <iterator>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#endif

using namespace air;
namespace fs = std::filesystem;

namespace
{

// A deadline for a hung worker, not a performance limit on a shared build machine.
constexpr auto kCompileTimeout = std::chrono::minutes(5);

bool ReloadMatches(const renderer::ShaderHotReload& reload, const std::optional<renderer::ShaderCompileResult>& result,
                   bool matches)
{
    if (!matches && result)
    {
        std::fprintf(stderr,
                     "  Reload result: success=%d compiled=%zu cacheHits=%zu restored=%zu shaders=%zu removed=%zu "
                     "sharedHeaderChanged=%d milliseconds=%.1f registered=%zu watched=%zu\nCompiler log:\n%s\n",
                     result->success, result->compiled, result->cacheHits, result->restored, result->shaders.size(),
                     result->removed.size(), result->sharedHeaderChanged, result->milliseconds, reload.GetShaderCount(),
                     reload.GetWatchedFileCount(), result->log.c_str());
    }
    return matches;
}

std::string ReadText(const fs::path& path)
{
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// Publish content and its final timestamp together. A background scan must not see a truncated
// write or the intermediate timestamp of a save that deliberately preserves the old time.
void WriteSource(const fs::path& path, const std::string& text,
                 std::optional<fs::file_time_type> preservedTime = std::nullopt)
{
    const bool existed = fs::exists(path);
    const fs::file_time_type before = existed ? fs::last_write_time(path) : fs::file_time_type::min();
    const fs::path temporary = path.string() + ".save";
    std::ofstream(temporary, std::ios::binary) << text;
    if (preservedTime)
    {
        fs::last_write_time(temporary, *preservedTime);
    }
    else if (existed && fs::last_write_time(temporary) <= before)
    {
        fs::last_write_time(temporary, before + std::chrono::seconds(1));
    }
#if defined(_WIN32)
    // A watcher may briefly hold the old file without delete sharing.
    const auto deadline = std::chrono::steady_clock::now() + kCompileTimeout;
    while (!MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING))
    {
        const auto error = GetLastError();
        if ((error != ERROR_ACCESS_DENIED && error != ERROR_SHARING_VIOLATION) ||
            std::chrono::steady_clock::now() >= deadline)
        {
            std::error_code ignored;
            fs::remove(temporary, ignored);
            throw fs::filesystem_error("cannot publish test source", path,
                                       std::error_code(static_cast<int>(error), std::system_category()));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
#else
    fs::rename(temporary, path);
#endif
}

void RemoveSource(const fs::path& path)
{
    // As above: a watcher may briefly hold it.
    const auto deadline = std::chrono::steady_clock::now() + kCompileTimeout;
    std::error_code error;
    while (!fs::remove(path, error) && error && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT(!error);
}

// The compiler the build itself uses, from its manifest; empty when shaders are not compiled.
fs::path BuildCompiler()
{
    const std::optional<json::Value> manifest = json::Parse(ReadText(fs::path(AIR_BUILD_SHADER_DIR) / "manifest.json"));
    const json::Value* compiler = manifest ? manifest->Find("compiler") : nullptr;
    return compiler && fs::exists(compiler->AsString()) ? fs::path(compiler->AsString()) : fs::path();
}

std::optional<renderer::ShaderCompileResult> WaitForCompile(renderer::ShaderHotReload& reload)
{
    const auto deadline = std::chrono::steady_clock::now() + kCompileTimeout;
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (std::optional<renderer::ShaderCompileResult> result = reload.Poll())
        {
            return result;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    std::fprintf(stderr, "  No reload result within %lld seconds: compiling=%d registered=%zu watched=%zu\n",
                 static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(kCompileTimeout).count()),
                 reload.IsCompiling(), reload.GetShaderCount(), reload.GetWatchedFileCount());
    return std::nullopt;
}

const char* const kGoodShader = "#include \"FillShared.h\"\n"
                                "RWTexture2D<float4> image : register(u0);\n"
                                "[numthreads(8, 8, 1)]\n"
                                "void Main(uint3 id : SV_DispatchThreadID)\n"
                                "{\n"
                                "    image[id.xy] = kFill;\n"
                                "}\n";

} // namespace

TEST(Json_ParseRoundTripAndErrors)
{
    json::Value v;
    v["name"] = "a \"quoted\" \\ path\n";
    v["number"] = 1.5;
    v["list"].Push(true);
    v["list"].Push(nullptr);
    v["nested"]["k"] = -2;
    const std::optional<json::Value> parsed = json::Parse(v.Dump());
    EXPECT(parsed && parsed->Dump(0) == v.Dump(0));
    EXPECT(parsed->Find("name")->AsString() == "a \"quoted\" \\ path\n");
    EXPECT(parsed->Find("nested")->Find("k")->AsNumber() == -2.0);
    EXPECT(parsed->Find("list")->AsArray().size() == 2 && parsed->Find("list")->AsArray()[0].AsBool());
    EXPECT(parsed->Find("missing") == nullptr && json::Value(3).AsString().empty());
    // \u escapes, including a surrogate pair, decode to UTF-8.
    EXPECT(json::Parse("\"\\u00e9\\ud83d\\ude00\"")->AsString() == "\xc3\xa9\xf0\x9f\x98\x80");
    std::string error;
    EXPECT(!json::Parse("{\"a\": }", &error) && error.find("byte") != std::string::npos);
    EXPECT(!json::Parse("[1, 2", &error));
    EXPECT(!json::Parse("1 2", &error));
    EXPECT(!json::Parse("\"\\ud83d\"", &error)); // unpaired surrogate
}

TEST(Process_RunsProgramsAndCapturesOutput)
{
#if defined(_WIN32)
    const ProcessResult result = RunProcess("C:/Windows/System32/cmd.exe", {"/c", "echo", "hello world"});
#else
    const ProcessResult result = RunProcess("/bin/sh", {"-c", "echo hello world"});
#endif
    EXPECT(result.exitCode == 0 && result.output.find("hello world") != std::string::npos);
    EXPECT(RunProcess("/definitely/not/a/program", {}).exitCode == -1);
}

TEST(ShaderHotReload_UnavailableWithoutManifest)
{
    const TestFolder folder("no shaders");
    renderer::ShaderHotReload reload(folder.path / "nothing");
    EXPECT(!reload.IsAvailable() && !reload.GetUnavailableReason().empty());
    EXPECT(!reload.Poll());
}

static void CheckHotReload(bool cached)
{
    const fs::path compiler = BuildCompiler();
    if (compiler.empty())
    {
        return; // this build compiles no shaders (no dxc): nothing to reload with
    }
    const auto build = json::Parse(ReadText(fs::path(AIR_BUILD_SHADER_DIR) / "manifest.json"));
    if (cached && (!build || !build->Find("cacheTool") || !build->Find("python")))
    {
        return;
    }
    const TestFolder folder(cached ? "air hot cache test" : "air_hot_reload_test");
    const fs::path& root = folder.path;
    fs::create_directories(root / "src");
    const fs::path source = root / "src" / "Fill.hlsl";
    const fs::path header = root / "src" / "FillShared.h";
    const fs::path output = root / "shaders" / "test" / "Fill.cs.dxil";
    WriteSource(header, "static const float4 kFill = float4(1, 1, 1, 1);\n");
    WriteSource(source, kGoodShader);

    json::Value entry;
    entry["name"] = "test";
    entry["format"] = "dxil";
    entry["source"] = source.generic_string();
    entry["output"] = output.generic_string();
    for (const char* argument : {"-T", "cs_6_6", "-E", "Main", "-HV", "2021", "-WX"})
    {
        entry["args"].Push(argument);
    }
    entry["args"].Push("-I");
    entry["args"].Push((root / "src").generic_string());
    entry["watch"].Push(source.generic_string());
    entry["watch"].Push(header.generic_string());
    json::Value manifest;
    manifest["compiler"] = compiler.generic_string();
    if (cached)
    {
        manifest["cacheTool"] = *build->Find("cacheTool");
        manifest["python"] = *build->Find("python");
    }
    manifest["shaders"].Push(std::move(entry));
    fs::create_directories(root / "shaders");
    std::ofstream(root / "shaders" / "manifest.json") << manifest.Dump();

    renderer::ShaderHotReload reload(root / "shaders");
    EXPECT(reload.IsAvailable() && reload.GetShaderCount() == 1 && reload.GetWatchedFileCount() == 2);
    EXPECT(!reload.Poll());
    if (cached)
    {
        const auto cold = WaitForCompile(reload);
        EXPECT(ReloadMatches(reload, cold, cold && cold->success && cold->compiled == 1 && cold->shaders.size() == 1));
        const auto original = fs::last_write_time(output);
        // A touch validates the content but must not recompile, replace outputs or reset pipelines.
        fs::last_write_time(header, fs::last_write_time(header) + std::chrono::seconds(1));
        const auto warm = WaitForCompile(reload);
        EXPECT(ReloadMatches(reload, warm,
                             warm && warm->success && warm->cacheHits == 1 && warm->compiled == 0 &&
                                 warm->shaders.empty()));
        EXPECT(fs::last_write_time(output) == original);
    }
    const auto timestamp = fs::last_write_time(header);

    // Editing an included header recompiles the shader that includes it.
    // Preserved times must not hide a genuine edit.
    WriteSource(header, "static const float4 kFill = float4(0.5, 0.5, 0.5, 1);\n",
                cached ? std::optional(timestamp) : std::nullopt);
    std::optional<renderer::ShaderCompileResult> result = WaitForCompile(reload);
    EXPECT(ReloadMatches(reload, result,
                         result && result->success && result->shaders.size() == 1 &&
                             result->shaders[0] == "test/Fill.cs.dxil"));
    EXPECT(ReloadMatches(reload, result,
                         result && result->sharedHeaderChanged)); // *Shared.h is also compiled into C++ by convention
    EXPECT(fs::exists(output));
    const std::string good = ReadText(output);

    // A syntax error fails the compile, reports the compiler's message and keeps the previous output.
    WriteSource(source, "void Main( {\n");
    result = WaitForCompile(reload);
    EXPECT(ReloadMatches(reload, result, result && !result->success && result->log.find("error") != std::string::npos));
    EXPECT(ReadText(output) == good);
    EXPECT(!fs::exists(fs::path(output.string() + ".tmp")));

    // Fixed again, and a forced recompile of everything.
    WriteSource(source, kGoodShader);
    result = WaitForCompile(reload);
    EXPECT(ReloadMatches(reload, result, result && result->success));
    reload.RecompileAll();
    result = WaitForCompile(reload);
    EXPECT(ReloadMatches(reload, result,
                         result && result->success && !result->sharedHeaderChanged && result->compiled == 1));
    if (cached)
    {
        WriteSource(header, "static const float4 kFill = float4(1, 1, 1, 1);\n");
        result = WaitForCompile(reload);
        EXPECT(ReloadMatches(reload, result,
                             result && result->success && result->cacheHits == 1 && result->restored == 1));
        EXPECT(ReloadMatches(reload, result, result && result->shaders.size() == 1 && ReadText(output) != good));
        const auto extra = root / "src" / "Extra.hlsli";
        WriteSource(extra, "static const float4 kFill = float4(0.2, 1, 1, 1);\n");
        WriteSource(header, "#include \"Extra.hlsli\"\n");
        result = WaitForCompile(reload);
        EXPECT(ReloadMatches(reload, result, result && result->success && reload.GetWatchedFileCount() == 3));
        WriteSource(extra, "static const float4 kFill = float4(0.4, 1, 1, 1);\n");
        result = WaitForCompile(reload);
        EXPECT(ReloadMatches(reload, result,
                             result && result->success && result->compiled == 1 && result->shaders.size() == 1));
        WriteSource(header, "#include \"Late.hlsli\"\n");
        result = WaitForCompile(reload);
        EXPECT(ReloadMatches(reload, result, result && !result->success));
        WriteSource(root / "src" / "Late.hlsli", "static const float4 kFill = float4(0.8, 1, 1, 1);\n");
        result = WaitForCompile(reload);
        EXPECT(ReloadMatches(reload, result, result && result->success && result->shaders.size() == 1));
    }
}

TEST(ShaderHotReload_RecompilesChangesAndKeepsOutputsOnError)
{
    CheckHotReload(false);
}

TEST(ShaderHotReload_CacheInvalidationAndRollback)
{
    CheckHotReload(true);
}

TEST(ShaderHotReload_DiscoversNewEntriesAndRetiresOutputs)
{
    const auto build = json::Parse(ReadText(fs::path(AIR_BUILD_SHADER_DIR) / "manifest.json"));
    if (!build || !build->Find("registry") || BuildCompiler().empty())
    {
        return;
    }
    const TestFolder sandbox("air discovery");
    const auto root = sandbox.path / "shaders";
    const auto sources = sandbox.path / "src";
    fs::create_directories(root);
    fs::create_directories(sources);
    json::Value group;
    group["name"] = "test";
    group["directory"] = sources.generic_string();
    group["includeDirs"].Push(sources.generic_string());
    json::Value manifest;
    for (const auto* field : {"compiler", "python", "cacheTool"})
    {
        manifest[field] = *build->Find(field);
    }
    manifest["registry"].Push(group);
    manifest["shaders"] = json::Value::MakeArray();
    const auto manifestPath = root / "manifest.json";
    WriteSource(manifestPath, manifest.Dump());
    {
        renderer::ShaderHotReload reload(root);
        EXPECT(reload.IsAvailable() && !reload.GetShaderCount());
        auto result = WaitForCompile(reload);
        EXPECT(ReloadMatches(reload, result, result && result->success && result->shaders.empty()));

        // Editors can create a file before its first complete save. Fixing the file itself
        // must recover registration even though no successful entry existed to watch.
        const auto source = sources / "First.HLSL";
        WriteSource(source, "// incomplete\n");
        // Repair between worker completion and the frame that consumes the error. A
        // watcher attached only after reading that error would miss the second save.
        const auto deadline = std::chrono::steady_clock::now() + kCompileTimeout;
        while (!reload.IsCompiling() && std::chrono::steady_clock::now() < deadline)
        {
            reload.Poll();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        EXPECT(reload.IsCompiling());
        while (reload.IsCompiling() && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        const std::string code = "[numthreads(1,1,1)] void Main() {}\n";
        WriteSource(source, code);
        result = WaitForCompile(reload);
        EXPECT(ReloadMatches(reload, result, result && !result->success && !reload.GetShaderCount()));
        result = WaitForCompile(reload);
        const auto output = root / "test" / "First.cs.dxil";
        EXPECT(ReloadMatches(reload, result,
                             result && result->success && result->compiled == 1 && reload.GetShaderCount() == 1));
        EXPECT(fs::exists(output));

        // A target change must replace the old identity even with the same source filename.
        WriteSource(source, "// air-shader-target: ps_6_6\nfloat4 Main() : SV_Target { return 1; }\n");
        result = WaitForCompile(reload);
        EXPECT(ReloadMatches(reload, result,
                             result && result->success && result->removed.size() == 1 && result->shaders.size() == 1));
        EXPECT(!fs::exists(output) && fs::exists(root / "test" / "First.ps.dxil"));

        // Another build can register the file before the editor sees the directory change.
        const auto nested = sources / "effects" / "Second.hlsl";
        fs::create_directory(nested.parent_path());
        WriteSource(nested, code);
        const auto external = RunProcess(fs::path(manifest["python"].AsString()),
                                         {"-I", manifest["cacheTool"].AsString(), "--manifest", manifestPath.string()});
        EXPECT(external.exitCode == 0);
        result = WaitForCompile(reload);
        EXPECT(ReloadMatches(reload, result,
                             result && result->success && result->compiled == 0 && reload.GetShaderCount() == 2));
        EXPECT(ReloadMatches(reload, result,
                             result && result->shaders.size() == 1 && result->shaders[0] == "test/Second.cs.dxil"));
        RemoveSource(source);
        RemoveSource(nested);
        result = WaitForCompile(reload);
        EXPECT(ReloadMatches(reload, result,
                             result && result->success && result->removed.size() == 2 && result->shaders.empty()));
        EXPECT(reload.IsAvailable() && !reload.GetShaderCount());
        EXPECT(!fs::exists(root / "test" / "First.ps.dxil") && !fs::exists(root / "test" / "Second.cs.dxil"));
    }
}
