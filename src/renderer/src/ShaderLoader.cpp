#include "air/renderer/ShaderLoader.h"

#include "air/core/Compression.h"
#include "air/core/Log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <fstream>
#include <span>
#include <string_view>

namespace air::renderer
{
namespace
{
namespace fs = std::filesystem;

// Each frame builder owns its pipelines. Only the notification crosses threads.
std::atomic<u64> gSceneShaderRevision{1};

// tools/shader_pack.py stores a small sorted directory followed by independently compressed shader
// blobs. All offsets are relative to the start of the payload. Equal blobs share a single offset.
constexpr u32 kMaxShaderBytes = 64u << 20;
constexpr u32 kMaxDirectoryBytes = 1u << 20;

u32 ReadU32(const u8* p)
{
    return u32(p[0]) | (u32(p[1]) << 8) | (u32(p[2]) << 16) | (u32(p[3]) << 24);
}

bool ReadBytes(std::ifstream& file, std::span<u8> bytes)
{
    return bool(file.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size())));
}

bool SafeKey(std::string_view key)
{
    const size_t slash = key.find('/');
    if (slash == std::string_view::npos || !slash || key.find('/', slash + 1) != std::string_view::npos ||
        key.front() == '.' || slash + 1 >= key.size() || key[slash + 1] == '.')
    {
        return false;
    }
    return (key.ends_with(".dxil") || key.ends_with(".spv")) &&
           key.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-") ==
               std::string_view::npos;
}

struct PackedShader
{
    std::string_view key;
    std::streamoff offset;
    u32 packedSize;
    u32 size;
};

// One open file for both the directory and the read. No shared pointer to a previous generation
// survives a reload, even if a replacement file has exactly the same size and timestamp.
struct ShaderPack
{
    std::ifstream file;
    std::vector<u8> directory;
    std::vector<PackedShader> entries;

    bool Open(const fs::path& root)
    {
        const fs::path path = root / "shaders.airpack";
        file.open(path, std::ios::binary | std::ios::ate);
        if (!file)
        {
            return false;
        }
        if (!ReadDirectory())
        {
            AIR_LOG(Error, "Shader", "invalid shader directory in {}", path.string());
            return false;
        }
        return true;
    }

    bool ReadDirectory()
    {
        const std::streamoff length = file.tellg();
        std::array<u8, 24> header{};
        file.seekg(0);
        if (!ReadBytes(file, header) || std::string_view(reinterpret_cast<const char*>(header.data()), 8) != "AIRSPK01")
        {
            return false;
        }
        const u32 count = ReadU32(header.data() + 8);
        const u32 dirSize = ReadU32(header.data() + 12);
        const u32 payloadSize = ReadU32(header.data() + 16);
        const std::streamoff base = std::streamoff(header.size()) + dirSize;
        if (count == 0 || count > dirSize / 16 || dirSize > kMaxDirectoryBytes || base + payloadSize != length)
        {
            return false;
        }
        directory.resize(dirSize);
        if (!ReadBytes(file, directory))
        {
            return false;
        }
        u32 hash = 2166136261u;
        for (u8 byte : directory)
        {
            hash = (hash ^ byte) * 16777619u;
        }
        if (hash != ReadU32(header.data() + 20))
        {
            return false;
        }
        entries.reserve(count);
        std::span<const u8> rest(directory);
        for (u32 index = 0; index < count; ++index)
        {
            if (rest.size() < 16)
            {
                return false;
            }
            const u32 offset = ReadU32(rest.data());
            const u32 packedSize = ReadU32(rest.data() + 4);
            const u32 size = ReadU32(rest.data() + 8);
            const u32 nameSize = ReadU32(rest.data() + 12);
            rest = rest.subspan(16);
            if (nameSize > rest.size() || offset > payloadSize || packedSize > payloadSize - offset || packedSize < 6 ||
                packedSize > kMaxShaderBytes + (1u << 20) || !size || size > kMaxShaderBytes)
            {
                return false;
            }
            const std::string_view key(reinterpret_cast<const char*>(rest.data()), nameSize);
            if (!SafeKey(key) || (!entries.empty() && key <= entries.back().key))
            {
                return false;
            }
            entries.push_back({key, base + offset, packedSize, size});
            rest = rest.subspan(nameSize);
        }
        return rest.empty();
    }

    bool Read(const PackedShader& shader, std::vector<u8>& bytes)
    {
        file.seekg(shader.offset);
        std::vector<u8> compressed(shader.packedSize);
        bytes.resize(shader.size);
        std::string error;
        if (!ReadBytes(file, compressed) || !InflateZlib(compressed, bytes, &error))
        {
            AIR_LOG(Error, "Shader", "cannot read packed shader {}: {}", shader.key, error);
            bytes.clear();
            return false;
        }
        return true;
    }
};

bool ReadShader(const fs::path& path, std::vector<u8>& bytes)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (file)
    {
        const std::streamoff length = file.tellg();
        if (length <= 0 || length > kMaxShaderBytes)
        {
            return false;
        }
        bytes.resize(size_t(length));
        file.seekg(0);
        if (!ReadBytes(file, bytes))
        {
            bytes.clear();
            return false;
        }
        return true;
    }

    // Never fall back to old code when a newer loose output exists but cannot be opened.
    std::error_code error;
    if (fs::exists(path, error) || error)
    {
        return false;
    }
    ShaderPack pack;
    const fs::path feature = path.parent_path();
    if (!pack.Open(feature.parent_path()))
    {
        return false;
    }
    const auto key = (feature.filename() / path.filename()).generic_string();
    const auto shader = std::ranges::lower_bound(pack.entries, std::string_view(key), {}, &PackedShader::key);
    return shader != pack.entries.end() && shader->key == key && pack.Read(*shader, bytes);
}

fs::path ShaderPath(const rhi::Device& device, const fs::path& dir, const std::string& stem)
{
    return dir / (stem + (device.GetBackend() == rhi::Backend::Vulkan ? ".spv" : ".dxil"));
}

rhi::ShaderBlob LoadBlob(const rhi::Device& device, const fs::path& dir, const std::string& stem,
                         std::string entryPoint, bool required)
{
    rhi::ShaderBlob blob;
    blob.entryPoint = std::move(entryPoint);
    const fs::path path = ShaderPath(device, dir, stem);
    blob.assetKey = (path.parent_path().filename() / path.filename()).generic_string();
    if (!ReadShader(path, blob.bytecode) && required && device.GetBackend() != rhi::Backend::Null)
    {
        AIR_LOG(Error, "Shader", "missing or unreadable compiled shader {}", path.string());
    }
    return blob;
}
} // namespace

std::vector<std::string> ListPackedShaders(const fs::path& root)
{
    ShaderPack pack;
    if (!pack.Open(root))
    {
        return {};
    }
    std::vector<std::string> keys;
    keys.reserve(pack.entries.size());
    std::vector<u8> bytes;
    for (const PackedShader& shader : pack.entries)
    {
        if (!pack.Read(shader, bytes))
        {
            return {};
        }
        keys.emplace_back(shader.key);
    }
    return keys;
}

rhi::ShaderBlob LoadShader(const rhi::Device& device, const std::filesystem::path& dir, const std::string& stem,
                           std::string entryPoint)
{
    return LoadBlob(device, dir, stem, std::move(entryPoint), true);
}

void InvalidateSceneShaders()
{
    gSceneShaderRevision.fetch_add(1, std::memory_order_release);
}

void LazyComputePipeline::Load(const rhi::Device& device, const std::filesystem::path& dir, const std::string& stem,
                               std::string debugName, u32 pushConstantBytes)
{
    if (dir.filename() == "renderer")
    {
        mSceneRevision = gSceneShaderRevision.load(std::memory_order_acquire);
        mScenePath = ShaderPath(device, dir, stem);
    }
    mDesc.shader = LoadBlob(device, dir, stem, "Main", false);
    mAvailable = device.GetBackend() == rhi::Backend::Null || !mDesc.shader.bytecode.empty();
    mDesc.pushConstantBytes = pushConstantBytes;
    mDesc.debugName = std::move(debugName);
    mDesc.async = true;
}

bool LazyComputePipeline::Refresh(rhi::Device& device)
{
    if (!mSceneRevision)
    {
        return false;
    }
    const u64 revision = gSceneShaderRevision.load(std::memory_order_acquire);
    if (revision == mSceneRevision)
    {
        return false;
    }
    mSceneRevision = revision;
    std::vector<u8> bytes;
    if (!ReadShader(mScenePath, bytes))
    {
        if (device.GetBackend() != rhi::Backend::Null)
        {
            AIR_LOG(Warning, "Shader", "could not refresh {}, keeping the previous shader", mScenePath.string());
        }
        return false;
    }
    if (bytes == mDesc.shader.bytecode)
    {
        return false;
    }
    mDesc.shader.bytecode.swap(bytes);
    if (mPipeline.IsValid())
    {
        rhi::ComputePipelineDesc desc = mDesc;
        desc.async = false; // the previous pipeline stays where the driver refuses the new one
        const auto replacement = device.CreateComputePipeline(desc);
        if (!replacement.IsValid())
        {
            mDesc.shader.bytecode.swap(bytes);
            AIR_LOG(Error, "Shader", "keeping the previous pipeline for {}", mScenePath.string());
            return false;
        }
        device.DestroyPipeline(mPipeline);
        mPipeline = replacement;
    }
    mAvailable = true;
    return true;
}

rhi::PipelineHandle LazyComputePipeline::Get(rhi::Device& device)
{
    Refresh(device);
    if (!mPipeline.IsValid() && mAvailable)
    {
        mPipeline = device.CreateComputePipeline(mDesc);
        mAvailable = mPipeline.IsValid();
        // Only persistent scene pipelines compare old and new bytecode on an edit.
        if (!mSceneRevision)
        {
            mDesc.shader.bytecode = std::vector<u8>{};
        }
    }
    mAvailable = mAvailable && !device.IsPipelineRefused(mPipeline);
    return mPipeline;
}

bool LazyComputePipeline::Create(rhi::Device& device)
{
    mAvailable = device.WaitForPipeline(Get(device));
    return mAvailable;
}

void LazyComputePipeline::Destroy(rhi::Device& device)
{
    if (mPipeline.IsValid())
    {
        device.DestroyPipeline(mPipeline);
    }
    mPipeline = {};
    mScenePath.clear();
    mSceneRevision = 0;
    mAvailable = false;
}

void LazyGraphicsPipeline::Load(const rhi::Device& device, const std::filesystem::path& dir,
                                rhi::GraphicsPipelineDesc desc, const std::string& vertexOrMeshStem,
                                const std::string& pixelStem)
{
    mDesc = std::move(desc);
    mDesc.async = true;
    auto& first = vertexOrMeshStem.ends_with(".ms") ? mDesc.mesh : mDesc.vertex;
    first = LoadBlob(device, dir, vertexOrMeshStem, "Main", false);
    if (!pixelStem.empty())
    {
        mDesc.pixel = LoadBlob(device, dir, pixelStem, "Main", false);
    }
    mAvailable = device.GetBackend() == rhi::Backend::Null ||
                 (!first.bytecode.empty() && (pixelStem.empty() || !mDesc.pixel.bytecode.empty()));
}

rhi::PipelineHandle LazyGraphicsPipeline::Get(rhi::Device& device)
{
    if (!mPipeline.IsValid() && mAvailable)
    {
        mPipeline = device.CreateGraphicsPipeline(mDesc);
        mAvailable = mPipeline.IsValid();
        mDesc.vertex.bytecode = {};
        mDesc.mesh.bytecode = {};
        mDesc.pixel.bytecode = {};
    }
    mAvailable = mAvailable && !device.IsPipelineRefused(mPipeline);
    return mPipeline;
}

bool LazyGraphicsPipeline::Create(rhi::Device& device)
{
    mAvailable = device.WaitForPipeline(Get(device));
    return mAvailable;
}

void LazyGraphicsPipeline::Destroy(rhi::Device& device)
{
    if (mPipeline.IsValid())
    {
        device.DestroyPipeline(mPipeline);
    }
    mPipeline = {};
    mAvailable = false;
}

void LazyRayTracingPipeline::Load(const rhi::Device& device, const std::filesystem::path& dir,
                                  rhi::RayTracingPipelineDesc desc, const std::string& stem)
{
    mDesc = std::move(desc);
    mDesc.async = true;
    mDesc.library = LoadBlob(device, dir, stem, "", true);
    mAvailable = device.GetBackend() == rhi::Backend::Null || !mDesc.library.bytecode.empty();
}

rhi::PipelineHandle LazyRayTracingPipeline::Get(rhi::Device& device)
{
    if (!mPipeline.IsValid() && mAvailable)
    {
        mPipeline = device.CreateRayTracingPipeline(mDesc);
        mAvailable = mPipeline.IsValid();
        mDesc.library.bytecode = {};
    }
    mAvailable = mAvailable && !device.IsPipelineRefused(mPipeline);
    return mPipeline;
}

void LazyRayTracingPipeline::Destroy(rhi::Device& device)
{
    if (mPipeline.IsValid())
    {
        device.DestroyPipeline(mPipeline);
    }
    mPipeline = {};
    mAvailable = false;
}

} // namespace air::renderer
