#include "air/script/Source.h"

#include "Compile.h"

#include "air/core/Json.h"
#include "air/core/Log.h"
#include "air/script/Tests.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>

namespace air::script
{

namespace
{

namespace fs = std::filesystem;

std::optional<std::string> ReadFile(const fs::path& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        return std::nullopt;
    }
    return std::string(std::istreambuf_iterator<char>(file), {});
}

// What a file can be called on every system. Elsewhere a backslash or a drive's colon would lead out of a folder.
bool IsPlainName(std::string_view name)
{
    return name.find_first_of("\\:*?\"<>|") == std::string_view::npos &&
           std::ranges::none_of(name, [](char c) { return static_cast<unsigned char>(c) < 0x20; });
}

bool IsModule(const fs::path& path)
{
    const std::string name = path.filename().generic_string();
    return name.ends_with(".json") || (name.ends_with(".luau") && !name.ends_with(".d.luau"));
}

class FolderSource final : public Source
{
public:
    struct Root
    {
        std::string prefix; // "" or "@design/"
        fs::path folder;
    };

    explicit FolderSource(std::vector<Root> roots) : mRoots(std::move(roots)) {}

    std::vector<SourceFile> List() const override
    {
        std::vector<SourceFile> files;
        for (const Root& root : mRoots)
        {
            std::error_code error;
            for (fs::recursive_directory_iterator it(root.folder, error), end; !error && it != end; it.increment(error))
            {
                if (it->path().filename().generic_string().starts_with('.'))
                {
                    if (it->is_directory(error))
                    {
                        it.disable_recursion_pending();
                    }
                    continue;
                }
                if (!it->is_regular_file(error) || !IsModule(it->path()))
                {
                    continue;
                }
                const auto time = it->last_write_time(error).time_since_epoch().count();
                const u64 size = it->file_size(error);
                files.push_back({root.prefix + it->path().lexically_relative(root.folder).generic_string(),
                                 u64(time) ^ (size * 0x9E3779B97F4A7C15ull)});
            }
        }
        std::sort(files.begin(), files.end(), [](const SourceFile& a, const SourceFile& b) { return a.name < b.name; });
        return files;
    }

    std::optional<std::string> Read(const std::string& name) const override
    {
        const std::optional<fs::path> path = Find(name);
        return path ? ReadFile(*path) : std::nullopt;
    }

    std::string PathOf(const std::string& name) const override
    {
        const std::optional<fs::path> path = Find(name);
        return path ? path->generic_string() : name;
    }

private:
    std::optional<fs::path> Find(const std::string& name) const
    {
        for (const Root& root : mRoots)
        {
            if (root.prefix.empty() ? !name.starts_with('@') : name.starts_with(root.prefix))
            {
                return (root.folder / name.substr(root.prefix.size())).lexically_normal();
            }
        }
        return std::nullopt;
    }

    std::vector<Root> mRoots;
};

class PackSource final : public Source
{
public:
    explicit PackSource(std::map<std::string, std::string> files) : mFiles(std::move(files)) {}

    std::vector<SourceFile> List() const override
    {
        std::vector<SourceFile> files;
        files.reserve(mFiles.size());
        for (const auto& [name, text] : mFiles)
        {
            files.push_back({name, 0});
        }
        return files;
    }
    std::optional<std::string> Read(const std::string& name) const override
    {
        const auto file = mFiles.find(name);
        return file == mFiles.end() ? std::nullopt : std::optional(file->second);
    }
    bool IsCompiled() const override { return true; }

private:
    std::map<std::string, std::string> mFiles;
};

// A pack: the header, then per file its name and its bytes, each after its length.
constexpr char kPackMagic[8] = {'A', 'I', 'R', 'S', 'C', 'R', 'P', '1'};

void AppendBlock(std::string& out, std::string_view bytes)
{
    const u32 size = u32(bytes.size());
    out.append(reinterpret_cast<const char*>(&size), sizeof(size));
    out.append(bytes);
}

bool TakeBlock(std::string_view& in, std::string& out)
{
    u32 size = 0;
    if (in.size() < sizeof(size))
    {
        return false;
    }
    std::memcpy(&size, in.data(), sizeof(size));
    in.remove_prefix(sizeof(size));
    if (in.size() < size)
    {
        return false;
    }
    out.assign(in.substr(0, size));
    in.remove_prefix(size);
    return true;
}

} // namespace

std::shared_ptr<const Source> OpenFolder(const fs::path& folder, const std::map<std::string, fs::path>& aliases)
{
    std::error_code error;
    if (!fs::is_directory(folder, error))
    {
        AIR_LOG(Error, "Script", "{} is not a folder", folder.generic_string());
        return nullptr;
    }
    std::map<std::string, fs::path> targets = aliases;
    const fs::path configPath = folder / ".luaurc";
    if (const std::optional<std::string> text = ReadFile(configPath))
    {
        std::string problem;
        const std::optional<json::Value> config = json::Parse(*text, &problem);
        if (!config)
        {
            AIR_LOG(Error, "Script", "{}: {}", configPath.generic_string(), problem);
            return nullptr;
        }
        if (const json::Value* named = config->Find("aliases"))
        {
            for (const auto& [name, target] : named->AsObject())
            {
                targets.try_emplace(name, (folder / target.AsString()).lexically_normal());
            }
        }
    }
    targets.erase("air"); // the library's, which is part of the engine; editors read it from a folder
    std::vector<FolderSource::Root> roots = {{"", folder}};
    for (const auto& [name, target] : targets)
    {
        roots.push_back({"@" + name + "/", target});
    }
    return std::make_shared<FolderSource>(std::move(roots));
}

MemorySource::MemorySource(std::map<std::string, std::string> files)
{
    for (auto& [name, text] : files)
    {
        Set(name, std::move(text));
    }
}

void MemorySource::Set(const std::string& name, std::string text)
{
    const std::scoped_lock lock(mMutex);
    mFiles[name] = {std::move(text), ++mStamps};
}

void MemorySource::Remove(const std::string& name)
{
    const std::scoped_lock lock(mMutex);
    mFiles.erase(name);
}

std::vector<SourceFile> MemorySource::List() const
{
    const std::scoped_lock lock(mMutex);
    std::vector<SourceFile> files;
    files.reserve(mFiles.size());
    for (const auto& [name, file] : mFiles)
    {
        files.push_back({name, file.stamp});
    }
    return files;
}

std::optional<std::string> MemorySource::Read(const std::string& name) const
{
    const std::scoped_lock lock(mMutex);
    const auto file = mFiles.find(name);
    return file == mFiles.end() ? std::nullopt : std::optional(file->second.text);
}

std::string WritePack(const Source& source, const fs::path& file)
{
    std::string pack(kPackMagic, sizeof(kPackMagic));
    std::string errors;
    for (const SourceFile& entry : source.List())
    {
        if (entry.name.ends_with(kTestEnding))
        {
            continue;
        }
        std::optional<std::string> text = source.Read(entry.name);
        if (!text)
        {
            errors += source.PathOf(entry.name) + ": cannot be read\n";
            continue;
        }
        if (entry.name.ends_with(".luau"))
        {
            Compiled compiled = Compile("@" + source.PathOf(entry.name), *text, {.traceable = false});
            errors += compiled.error.empty() ? "" : compiled.error + "\n";
            text = std::move(compiled.bytecode);
        }
        else if (std::string problem; !json::Parse(*text, &problem))
        {
            errors += source.PathOf(entry.name) + ": " + problem + "\n";
        }
        AppendBlock(pack, entry.name);
        AppendBlock(pack, *text);
    }
    if (!errors.empty())
    {
        return errors;
    }
    std::ofstream out(file, std::ios::binary);
    out.write(pack.data(), std::streamsize(pack.size()));
    out.close();
    return out ? std::string() : file.generic_string() + ": cannot be written\n";
}

std::shared_ptr<const Source> OpenPack(const fs::path& file)
{
    const std::optional<std::string> pack = ReadFile(file);
    std::map<std::string, std::string> files;
    std::string_view rest = pack ? std::string_view(*pack) : std::string_view();
    if (!rest.starts_with(std::string_view(kPackMagic, sizeof(kPackMagic))))
    {
        AIR_LOG(Error, "Script", "{} is not a script pack of this engine", file.generic_string());
        return nullptr;
    }
    rest.remove_prefix(sizeof(kPackMagic));
    while (!rest.empty())
    {
        std::string name;
        std::string bytes;
        if (!TakeBlock(rest, name) || !TakeBlock(rest, bytes))
        {
            AIR_LOG(Error, "Script", "{} is cut short", file.generic_string());
            return nullptr;
        }
        files[name] = std::move(bytes);
    }
    return std::make_shared<PackSource>(std::move(files));
}

bool IsInside(std::string_view path)
{
    while (true)
    {
        const size_t slash = path.find('/');
        const std::string_view part = path.substr(0, slash);
        if (part.empty() || part == ".." || !IsPlainName(part))
        {
            return false;
        }
        if (slash == std::string_view::npos)
        {
            return true;
        }
        path.remove_prefix(slash + 1);
    }
}

std::string ResolveModule(std::string_view from, std::string_view request, std::string& error)
{
    // The alias a path starts with stays in front: no ".." leads out of it.
    const auto split = [](std::string_view path)
    {
        std::vector<std::string_view> parts;
        while (true)
        {
            const size_t slash = path.find('/');
            parts.push_back(path.substr(0, slash));
            if (slash == std::string_view::npos)
            {
                return parts;
            }
            path.remove_prefix(slash + 1);
        }
    };
    std::vector<std::string_view> path;
    size_t fixed = 0;
    if (request.starts_with("./") || request.starts_with("../"))
    {
        path = split(from);
        path.pop_back();
        fixed = from.starts_with('@') ? 1 : 0;
    }
    else if (request.starts_with('@') && request.find('/') != std::string_view::npos)
    {
        fixed = 1;
    }
    else
    {
        error = std::format("\"{}\" must start with ./, ../ or @alias/", request);
        return {};
    }
    for (const std::string_view part : split(request))
    {
        if (part == "..")
        {
            if (path.size() <= fixed)
            {
                error = std::format("\"{}\" leads out of the scripts", request);
                return {};
            }
            path.pop_back();
        }
        else if (part.empty())
        {
            error = std::format("\"{}\" has an empty part", request);
            return {};
        }
        else if (!IsPlainName(part))
        {
            error = std::format("\"{}\" has a character that no file's name has", request);
            return {};
        }
        else if (part != ".")
        {
            path.push_back(part);
        }
    }
    std::string file;
    for (const std::string_view part : path)
    {
        file += (file.empty() ? "" : "/") + std::string(part);
    }
    if (file.ends_with(".luau"))
    {
        error = std::format("\"{}\" names a script without its ending", request);
        return {};
    }
    return file.ends_with(".json") ? file : file + ".luau";
}

} // namespace air::script
