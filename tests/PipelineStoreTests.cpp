// The driver's compiled pipelines on disk (src/rhi/src/PipelineStore.h): what one process saved another finds, damaged
// files are misses, and the budget drops the blobs used longest ago.

#include "TestFramework.h"

#include "../src/rhi/src/PipelineStore.h"

#include "air/core/TaskSystem.h"

#include <atomic>
#include <barrier>
#include <chrono>
#include <format>
#include <fstream>
#include <thread>

using namespace air;
using rhi::PipelineStore;
namespace fs = std::filesystem;

namespace
{

struct StoreFolder
{
    fs::path path = fs::temp_directory_path() /
                    std::format("air-pipelines-{}", std::chrono::steady_clock::now().time_since_epoch().count());
    ~StoreFolder()
    {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

PipelineStore::Key KeyOf(u8 value)
{
    PipelineStore::Key key{};
    key.fill(value);
    return key;
}

std::vector<u8> BlobOf(u8 value, size_t bytes = 1000)
{
    std::vector<u8> blob(bytes, value);
    blob.back() = u8(value + 1);
    return blob;
}

// As if its last use were that long ago.
void Age(const fs::path& path, std::chrono::hours age)
{
    fs::last_write_time(path, fs::file_time_type::clock::now() - age);
}

void Write(const fs::path& path, std::string_view text)
{
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
}

} // namespace

TEST(PipelineStore_KeepsBlobsAcrossInstances)
{
    StoreFolder folder;
    {
        const PipelineStore store(folder.path, "driver-a");
        EXPECT(store.Load(KeyOf(1)).empty());
        EXPECT(store.GetUsage().files == 0);
        EXPECT(store.Save(KeyOf(1), BlobOf(1)));
        EXPECT(store.Save(KeyOf(2), BlobOf(2, 7)));
        EXPECT(!store.Save(KeyOf(3), {}));
        EXPECT(store.Save(KeyOf(1), BlobOf(9))); // compiled again: the new one replaces it
    }
    const PipelineStore store(folder.path, "driver-a");
    EXPECT(store.Load(KeyOf(1)) == BlobOf(9));
    EXPECT(store.Load(KeyOf(2)) == BlobOf(2, 7));
    EXPECT(store.Load(KeyOf(3)).empty());
    EXPECT(store.GetUsage().files == 2); // no temporary file stays
    // Another driver compiles its own.
    const PipelineStore other(folder.path, "driver-b");
    EXPECT(other.Load(KeyOf(1)).empty());
    EXPECT(other.Save(KeyOf(1), BlobOf(5)));
    EXPECT(store.Load(KeyOf(1)) == BlobOf(9));
    EXPECT(store.GetUsage().files == 3); // the budget is the folder's
}

TEST(PipelineStore_DamagedFilesAreMisses)
{
    StoreFolder folder;
    const PipelineStore store(folder.path, "driver");
    EXPECT(store.Save(KeyOf(1), BlobOf(1)));
    const fs::path path = store.PathOf(KeyOf(1));
    const auto size = fs::file_size(path);
    { // one byte changed
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(std::streamoff(size) - 100);
        file.put('x');
    }
    EXPECT(store.Load(KeyOf(1)).empty());
    EXPECT(store.Save(KeyOf(1), BlobOf(1)));
    EXPECT(store.Load(KeyOf(1)) == BlobOf(1));
    for (const auto length : {size - 1, std::uintmax_t(24), std::uintmax_t(3), std::uintmax_t(0)})
    {
        fs::resize_file(path, length); // cut off
        EXPECT(store.Load(KeyOf(1)).empty());
    }
}

TEST(PipelineStore_TrimDropsTheOnesUsedLongestAgo)
{
    StoreFolder folder;
    const PipelineStore store(folder.path, "driver");
    const PipelineStore old(folder.path, "old-driver");
    for (u8 i = 0; i < 6; ++i)
    {
        EXPECT(store.Save(KeyOf(i), BlobOf(i)));
        Age(store.PathOf(KeyOf(i)), std::chrono::hours(100 - i)); // 0 the oldest
    }
    EXPECT(old.Save(KeyOf(0), BlobOf(0)));
    Age(old.PathOf(KeyOf(0)), std::chrono::hours(1000));
    // What the folder holds besides: the recipes, whatever a person put there.
    const std::string recipes = "recipes", text(5000, 'n');
    Write(folder.path / "observed.airrecipes", recipes);
    Write(folder.path / "driver" / "notes.txt", text);
    Write(folder.path / "driver" / "0123.pso", text);
    // An interrupted write of last week, and the library file of earlier versions.
    const std::string name = store.PathOf(KeyOf(7)).stem().string();
    Write(folder.path / "driver" / (name + ".0000000100000002.tmp"), "half");
    Age(folder.path / "driver" / (name + ".0000000100000002.tmp"), std::chrono::hours(2000));
    Write(folder.path / "0011.airpso", "library");
    Age(folder.path / "0011.airpso", std::chrono::hours(3000));

    const u64 each = fs::file_size(store.PathOf(KeyOf(0)));
    EXPECT(store.GetUsage().files == 9);
    // A use counts: the oldest of the current driver becomes the newest.
    EXPECT(store.Load(KeyOf(0)) == BlobOf(0));

    EXPECT(store.Trim(1u << 20, 0).files == 9); // within the budget: nothing goes
    const auto left = store.Trim(5 * each, 3 * each);
    EXPECT(left.files == 3 && left.bytes == 3 * each);
    EXPECT(store.Load(KeyOf(0)) == BlobOf(0) && store.Load(KeyOf(4)) == BlobOf(4) && store.Load(KeyOf(5)) == BlobOf(5));
    EXPECT(store.Load(KeyOf(1)).empty() && store.Load(KeyOf(2)).empty() && store.Load(KeyOf(3)).empty());
    EXPECT(!fs::exists(folder.path / "old-driver") && !fs::exists(folder.path / "0011.airpso"));
    EXPECT(fs::file_size(folder.path / "observed.airrecipes") == recipes.size());
    EXPECT(fs::exists(folder.path / "driver" / "notes.txt") && fs::exists(folder.path / "driver" / "0123.pso"));
}

// Processes that trim at once see the same files, and choose the same ones to go: none that all of them would keep.
TEST(PipelineStore_TwoThatTrimAtOnceDeleteOnce)
{
    StoreFolder folder;
    const PipelineStore store(folder.path, "driver");
    constexpr u8 kFiles = 240;
    for (u8 i = 0; i < kFiles; ++i)
    {
        EXPECT(store.Save(KeyOf(i), BlobOf(i)));
        Age(store.PathOf(KeyOf(i)), std::chrono::hours(1000 - i));
    }
    const u64 each = store.GetUsage().bytes / kFiles;
    std::barrier start(3);
    const auto trim = [&]
    {
        const PipelineStore own(folder.path, "driver");
        start.arrive_and_wait();
        own.Trim(230 * each, 160 * each);
    };
    std::thread one(trim), two(trim), three(trim);
    one.join();
    two.join();
    three.join();
    EXPECT(store.GetUsage().files == 160);
    EXPECT(store.Load(KeyOf(kFiles - 160)) == BlobOf(kFiles - 160) && store.Load(KeyOf(kFiles - 161)).empty());
}

// Tasks compile side by side, some of them the same pipeline: a reader sees a whole blob or none.
TEST(PipelineStore_WritersAndReadersSideBySide)
{
    StoreFolder folder;
    const PipelineStore store(folder.path, "driver");
    TaskSystem tasks(4);
    std::atomic<u32> torn{0};
    tasks.ParallelFor(200,
                      [&](u32 i)
                      {
                          const u8 key = u8(i % 5);
                          const std::vector<u8> blob = BlobOf(key, 20000 + key);
                          if (i % 3 == 0)
                          {
                              store.Save(KeyOf(key), blob);
                          }
                          const std::vector<u8> loaded = store.Load(KeyOf(key));
                          torn += !loaded.empty() && loaded != blob ? 1 : 0;
                      });
    EXPECT(torn == 0);
    for (u8 key = 0; key < 5; ++key)
    {
        EXPECT(store.Load(KeyOf(key)) == BlobOf(key, 20000 + key));
    }
    EXPECT(store.GetUsage().files == 5);
}
