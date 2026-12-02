#include "air/core/Image.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <string>

namespace air
{

namespace
{

float LinearToSrgb(float v)
{
    v = std::clamp(v, 0.0f, 1.0f);
    return v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
}

float SrgbToLinear(float v)
{
    return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

// Reads the next whitespace separated token of a PNM/PFM header, skipping '#' comments.
bool ReadToken(std::istream& in, std::string& token)
{
    token.clear();
    char c;
    while (in.get(c))
    {
        if (c == '#')
        {
            std::string ignored;
            std::getline(in, ignored);
        }
        else if (!std::isspace(static_cast<unsigned char>(c)))
        {
            token += c;
            break;
        }
    }
    while (in.get(c) && !std::isspace(static_cast<unsigned char>(c)))
    {
        token += c;
    }
    return !token.empty();
}

} // namespace

bool WritePfm(const std::filesystem::path& path, const Image& image)
{
    std::ofstream out(path, std::ios::binary);
    if (!out)
    {
        return false;
    }
    const bool littleEndian = std::endian::native == std::endian::little;
    out << "PF\n" << image.width << ' ' << image.height << '\n' << (littleEndian ? "-1.0" : "1.0") << '\n';
    // PFM stores rows bottom to top.
    std::vector<float> row(size_t(image.width) * 3);
    for (u32 y = image.height; y-- > 0;)
    {
        for (u32 x = 0; x < image.width; ++x)
        {
            const float* p = image.At(x, y);
            row[x * 3 + 0] = p[0];
            row[x * 3 + 1] = p[1];
            row[x * 3 + 2] = p[2];
        }
        out.write(reinterpret_cast<const char*>(row.data()), std::streamsize(row.size() * sizeof(float)));
    }
    return bool(out);
}

std::optional<Image> ReadPfm(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    std::string magic, w, h, scale;
    if (!in || !ReadToken(in, magic) || (magic != "PF" && magic != "Pf") || !ReadToken(in, w) || !ReadToken(in, h) ||
        !ReadToken(in, scale))
    {
        return std::nullopt;
    }
    const u32 channels = magic == "PF" ? 3 : 1;
    Image image(u32(std::stoul(w)), u32(std::stoul(h)));
    const bool fileLittle = std::stof(scale) < 0.0f;
    const bool swap = fileLittle != (std::endian::native == std::endian::little);
    std::vector<float> row(size_t(image.width) * channels);
    for (u32 y = image.height; y-- > 0;)
    {
        if (!in.read(reinterpret_cast<char*>(row.data()), std::streamsize(row.size() * sizeof(float))))
        {
            return std::nullopt;
        }
        for (float& f : row)
        {
            if (swap)
            {
                u32 bits;
                std::memcpy(&bits, &f, 4);
                bits = (bits >> 24) | ((bits >> 8) & 0xFF00) | ((bits << 8) & 0xFF0000) | (bits << 24);
                std::memcpy(&f, &bits, 4);
            }
        }
        for (u32 x = 0; x < image.width; ++x)
        {
            float* p = image.At(x, y);
            for (u32 c = 0; c < 3; ++c)
            {
                p[c] = row[x * channels + (channels == 3 ? c : 0)];
            }
            p[3] = 1.0f;
        }
    }
    return image;
}

bool WritePpm(const std::filesystem::path& path, const Image& image, bool encodeSrgb)
{
    std::ofstream out(path, std::ios::binary);
    if (!out)
    {
        return false;
    }
    out << "P6\n" << image.width << ' ' << image.height << "\n255\n";
    std::vector<u8> row(size_t(image.width) * 3);
    for (u32 y = 0; y < image.height; ++y)
    {
        for (u32 x = 0; x < image.width; ++x)
        {
            const float* p = image.At(x, y);
            for (u32 c = 0; c < 3; ++c)
            {
                const float v = encodeSrgb ? LinearToSrgb(p[c]) : std::clamp(p[c], 0.0f, 1.0f);
                row[x * 3 + c] = u8(std::lround(v * 255.0f));
            }
        }
        out.write(reinterpret_cast<const char*>(row.data()), std::streamsize(row.size()));
    }
    return bool(out);
}

std::optional<Image> ReadPpm(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    std::string magic, w, h, maxValue;
    if (!in || !ReadToken(in, magic) || magic != "P6" || !ReadToken(in, w) || !ReadToken(in, h) ||
        !ReadToken(in, maxValue) || std::stoi(maxValue) != 255)
    {
        return std::nullopt;
    }
    Image image(u32(std::stoul(w)), u32(std::stoul(h)));
    std::vector<u8> row(size_t(image.width) * 3);
    for (u32 y = 0; y < image.height; ++y)
    {
        if (!in.read(reinterpret_cast<char*>(row.data()), std::streamsize(row.size())))
        {
            return std::nullopt;
        }
        for (u32 x = 0; x < image.width; ++x)
        {
            float* p = image.At(x, y);
            for (u32 c = 0; c < 3; ++c)
            {
                p[c] = SrgbToLinear(row[x * 3 + c] / 255.0f);
            }
            p[3] = 1.0f;
        }
    }
    return image;
}

std::optional<Image> ReadImage(const std::filesystem::path& path)
{
    const std::string ext = path.extension().string();
    if (ext == ".pfm")
    {
        return ReadPfm(path);
    }
    if (ext == ".ppm")
    {
        return ReadPpm(path);
    }
    return std::nullopt;
}

std::vector<u32> ChromaticityRegions(const Image& image, float tolerance)
{
    const size_t count = size_t(image.width) * image.height;
    std::vector<float> chroma(count * 3, 0.0f);
    std::vector<u8> lit(count, 0);
    for (size_t i = 0; i < count; ++i)
    {
        const float* p = &image.rgba[i * 4];
        const float largest = std::max({p[0], p[1], p[2]});
        if (largest > 1e-6f)
        {
            lit[i] = 1;
            for (u32 c = 0; c < 3; ++c)
            {
                chroma[i * 3 + c] = p[c] / largest;
            }
        }
    }
    // Union-find over the pixels, joining each to its right and lower neighbours of the same chromaticity.
    std::vector<u32> parent(count);
    for (size_t i = 0; i < count; ++i)
    {
        parent[i] = u32(i);
    }
    auto find = [&](u32 v)
    {
        while (parent[v] != v)
        {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        return v;
    };
    auto join = [&](size_t a, size_t b)
    {
        if (lit[a] == 0 || lit[b] == 0)
        {
            return;
        }
        for (u32 c = 0; c < 3; ++c)
        {
            if (std::abs(chroma[a * 3 + c] - chroma[b * 3 + c]) >= tolerance)
            {
                return;
            }
        }
        parent[find(u32(a))] = find(u32(b));
    };
    for (u32 y = 0; y < image.height; ++y)
    {
        for (u32 x = 0; x < image.width; ++x)
        {
            const size_t i = size_t(y) * image.width + x;
            if (x + 1 < image.width)
            {
                join(i, i + 1);
            }
            if (y + 1 < image.height)
            {
                join(i, i + image.width);
            }
        }
    }
    std::vector<u32> pixels(count, 0);
    for (size_t i = 0; i < count; ++i)
    {
        if (lit[i] != 0)
        {
            ++pixels[find(u32(i))];
        }
    }
    std::vector<u32> regions;
    for (u32 n : pixels)
    {
        if (n > 0)
        {
            regions.push_back(n);
        }
    }
    return regions;
}

FlickerMeter::FlickerMeter(u32 frameCount) : mFrameCount(std::max(frameCount, kLeastFrames)) {}

bool FlickerMeter::Add(const Image& frame)
{
    constexpr u32 kRing = 2 * kWideStride;
    if (mFrames == 0)
    {
        mWidth = frame.width;
        mHeight = frame.height;
        const size_t count = size_t(mWidth) * mHeight;
        mLevels.assign(count * kRing, 0.0f);
        mFlick.assign(count, 0.0f);
        mWide.assign(count, 0.0f);
        mEighths.assign(count * 8, 0.0f);
    }
    if (frame.width != mWidth || frame.height != mHeight || frame.Empty() || mFrames >= mFrameCount)
    {
        return false;
    }
    const size_t count = size_t(mWidth) * mHeight;
    const u32 eighth = std::min(u32(u64(mFrames) * 8 / mFrameCount), 7u);
    // The ring's slot of the frame `back` frames before this one.
    auto slot = [this](u32 back) { return (mFrames + kRing - back) % kRing; };
    const u32 now = slot(0);
    for (size_t i = 0; i < count; ++i)
    {
        const float* p = &frame.rgba[i * 4];
        const float level = (LinearToSrgb(p[0]) + LinearToSrgb(p[1]) + LinearToSrgb(p[2])) * (255.0f / 3.0f);
        float* levels = &mLevels[i * kRing];
        if (mFrames >= 2)
        {
            mFlick[i] += std::abs(levels[slot(1)] - 0.5f * (levels[slot(2)] + level));
        }
        if (mFrames >= kRing)
        {
            mWide[i] += std::abs(levels[slot(kWideStride)] - 0.5f * (levels[now] + level)); // levels[now]: kRing back
        }
        mEighths[i * 8 + eighth] += level;
        levels[now] = level;
    }
    ++mEighthFrames[eighth];
    ++mFrames;
    return true;
}

FlickerResult FlickerMeter::Finish(const FlickerOptions& options) const
{
    FlickerResult result;
    result.frames = mFrames;
    result.width = mWidth;
    result.height = mHeight;
    if (mFrames < kLeastFrames)
    {
        return result;
    }
    const u32 rows = mHeight - std::min(options.ignoreBottomRows, mHeight);
    const size_t count = size_t(mWidth) * rows;
    if (count == 0)
    {
        return result;
    }
    std::vector<float> flick(count);
    std::vector<float> wide(count);
    std::vector<float> swing(count);
    double flickSum = 0.0;
    double wideSum = 0.0;
    double swingSum = 0.0;
    for (size_t i = 0; i < count; ++i)
    {
        flick[i] = mFlick[i] / float(mFrames - 2);
        wide[i] = mWide[i] / float(mFrames - 2 * kWideStride);
        wideSum += wide[i];
        double mean = 0.0;
        double square = 0.0;
        u32 parts = 0;
        for (u32 e = 0; e < 8; ++e)
        {
            if (mEighthFrames[e] > 0)
            {
                const double m = double(mEighths[i * 8 + e]) / double(mEighthFrames[e]);
                mean += m;
                square += m * m;
                ++parts;
            }
        }
        mean /= double(parts);
        swing[i] = float(std::sqrt(std::max(square / double(parts) - mean * mean, 0.0)));
        flickSum += flick[i];
        swingSum += swing[i];
    }
    auto percentile = [count](std::vector<float> values, double share)
    {
        const size_t at = std::min(size_t(share * double(count)), count - 1);
        std::nth_element(values.begin(), values.begin() + std::ptrdiff_t(at), values.end());
        return double(values[at]);
    };
    result.flickMean = flickSum / double(count);
    result.flickP50 = percentile(flick, 0.5);
    result.flickP90 = percentile(flick, 0.9);
    result.flickP99 = percentile(flick, 0.99);
    result.flickP999 = percentile(flick, 0.999);
    result.flickMax = double(*std::max_element(flick.begin(), flick.end()));
    result.wideMean = wideSum / double(count);
    result.wideP99 = percentile(wide, 0.99);
    result.wideP999 = percentile(wide, 0.999);
    result.wideMax = double(*std::max_element(wide.begin(), wide.end()));
    result.swingMean = swingSum / double(count);
    result.swingP99 = percentile(swing, 0.99);
    result.swingP999 = percentile(swing, 0.999);
    result.swingMax = double(*std::max_element(swing.begin(), swing.end()));

    // The flickering pixels' 8-connected regions: union-find, each pixel joined to those right of and below it.
    std::vector<u8> flickers(count);
    std::vector<u32> parent(count);
    for (size_t i = 0; i < count; ++i)
    {
        flickers[i] =
            flick[i] > options.threshold || wide[i] > options.threshold || swing[i] > 2.0f * options.threshold ? 1 : 0;
        parent[i] = u32(i);
        result.flickeringPixels += flickers[i];
    }
    result.flickeringFraction = double(result.flickeringPixels) / double(count);
    auto find = [&](u32 v)
    {
        while (parent[v] != v)
        {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        return v;
    };
    auto join = [&](size_t a, size_t b)
    {
        if (flickers[a] != 0 && flickers[b] != 0)
        {
            parent[find(u32(a))] = find(u32(b));
        }
    };
    for (u32 y = 0; y < rows; ++y)
    {
        for (u32 x = 0; x < mWidth; ++x)
        {
            const size_t i = size_t(y) * mWidth + x;
            if (x + 1 < mWidth)
            {
                join(i, i + 1);
            }
            if (y + 1 < rows)
            {
                join(i, i + mWidth);
                if (x + 1 < mWidth)
                {
                    join(i, i + mWidth + 1);
                }
                if (x > 0)
                {
                    join(i, i + mWidth - 1);
                }
            }
        }
    }
    std::vector<u32> spotOf(count, ~0u);
    for (u32 y = 0; y < rows; ++y)
    {
        for (u32 x = 0; x < mWidth; ++x)
        {
            const size_t i = size_t(y) * mWidth + x;
            if (flickers[i] == 0)
            {
                continue;
            }
            const u32 root = find(u32(i));
            if (spotOf[root] == ~0u)
            {
                spotOf[root] = u32(result.spots.size());
                result.spots.push_back({.x0 = x, .y0 = y, .x1 = x + 1, .y1 = y + 1});
            }
            FlickerSpot& spot = result.spots[spotOf[root]];
            spot.x0 = std::min(spot.x0, x);
            spot.y0 = std::min(spot.y0, y);
            spot.x1 = std::max(spot.x1, x + 1);
            spot.y1 = std::max(spot.y1, y + 1);
            ++spot.pixels;
            spot.strength += double(flick[i]) + double(wide[i]) + double(swing[i]);
        }
    }
    std::erase_if(result.spots, [&](const FlickerSpot& s) { return s.pixels < options.minSpotPixels; });
    std::sort(result.spots.begin(), result.spots.end(),
              [](const FlickerSpot& a, const FlickerSpot& b) { return a.strength > b.strength; });
    for (const FlickerSpot& spot : result.spots)
    {
        result.spotPixels += spot.pixels;
    }
    result.map = Image(mWidth, mHeight);
    for (size_t i = 0; i < count; ++i)
    {
        float* p = &result.map.rgba[i * 4];
        p[0] = flick[i] / 6.4f;
        p[1] = swing[i] / 6.4f;
        p[2] = wide[i] / 6.4f;
        p[3] = 1.0f;
    }
    return result;
}

ImageCompareResult CompareImages(const Image& reference, const Image& test, const ImageCompareOptions& options)
{
    ImageCompareResult result;
    if (reference.width != test.width || reference.height != test.height || reference.Empty())
    {
        result.sizeMismatch = true;
        result.passed = false;
        return result;
    }
    result.diff = Image(reference.width, reference.height);
    double sumSq = 0.0;
    for (u32 y = 0; y < reference.height; ++y)
    {
        for (u32 x = 0; x < reference.width; ++x)
        {
            const float* a = reference.At(x, y);
            const float* b = test.At(x, y);
            float pixelMax = 0.0f;
            for (u32 c = 0; c < 3; ++c)
            {
                const float d = std::fabs(a[c] - b[c]);
                sumSq += double(d) * d;
                pixelMax = std::max(pixelMax, d);
            }
            result.maxAbsDiff = std::max(result.maxAbsDiff, double(pixelMax));
            if (pixelMax > options.pixelThreshold)
            {
                ++result.differingPixels;
            }
            float* out = result.diff.At(x, y);
            out[0] = std::min(1.0f, pixelMax * 10.0f);
            out[3] = 1.0f;
        }
    }
    const double pixelCount = double(reference.width) * reference.height;
    result.rmse = std::sqrt(sumSq / (pixelCount * 3.0));
    result.psnr = result.rmse > 0.0 ? 20.0 * std::log10(1.0 / result.rmse) : std::numeric_limits<double>::infinity();
    result.differingFraction = double(result.differingPixels) / pixelCount;
    result.passed = result.rmse <= options.maxRmse && result.differingFraction <= options.maxDifferingFraction;
    return result;
}

std::string ImageCompareResult::Summary() const
{
    if (sizeMismatch)
    {
        return "FAIL: image sizes differ";
    }
    return std::format("{}: rmse={:.6f} psnr={:.2f}dB maxAbsDiff={:.6f} differingPixels={} ({:.4f}%)",
                       passed ? "PASS" : "FAIL", rmse, psnr, maxAbsDiff, differingPixels, differingFraction * 100.0);
}

} // namespace air
