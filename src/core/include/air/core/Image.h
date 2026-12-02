#pragma once

// CPU image + comparison utilities for golden image tests.
//   * PFM (float, linear HDR) is the reference format: exact, no tonemapping, trivial to parse.
//   * PPM (8-bit) is for quick viewing and diff heatmaps.
// CompareImages() gives the metrics an AI agent or CI uses to decide pass/fail.

#include "air/core/Types.h"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace air
{

struct Image
{
    u32 width = 0;
    u32 height = 0;
    std::vector<float> rgba; // width * height * 4, linear, row 0 = top

    Image() = default;
    Image(u32 w, u32 h) : width(w), height(h), rgba(size_t(w) * h * 4, 0.0f) {}

    float* At(u32 x, u32 y) { return &rgba[(size_t(y) * width + x) * 4]; }
    const float* At(u32 x, u32 y) const { return &rgba[(size_t(y) * width + x) * 4]; }
    bool Empty() const { return width == 0 || height == 0; }
};

bool WritePfm(const std::filesystem::path& path, const Image& image);
std::optional<Image> ReadPfm(const std::filesystem::path& path);
// Clamps to [0,1] and applies sRGB encoding (or writes the values as they are when the image is
// already display-encoded, e.g. a tonemapped frame).
bool WritePpm(const std::filesystem::path& path, const Image& image, bool encodeSrgb = true);
std::optional<Image> ReadPpm(const std::filesystem::path& path);
// Picks the reader from the extension (.pfm / .ppm).
std::optional<Image> ReadImage(const std::filesystem::path& path);

struct ImageCompareOptions
{
    float pixelThreshold = 1e-3f; // per-channel absolute difference that counts a pixel as different
    float maxRmse = 1e-3f;        // pass criteria
    float maxDifferingFraction = 0.0f;
};

struct ImageCompareResult
{
    bool sizeMismatch = false;
    double rmse = 0.0;
    double psnr = 0.0; // dB, +inf when identical
    double maxAbsDiff = 0.0;
    u64 differingPixels = 0;
    double differingFraction = 0.0;
    bool passed = false;
    Image diff; // per-pixel |a-b| scaled for visibility (red heatmap)

    std::string Summary() const;
};

ImageCompareResult CompareImages(const Image& reference, const Image& test, const ImageCompareOptions& options = {});

// The pixel counts of the image's 4-connected regions of one chromaticity (rgb / max(rgb), each channel within
// `tolerance`), black pixels left out. A debug view that gives every triangle a hash colour times its shading
// (pathtracer.debugView 20; 18 per cluster) has a region per visible piece of a triangle.
std::vector<u32> ChromaticityRegions(const Image& image, float tolerance = 0.01f);

// How a sequence of displayed frames flickers (`aircli flicker`), where means over the image say little: a few
// spots that flash are what the eye finds. Per pixel, of its display level over the frames (the mean of its
// sRGB-encoded channels, of 255: an 8-bit frame's own values), at three paces: `flick`, the mean of |x(t) - (x(t-1)
// + x(t+1)) / 2| (what changes from one frame to the next; a steady change cancels); `wide`, the same over frames
// kWideStride apart (what repeats every few frames: a cycle of the frame's jitter or of work spread over frames,
// the pace the eye is most sensitive to, and what a capture of a running window sees); and `swing`, the deviation
// of its means over eighths of the sequence (what changes slowly). A pixel flickers when its flick or its wide
// exceeds `threshold`, or its swing twice that; a spot is an 8-connected region of at least `minSpotPixels` of them.
struct FlickerOptions
{
    float threshold = 1.5f; // display levels
    u32 minSpotPixels = 6;
    u32 ignoreBottomRows = 0; // rows at the bottom left out (an overlay drawn into the frames)
};

struct FlickerSpot
{
    u32 x0 = 0; // its box, x1 and y1 past the last pixel
    u32 y0 = 0;
    u32 x1 = 0;
    u32 y1 = 0;
    u32 pixels = 0;
    double strength = 0.0; // flick + wide + swing summed over its pixels
};

struct FlickerResult
{
    u32 frames = 0;
    u32 width = 0;
    u32 height = 0;
    double flickMean = 0.0;
    double flickP50 = 0.0;
    double flickP90 = 0.0;
    double flickP99 = 0.0;
    double flickP999 = 0.0;
    double flickMax = 0.0;
    double wideMean = 0.0;
    double wideP99 = 0.0;
    double wideP999 = 0.0;
    double wideMax = 0.0;
    double swingMean = 0.0;
    double swingP99 = 0.0;
    double swingP999 = 0.0;
    double swingMax = 0.0;
    u64 flickeringPixels = 0;
    double flickeringFraction = 0.0;
    u64 spotPixels = 0;
    std::vector<FlickerSpot> spots; // the strongest first
    Image map;                      // r: flick, g: swing, b: wide, each 1 at 6.4 levels (for viewing: WritePpm)
};

// Takes the frames one at a time, in order (a sequence need not fit in memory).
class FlickerMeter
{
public:
    static constexpr u32 kWideStride = 8;
    static constexpr u32 kLeastFrames = 4 * kWideStride;

    // `frameCount`: the sequence's length (the eighths of `swing`), at least kLeastFrames.
    explicit FlickerMeter(u32 frameCount);
    // False where the frame's size is not the first one's, or more frames come than announced.
    bool Add(const Image& frame);
    FlickerResult Finish(const FlickerOptions& options = {}) const;

private:
    u32 mFrameCount = 0;
    u32 mFrames = 0;
    u32 mWidth = 0;
    u32 mHeight = 0;
    std::vector<float> mLevels;  // the last 2 * kWideStride frames' levels (a ring)
    std::vector<float> mFlick;   // sums of the second differences of frames one apart
    std::vector<float> mWide;    // and of frames kWideStride apart
    std::vector<float> mEighths; // 8 sums of levels per pixel
    u32 mEighthFrames[8] = {};
};

} // namespace air
