// aircli: headless driver for the renderer, built for humans and AI agents alike.
// Everything it does is available as text or JSON; exit codes are meaningful (0 ok, 1 failed check,
// 2 usage / setup error).
//
//   aircli render   [--backend null|d3d12|vulkan] [--features a,b] [--set feature.param=value]...
//                   [--frames N] [--width W] [--height H] [--render-scale S] [--shaders DIR]
//                   [--dump-graph out.dot] [--dump-commands] [--report out.json] [--profile] [--no-validation]
//                   [--no-async-compute] [--no-transient-pool] [--no-aliasing]   (every transient in memory
//                                    of its own: rules out aliasing) [--html profile.html]   (report of the last frame)
//                   [--alloc-sites N]   (the last frame's N busiest heap allocation call sites, slow)
//                   [--vram-budget MIB]   (caps the video memory budget the memory kept for reuse follows)
//                   [--no-tight-alignment]   (D3D12: pack small buffers, the fallback without driver support)
//                   [--no-clustered-geometry]   (D3D12: no DXR clustered geometry: clustered scenes cannot load)
//                   [--gpu-validation]   (D3D12 GPU-based validation, slow)
//                   [--crash-dumps off|on|full]   (D3D12: what a GPU crash leaves in out/crashes, .dxdmp)
//                   [--scene NAME] [--output image.pfm|image.ppm]   (aircli scenes lists them)
//                   [--output-frames N]   (also the N - 1 frames before the last: image.<frame>.pfm)
//                   [--camera-motion RIGHT,UP,FORWARD[,YAW[,PITCH[,FRAMES[,START]]]]]   (every frame: metres,
//                                    degrees; FRAMES: only so many, then still; START: still for so many first)
//                   [--sun ELEVATION,AZIMUTH] [--aerosols DEPTH]   (physical sky, degrees)
//                   [--clouds COVERAGE[,BOTTOM,TOP[,WIND[,HEADING]]]] [--clouds-exact]   (cloud layer; 0: none)
//                   [--cirrus COVERAGE[,ALTITUDE[,DEPTH]]]   (the high cirrus over the layer; 0: none)
//                   [--camera EX,EY,EZ,TX,TY,TZ[,FOV]] [--ev EV100]   (eye, target, degrees)
//                   [--volume FILE.vdb|plume|none[,EXTINCTION[,ALBEDO[,ANISOTROPY]]]] [--volume-grid NAME]
//                   [--volume-at X,Y,Z[,SIZE]]...   (smoke or clouds of voxels among the surfaces)
//                   [--neural-textures off|load|sample[,BPP[,STEPS]]] [--ntc-cache DIR]   (LibNTC)
//                   [--model FILE[,X,Y,Z[,HEIGHT[,YAW]]]]...   (a glTF, FBX or OBJ model into the scene)
//                   [--lod-error PIXELS[,SHADOW_PIXELS[,OFFSCREEN_SCALE]]] [--cluster-memory GEOMETRY_MIB[,CLAS_MIB]]
//                   [--stream-frames N]   (clustered meshes: level of detail error in the view, in pixels of
//                                    the render height; of the shadow maps' casters, of the output height;
//                                    how much coarser out of view; pools; frames rendered first while their
//                                    detail streams in, 0: none)
//   aircli features                         list available features and their parameters (JSON)
//   aircli scenes                           list built-in scenes and their sizes (JSON)
//   aircli reference --output image.pfm [--scene NAME] [--width W] [--height H] [--spp N] [--bounces N]
//                    [--furnace] [--no-nee] [--light-tree-bounces N] [--sun E,A] [--aerosols D]
//                    [--clouds C[,B,T]] [--clouds-exact] [--cirrus C[,A,D]] [--cloud-events N] [--camera ...]
//                    [--ev EV100] [--subsurface-model 0|1|2] [--regularize SHARE]
//                    [--volume ...] [--volume-grid NAME] [--volume-at ...] [--volume-events N]
//                    [--neural-textures ...] [--ntc-cache DIR]
//                    [--volume-march [--frames N] [--probe-frames N] [--volume-step S]
//                    [--volume-shadow-size N] [--volume-lights N]]   (the real-time volumes' method)
//   aircli vdb FILE.vdb [--read GRID] [--max-resolution N]   the grids of an OpenVDB file (JSON); --read
//                    reads one as a volume would and reports its voxels
//   aircli clusters FILE.gltf [--cache FILE] [--budget MTRIANGLES] [--meshes] [--only M,..] [--levels M,..]
//                    clusters a glTF's meshes at many levels of detail (or loads its cache) and reports the
//                    result (JSON); --only clusters just those meshes, in memory; --levels reports those
//                    meshes per level: triangles, errors, how far the normals lean from the faces
//   aircli compare REF TEST [--diff out.ppm] [--max-rmse X] [--threshold T] [--max-differing F]
//   aircli flicker IMAGE.ppm [--threshold LEVELS] [--min-spot PIXELS] [--ignore-bottom ROWS] [--map out.ppm]
//                    [--top N]   the spots that flicker in the frames of `render --output IMAGE.ppm
//                    --output-frames N` (IMAGE.<frame>.ppm and IMAGE.ppm, at least 32; JSON): per pixel what
//                    changes from frame to frame, over frames 8 apart and slowly, of 255
//   aircli triangle-sizes IMAGE.pfm   how many pixels the visible triangles of a pathtracer.debugView=20 image
//                    cover (JSON; 18: clusters), written without tone mapping at the render size: render
//                    --features pathtracer --set pathtracer.debugView=20 --output IMAGE.pfm
//   aircli mlp-check [--backend d3d12] [--shaders DIR] [--samples N]   the GPU's neural network kernels
//                    (float32 and linear algebra) against the CPU's (JSON; exit 1 when they disagree)
//   aircli ntc-check [--backend d3d12] [--shaders DIR] [--bpp B] [--steps N] [--ntc-cache DIR]   neural
//                    texture decoding in the shader (as on sample) against LibNTC's on CUDA (JSON)
//   aircli coat-check [--scene NAME] [--directions N]   the neural coat of a scene's coated materials
//   aircli subsurface-fit [--walks N] [--steps N] [--write FILE]   the neural subsurface profile against
//                         the half-space walk; --write fits it anew and writes the header (the
//                         feature's shaders/SubsurfaceProfileNetwork.h)
//                    against the random walk it learnt from: errors and albedos (JSON)
//
// `render` fails (exit 1) if any frame produced a validation error or the device was lost (the report's
// deviceLost names the crash dump it left).

#include "air/core/Assert.h"
#include "air/core/Image.h"
#include "air/core/Json.h"
#include "air/core/Log.h"
#include "air/core/Memory.h"
#include "air/core/Profiler.h"
#include "air/core/TaskSystem.h"
#include "air/features/pathtracer/NeuralCoat.h"
#include "air/features/pathtracer/ReferenceRenderer.h"
#include "air/features/pathtracer/SubsurfaceFit.h"
#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Diagnostics.h"
#include "air/renderer/FrameRunner.h"
#include "air/renderer/NeuralNetwork.h"
#include "air/renderer/NeuralTextures.h"
#include "air/renderer/ProfileReport.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/Scene.h"
#include "air/renderer/SceneFiles.h"
#include "air/renderer/Transfer.h"
#include "air/renderer/Vdb.h"
#include "air/rhi/RHIDevice.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace air;

namespace
{

constexpr int kExitOk = 0;
constexpr int kExitCheckFailed = 1;
constexpr int kExitUsage = 2;

// Where GPU crash dumps are kept (rhi::DeviceDesc::crashDumpDirectory), next to the other outputs.
const char* const kCrashDumpDirectory = "out/crashes";

// The whole command line, for a crash dump's context.
std::string gCommandLine;

int Usage()
{
    std::fputs(
        "usage:\n"
        "  aircli render [--backend null|d3d12|vulkan] [--features a,b] [--set feature.param=value]...\n"
        "                [--frames N] [--width W] [--height H] [--render-scale S] [--shaders DIR]\n"
        "                [--dump-graph out.dot] [--dump-commands] [--report out.json] [--profile]\n"
        "                [--no-validation] [--no-async-compute] [--no-transient-pool] [--no-aliasing]\n"
        "                [--alloc-sites N] [--vram-budget MIB]   (cap the video memory budget)\n"
        "                [--html profile.html]\n"
        "                [--no-tight-alignment]   (D3D12: pack small buffers, the fallback without driver support)\n"
        "                [--no-clustered-geometry]   (D3D12: without DXR clustered geometry)\n"
        "                [--gpu-validation]   (D3D12 GPU-based validation, slow)\n"
        "                [--crash-dumps off|on|full]   (D3D12: GPU crash dumps in out/crashes, .dxdmp)\n"
        "                [--scene NAME] [--output image.pfm|image.ppm] [--output-frames N]\n"
        "                [--camera-motion RIGHT,UP,FORWARD[,YAW[,PITCH[,FRAMES[,START]]]]]   (every frame: metres,\n"
        "                                 degrees; FRAMES: only so many, then still; START: still for so many first)\n"
        "                [--sun ELEVATION,AZIMUTH] [--aerosols DEPTH]   (physical sky)\n"
        "                [--clouds COVERAGE[,BOTTOM,TOP[,WIND[,HEADING]]]] [--clouds-exact]   (cloud layer; 0: none)\n"
        "                [--cirrus COVERAGE[,ALTITUDE[,DEPTH]]]   (high cirrus over the layer; 0: none)\n"
        "                [--camera EX,EY,EZ,TX,TY,TZ[,FOV]] [--ev EV100]   (eye, target, degrees)\n"
        "                [--volume FILE.vdb|plume|none[,EXTINCTION[,ALBEDO[,ANISOTROPY]]]]\n"
        "                [--volume-grid NAME] [--volume-at X,Y,Z[,SIZE]]...   (smoke or clouds of voxels)\n"
        "                [--neural-textures off|load|sample[,BPP[,STEPS]]] [--ntc-cache DIR]\n"
        "                [--model FILE[,X,Y,Z[,HEIGHT[,YAW]]]]...   (glTF, FBX, OBJ)\n"
        "                [--lod-error PIXELS[,SHADOW_PIXELS[,OFFSCREEN_SCALE]]]\n"
        "                [--cluster-memory GEOMETRY_MIB[,CLAS_MIB]] [--stream-frames N]\n"
        "  aircli reference --output image.pfm [--scene NAME] [--width W] [--height H] [--spp N]\n"
        "                [--bounces N] [--furnace] [--no-nee] [--light-tree-bounces N]\n"
        "                [--sun ELEVATION,AZIMUTH] [--aerosols DEPTH]\n"
        "                [--clouds COVERAGE[,BOTTOM,TOP[,WIND[,HEADING]]]] [--clouds-exact] [--cloud-events N]\n"
        "                [--subsurface-model 0|1|2]   (neural profile, random walk, Burley's profile)\n"
        "                [--regularize SHARE]   (path regularization, as pathtracer.regularizeShare)\n"
        "                [--cirrus COVERAGE[,ALTITUDE[,DEPTH]]]\n"
        "                [--camera EX,EY,EZ,TX,TY,TZ[,FOV]] [--ev EV100]\n"
        "                [--volume ...] [--volume-grid NAME] [--volume-at ...] [--volume-events N]\n"
        "                [--neural-textures off|load|sample[,BPP[,STEPS]]] [--ntc-cache DIR]\n"
        "                [--model FILE[,X,Y,Z[,HEIGHT[,YAW]]]]...   (glTF, FBX, OBJ)\n"
        "                [--volume-march [--frames N] [--probe-frames N] [--volume-step S]\n"
        "                [--volume-shadow-size N] [--volume-lights N]]\n"
        "  aircli features | scenes\n"
        "  aircli vdb FILE.vdb [--read GRID] [--max-resolution N]\n"
        "  aircli clusters FILE.gltf [--cache FILE] [--budget MTRIANGLES] [--meshes] [--only M,..] [--levels M,..]\n"
        "                  (cluster LOD, JSON)\n"
        "  aircli compare REF TEST [--diff out.ppm] [--max-rmse X] [--threshold T] [--max-differing F]\n"
        "  aircli flicker IMAGE.ppm [--threshold LEVELS] [--min-spot PIXELS] [--ignore-bottom ROWS] [--map out.ppm]\n"
        "                 [--top N]   (the spots that flicker in the frames of render --output-frames N, JSON)\n"
        "  aircli triangle-sizes IMAGE.pfm   (a debugView=20 image's visible triangles, JSON)\n"
        "  aircli mlp-check [--backend d3d12] [--shaders DIR] [--samples N]\n"
        "  aircli ntc-check [--backend d3d12] [--shaders DIR] [--bpp B] [--steps N] [--ntc-cache DIR]\n"
        "  aircli coat-check [--scene NAME] [--directions N]\n"
        "  aircli subsurface-fit [--walks N] [--steps N] [--write SubsurfaceProfileNetwork.h]\n"
        "  aircli tasks-bench [--workers N] [--foreground N] [--runs N]   (task system overheads, JSON)\n",
        stderr);
    return kExitUsage;
}

std::vector<std::string> Split(std::string_view text, char separator)
{
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= text.size())
    {
        const size_t end = std::min(text.find(separator, start), text.size());
        if (end > start)
        {
            parts.emplace_back(text.substr(start, end - start));
        }
        start = end + 1;
    }
    return parts;
}

// Small argument cursor: Next() returns the following argument or reports a usage error.
struct Args
{
    std::vector<std::string_view> items;
    size_t index = 0;
    bool error = false;

    bool Done() const { return index >= items.size(); }
    std::string_view Peek() const { return items[index]; }
    std::string_view Take() { return items[index++]; }
    std::string_view Next()
    {
        if (Done())
        {
            error = true;
            return {};
        }
        return Take();
    }
};

// ---------------------------------------------------------------------------
// features
// ---------------------------------------------------------------------------
int CommandFeatures()
{
    renderer::FeatureRegistry registry;
    renderer::RegisterBuiltinFeatures(registry);
    json::Value out = json::Value::MakeArray();
    for (const renderer::FeatureInfo& info : registry.List())
    {
        json::Value item = json::Value::MakeObject();
        item["name"] = info.name;
        item["description"] = info.description;
        item["parameters"] = info.create()->Parameters().ToJson();
        out.Push(std::move(item));
    }
    std::puts(out.Dump().c_str());
    return kExitOk;
}

// ---------------------------------------------------------------------------
// scenes
// ---------------------------------------------------------------------------
// A scene's size and lights.
json::Value DescribeScene(const std::string& name, const renderer::SceneDesc& desc)
{
    u64 triangles = 0;
    u32 emissive = 0;
    for (const renderer::Instance& instance : desc.instances)
    {
        triangles += desc.meshes[instance.mesh].indices.size() / 3;
        emissive += desc.materials[instance.material].emissionNits > 0.0f ? 1u : 0u;
    }
    json::Value item = json::Value::MakeObject();
    item["name"] = name;
    item["instances"] = u64(desc.instances.size());
    item["meshes"] = u64(desc.meshes.size());
    item["materials"] = u64(desc.materials.size());
    item["textureSets"] = u64(desc.textureSets.size());
    item["triangles"] = triangles;
    item["emissiveInstances"] = emissive;
    item["ev100"] = desc.camera.ev100;
    if (desc.clusterGeometry && !desc.clusterInstances.empty())
    {
        // Clustered meshes (§8.22): their original triangles, as instanced, before any level of detail.
        u64 clustered = 0;
        for (const renderer::ClusterInstance& instance : desc.clusterInstances)
        {
            clustered += desc.clusterGeometry->meshes[instance.mesh].originalTriangles;
        }
        item["clusteredInstances"] = u64(desc.clusterInstances.size());
        item["clusteredMeshes"] = u64(desc.clusterGeometry->meshes.size());
        item["clusteredTriangles"] = clustered;
        item["clusters"] = desc.clusterGeometry->ClusterCount();
    }
    return item;
}

int CommandScenes()
{
    json::Value out = json::Value::MakeArray();
    for (const std::string& name : renderer::BuiltinSceneNames())
    {
        const std::optional<renderer::SceneDesc> found = renderer::MakeBuiltinScene(name);
        AIR_CHECK(found.has_value(), "scene '{}' is listed but cannot be made", name);
        out.Push(DescribeScene(name, *found));
    }
    // The file scenes (SceneFiles.h): loaded when their assets are there (seconds each), else what is
    // missing.
    for (const std::string& name : renderer::FileSceneNames())
    {
        std::string problem;
        const std::optional<renderer::SceneDesc> found = renderer::MakeFileScene(name, &problem);
        json::Value item = found ? DescribeScene(name, *found) : json::Value::MakeObject();
        item["name"] = name;
        item["file"] = true;
        item["available"] = found.has_value();
        if (!found)
        {
            item["problem"] = problem;
        }
        out.Push(std::move(item));
    }
    std::puts(out.Dump().c_str());
    return kExitOk;
}

// Changes to a built-in scene:
//   --sun ELEVATION,AZIMUTH (degrees) and --aerosols DEPTH give it the physical sky (Sky.h);
//   --clouds COVERAGE[,BOTTOM,TOP[,WIND[,HEADING]]] (metres) adds a cloud layer (Clouds.h), 0 removes it;
//   --clouds-exact keeps their phase function's diffraction peak; --cirrus COVERAGE[,ALTITUDE[,DEPTH]]
//   sets the high cirrus over them (the fraction of the sky, metres, its vertical optical depth);
//   --camera EX,EY,EZ,TX,TY,TZ[,FOV] puts the camera at the eye looking at the target (vertical field
//   of view in degrees), --ev EV100 sets its exposure;
//   --volume FILE.vdb|plume|none[,EXTINCTION[,ALBEDO[,ANISOTROPY]]] puts a volume (Volume.h) in it: a
//   grid of an OpenVDB file (--volume-grid NAME, else "density" or its first float grid) or the
//   procedural plume of smoke; none removes them all. The n-th --volume sets the scene's n-th volume
//   (its other settings stay) or adds one. --volume-at X,Y,Z[,SIZE] places the last one given (before
//   any --volume: the first): with SIZE its longest side is scaled to SIZE metres and its bottom
//   centred on the point, else the point moves the file's own placement; --volume-grid likewise;
//   --neural-textures off|load|sample[,BPP[,STEPS]] puts its texture sets through neural texture
//   compression (NeuralTextures.h) at about BPP bits per texel (4) with STEPS training steps (20000),
//   decoded on load or by the shader on sample; compressed sets are kept in --ntc-cache DIR (a
//   directory in the temporary files; "" keeps none);
//   --model FILE[,X,Y,Z[,HEIGHT[,YAW]]] adds a model file (glTF, FBX, OBJ; SceneFiles.h) standing on the
//   point (the origin), HEIGHT metres tall (its own size: 0), turned YAW degrees about +y; repeated for
//   several.
struct SceneOptions
{
    std::optional<std::pair<float, float>> sun;
    std::optional<float> aerosols;
    std::vector<std::string> clouds;
    bool cloudsExact = false;
    std::vector<std::string> cirrus;
    std::vector<std::string> camera;
    std::optional<float> ev100;
    struct VolumeOption
    {
        std::vector<std::string> spec; // empty: options given before any --volume
        std::optional<std::string> grid;
        std::vector<std::string> at;
    };
    std::vector<VolumeOption> volumes;
    std::vector<std::vector<std::string>> models;
    renderer::NeuralTextureOptions neural;

    // True when `arg` was one of these options.
    bool Parse(std::string_view arg, Args& args)
    {
        if (arg == "--neural-textures")
        {
            const std::vector<std::string> spec = Split(args.Next(), ',');
            const std::string mode = spec.empty() ? std::string() : spec[0];
            if (mode == "off" || mode == "load" || mode == "sample")
            {
                neural.mode = mode == "off"    ? renderer::NeuralTextureMode::Off
                              : mode == "load" ? renderer::NeuralTextureMode::OnLoad
                                               : renderer::NeuralTextureMode::OnSample;
            }
            else
            {
                args.error = true;
            }
            if (spec.size() >= 2)
            {
                neural.bitsPerPixel = std::stof(spec[1]);
            }
            if (spec.size() >= 3)
            {
                neural.steps = u32(std::stoul(spec[2]));
            }
            return true;
        }
        if (arg == "--ntc-cache")
        {
            neural.cache = std::string(args.Next());
            return true;
        }
        if (arg == "--sun")
        {
            const std::string value(args.Next());
            const size_t comma = value.find(',');
            sun = std::pair{std::stof(value.substr(0, comma)),
                            comma == std::string::npos ? 0.0f : std::stof(value.substr(comma + 1))};
            return true;
        }
        if (arg == "--aerosols")
        {
            aerosols = std::stof(std::string(args.Next()));
            return true;
        }
        if (arg == "--clouds")
        {
            clouds = Split(args.Next(), ',');
            return true;
        }
        if (arg == "--clouds-exact")
        {
            cloudsExact = true;
            return true;
        }
        if (arg == "--cirrus")
        {
            cirrus = Split(args.Next(), ',');
            return true;
        }
        if (arg == "--camera")
        {
            camera = Split(args.Next(), ',');
            return true;
        }
        if (arg == "--ev")
        {
            ev100 = std::stof(std::string(args.Next()));
            return true;
        }
        if (arg == "--model")
        {
            models.push_back(Split(args.Next(), ','));
            return true;
        }
        if (arg == "--volume")
        {
            if (volumes.empty() || !volumes.back().spec.empty())
            {
                volumes.emplace_back();
            }
            volumes.back().spec = Split(args.Next(), ',');
            return true;
        }
        if (arg == "--volume-grid" || arg == "--volume-at")
        {
            if (volumes.empty())
            {
                volumes.emplace_back();
            }
            if (arg == "--volume-grid")
            {
                volumes.back().grid = std::string(args.Next());
            }
            else
            {
                volumes.back().at = Split(args.Next(), ',');
            }
            return true;
        }
        return false;
    }

    // False (logged) when a model cannot be read.
    bool AddModels(renderer::SceneDesc& scene) const
    {
        for (const std::vector<std::string>& spec : models)
        {
            std::string problem;
            const std::optional<renderer::ImportedModel> model =
                renderer::ImportModel(scene, spec.empty() ? std::string() : spec[0], {}, &problem);
            if (!model)
            {
                AIR_LOG(Error, "aircli", "--model: {}", problem);
                return false;
            }
            auto value = [&](size_t i, float fallback) { return spec.size() > i ? std::stof(spec[i]) : fallback; };
            const float height = value(4, 0.0f);
            const float size = model->boundsMax.y - model->boundsMin.y;
            renderer::PlaceModel(scene, *model, height > 0.0f && size > 0.0f ? height / size : 1.0f, value(5, 0.0f),
                                 {value(1, 0.0f), value(2, 0.0f), value(3, 0.0f)});
        }
        return true;
    }

    void Apply(renderer::SceneDesc& scene) const
    {
        if (sun)
        {
            scene.sky.physical = true;
            scene.sky.sunElevation = sun->first;
            scene.sky.sunAzimuth = sun->second;
        }
        if (aerosols)
        {
            scene.sky.aerosolDepth = *aerosols;
        }
        if (!clouds.empty())
        {
            scene.clouds.coverage = std::stof(clouds[0]);
            scene.clouds.enabled = scene.clouds.coverage > 0.0f;
            if (clouds.size() >= 3)
            {
                scene.clouds.bottom = std::stof(clouds[1]);
                scene.clouds.top = std::stof(clouds[2]);
            }
            if (clouds.size() >= 4)
            {
                scene.clouds.windSpeed = std::stof(clouds[3]);
            }
            if (clouds.size() >= 5)
            {
                scene.clouds.windHeading = std::stof(clouds[4]);
            }
            // Clouds in a uniform environment would have no sun to light them.
            scene.sky.physical = scene.sky.physical || scene.clouds.enabled;
        }
        scene.clouds.exactPhase = scene.clouds.exactPhase || cloudsExact;
        if (!cirrus.empty())
        {
            scene.clouds.cirrus = std::stof(cirrus[0]);
            if (cirrus.size() >= 2)
            {
                scene.clouds.cirrusAltitude = std::stof(cirrus[1]);
            }
            if (cirrus.size() >= 3)
            {
                scene.clouds.cirrusDepth = std::stof(cirrus[2]);
            }
        }
        if (camera.size() >= 6)
        {
            const hlsl::float3 eye(std::stof(camera[0]), std::stof(camera[1]), std::stof(camera[2]));
            const hlsl::float3 d =
                hlsl::normalize(hlsl::float3(std::stof(camera[3]), std::stof(camera[4]), std::stof(camera[5])) - eye);
            scene.camera.position = eye;
            scene.camera.yaw = std::atan2(-d.x, -d.z); // yaw 0, pitch 0 looks down -z
            scene.camera.pitch = std::asin(std::clamp(d.y, -1.0f, 1.0f));
            if (camera.size() >= 7)
            {
                scene.camera.verticalFov = std::stof(camera[6]) * 3.14159265f / 180.0f;
            }
        }
        if (ev100)
        {
            scene.camera.ev100 = *ev100;
        }
        size_t next = 0; // the scene volume the next --volume sets
        for (const VolumeOption& option : volumes)
        {
            if (!option.spec.empty() && option.spec[0] == "none")
            {
                scene.volumes.clear();
                next = 0;
                continue;
            }
            if (next >= scene.volumes.size())
            {
                if (option.spec.empty())
                {
                    continue; // placement for a volume the scene does not have
                }
                scene.volumes.emplace_back();
            }
            renderer::Volume& volume = scene.volumes[next++];
            const std::vector<std::string>& spec = option.spec;
            if (!spec.empty())
            {
                volume.enabled = true;
                volume.file = spec[0] == "plume" ? std::string() : spec[0];
                if (spec.size() >= 2)
                {
                    volume.extinction = std::stof(spec[1]);
                }
                if (spec.size() >= 3)
                {
                    volume.albedo = std::stof(spec[2]);
                }
                if (spec.size() >= 4)
                {
                    volume.anisotropy = std::stof(spec[3]);
                }
            }
            if (option.grid)
            {
                volume.grid = *option.grid;
            }
            if (option.at.size() >= 3)
            {
                volume.position = {std::stof(option.at[0]), std::stof(option.at[1]), std::stof(option.at[2])};
                volume.size = option.at.size() >= 4 ? std::stof(option.at[3]) : 0.0f;
            }
        }
        scene.volumes.resize(std::min<size_t>(scene.volumes.size(), gpu::kMaxVolumes));
    }

    // Neural texture compression of the scene's texture sets (--neural-textures), its results in
    // report["neuralTextures"]. False (logged) when they could not be compressed.
    bool ApplyNeuralTextures(renderer::SceneDesc& scene, json::Value* report) const
    {
        std::vector<renderer::NeuralTextureReport> sets;
        std::string error;
        const auto start = std::chrono::steady_clock::now();
        if (!renderer::ApplyNeuralTextures(scene, neural, &sets, &error))
        {
            AIR_LOG(Error, "aircli", "--neural-textures: {}", error);
            return false;
        }
        json::Value list = json::Value::MakeArray();
        for (const renderer::NeuralTextureReport& set : sets)
        {
            AIR_LOG(Info, "aircli", "neural textures '{}': {:.2f} bpp, PSNR {:.2f} dB, {} -> {} bytes{}", set.name,
                    set.bitsPerPixel, set.psnr, set.sourceBytes, set.compressedBytes, set.cached ? " (cached)" : "");
            json::Value item = json::Value::MakeObject();
            item["name"] = set.name;
            item["bitsPerPixel"] = set.bitsPerPixel;
            item["psnr"] = set.psnr;
            item["sourceBytes"] = set.sourceBytes;
            item["compressedBytes"] = set.compressedBytes;
            item["cached"] = set.cached;
            list.Push(std::move(item));
        }
        if (!sets.empty())
        {
            AIR_LOG(Info, "aircli", "neural textures: {:.1f} s",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
        if (report)
        {
            (*report)["neuralTextures"] = std::move(list);
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// reference: the path tracer's estimator on the CPU, to validate GPU output with `compare`; with
// --volume-march the real-time volumes' (pt::RenderVolumeMarchReference), `--spp` paths per pixel and
// frame
// ---------------------------------------------------------------------------
int CommandReference(Args& args)
{
    std::string sceneName = "cornell_box";
    std::string outputPath;
    SceneOptions sceneOptions;
    pt::ReferenceSettings settings;
    settings.width = 320;
    settings.height = 180;
    settings.samplesPerPixel = 0; // 256, or 16 a frame with --volume-march
    bool volumeMarch = false;
    pt::VolumeMarchReferenceSettings march;
    while (!args.Done())
    {
        const std::string_view arg = args.Take();
        if (arg == "--scene")
        {
            sceneName = args.Next();
        }
        else if (arg == "--output")
        {
            outputPath = args.Next();
        }
        else if (arg == "--width")
        {
            settings.width = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--height")
        {
            settings.height = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--spp")
        {
            settings.samplesPerPixel = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--bounces")
        {
            settings.maxBounces = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--furnace")
        {
            settings.furnace = true;
        }
        else if (arg == "--no-nee")
        {
            settings.nextEventEstimation = false;
        }
        else if (arg == "--cloud-events")
        {
            settings.cloudEvents = u32(std::stoul(std::string(args.Next()))); // as pathtracer.cloudEvents
        }
        else if (arg == "--volume-events")
        {
            settings.volumeEvents = u32(std::stoul(std::string(args.Next()))); // as pathtracer.volumeEvents
        }
        else if (arg == "--subsurface-model")
        {
            settings.subsurfaceModel = u32(std::stoul(std::string(args.Next()))); // as pathtracer.subsurfaceModel
        }
        else if (arg == "--regularize")
        {
            settings.regularization = std::stof(std::string(args.Next())); // as pathtracer.regularizeShare
        }
        else if (arg == "--light-tree-bounces")
        {
            settings.lightTreeBounces = u32(std::stoul(std::string(args.Next()))); // as pathtracer.lightTreeBounces
        }
        else if (arg == "--volume-march")
        {
            volumeMarch = true;
        }
        else if (arg == "--frames")
        {
            march.frames = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--probe-frames")
        {
            march.probeFrames = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--volume-step")
        {
            march.march.step = std::stof(std::string(args.Next())); // as pathtracer.volumeStep
        }
        else if (arg == "--volume-shadow-size")
        {
            march.march.shadowSize = u32(std::stoul(std::string(args.Next()))); // as pathtracer.volumeShadowSize
        }
        else if (arg == "--volume-lights")
        {
            march.march.lights = u32(std::stoul(std::string(args.Next()))); // as pathtracer.volumeLights
        }
        else if (sceneOptions.Parse(arg, args))
        {
        }
        else
        {
            AIR_LOG(Error, "aircli", "unknown option '{}'", arg);
            return Usage();
        }
    }
    std::string sceneError;
    std::optional<renderer::SceneDesc> scene = renderer::MakeScene(sceneName, &sceneError);
    if (!scene && !sceneError.empty())
    {
        AIR_LOG(Error, "aircli", "{}", sceneError);
        return kExitUsage;
    }
    if (args.error || outputPath.empty() || !scene)
    {
        return Usage();
    }
    if (!sceneOptions.AddModels(*scene))
    {
        return kExitUsage;
    }
    sceneOptions.Apply(*scene);
    if (!sceneOptions.ApplyNeuralTextures(*scene, nullptr))
    {
        return kExitUsage;
    }
    if (volumeMarch && scene->volumes.empty())
    {
        AIR_LOG(Error, "aircli", "--volume-march: scene '{}' has no volumes", sceneName);
        return kExitUsage;
    }
    if (settings.samplesPerPixel == 0)
    {
        settings.samplesPerPixel = volumeMarch ? 16 : 256;
    }
    TaskSystem& tasks = TaskSystem::Global();
    settings.tasks = &tasks;
    const auto start = std::chrono::steady_clock::now();
    const Image image = volumeMarch ? pt::RenderVolumeMarchReference(*scene, scene->camera, settings, march)
                                    : pt::RenderReference(*scene, scene->camera, settings);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const bool ppm = outputPath.ends_with(".ppm");
    if (!(ppm ? WritePpm(outputPath, image) : WritePfm(outputPath, image)))
    {
        AIR_LOG(Error, "aircli", "could not write '{}'", outputPath);
        return kExitCheckFailed;
    }
    json::Value report = json::Value::MakeObject();
    report["output"] = outputPath;
    report["scene"] = sceneName;
    report["seconds"] = seconds;
    std::puts(report.Dump().c_str());
    return kExitOk;
}

// ---------------------------------------------------------------------------
// compare
// ---------------------------------------------------------------------------
int CommandCompare(Args& args)
{
    std::vector<std::string> files;
    std::string diffPath;
    ImageCompareOptions options;
    while (!args.Done())
    {
        const std::string_view arg = args.Take();
        if (arg == "--diff")
        {
            diffPath = args.Next();
        }
        else if (arg == "--max-rmse")
        {
            options.maxRmse = std::stof(std::string(args.Next()));
        }
        else if (arg == "--threshold")
        {
            options.pixelThreshold = std::stof(std::string(args.Next()));
        }
        else if (arg == "--max-differing")
        {
            options.maxDifferingFraction = std::stof(std::string(args.Next()));
        }
        else
        {
            files.emplace_back(arg);
        }
    }
    if (args.error || files.size() != 2)
    {
        return Usage();
    }
    const auto reference = ReadImage(files[0]);
    const auto test = ReadImage(files[1]);
    if (!reference || !test)
    {
        AIR_LOG(Error, "aircli", "could not read '{}' (supported: .pfm, .ppm)", !reference ? files[0] : files[1]);
        return kExitUsage;
    }
    const ImageCompareResult result = CompareImages(*reference, *test, options);
    if (!diffPath.empty() && !result.sizeMismatch)
    {
        WritePpm(diffPath, result.diff);
    }
    json::Value out = json::Value::MakeObject();
    out["passed"] = result.passed;
    out["sizeMismatch"] = result.sizeMismatch;
    out["rmse"] = result.rmse;
    out["psnr"] = result.psnr;
    out["maxAbsDiff"] = result.maxAbsDiff;
    out["differingPixels"] = result.differingPixels;
    out["differingFraction"] = result.differingFraction;
    out["summary"] = result.Summary();
    std::puts(out.Dump().c_str());
    return result.passed ? kExitOk : kExitCheckFailed;
}

// ---------------------------------------------------------------------------
// flicker: the spots that flicker in a sequence of displayed frames
// ---------------------------------------------------------------------------
// The frames `render --output IMAGE.ppm --output-frames N` wrote (IMAGE.<frame>.ppm in the order of their numbers,
// then IMAGE.ppm), through FlickerMeter: what an image's means hide and the eye finds (a still camera's frames; a
// moving camera's change everywhere). Compare against the same frames of the chain it should look like.
int CommandFlicker(Args& args)
{
    std::string path;
    std::string mapPath;
    FlickerOptions options;
    u32 top = 12;
    while (!args.Done())
    {
        const std::string_view arg = args.Take();
        if (arg == "--threshold")
        {
            options.threshold = std::stof(std::string(args.Next()));
        }
        else if (arg == "--min-spot")
        {
            options.minSpotPixels = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--ignore-bottom")
        {
            options.ignoreBottomRows = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--map")
        {
            mapPath = args.Next();
        }
        else if (arg == "--top")
        {
            top = u32(std::stoul(std::string(args.Next())));
        }
        else if (path.empty())
        {
            path = arg;
        }
        else
        {
            return Usage();
        }
    }
    if (args.error || path.empty())
    {
        return Usage();
    }
    // IMAGE.<frame>.ext beside IMAGE.ext, by frame.
    const std::filesystem::path last(path);
    const std::string stem = last.stem().string();
    const std::string extension = last.extension().string();
    std::vector<std::pair<u64, std::filesystem::path>> numbered;
    std::error_code error;
    const std::filesystem::path directory = last.parent_path().empty() ? "." : last.parent_path();
    for (const auto& entry : std::filesystem::directory_iterator(directory, error))
    {
        const std::string name = entry.path().filename().string();
        if (name.size() <= stem.size() + extension.size() + 1 || !name.starts_with(stem + ".") ||
            !name.ends_with(extension))
        {
            continue;
        }
        const std::string number = name.substr(stem.size() + 1, name.size() - stem.size() - 1 - extension.size());
        if (!number.empty() && std::all_of(number.begin(), number.end(), [](char c) { return c >= '0' && c <= '9'; }))
        {
            numbered.emplace_back(std::stoull(number), entry.path());
        }
    }
    std::sort(numbered.begin(), numbered.end());
    std::vector<std::filesystem::path> files;
    for (const auto& [number, file] : numbered)
    {
        files.push_back(file);
    }
    if (std::filesystem::exists(last, error))
    {
        files.push_back(last);
    }
    if (files.size() < FlickerMeter::kLeastFrames)
    {
        AIR_LOG(Error, "aircli", "'{}': {} frames found, at least {} are needed (render --output-frames N)", path,
                files.size(), FlickerMeter::kLeastFrames);
        return kExitUsage;
    }
    FlickerMeter meter{u32(files.size())};
    for (const std::filesystem::path& file : files)
    {
        const std::optional<Image> frame = ReadImage(file);
        if (!frame || !meter.Add(*frame))
        {
            AIR_LOG(Error, "aircli", "could not read '{}', or its size is not the first frame's", file.string());
            return kExitUsage;
        }
    }
    const FlickerResult result = meter.Finish(options);
    if (!mapPath.empty())
    {
        WritePpm(mapPath, result.map, false);
    }
    const double pixels =
        double(result.width) * double(result.height - std::min(options.ignoreBottomRows, result.height));
    json::Value out = json::Value::MakeObject();
    out["image"] = path;
    out["frames"] = double(result.frames);
    out["width"] = double(result.width);
    out["height"] = double(result.height);
    out["threshold"] = double(options.threshold);
    json::Value flick = json::Value::MakeObject();
    flick["mean"] = result.flickMean;
    flick["p50"] = result.flickP50;
    flick["p90"] = result.flickP90;
    flick["p99"] = result.flickP99;
    flick["p999"] = result.flickP999;
    flick["max"] = result.flickMax;
    out["flick"] = std::move(flick); // of 255: what changes from one frame to the next
    json::Value wide = json::Value::MakeObject();
    wide["mean"] = result.wideMean;
    wide["p99"] = result.wideP99;
    wide["p999"] = result.wideP999;
    wide["max"] = result.wideMax;
    out["wide"] = std::move(wide); // of 255: what changes between frames 8 apart (repeats every few frames)
    json::Value swing = json::Value::MakeObject();
    swing["mean"] = result.swingMean;
    swing["p99"] = result.swingP99;
    swing["p999"] = result.swingP999;
    swing["max"] = result.swingMax;
    out["swing"] = std::move(swing); // of 255: what changes slowly
    out["flickeringPixels"] = result.flickeringPixels;
    out["flickeringFraction"] = result.flickeringFraction;
    out["spots"] = double(result.spots.size());
    out["spotPixels"] = result.spotPixels;
    out["spotFraction"] = pixels > 0.0 ? double(result.spotPixels) / pixels : 0.0;
    json::Value strongest = json::Value::MakeArray();
    for (size_t i = 0; i < result.spots.size() && i < top; ++i)
    {
        const FlickerSpot& s = result.spots[i];
        json::Value spot = json::Value::MakeObject();
        spot["x0"] = double(s.x0);
        spot["y0"] = double(s.y0);
        spot["x1"] = double(s.x1);
        spot["y1"] = double(s.y1);
        spot["pixels"] = double(s.pixels);
        spot["strength"] = s.strength;
        strongest.Push(std::move(spot));
    }
    out["strongest"] = std::move(strongest);
    std::puts(out.Dump().c_str());
    return kExitOk;
}

// ---------------------------------------------------------------------------
// triangle-sizes: the visible triangles of a triangles debug view
// ---------------------------------------------------------------------------
// The regions of one chromaticity of a pathtracer.debugView=20 image (ChromaticityRegions: a hash colour per
// triangle times its shading) as the triangles a frame shows: how many, the pixels each covers on average, how
// large the triangle the median covered pixel lies in is, and the share of the covered pixels in triangles of at
// most 2, 8 and 32 pixels. Measures how dense a level of detail looks (docs/architecture.md §8.22).
int CommandTriangleSizes(Args& args)
{
    if (args.Done())
    {
        return Usage();
    }
    const std::string path(args.Take());
    if (!args.Done())
    {
        return Usage();
    }
    const std::optional<Image> image = ReadImage(path);
    if (!image)
    {
        AIR_LOG(Error, "aircli", "could not read '{}' (supported: .pfm, .ppm)", path);
        return kExitUsage;
    }
    std::vector<u32> regions = ChromaticityRegions(*image);
    std::sort(regions.begin(), regions.end());
    u64 pixels = 0;
    for (u32 n : regions)
    {
        pixels += n;
    }
    u64 seen = 0;
    u32 median = 0;
    json::Value upTo = json::Value::MakeObject();
    const u32 limits[] = {2, 8, 32};
    u32 next = 0;
    for (u32 n : regions)
    {
        while (next < std::size(limits) && n > limits[next])
        {
            upTo[std::to_string(limits[next++])] = pixels > 0 ? double(seen) / double(pixels) : 0.0;
        }
        seen += n;
        if (median == 0 && seen * 2 >= pixels)
        {
            median = n;
        }
    }
    while (next < std::size(limits))
    {
        upTo[std::to_string(limits[next++])] = pixels > 0 ? double(seen) / double(pixels) : 0.0;
    }
    json::Value out = json::Value::MakeObject();
    out["image"] = path;
    out["pixels"] = double(u64(image->width) * image->height);
    out["coveredPixels"] = double(pixels);
    out["triangles"] = double(regions.size());
    out["pixelsPerTriangle"] = regions.empty() ? 0.0 : double(pixels) / double(regions.size());
    out["medianPixelTriangle"] = double(median);   // the triangle the median covered pixel lies in, in pixels
    out["shareInTrianglesUpTo"] = std::move(upTo); // of the covered pixels, by the triangle's pixels
    std::puts(out.Dump().c_str());
    return kExitOk;
}

// ---------------------------------------------------------------------------
// vdb: what an OpenVDB file holds, and what a volume reads of a grid
// ---------------------------------------------------------------------------
// Per level of detail (group depth) of each of `meshes`: groups, triangles, the errors at which the groups give
// way to their simplified versions, and how far the clusters' normals lean from their triangles' faces (area
// weighted, degrees): a normal leaning far over a large triangle shades it as a dark or bright wedge.
json::Value ClusterLevelStats(const renderer::ClusterGeometry& geometry, std::span<const u32> meshes)
{
    struct Level
    {
        u64 groups = 0;
        u64 clusters = 0;
        u64 triangles = 0;
        u64 vertices = 0;
        std::vector<float> errors;
        double area = 0.0;
        double lean = 0.0;
        double over[3] = {}; // area leaning over 30, 60, 90 degrees
        double flat = 0.0;   // area of the corners that take their face's normal (across a crease)
    };
    json::Value list = json::Value::MakeArray();
    for (const u32 index : meshes)
    {
        if (index >= geometry.meshes.size())
        {
            continue;
        }
        const renderer::ClusteredMesh& m = geometry.meshes[index];
        std::vector<Level> levels;
        for (const renderer::ClusterGroup& g : m.groups)
        {
            if (levels.size() <= g.depth)
            {
                levels.resize(g.depth + 1);
            }
            Level& l = levels[g.depth];
            ++l.groups;
            l.clusters += g.clusterCount;
            l.triangles += g.triangleCount;
            if (!g.IsCoarsest())
            {
                l.errors.push_back(g.simplified.error);
            }
            const std::span<const u8> bytes = geometry.GroupGeometry(g);
            for (u32 c = g.firstCluster; c < g.firstCluster + g.clusterCount; ++c)
            {
                const renderer::ClusterRecord& r = m.clusters[c];
                l.vertices += r.vertexCount;
                for (u32 t = 0; t < r.triangleCount; ++t)
                {
                    gpu::ClusterVertex v[3];
                    for (u32 k = 0; k < 3; ++k)
                    {
                        std::memcpy(&v[k],
                                    bytes.data() + r.vertexOffset +
                                        bytes[r.indexOffset + t * 3 + k] * sizeof(gpu::ClusterVertex),
                                    sizeof(gpu::ClusterVertex));
                    }
                    const hlsl::float3 n = hlsl::cross(v[1].position - v[0].position, v[2].position - v[0].position);
                    const double area = 0.5 * double(hlsl::length(n));
                    if (!(area > 0.0))
                    {
                        continue;
                    }
                    const hlsl::float3 face = hlsl::normalize(n);
                    const u8 flags = bytes[r.indexOffset + r.triangleCount * 3u + t]; // corners taking the face's
                    for (u32 k = 0; k < 3; ++k)
                    {
                        const hlsl::float3 normal =
                            (flags >> k) & 1u ? face : renderer::DecodeClusterNormal(v[k].normal);
                        const float cosine = std::clamp(hlsl::dot(normal, face), -1.0f, 1.0f);
                        const double degrees = std::acos(double(cosine)) * 57.29577951308232;
                        const double w = area / 3.0;
                        l.area += w;
                        l.lean += w * degrees;
                        l.flat += (flags >> k) & 1u ? w : 0.0;
                        for (u32 i = 0; i < 3; ++i)
                        {
                            l.over[i] += degrees > 30.0 * (i + 1) ? w : 0.0;
                        }
                    }
                }
            }
        }
        json::Value depths = json::Value::MakeArray();
        for (u32 d = 0; d < levels.size(); ++d)
        {
            Level& l = levels[d];
            json::Value item = json::Value::MakeObject();
            item["depth"] = u64(d);
            item["groups"] = l.groups;
            item["clusters"] = l.clusters;
            item["triangles"] = l.triangles;
            item["vertices"] = l.vertices;
            if (!l.errors.empty())
            {
                std::sort(l.errors.begin(), l.errors.end());
                item["errorMin"] = double(l.errors.front());
                item["errorMedian"] = double(l.errors[l.errors.size() / 2]);
                item["errorMax"] = double(l.errors.back());
            }
            const double area = std::max(l.area, 1e-30);
            item["normalLeanDegrees"] = l.lean / area;
            item["areaLeaningOver30"] = l.over[0] / area;
            item["areaLeaningOver60"] = l.over[1] / area;
            item["areaLeaningOver90"] = l.over[2] / area;
            item["areaFlat"] = l.flat / area;
            depths.Push(std::move(item));
        }
        json::Value item = json::Value::MakeObject();
        item["mesh"] = u64(index);
        item["name"] = m.name;
        item["levels"] = std::move(depths);
        list.Push(std::move(item));
    }
    return list;
}

// Clusters a glTF file's meshes (or loads its cluster cache) and reports what they became (JSON).
int CommandClusters(Args& args)
{
    std::string path;
    renderer::ClusterImportOptions options;
    std::vector<u32> levelMeshes;
    bool perMesh = false;
    u32 checkGroups = 0;
    while (!args.Done())
    {
        const std::string_view arg = args.Take();
        if (arg == "--cache")
        {
            options.cache = std::string(args.Next());
        }
        else if (arg == "--budget")
        {
            options.buildTriangleBudget = u64(std::stod(std::string(args.Next())) * 1e6);
        }
        else if (arg == "--meshes")
        {
            perMesh = true;
        }
        else if (arg == "--check")
        {
            checkGroups = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--only")
        {
            for (const std::string& m : Split(args.Next(), ','))
            {
                options.onlyMeshes.push_back(u32(std::stoul(m)));
            }
        }
        else if (arg == "--levels")
        {
            for (const std::string& m : Split(args.Next(), ','))
            {
                levelMeshes.push_back(u32(std::stoul(m)));
            }
        }
        else if (path.empty() && !arg.starts_with("--"))
        {
            path = arg;
        }
        else
        {
            AIR_LOG(Error, "aircli", "unknown option '{}'", arg);
            return Usage();
        }
    }
    if (args.error || path.empty())
    {
        return Usage();
    }
    const auto start = std::chrono::steady_clock::now();
    renderer::SceneDesc scene;
    std::string error;
    const std::optional<renderer::ImportedClusters> imported =
        renderer::ImportClusteredModel(scene, path, options, &error);
    if (!imported)
    {
        AIR_LOG(Error, "aircli", "{}", error);
        return kExitCheckFailed;
    }
    const renderer::ClusterGeometry& geometry = *scene.clusterGeometry;
    u64 original = 0;
    u64 coarsest = 0;
    u64 coarsestTriangles = 0;
    u64 triangles = 0;
    u64 nodes = 0;
    u32 maxDepth = 0;
    u64 maxGroupBytes = 0;
    for (const renderer::ClusteredMesh& m : geometry.meshes)
    {
        original += m.originalTriangles;
        nodes += m.nodes.size();
        for (const renderer::ClusterGroup& g : m.groups)
        {
            triangles += g.triangleCount;
            maxDepth = std::max(maxDepth, g.depth);
            maxGroupBytes = std::max<u64>(maxGroupBytes, g.geometryBytes);
            if (g.IsCoarsest())
            {
                coarsest += g.clusterCount;
                coarsestTriangles += g.triangleCount;
            }
        }
    }
    json::Value out = json::Value::MakeObject();
    out["file"] = path;
    out["built"] = imported->built;
    out["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    out["meshes"] = u64(geometry.meshes.size());
    out["instances"] = u64(imported->instanceCount);
    out["materials"] = u64(scene.materials.size());
    out["originalTriangles"] = original;
    out["clusteredTriangles"] = triangles; // every level
    out["groups"] = geometry.GroupCount();
    out["clusters"] = geometry.ClusterCount();
    out["nodes"] = nodes;
    out["maxDepth"] = u64(maxDepth);
    out["coarsestClusters"] = coarsest;
    out["coarsestTriangles"] = coarsestTriangles;
    out["geometryBytes"] = geometry.GeometryBytes();
    out["largestGroupBytes"] = maxGroupBytes;
    if (imported->built)
    {
        // Groups whose simplification moved the surface further than the simplifier estimated.
        u64 raised = 0;
        for (const renderer::ClusteredMesh& m : geometry.meshes)
        {
            raised += m.errorsRaised;
        }
        out["errorsRaised"] = raised;
    }
    if (checkGroups > 0)
    {
        // Every n-th group: its clusters' indices in range, vertices inside the mesh's bounds.
        u64 checked = 0;
        u64 problems = 0;
        u64 step = std::max<u64>(geometry.GroupCount() / checkGroups, 1);
        u64 index = 0;
        for (const renderer::ClusteredMesh& m : geometry.meshes)
        {
            const hlsl::float3 extent = m.boundsMax - m.boundsMin;
            const float slack = 1e-3f * std::max({extent.x, extent.y, extent.z, 1e-3f});
            for (const renderer::ClusterGroup& g : m.groups)
            {
                if (index++ % step != 0)
                {
                    continue;
                }
                ++checked;
                const std::span<const u8> bytes = geometry.GroupGeometry(g);
                for (u32 c = g.firstCluster; c < g.firstCluster + g.clusterCount; ++c)
                {
                    const renderer::ClusterRecord& r = m.clusters[c];
                    for (u32 v = 0; v < r.vertexCount; ++v)
                    {
                        gpu::ClusterVertex vertex;
                        std::memcpy(&vertex, bytes.data() + r.vertexOffset + v * sizeof(vertex), sizeof(vertex));
                        const hlsl::float3 p = vertex.position;
                        if (p.x < m.boundsMin.x - slack || p.y < m.boundsMin.y - slack || p.z < m.boundsMin.z - slack ||
                            p.x > m.boundsMax.x + slack || p.y > m.boundsMax.y + slack || p.z > m.boundsMax.z + slack)
                        {
                            if (problems++ < 5)
                            {
                                AIR_LOG(Error, "aircli", "mesh '{}': vertex ({}, {}, {}) outside its bounds", m.name,
                                        p.x, p.y, p.z);
                            }
                        }
                    }
                    for (u32 t = 0; t < r.triangleCount * 3u; ++t)
                    {
                        if (bytes[r.indexOffset + t] >= r.vertexCount && problems++ < 5)
                        {
                            AIR_LOG(Error, "aircli", "mesh '{}': index {} of {} vertices", m.name,
                                    bytes[r.indexOffset + t], r.vertexCount);
                        }
                    }
                }
            }
        }
        out["checkedGroups"] = checked;
        out["problems"] = problems;
    }
    if (perMesh)
    {
        json::Value meshes = json::Value::MakeArray();
        for (const renderer::ClusteredMesh& m : geometry.meshes)
        {
            json::Value item = json::Value::MakeObject();
            item["name"] = m.name;
            item["triangles"] = m.originalTriangles;
            item["groups"] = u64(m.groups.size());
            item["clusters"] = u64(m.clusters.size());
            item["fineError"] = double(m.fine.error);
            meshes.Push(std::move(item));
        }
        out["perMesh"] = std::move(meshes);
    }
    if (!levelMeshes.empty())
    {
        out["levels"] = ClusterLevelStats(geometry, levelMeshes);
    }
    out["processMemory"] = renderer::ToJson(GetProcessMemory()); // the build's peak commit among them
    std::puts(out.Dump().c_str());
    return kExitOk;
}

int CommandVdb(Args& args)
{
    std::string path;
    std::optional<std::string> read;
    u32 maxResolution = renderer::Volume{}.maxResolution;
    while (!args.Done())
    {
        const std::string_view arg = args.Take();
        if (arg == "--read")
        {
            read = std::string(args.Next());
        }
        else if (arg == "--max-resolution")
        {
            maxResolution = u32(std::stoul(std::string(args.Next())));
        }
        else if (path.empty() && !arg.starts_with("--"))
        {
            path = arg;
        }
        else
        {
            AIR_LOG(Error, "aircli", "unknown option '{}'", arg);
            return Usage();
        }
    }
    if (args.error || path.empty())
    {
        return Usage();
    }
    std::string error;
    const std::optional<renderer::VdbFileInfo> info = renderer::ReadVdbInfo(path, &error);
    if (!info)
    {
        AIR_LOG(Error, "aircli", "{}", error);
        return kExitCheckFailed;
    }
    auto vec3 = [](const auto* v)
    {
        json::Value out = json::Value::MakeArray();
        for (int i = 0; i < 3; ++i)
        {
            out.Push(double(v[i]));
        }
        return out;
    };
    json::Value out = json::Value::MakeObject();
    out["file"] = path;
    out["version"] = info->version;
    out["library"] = std::format("{}.{}", info->libraryMajor, info->libraryMinor);
    json::Value grids = json::Value::MakeArray();
    for (const renderer::VdbGridInfo& g : info->grids)
    {
        json::Value item = json::Value::MakeObject();
        item["name"] = g.name;
        item["valueType"] = g.valueType;
        item["nodes"] = g.nodes;
        item["halfFloat"] = g.halfFloat;
        item["class"] = g.gridClass;
        if (g.hasBounds)
        {
            item["boundsMin"] = vec3(g.boundsMin);
            item["boundsMax"] = vec3(g.boundsMax);
        }
        item["activeVoxels"] = g.activeVoxels;
        item["map"] = g.map;
        item["voxelSize"] = vec3(g.voxelSize);
        item["translation"] = vec3(g.translation);
        item["readable"] = g.readable;
        if (!g.readable)
        {
            item["why"] = g.why;
        }
        grids.Push(std::move(item));
    }
    out["grids"] = std::move(grids);
    int exit = kExitOk;
    if (read)
    {
        const auto start = std::chrono::steady_clock::now();
        const std::optional<renderer::VolumeGrid> grid = renderer::ReadVdbGrid(path, *read, maxResolution, &error);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        json::Value item = json::Value::MakeObject();
        if (grid)
        {
            double sum = 0.0;
            float largest = 0.0f;
            u64 occupied = 0;
            for (float d : grid->density)
            {
                sum += d;
                largest = std::max(largest, d);
                occupied += d > 0.0f ? 1u : 0u;
            }
            const u32 size[3] = {grid->sizeX, grid->sizeY, grid->sizeZ};
            item["size"] = vec3(size);
            item["voxelSize"] = grid->voxelSize;
            const float origin[3] = {grid->origin.x, grid->origin.y, grid->origin.z};
            item["origin"] = vec3(origin);
            item["meanDensity"] = grid->density.empty() ? 0.0 : sum / double(grid->density.size());
            item["maxDensity"] = largest;
            item["occupiedFraction"] = grid->density.empty() ? 0.0 : double(occupied) / double(grid->density.size());
            item["seconds"] = seconds;
        }
        else
        {
            item["error"] = error;
            exit = kExitCheckFailed;
        }
        out["read"] = std::move(item);
    }
    std::puts(out.Dump().c_str());
    return exit;
}

// ---------------------------------------------------------------------------
// mlp-check
// ---------------------------------------------------------------------------
int CommandMlpCheck(Args& args)
{
    rhi::Backend backend = rhi::Backend::D3D12;
    std::filesystem::path shaderRoot = renderer::FrameRunnerDesc{}.shaderRoot;
    u32 samples = 1024;
    while (!args.Done())
    {
        const std::string_view arg = args.Take();
        if (arg == "--backend")
        {
            const std::string_view b = args.Next();
            backend = b == "d3d12" ? rhi::Backend::D3D12 : b == "vulkan" ? rhi::Backend::Vulkan : rhi::Backend::Null;
        }
        else if (arg == "--shaders")
        {
            shaderRoot = std::string(args.Next());
        }
        else if (arg == "--samples")
        {
            samples = u32(std::stoul(std::string(args.Next())));
        }
        else
        {
            args.error = true;
        }
    }
    if (args.error)
    {
        return Usage();
    }
    auto device =
        rhi::CreateDevice({.backend = backend, .enableValidation = true, .crashDumpDirectory = kCrashDumpDirectory});
    if (!device)
    {
        AIR_LOG(Error, "aircli", "could not create a {} device", rhi::ToString(backend));
        return kExitUsage;
    }
    device->SetCrashContext("commandLine", gCommandLine);
    json::Value report = renderer::CheckNeuralNetwork(*device, shaderRoot / "renderer", samples, 1);
    report["adapter"] = device->GetCapabilities().adapterName;
    const bool passed = report["passed"].AsBool();
    std::puts(report.Dump().c_str());
    return passed ? kExitOk : kExitCheckFailed;
}

// ---------------------------------------------------------------------------
// subsurface-fit
// ---------------------------------------------------------------------------
int CommandSubsurfaceFit(Args& args)
{
    u32 walks = 200000;
    pt::SubsurfaceFitSettings settings;
    std::string write;
    while (!args.Done())
    {
        const std::string_view arg = args.Take();
        if (arg == "--walks")
        {
            walks = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--steps")
        {
            settings.steps = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--write")
        {
            write = args.Next();
        }
        else
        {
            args.error = true;
        }
    }
    if (args.error)
    {
        return Usage();
    }
    TaskSystem& tasks = TaskSystem::Global();
    auto start = std::chrono::steady_clock::now();
    const std::vector<pt::SubsurfaceProfileTable::Config> configs = pt::SubsurfaceFitConfigs();
    const pt::SubsurfaceProfileTable table = pt::SimulateSubsurfaceProfiles(configs, walks, 1, &tasks);
    const double walkSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    json::Value report = json::Value::MakeObject();
    report["walksPerConfig"] = walks;
    report["configs"] = u32(configs.size());
    report["walkSeconds"] = walkSeconds;
    report["compiled"] = pt::CheckSubsurfaceProfile(table, pt::CompiledSubsurfaceProfile());
    if (!write.empty())
    {
        start = std::chrono::steady_clock::now();
        const pt::SubsurfaceFitResult fit = pt::FitSubsurfaceProfile(table, settings, &tasks);
        report["fitSeconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        report["fitLoss"] = fit.loss;
        report["fitted"] = pt::CheckSubsurfaceProfile(table, fit.parameters);
        std::ofstream(write, std::ios::binary) << pt::SubsurfaceProfileHeader(fit.parameters);
        report["written"] = write;
    }
    std::printf("%s\n", report.Dump(2).c_str());
    return kExitOk;
}

// ---------------------------------------------------------------------------
// coat-check
// ---------------------------------------------------------------------------
int CommandCoatCheck(Args& args)
{
    std::string sceneName = "coated";
    u32 directions = 256;
    while (!args.Done())
    {
        const std::string_view arg = args.Take();
        if (arg == "--scene")
        {
            sceneName = args.Next();
        }
        else if (arg == "--directions")
        {
            directions = u32(std::stoul(std::string(args.Next())));
        }
        else
        {
            args.error = true;
        }
    }
    std::string sceneError;
    std::optional<renderer::SceneDesc> scene = renderer::MakeScene(sceneName, &sceneError);
    if (!scene && !sceneError.empty())
    {
        AIR_LOG(Error, "aircli", "{}", sceneError);
        return kExitUsage;
    }
    if (args.error || !scene)
    {
        return Usage();
    }
    TaskSystem& tasks = TaskSystem::Global();
    const std::vector<pt::CoatMaterialSample> materials = pt::CollectCoatMaterials(*scene);
    if (materials.empty())
    {
        AIR_LOG(Error, "aircli", "scene '{}' has no coated materials", sceneName);
        return kExitUsage;
    }
    const auto start = std::chrono::steady_clock::now();
    const pt::NeuralCoatResult coat = pt::TrainNeuralCoat(materials, {}, &tasks);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    json::Value report = pt::CheckNeuralCoat(materials, coat.parameters, directions, &tasks);
    report["scene"] = sceneName;
    report["trainingLoss"] = coat.loss;
    report["trainingSeconds"] = seconds;
    report["cached"] = coat.cached;
    std::puts(report.Dump().c_str());
    return kExitOk;
}

// ---------------------------------------------------------------------------
// ntc-check
// ---------------------------------------------------------------------------
int CommandNtcCheck(Args& args)
{
    rhi::Backend backend = rhi::Backend::D3D12;
    std::filesystem::path shaderRoot = renderer::FrameRunnerDesc{}.shaderRoot;
    renderer::NeuralTextureOptions options;
    options.steps = 20000;
    while (!args.Done())
    {
        const std::string_view arg = args.Take();
        if (arg == "--backend")
        {
            const std::string_view b = args.Next();
            backend = b == "d3d12" ? rhi::Backend::D3D12 : b == "vulkan" ? rhi::Backend::Vulkan : rhi::Backend::Null;
        }
        else if (arg == "--shaders")
        {
            shaderRoot = std::string(args.Next());
        }
        else if (arg == "--bpp")
        {
            options.bitsPerPixel = std::stof(std::string(args.Next()));
        }
        else if (arg == "--steps")
        {
            options.steps = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--ntc-cache")
        {
            options.cache = std::string(args.Next());
        }
        else
        {
            args.error = true;
        }
    }
    if (args.error)
    {
        return Usage();
    }
    auto device =
        rhi::CreateDevice({.backend = backend, .enableValidation = true, .crashDumpDirectory = kCrashDumpDirectory});
    if (!device)
    {
        AIR_LOG(Error, "aircli", "could not create a {} device", rhi::ToString(backend));
        return kExitUsage;
    }
    device->SetCrashContext("commandLine", gCommandLine);
    json::Value report = renderer::CheckNeuralTextures(*device, shaderRoot / "renderer", options);
    report["adapter"] = device->GetCapabilities().adapterName;
    const bool passed = report["passed"].AsBool();
    std::puts(report.Dump().c_str());
    return passed ? kExitOk : kExitCheckFailed;
}

// ---------------------------------------------------------------------------
// render
// ---------------------------------------------------------------------------
int CommandRender(Args& args)
{
    rhi::Backend backend = rhi::Backend::Null;
    bool validation = true;
    bool tightAlignment = true;
    bool clusteredGeometry = true;
    bool gpuValidation = false;
    rhi::CrashDumps crashDumps = rhi::CrashDumps::On;
    u32 frames = 4;
    renderer::FrameRunnerDesc desc;
    std::vector<std::string> featureNames = {"pathtracer"};
    std::vector<std::string> sets;
    std::string dumpGraph;
    std::string reportPath;
    std::string htmlPath;
    std::string sceneName = "cornell_box";
    std::string outputPath;
    u32 outputFrames = 0;
    // Per frame: metres right, up, forward; degrees of yaw, pitch; then the frames it moves for (0: all) and the
    // frames it stands still before (what a move does to a converged image, not to one still starting).
    std::vector<float> cameraMotion;
    SceneOptions sceneOptions;
    bool dumpCommands = false;
    u32 allocSites = 0;        // --alloc-sites: the last frame's busiest allocation call sites
    u64 videoMemoryBudget = 0; // --vram-budget
    renderer::ClusterSettings clusterSettings;
    u32 streamFrames = 600; // --stream-frames: at most this many frames to let clustered meshes stream in

    while (!args.Done())
    {
        const std::string_view arg = args.Take();
        if (arg == "--backend")
        {
            const std::string_view b = args.Next();
            backend = b == "d3d12" ? rhi::Backend::D3D12 : b == "vulkan" ? rhi::Backend::Vulkan : rhi::Backend::Null;
        }
        else if (arg == "--lod-error")
        {
            const std::vector<std::string> pixels = Split(args.Next(), ',');
            clusterSettings.lodPixels = std::stof(pixels[0]);
            if (pixels.size() > 1)
            {
                clusterSettings.shadowLodPixels = std::stof(pixels[1]);
            }
            if (pixels.size() > 2)
            {
                clusterSettings.offscreenLodScale = std::stof(pixels[2]);
            }
        }
        else if (arg == "--cluster-memory")
        {
            const std::vector<std::string> mib = Split(args.Next(), ',');
            clusterSettings.geometryBytes = u64(std::stoull(mib[0])) << 20;
            clusterSettings.clasBytes =
                mib.size() > 1 ? u64(std::stoull(mib[1])) << 20 : clusterSettings.geometryBytes * 4 / 3;
        }
        else if (arg == "--stream-frames")
        {
            streamFrames = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--cluster-validate")
        {
            clusterSettings.validate = true;
        }
        else if (arg == "--camera-motion")
        {
            cameraMotion.clear();
            for (const std::string& value : Split(args.Next(), ','))
            {
                cameraMotion.push_back(std::stof(value));
            }
            cameraMotion.resize(7, 0.0f);
        }
        else if (arg == "--output-frames")
        {
            outputFrames = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--features")
        {
            featureNames = Split(args.Next(), ',');
        }
        else if (arg == "--set")
        {
            sets.emplace_back(args.Next());
        }
        else if (arg == "--frames")
        {
            frames = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--width")
        {
            desc.width = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--height")
        {
            desc.height = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--render-scale")
        {
            desc.renderScale = std::stof(std::string(args.Next())); // < 1: the scene renders smaller, dlss upscales
        }
        else if (arg == "--shaders")
        {
            desc.shaderRoot = std::string(args.Next());
        }
        else if (arg == "--dump-graph")
        {
            dumpGraph = args.Next();
        }
        else if (arg == "--dump-commands")
        {
            dumpCommands = true;
        }
        else if (arg == "--report")
        {
            reportPath = args.Next();
        }
        else if (arg == "--profile")
        {
            desc.profile = true;
        }
        else if (arg == "--no-validation")
        {
            validation = false; // no D3D12 debug layer / DRED: timings like a release run
        }
        else if (arg == "--no-async-compute")
        {
            desc.graphConfig.enableAsyncCompute = false; // async passes run on the graphics queue
        }
        else if (arg == "--no-clustered-geometry")
        {
            clusteredGeometry = false; // D3D12: no DXR clustered geometry (nor its pipeline flags)
        }
        else if (arg == "--no-tight-alignment")
        {
            tightAlignment = false; // D3D12: small buffers packed into shared ones, as without driver support
        }
        else if (arg == "--gpu-validation")
        {
            gpuValidation = true; // D3D12 GPU-based validation: resource states as the GPU uses them (slow)
        }
        else if (arg == "--crash-dumps")
        {
            const std::string_view mode = args.Next();
            if (mode != "off" && mode != "on" && mode != "full")
            {
                AIR_LOG(Error, "aircli", "--crash-dumps takes off, on or full, not '{}'", mode);
                return Usage();
            }
            crashDumps = mode == "off"  ? rhi::CrashDumps::Off
                         : mode == "on" ? rhi::CrashDumps::On
                                        : rhi::CrashDumps::Full;
        }
        else if (arg == "--html")
        {
            htmlPath = args.Next();
            desc.profile = true; // the report shows GPU timings
        }
        else if (arg == "--no-transient-pool")
        {
            desc.poolTransients = false; // a new transient heap and resources every frame
        }
        else if (arg == "--no-aliasing")
        {
            desc.graphConfig.enableAliasing = false; // every transient in memory of its own
        }
        else if (arg == "--alloc-sites")
        {
            allocSites = std::max(1u, u32(std::stoul(std::string(args.Next()))));
        }
        else if (arg == "--vram-budget")
        {
            // MiB: the memory kept for reuse follows this budget when the OS's is larger.
            videoMemoryBudget = u64(std::stoull(std::string(args.Next()))) << 20;
        }
        else if (arg == "--scene")
        {
            sceneName = args.Next();
        }
        else if (arg == "--output")
        {
            outputPath = args.Next();
        }
        else if (sceneOptions.Parse(arg, args))
        {
        }
        else
        {
            AIR_LOG(Error, "aircli", "unknown option '{}'", arg);
            return Usage();
        }
    }
    if (args.error)
    {
        return Usage();
    }
    desc.captureCommands = dumpCommands;
    Profiler::Get().SetEnabled(desc.profile);
    Profiler::Get().SetThreadName("Main");

    auto device = rhi::CreateDevice({.backend = backend,
                                     .enableValidation = validation || gpuValidation,
                                     .enableGpuValidation = gpuValidation,
                                     .clusteredGeometry = clusteredGeometry,
                                     .tightAlignment = tightAlignment,
                                     .crashDumps = crashDumps,
                                     .crashDumpDirectory = kCrashDumpDirectory,
                                     .videoMemoryBudget = videoMemoryBudget});
    if (!device)
    {
        return kExitUsage;
    }
    device->SetCrashContext("commandLine", gCommandLine);
    device->SetCrashContext("scene", sceneName);
    TaskSystem& tasks = TaskSystem::Global();
    AIR_LOG(Info, "aircli", "backend {} on '{}', {} worker threads", rhi::ToString(device->GetBackend()),
            device->GetCapabilities().adapterName, tasks.GetWorkerCount());

    json::Value report = json::Value::MakeObject();
    report["backend"] = rhi::ToString(device->GetBackend());
    report["adapter"] = device->GetCapabilities().adapterName;
    json::Value& dumps = report["crashDumps"];
    dumps["mode"] = rhi::ToString(crashDumps);
    dumps["supported"] = device->GetCapabilities().crashDumps; // the OS writes them
    dumps["driverTier"] = device->GetCapabilities().crashDumpDriverTier;
    report["width"] = desc.width;
    report["height"] = desc.height;
    json::Value errors = json::Value::MakeArray();
    bool failed = false;

    {
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::FrameRunner runner(*device, tasks, desc);
        std::string sceneError;
        std::optional<renderer::SceneDesc> sceneDesc = renderer::MakeScene(sceneName, &sceneError);
        if (!sceneDesc)
        {
            AIR_LOG(Error, "aircli", "{}", sceneError);
            return kExitUsage;
        }
        if (!sceneOptions.AddModels(*sceneDesc))
        {
            return kExitUsage;
        }
        sceneOptions.Apply(*sceneDesc);
        if (!sceneOptions.ApplyNeuralTextures(*sceneDesc, &report))
        {
            return kExitUsage;
        }
        if (!sceneDesc->clusterInstances.empty() && !device->GetCapabilities().clusteredGeometry)
        {
            AIR_LOG(Error, "aircli",
                    "scene '{}' has clustered meshes (docs/architecture.md §8.22): they need DXR clustered geometry "
                    "(D3D12 with the preview Agility SDK, a driver that supports it; not --no-clustered-geometry)",
                    sceneName);
            return kExitUsage;
        }
        renderer::Scene scene(*device, std::move(*sceneDesc), clusterSettings);
        renderer::Camera camera = scene.Desc().camera;
        report["scene"] = sceneName;

        for (const std::string& name : featureNames)
        {
            auto feature = registry.Create(name);
            if (!feature)
            {
                AIR_LOG(Error, "aircli", "unknown feature '{}' (see `aircli features`)", name);
                return kExitUsage;
            }
            if (!runner.AddFeature(name, std::move(feature)))
            {
                return kExitUsage;
            }
        }
        for (const std::string& set : sets)
        {
            const size_t eq = set.find('=');
            std::string error;
            if (eq == std::string::npos)
            {
                error = "--set expects feature.param=value, got '" + set + "'";
            }
            else if (runner.SetParameter(std::string_view(set).substr(0, eq), std::string_view(set).substr(eq + 1),
                                         &error))
            {
                continue;
            }
            AIR_LOG(Error, "aircli", "{}", error);
            return kExitUsage;
        }

        // Writes the frame's output; the frame output is left in SRVCompute by FrameRunner. It is
        // display-encoded when the tonemap feature ran last (as the editor shows it), so a .ppm then takes
        // its values as they are: encoding them again washed out every image.
        const bool displayEncoded = !featureNames.empty() && featureNames.back() == "tonemap";
        auto writeOutput = [&](const std::string& path)
        {
            const std::optional<Image> image =
                renderer::ReadbackTexture(*device, runner.GetOutput(), rhi::Access::SRVCompute);
            const bool ppm = path.ends_with(".ppm");
            if (!image || !(ppm ? WritePpm(path, *image, !displayEncoded) : WritePfm(path, *image)))
            {
                AIR_LOG(Error, "aircli", "could not write '{}'", path);
                errors.Push("could not write " + path);
                failed = true;
                return false;
            }
            AIR_LOG(Info, "aircli", "wrote {}", path);
            return true;
        };

        // Clustered meshes stream their detail in over the first frames: those are rendered before the
        // measured ones, until nothing is coming in any more (or --stream-frames of them).
        u32 streamed = 0;
        const auto streamStart = std::chrono::steady_clock::now();
        while (streamFrames > 0 && scene.Get().framePasses && streamed < streamFrames &&
               (streamed < 4 || scene.IsStreamingClusters()))
        {
            scene.Update();
            const renderer::FrameResult result = runner.RenderFrame(scene.Get(), camera);
            for (const std::string& e : result.validationErrors)
            {
                errors.Push(std::string("streaming frame ") + std::to_string(streamed) + ": " + e);
                failed = true;
            }
            ++streamed;
            if (streamed % 50 == 0)
            {
                const renderer::ClusterStats s = scene.GetClusterStats();
                AIR_LOG(Info, "aircli",
                        "streaming: {} frames, {} groups resident ({:.1f} M triangles), loading {} (reading {}, "
                        "uploading {}, sizing {}, building {}), {} requested, level of detail x{:.2f} (needed "
                        "{:.0f}% of a pool)",
                        streamed, s.residentGroups, double(s.residentTriangles) / 1e6, s.loading, s.reading,
                        s.uploading, s.sizing, s.building, s.requested, s.lodScale, s.neededFill * 100.0f);
            }
        }
        if (scene.Get().framePasses)
        {
            json::Value streaming = json::Value::MakeObject();
            streaming["frames"] = u64(streamed);
            streaming["seconds"] =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - streamStart).count();
            streaming["settled"] = !scene.IsStreamingClusters();
            report["clusterStreaming"] = std::move(streaming);
        }

        json::Value frameReports = json::Value::MakeArray();
        json::Value commands = json::Value::MakeArray();
        std::shared_ptr<const renderer::FrameCapture> capture; // the last frame's, for --html
        for (u32 frame = 0; frame < frames; ++frame)
        {
            if (!htmlPath.empty() && frame + 1 == frames)
            {
                runner.RequestCapture();
            }
            if (frame == 0)
            {
                runner.RequestGraphDump(); // the report and --dump-graph show the first frame's graph
            }
            if (!cameraMotion.empty() && float(frame) > cameraMotion[6] &&
                (cameraMotion[5] <= 0.0f || float(frame) <= cameraMotion[6] + cameraMotion[5]))
            {
                // Along the camera's own axes, then turned.
                camera.position += camera.Right() * cameraMotion[0] + camera.Up() * cameraMotion[1] +
                                   camera.Forward() * cameraMotion[2];
                camera.yaw += cameraMotion[3] * 3.14159265f / 180.0f;
                camera.pitch += cameraMotion[4] * 3.14159265f / 180.0f;
            }
            Profiler::Get().BeginFrame();
            const bool trackSites = allocSites > 0 && frame + 1 == frames;
            if (trackSites)
            {
                memory::TakeCallSites(0); // count this frame alone
                memory::SetCallSiteTracking(true);
            }
            scene.Update();
            renderer::FrameResult result = runner.RenderFrame(scene.Get(), camera);
            if (trackSites)
            {
                memory::SetCallSiteTracking(false);
                json::Value sites = json::Value::MakeArray();
                std::printf("Allocation call sites of the last frame (%llu allocations):\n",
                            static_cast<unsigned long long>(result.cpuMemory.allocations));
                for (const memory::CallSite& site : memory::TakeCallSites(allocSites))
                {
                    json::Value item = json::Value::MakeObject();
                    item["allocations"] = site.allocations;
                    item["bytes"] = site.bytes;
                    json::Value framesJson = json::Value::MakeArray();
                    std::printf("  %6llu x %8llu B", static_cast<unsigned long long>(site.allocations),
                                static_cast<unsigned long long>(site.bytes));
                    for (size_t i = 0; i < site.frames.size(); ++i)
                    {
                        std::printf("%s%s\n", i == 0 ? "  " : "                         < ", site.frames[i].c_str());
                        framesJson.Push(site.frames[i]);
                    }
                    if (site.frames.empty())
                    {
                        std::printf("\n");
                    }
                    item["frames"] = std::move(framesJson);
                    sites.Push(std::move(item));
                }
                report["allocationSites"] = std::move(sites);
            }
            Profiler::Get().EndFrame();
            if (!outputPath.empty() && frame + outputFrames >= frames && frame + 1 < frames)
            {
                // The frames before the last: name.<frame>.ext next to --output.
                const std::filesystem::path path(outputPath);
                writeOutput((path.parent_path() /
                             std::format("{}.{:04}{}", path.stem().string(), frame, path.extension().string()))
                                .string());
            }
            if (result.capture)
            {
                capture = result.capture;
            }
            if (frame == 0)
            {
                std::fputs(result.graphText.c_str(), stdout);
                report["graph"] = result.graphText;
                if (!dumpGraph.empty())
                {
                    std::ofstream(dumpGraph) << result.graphviz;
                    AIR_LOG(Info, "aircli", "wrote {}", dumpGraph);
                }
            }
            for (const std::string& line : result.commands)
            {
                std::printf("frame %u: %s\n", frame, line.c_str());
                commands.Push(std::string("frame ") + std::to_string(frame) + ": " + line);
            }
            for (const std::string& e : result.validationErrors)
            {
                errors.Push(std::string("frame ") + std::to_string(frame) + ": " + e);
                failed = true;
            }
            json::Value frameJson = result.ToJson();
            if (scene.Get().framePasses)
            {
                // Streaming frame by frame (a moving camera's cut catching up; the level of detail's scale).
                const renderer::ClusterStats s = scene.GetClusterStats();
                json::Value c = json::Value::MakeObject();
                c["lodScale"] = double(s.lodScale);
                c["neededFill"] = double(s.neededFill);
                c["requested"] = u64(s.requested);
                c["loading"] = u64(s.loading);
                c["loaded"] = u64(s.loadedThisFrame);
                c["evicted"] = u64(s.evictedThisFrame);
                c["residentTriangles"] = s.residentTriangles;
                frameJson["clusters"] = std::move(c);
            }
            frameReports.Push(std::move(frameJson));
        }
        report["frames"] = std::move(frameReports);
        if (scene.Get().framePasses)
        {
            const renderer::ClusterStats s = scene.GetClusterStats();
            json::Value c = json::Value::MakeObject();
            c["groups"] = u64(s.groups);
            c["residentGroups"] = u64(s.residentGroups);
            c["residentClusters"] = u64(s.residentClusters);
            c["residentTriangles"] = s.residentTriangles;
            c["geometryBytesUsed"] = s.geometryBytesUsed;
            c["clasBytesUsed"] = s.clasBytesUsed;
            c["loading"] = u64(s.loading);
            c["reading"] = u64(s.reading);
            c["uploading"] = u64(s.uploading);
            c["sizing"] = u64(s.sizing);
            c["building"] = u64(s.building);
            c["requested"] = u64(s.requested);
            c["selectedClusters"] = u64(s.selectedClusters);
            c["traversedInstances"] = u64(s.traversedInstances);
            c["nodesVisited"] = u64(s.nodesVisited);
            c["overflow"] = s.overflow;
            c["lodScale"] = double(s.lodScale);
            c["neededFill"] = double(s.neededFill);
            c["coarseReady"] = s.coarseReady;
            c["validationErrors"] = s.validationErrors;
            if (s.validationErrors > 0)
            {
                errors.Push(std::format("clustered meshes: {} BLAS validation errors", s.validationErrors));
                failed = true;
            }
            report["clusters"] = std::move(c);
        }
        // Where the last frame's camera was, as --camera takes it: render a static camera there to compare
        // with a moving one's last frame.
        const hlsl::float3 target = camera.position + camera.Forward();
        report["finalCamera"] =
            std::format("{},{},{},{},{},{},{}", camera.position.x, camera.position.y, camera.position.z, target.x,
                        target.y, target.z, camera.verticalFov * 180.0f / 3.14159265f);
        if (!outputPath.empty() && writeOutput(outputPath))
        {
            report["output"] = outputPath;
        }
        report["features"] = runner.DescribeFeatures();
        if (desc.profile)
        {
            device->WaitIdle(); // lets the last frames' GPU timings resolve
            report["gpuProfile"] = renderer::ToJson(device->GetGpuTimings());
            report["cpuProfile"] = renderer::ToJson(Profiler::Get().GetLastFrame());
            report["memory"] = renderer::ToJson(device->GetMemoryStats());
            report["processMemory"] = renderer::ToJson(GetProcessMemory());
        }
        if (capture)
        {
            // After WaitIdle the GPU timings are the last frame's: the captured one.
            const json::Value profile = renderer::MakeProfileReport({.capture = capture.get(),
                                                                     .gpu = device->GetGpuTimings(),
                                                                     .backend = rhi::ToString(device->GetBackend()),
                                                                     .adapter = device->GetCapabilities().adapterName,
                                                                     .scene = sceneName,
                                                                     .features = runner.DescribeFeatures()});
            if (renderer::WriteProfileHtml(htmlPath, profile))
            {
                AIR_LOG(Info, "aircli", "wrote {}", htmlPath);
                report["html"] = htmlPath;
            }
            else
            {
                AIR_LOG(Error, "aircli", "could not write '{}'", htmlPath);
                errors.Push("could not write " + htmlPath);
                failed = true;
            }
        }
        if (dumpCommands)
        {
            report["commands"] = std::move(commands);
        }
    }
    device->WaitIdle();
    // A lost device fails the run; the crash dump it left (out/crashes/*.dxdmp) is what to read next.
    if (const rhi::DeviceLost lost = device->GetDeviceLost(); lost.lost)
    {
        json::Value& deviceLost = report["deviceLost"];
        deviceLost["reason"] = lost.reason;
        deviceLost["crashDump"] = lost.crashDump.empty() ? json::Value() : json::Value(lost.crashDump.string());
        deviceLost["inFlight"] = device->DescribeCrashContext();
        errors.Push("device lost: " + lost.reason +
                    (lost.crashDump.empty() ? std::string() : " (crash dump " + lost.crashDump.string() + ")"));
        failed = true;
    }

    json::Value memory = json::Value::MakeObject();
    const rhi::MemoryStats stats = device->GetMemoryStats();
    for (u32 i = 0; i < u32(rhi::MemoryLocation::Count); ++i)
    {
        const auto& s = stats.perLocation[i];
        json::Value& m = memory[rhi::ToString(rhi::MemoryLocation(i))];
        m["heaps"] = s.heapCount;
        m["reservedBytes"] = s.reservedBytes;
        m["usedBytes"] = s.usedBytes;
        m["allocations"] = s.allocationCount;
        if (s.allocationCount > 0)
        {
            errors.Push(std::format("leak: {} live allocations in {} after shutdown", s.allocationCount,
                                    rhi::ToString(rhi::MemoryLocation(i))));
            failed = true;
        }
    }
    report["memoryAfterShutdown"] = std::move(memory);
    report["errors"] = std::move(errors);
    report["passed"] = !failed;

    if (!reportPath.empty())
    {
        const std::filesystem::path path(reportPath);
        if (path.has_parent_path())
        {
            std::filesystem::create_directories(path.parent_path());
        }
        std::ofstream(path) << report.Dump() << '\n';
        AIR_LOG(Info, "aircli", "wrote {}", reportPath);
    }
    AIR_LOG(Info, "aircli", "{}", failed ? "FAILED (see errors in report)" : "OK");
    return failed ? kExitCheckFailed : kExitOk;
}

// ---------------------------------------------------------------------------
// tasks-bench
// ---------------------------------------------------------------------------
// The task system's overheads (docs/architecture.md §2.5): launches, dependencies, fan-out, ParallelFor,
// pipes and nested waits, best of --runs, as JSON. Measure a scheduler change before and after.
int CommandTasksBench(Args& args)
{
    TaskSystemDesc desc;
    bool privateSystem = false;
    int runs = 5;
    while (!args.Done())
    {
        const std::string_view arg = args.Take();
        if (arg == "--workers")
        {
            desc.workers = u32(std::stoul(std::string(args.Next())));
            privateSystem = true;
        }
        else if (arg == "--foreground")
        {
            desc.foregroundWorkers = u32(std::stoul(std::string(args.Next())));
            privateSystem = true;
        }
        else if (arg == "--runs")
        {
            runs = std::max(1, std::stoi(std::string(args.Next())));
        }
        else
        {
            args.error = true;
        }
    }
    if (args.error)
    {
        return Usage();
    }
    std::unique_ptr<TaskSystem> own = privateSystem ? std::make_unique<TaskSystem>(desc) : nullptr;
    TaskSystem& tasks = own ? *own : TaskSystem::Global();
    using Clock = std::chrono::steady_clock;
    auto best = [&](auto&& body)
    {
        double ms = 1e30;
        for (int i = 0; i < runs; ++i)
        {
            const auto start = Clock::now();
            body();
            ms = std::min(ms, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        }
        return ms;
    };
    auto spin = [](u32 iterations)
    {
        volatile u64 x = 0;
        for (u32 i = 0; i < iterations; ++i)
        {
            x = x + u64(i) * 2654435761u;
        }
    };
    std::atomic<u64> sink{0};
    json::Value report = json::Value::MakeObject();
    report["workers"] = tasks.GetWorkerCount();
    report["foregroundWorkers"] = tasks.GetForegroundWorkerCount();
    const TaskSystem::Stats before = tasks.GetStats();
    auto record = [&](const char* name, double ms, double items)
    {
        json::Value& entry = report["benchmarks"][name];
        entry["ms"] = ms;
        if (items > 0)
        {
            entry["nsPerItem"] = ms * 1e6 / items;
        }
        AIR_LOG(Info, "aircli", "{:<34} {:9.3f} ms{}", name, ms,
                items > 0 ? std::format("  {:7.0f} ns/item", ms * 1e6 / items) : std::string());
    };

    constexpr u32 kIndependent = 100000;
    record("launch independent (100k)",
           best(
               [&]
               {
                   std::vector<TaskHandle> handles;
                   handles.reserve(kIndependent);
                   for (u32 i = 0; i < kIndependent; ++i)
                   {
                       handles.push_back(tasks.Launch("bench", [&] { sink.fetch_add(1, std::memory_order_relaxed); }));
                   }
                   tasks.WhenAll(handles).Wait();
               }),
           kIndependent);
    constexpr u32 kChain = 20000;
    record("dependency chain (20k)",
           best(
               [&]
               {
                   TaskHandle last;
                   for (u32 i = 0; i < kChain; ++i)
                   {
                       last = tasks.Launch("bench", [&] { sink.fetch_add(1, std::memory_order_relaxed); },
                                           {&last, last.IsValid() ? size_t(1) : size_t(0)});
                   }
                   last.Wait();
               }),
           kChain);
    constexpr u32 kFanOut = 10000;
    record("fan-out from a worker (10k x 200 spins)",
           best(
               [&]
               {
                   tasks
                       .Launch("bench",
                               [&]
                               {
                                   std::vector<TaskHandle> children;
                                   children.reserve(kFanOut);
                                   for (u32 i = 0; i < kFanOut; ++i)
                                   {
                                       children.push_back(tasks.Launch("bench", [&] { spin(200); }));
                                   }
                                   tasks.WhenAll(children).Wait();
                               })
                       .Wait();
               }),
           kFanOut);
    // Nearly empty bodies (one shared write in the whole loop): what the 1024 batches cost to hand out.
    record("parallelFor 1024 batches of 4096",
           best(
               [&]
               {
                   tasks.ParallelFor(
                       4u << 20,
                       [&](u32 i)
                       {
                           if (i == 7)
                           {
                               sink.fetch_add(1, std::memory_order_relaxed);
                           }
                       },
                       4096);
               }),
           1024);
    record("parallelFor 48 x ~5 us", best([&] { tasks.ParallelFor(48, [&](u32) { spin(20000); }, 1); }), 48);
    record("parallelFor 8 x ~0.5 us (latency)", best([&] { tasks.ParallelFor(8, [&](u32) { spin(2000); }, 1); }), 8);
    constexpr u32 kPiped = 25000;
    record("pipe, 4 producers (100k)",
           best(
               [&]
               {
                   Pipe pipe(tasks, "Bench");
                   std::vector<std::thread> producers;
                   for (u32 p = 0; p < 4; ++p)
                   {
                       producers.emplace_back(
                           [&]
                           {
                               for (u32 i = 0; i < kPiped; ++i)
                               {
                                   pipe.Launch("bench", [&] { sink.fetch_add(1, std::memory_order_relaxed); });
                               }
                           });
                   }
                   for (std::thread& t : producers)
                   {
                       t.join();
                   }
                   pipe.WaitIdle();
               }),
           4.0 * kPiped);
    struct Tree
    {
        static TaskHandle Launch(TaskSystem& tasks, int depth)
        {
            return tasks.Launch("bench",
                                [&tasks, depth]
                                {
                                    if (depth > 0)
                                    {
                                        TaskHandle a = Launch(tasks, depth - 1);
                                        TaskHandle b = Launch(tasks, depth - 1);
                                        a.Wait();
                                        b.Wait();
                                    }
                                });
        }
    };
    record("nested waits, binary tree (64k)", best([&] { Tree::Launch(tasks, 15).Wait(); }), 65535);

    const TaskSystem::Stats after = tasks.GetStats();
    json::Value& stats = report["stats"];
    stats["launched"] = after.launched - before.launched;
    stats["executed"] = after.executed - before.executed;
    stats["retracted"] = after.retracted - before.retracted;
    stats["stolen"] = after.stolen - before.stolen;
    stats["helped"] = after.helped - before.helped;
    stats["sleeps"] = after.sleeps - before.sleeps;
    stats["wakes"] = after.wakes - before.wakes;
    stats["overflowed"] = after.overflowed - before.overflowed;
    std::puts(report.Dump().c_str());
    return sink.load() > 0 ? kExitOk : kExitCheckFailed;
}

} // namespace

int main(int argc, char** argv)
{
    Args args;
    gCommandLine = "aircli";
    for (int i = 1; i < argc; ++i)
    {
        args.items.emplace_back(argv[i]);
        gCommandLine += std::string(" ") + argv[i];
    }
    if (args.Done())
    {
        return Usage();
    }
    const std::string_view command = args.Take();
    if (command == "render")
    {
        return CommandRender(args);
    }
    if (command == "features")
    {
        return CommandFeatures();
    }
    if (command == "scenes")
    {
        return CommandScenes();
    }
    if (command == "reference")
    {
        return CommandReference(args);
    }
    if (command == "compare")
    {
        return CommandCompare(args);
    }
    if (command == "flicker")
    {
        return CommandFlicker(args);
    }
    if (command == "triangle-sizes")
    {
        return CommandTriangleSizes(args);
    }
    if (command == "mlp-check")
    {
        return CommandMlpCheck(args);
    }
    if (command == "ntc-check")
    {
        return CommandNtcCheck(args);
    }
    if (command == "coat-check")
    {
        return CommandCoatCheck(args);
    }
    if (command == "subsurface-fit")
    {
        return CommandSubsurfaceFit(args);
    }
    if (command == "vdb")
    {
        return CommandVdb(args);
    }
    if (command == "clusters")
    {
        return CommandClusters(args);
    }
    if (command == "tasks-bench")
    {
        return CommandTasksBench(args);
    }
    return Usage();
}
