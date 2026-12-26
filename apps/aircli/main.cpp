// aircli: headless driver for the renderer, built for humans and AI agents alike.
// Everything it does is available as text or JSON; exit codes are meaningful (0 ok, 1 failed check,
// 2 usage / setup error).
//
//   aircli render   [--backend null|d3d12|vulkan] [--features a,b] [--set feature.param=value]...
//                   [--frames N] [--width W] [--height H] [--render-scale S] [--shaders DIR]
//                   [--capture-frame N]   (sampling sequence starts here after streaming; default 0)
//                   [--dump-graph out.dot] [--dump-commands] [--report out.json] [--profile] [--no-validation]
//                   [--no-async-compute] [--no-transient-pool] [--no-aliasing]   (every transient in memory
//                                    of its own: rules out aliasing) [--html profile.html]   (report of the last frame)
//                   [--alloc-sites N]   (the last frame's N busiest heap allocation call sites, slow)
//                   [--vram-budget MIB]   (caps the video memory budget the memory kept for reuse follows)
//                   [--no-tight-alignment]   (D3D12: pack small buffers, the fallback without driver support)
//                   [--no-clustered-geometry]   (D3D12: no DXR clustered geometry: clustered scenes cannot load)
//                   [--no-opacity-micromaps]   (D3D12: cutouts without opacity micromaps, to compare)
//                   [--gpu-validation]   (D3D12 GPU-based validation, slow)
//                   [--crash-dumps off|on|full]   (D3D12: what a GPU crash leaves in out/crashes, .dxdmp)
//                   [--scene NAME] [--output image.pfm|image.ppm]   (aircli scenes lists them; test scenes by name)
//                   [--scripts DIR [--assets DIR] [--alias NAME=DIR]... [--play FILE] [--play-from SECONDS]]
//                                    (a game made of scripts is the scene: every frame moves it on by --sim-step, with
//                                    a play's input or none, from SECONDS into the game on. --camera and
//                                    --camera-motion go before the game's camera, --set before its parameters)
//                   [--output-frames N]   (also the N - 1 frames before the last: image.<frame>.pfm)
//                   [--camera-motion RIGHT,UP,FORWARD[,YAW[,PITCH[,FRAMES[,START]]]]]...   (every frame: metres,
//                                    degrees; FRAMES: only so many, then still; START: still for so many first;
//                                    repeated: one after another, each from where the one before left the camera)
//                   [--sun ELEVATION,AZIMUTH] [--aerosols DEPTH]   (physical sky, degrees)
//                   [--clouds COVERAGE[,BOTTOM,TOP[,WIND[,HEADING[,TOWERING[,SCALE,EXTINCTION]]]]]]
//                   [--clouds-exact] [--clouds-maritime | --clouds-stratocumulus]
//                                    (cloud layer; 0: none)
//                   [--cirrus COVERAGE[,ALTITUDE[,DEPTH]]]   (the high cirrus over the layer; 0: none)
//                   [--camera EX,EY,EZ,TX,TY,TZ[,FOV]] [--ev EV100]   (eye, target, degrees)
//                   [--volume FILE.vdb|plume|none[,EXTINCTION[,ALBEDO[,ANISOTROPY]]]] [--volume-grid NAME]
//                   [--volume-at X,Y,Z[,SIZE]]...   (smoke or clouds of voxels among the surfaces)
//                   [--fog DENSITY[,HEIGHT[,FALLOFF[,ALBEDO[,ANISOTROPY[,NOISE]]]]]|off]   (height fog)
//                   [--fog-volume X,Y,Z,SX,SY,SZ[,DENSITY[,EDGE[,SHAPE[,YAW]]]]]...   (fog banks)
//                   [--fluid X,Y,Z,SX,SY,SZ[,RESOLUTION[,INITIAL]]]... [--fluid-source X,Y,Z[,RADIUS[,RATE
//                   [,HEAT[,VX,VY,VZ]]]]]...   (a gas volume and what feeds it; render only)
//                   [--model FILE[,X,Y,Z[,HEIGHT[,YAW]]]]...   (a glTF, FBX or OBJ model into the scene)
//                   [--anim-clip NAME] [--anim-time SECONDS] [--anim-step SECONDS[,FRAMES]]
//                   [--anim-rebuild all|refit]                 (force a skinned BLAS policy)
//                   [--figures N]                              (skinned or skinned_sample)
//                   [--cluster-meshes [--cluster-cache FILE]]   (the scene's meshes as clustered meshes)
//                   [--lod-error PIXELS[,SHADOW_PIXELS[,OFFSCREEN_SCALE[,MOTION]]]]
//                   [--cluster-memory GEOMETRY_MIB[,CLAS_MIB]]
//                   [--stream-frames N] [--detail-error METRES]   (clustered meshes: level of detail error in
//                                    the view, in pixels of the render height; of the shadow maps' casters, of the
//                                    output height; how much coarser out of view; the share of a frame's motion
//                                    below which a moving camera streams nothing in, 0: off; pools; frames rendered
//                                    first while their detail streams in, 0: none; the world error where leaves
//                                    rest, 0: off)
//                   [--partitioned-tlas]   (clustered meshes: a TLAS changed in place, not built anew)
//                   [--tlas-refits N]   (a TLAS the GPU builds: refit at most N frames in a row between
//                                      builds anew where no instance came, went or hid; 32; 0: always anew)
//                   [--no-direct-storage]   (clustered meshes: tasks read the cache file, not DirectStorage)
//                   [--shared-levels N[,TRIANGLES[,PER_INSTANCE]]]   (clustered meshes: levels of detail instances
//                                          share, per mesh: TRIANGLES at most, PER_INSTANCE per instance of the mesh)
//                   [--world-size KM] [--world-fixed]   (worlds of cells: prop_world KM x KM kilometres; the cells
//                                    near the camera as fixed instances, without streaming)
//                   [--world-hlod on|off] [--world-drop PIXELS]   (prop_world: its cells' HLODs, off; instances
//                                    smaller than PIXELS to twice that leave the TLAS, 1; 0: none)
//                   [--world-offset X,Y,Z] [--origin-reach METRES]   (the scene X,Y,Z metres from the world's zero;
//                                    the render origin follows the camera beyond METRES, 1024; 0: the world's zero)
//                   [--terrain-memory NODES[,PAGES_MIB]]   (a terrain's pools: clusters resident, height pages; the
//                                          clustered meshes' memory-driven scale is the terrain's too)
//                   [--terrain-detail LEVELS|off]   (the levels below a terrain's samples where bodies press it, 5;
//                                          off: no deformation)
//                   [--sea-time SECONDS]   (the sea's time at the first frame, 0)
//   aircli features                         list available features and their parameters (JSON)
//   aircli scenes                           list the scenes (not the test scenes) and their sizes (JSON)
//   aircli reference --output image.pfm [--scene NAME] [--width W] [--height H] [--spp N] [--bounces N]
//                    [--furnace] [--no-nee] [--light-tree-bounces N] [--sun E,A] [--aerosols D]
//                    [--clouds C[,B,T]] [--clouds-exact] [--clouds-maritime | --clouds-stratocumulus]
//                    [--cirrus C[,A,D]] [--cloud-events N]
//                    [--ev EV100] [--subsurface-model 1|2] [--regularize SHARE] [--water-shadows 0|1]
//                    [--air-shadows 0|1] [--camera ...]
//                    [--volume ...] [--volume-grid NAME] [--volume-at ...] [--volume-events N]
//                    [--volume-march [--frames N] [--probe-frames N] [--volume-step S]
//                    [--volume-shadow-size N] [--volume-lights N]]   (the real-time volumes' method)
//   aircli vdb FILE.vdb [--read GRID] [--max-resolution N]   the grids of an OpenVDB file (JSON); --read
//                    reads one as a volume would and reports its voxels
//   aircli plant FILE.xml [--lods]   a plant model of the forest pack (JSON): skeleton, branches, twigs; --lods
//                    its levels of detail and how the wind moves its bones (docs/architecture.md §8.42)
//   aircli clusters FILE.gltf [--cache FILE] [--budget MTRIANGLES] [--leaf-cards] [--meshes] [--only M,..]
//                    [--levels M,..]   clusters a glTF's meshes at many levels of detail (or loads its cache) and
//                    reports the result (JSON); --leaf-cards gives every cut out part of small pieces the levels of
//                    leaf cards (a scene that asks for them finds only a cache made so); --only clusters just those
//                    meshes, in memory; --levels reports those meshes per level: triangles, errors, how far the
//                    normals lean from the faces
//   aircli compare REF TEST [--diff out.ppm] [--max-rmse X] [--threshold T] [--max-differing F]
//   aircli flicker IMAGE.ppm [--threshold LEVELS] [--min-spot PIXELS] [--ignore-bottom ROWS] [--map out.ppm]
//                    [--top N]   the spots that flicker in the frames of `render --output IMAGE.ppm
//                    --output-frames N` (IMAGE.<frame>.ppm and IMAGE.ppm, at least 32; JSON): per pixel what
//                    changes from frame to frame, over frames 8 apart and slowly, of 255
//   aircli triangle-sizes IMAGE.pfm   how many pixels the visible triangles of a raytracing.debugView=20 image
//                    cover (JSON; 18: clusters), written without tone mapping at the render size: render
//                    --features raytracing --set raytracing.debugView=20 --output IMAGE.pfm
//   aircli ocean-check [--backend d3d12] [--shaders DIR] [--frames N] [--shelter]   the sea's GPU fields and vertices
//   against
//                    its CPU twin (JSON; exit 1 when they disagree)
//
// `render` fails (exit 1) if any frame produced a validation error or the device was lost (the report's
// deviceLost names the crash dump it left).

#include "CaptureWarmup.h"
#include "RenderedGame.h"

#include "air/core/Assert.h"
#include "air/core/CrashHandler.h"
#include "air/core/Image.h"
#include "air/core/Json.h"
#include "air/core/Log.h"
#include "air/core/Memory.h"
#include "air/core/Profiler.h"
#include "air/core/TaskSystem.h"
#include "air/features/raytracing/ReferenceRenderer.h"
#include "air/gameplay/Tool.h"
#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Diagnostics.h"
#include "air/renderer/Forest.h"
#include "air/renderer/FrameRunner.h"
#include "air/renderer/Ocean.h"
#include "air/renderer/ParticleFiles.h"
#include "air/renderer/PlantCards.h"
#include "air/renderer/PlantLod.h"
#include "air/renderer/PlantModel.h"
#include "air/renderer/ProfileReport.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/Scene.h"
#include "air/renderer/SceneFiles.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/Transfer.h"
#include "air/renderer/Vdb.h"
#include "air/renderer/World.h"
#include "air/renderer/shader/UpscaleShared.h"
#include "air/rhi/RHIDevice.h"
#include "air/scenes/PropWorld.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>

#include <shellapi.h> // CommandLineToArgvW
#endif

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
        "                [--capture-frame N]   (first sampling frame after streaming; default 0)\n"
        "                [--dump-graph out.dot] [--dump-commands] [--report out.json] [--profile]\n"
        "                [--no-validation] [--no-async-compute] [--no-transient-pool] [--no-aliasing]\n"
        "                [--alloc-sites N] [--vram-budget MIB]   (cap the video memory budget)\n"
        "                [--html profile.html]\n"
        "                [--no-tight-alignment]   (D3D12: pack small buffers, the fallback without driver support)\n"
        "                [--no-clustered-geometry]   (D3D12: without DXR clustered geometry)\n"
        "                [--no-opacity-micromaps]   (D3D12: cutouts without opacity micromaps, to compare)\n"
        "                [--gpu-validation]   (D3D12 GPU-based validation, slow)\n"
        "                [--crash-dumps off|on|full]   (D3D12: GPU crash dumps in out/crashes, .dxdmp)\n"
        "                [--scene NAME] [--output image.pfm|image.ppm] [--output-frames N]\n"
        "                [--scripts DIR [--assets DIR] [--alias NAME=DIR]... [--play FILE] [--play-from SECONDS]]\n"
        "                                 (a game made of scripts as the scene: a frame moves it on by --sim-step,\n"
        "                                 with a play's input or none, from SECONDS into the game on)\n"
        "                [--camera-motion RIGHT,UP,FORWARD[,YAW[,PITCH[,FRAMES[,START]]]]]...   (every frame: metres,\n"
        "                                 degrees; FRAMES: only so many, then still; START: still for so many first;\n"
        "                                 repeated: one after another)\n"
        "                [--sun ELEVATION,AZIMUTH] [--aerosols DEPTH]   (physical sky)\n"
        "                [--clouds COVERAGE[,BOTTOM,TOP[,WIND[,HEADING[,TOWERING[,SCALE,EXTINCTION]]]]]]\n"
        "                [--clouds-exact] [--clouds-maritime | --clouds-stratocumulus]\n"
        "                                 (cloud layer; 0: none)\n"
        "                [--cirrus COVERAGE[,ALTITUDE[,DEPTH]]]   (high cirrus over the layer; 0: none)\n"
        "                [--camera EX,EY,EZ,TX,TY,TZ[,FOV]] [--ev EV100]   (eye, target, degrees)\n"
        "                [--volume FILE.vdb|plume|none[,EXTINCTION[,ALBEDO[,ANISOTROPY]]]]\n"
        "                [--volume-grid NAME] [--volume-at X,Y,Z[,SIZE]]...   (smoke or clouds of voxels)\n"
        "                [--fog DENSITY[,HEIGHT[,FALLOFF[,ALBEDO[,ANISOTROPY[,NOISE]]]]]|off]   (height fog)\n"
        "                [--fog-volume X,Y,Z,SX,SY,SZ[,DENSITY[,EDGE[,SHAPE[,YAW]]]]]...   (fog banks)\n"
        "                [--fluid X,Y,Z,SX,SY,SZ[,RESOLUTION[,INITIAL]]]...   (a gas volume)\n"
        "                [--fluid-source X,Y,Z[,RADIUS[,RATE[,HEAT[,VX,VY,VZ]]]]]...\n"
        "                [--model FILE[,X,Y,Z[,HEIGHT[,YAW]]]]...   (glTF, FBX, OBJ)\n"
        "                [--anim-clip NAME] [--anim-time SECONDS]   (initial glTF pose)\n"
        "                [--anim-step SECONDS[,FRAMES]]             (advance after frame 0, then hold)\n"
        "                [--anim-rebuild all|refit]                 (force a skinned BLAS policy)\n"
        "                [--figures N]                              (1..50 in skinned or skinned_sample)\n"
        "                [--features raytracing,motion_vectors]     (guide in pixels, use .pfm)\n"
        "                [--cluster-meshes [--cluster-cache FILE]]   (the scene's meshes as clustered meshes)\n"
        "                [--wind SPEED[,HEADING[,GUSTINESS[,TURBULENCE]]]]   (m/s at 2 m; degrees from +x to +z)\n"
        "                [--leaves X,Y,Z,RADIUS,COUNT[,SEED]]...   (dry leaves dropped onto the scene) [--walker]\n"
        "                [--particles FILE[@X,Y,Z[,YAW[,SCALE]]]]...   (particle effects, JSON; render only)\n"
        "                [--balls N] [--throw X,Y,Z,VX,VY,VZ[,RADIUS[,FRAME]]]... [--sim-step SECONDS]\n"
        "                [--walker-path X0,Y0,Z0,X1,Y1,Z1[,SPEED[,FRAME]]]   (the walker's eyes; m/s, 1.4)\n"
        "                [--figure-path X,Z[,SPEED[,FRAME]]]   (the first figure walks there over the ground; m/s, 1)\n"
        "                [--leaf-dump FILE.csv]   (every leaf's state after the last frame)\n"
        "                [--sea LEVEL[,FETCH_KM[,CHOPPINESS[,DEPTH]]]|off] [--swell HEIGHT,PERIOD[,HEADING[,SPREAD]]]\n"
        "                                 (a sea at LEVEL metres, its waves from --wind; render only)\n"
        "                [--lod-error PIXELS[,SHADOW_PIXELS[,OFFSCREEN_SCALE[,MOTION]]]]\n"
        "                [--cluster-memory GEOMETRY_MIB[,CLAS_MIB]] [--stream-frames N]\n"
        "                [--stream-min-frames N]   (minimum warm-up frames; default 4, capped by --stream-frames)\n"
        "                [--detail-error METRES]   (clustered geometry where leaves rest; 0: off)\n"
        "                [--partitioned-tlas]   (clustered geometry: a TLAS changed in place; traces slower)\n"
        "                [--tlas-refits N]   (a TLAS the GPU builds: N refits in a row at most, 32; 0: built anew)\n"
        "                [--no-direct-storage]   (clustered geometry: tasks read the cache file, CPU decompression)\n"
        "                [--shared-levels N[,TRIANGLES[,PER_INSTANCE]]]   (levels of detail a mesh's instances share)\n"
        "                [--world-size KM] [--world-fixed]   (prop_world's size; the cells near the camera, fixed)\n"
        "                [--world-hlod on|off] [--world-drop PIXELS]   (prop_world's HLODs, off; instances smaller\n"
        "                                 than PIXELS to twice that out of the TLAS, 1; 0: none)\n"
        "                [--world-offset X,Y,Z] [--origin-reach METRES]   (the scene's place in the world; the render\n"
        "                                 origin follows the camera beyond METRES, 1024; 0: at the world's zero)\n"
        "                [--terrain-memory NODES[,PAGES_MIB]]   (a terrain's resident clusters and height pages)\n"
        "                [--terrain-detail LEVELS|off]   (levels below a terrain's samples where bodies press it)\n"
        "                [--sea-time SECONDS]   (the sea's time at the first frame)\n"
        "  aircli reference --output image.pfm [--scene NAME] [--width W] [--height H] [--spp N]\n"
        "                [--bounces N] [--furnace] [--no-nee] [--light-tree-bounces N]\n"
        "                [--sun ELEVATION,AZIMUTH] [--aerosols DEPTH]\n"
        "                [--clouds COVERAGE[,BOTTOM,TOP[,WIND[,HEADING[,TOWERING[,SCALE,EXTINCTION]]]]]]\n"
        "                [--clouds-exact] [--clouds-maritime | --clouds-stratocumulus]\n"
        "                [--cloud-events N]\n"
        "                [--subsurface-model 1|2]   (random walk, Burley's profile)\n"
        "                [--regularize SHARE]   (path regularization, as raytracing.regularizeShare)\n"
        "                [--water-shadows 0|1]   (lights seen from under water: 1 in straight lines, 0 blocked)\n"
        "                [--air-shadows 0|1]   (the air's light only where the air is lit, as raytracing.airShadows)\n"
        "                [--cirrus COVERAGE[,ALTITUDE[,DEPTH]]]\n"
        "                [--camera EX,EY,EZ,TX,TY,TZ[,FOV]] [--ev EV100]\n"
        "                [--volume ...] [--volume-grid NAME] [--volume-at ...] [--volume-events N]\n"
        "                [--model FILE[,X,Y,Z[,HEIGHT[,YAW]]]]...   (glTF, FBX, OBJ)\n"
        "                [--anim-clip NAME] [--anim-time SECONDS]   (fixed glTF pose)\n"
        "                [--figures N]                              (1..50 in skinned or skinned_sample)\n"
        "                [--volume-march [--frames N] [--probe-frames N] [--volume-step S]\n"
        "                [--volume-shadow-size N] [--volume-lights N]]\n"
        "  aircli features | scenes\n"
        "  aircli vdb FILE.vdb [--read GRID] [--max-resolution N]\n"
        "  aircli plant FILE.xml [--lods]\n"
        "  aircli clusters FILE.gltf [--cache FILE] [--budget MTRIANGLES] [--leaf-cards] [--meshes] [--only M,..]\n"
        "                  [--levels M,..]   (cluster LOD, JSON)\n"
        "  aircli compare REF TEST [--diff out.ppm] [--max-rmse X] [--threshold T] [--max-differing F]\n"
        "  aircli flicker IMAGE.ppm [--threshold LEVELS] [--min-spot PIXELS] [--ignore-bottom ROWS] [--map out.ppm]\n"
        "                 [--top N]   (the spots that flicker in the frames of render --output-frames N, JSON)\n"
        "  aircli triangle-sizes IMAGE.pfm   (a debugView=20 image's visible triangles, JSON)\n"
        "  aircli ocean-check [--backend d3d12] [--shaders DIR] [--frames N] [--shelter]\n"
        "  aircli tasks-bench [--workers N] [--foreground N] [--runs N]   (task system overheads, JSON)\n",
        stderr);
    std::fwrite(gameplay::kToolUsage.data(), 1, gameplay::kToolUsage.size(), stderr);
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
    std::vector<std::string> utf8; // the same in UTF-8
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
    // The same in UTF-8, for names of files the system's code page may not have.
    std::string_view NextUtf8()
    {
        const size_t at = index;
        return Next().empty() ? std::string_view() : std::string_view(utf8[at]);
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
// A world's streaming (renderer::WorldStats): its cells and instances, this frame's changes.
json::Value WorldJson(const renderer::WorldStats& s)
{
    json::Value w = json::Value::MakeObject();
    w["cellsLoaded"] = u64(s.cellsLoaded);
    w["cellsPending"] = u64(s.cellsPending);
    w["cellsMaking"] = u64(s.cellsMaking);
    w["instances"] = u64(s.instances);
    w["instanceCapacity"] = u64(s.instanceCapacity);
    w["instancesAdded"] = u64(s.instancesAdded);
    w["instancesRemoved"] = u64(s.instancesRemoved);
    w["hlods"] = u64(s.hlods);
    w["instancesHidden"] = u64(s.instancesHidden);
    w["instancesDropped"] = u64(s.instancesDropped);
    w["instancesTraced"] = u64(s.instancesTraced);
    w["cellsStarted"] = u64(s.cellsStarted);
    w["cellsDropped"] = u64(s.cellsDropped);
    w["totalCellsMade"] = s.totalCellsMade;
    w["totalCellsDropped"] = s.totalCellsDropped;
    w["poolFull"] = s.poolFull;
    w["cpuMs"] = s.cpuMilliseconds;
    return w;
}

json::Value FiguresJson(const renderer::FigureStats& s, float seconds)
{
    json::Value f = json::Value::MakeObject();
    f["time"] = double(seconds); // requested time of the first figure, before wrapping the clip
    f["figures"] = u64(s.figures);
    f["visible"] = u64(s.visible);
    f["joints"] = u64(s.joints);
    f["posed"] = u64(s.posed);
    f["skinnedVertices"] = u64(s.skinnedVertices);
    f["refits"] = u64(s.refits);
    f["rebuilds"] = u64(s.rebuilds);
    f["refitTriangles"] = u64(s.refitTriangles);
    f["rebuildTriangles"] = u64(s.rebuildTriangles);
    f["levelSwitches"] = u64(s.levelSwitches);
    f["levels"] = json::Value::MakeArray();
    for (u32 count : s.levels)
    {
        f["levels"].Push(u64(count));
    }
    f["rates"] = json::Value::MakeArray();
    for (u32 count : s.rates)
    {
        f["rates"].Push(u64(count));
    }
    f["cpuMs"] = s.cpuMs;
    f["vertexBytes"] = s.vertexBytes;
    f["blasBytes"] = s.blasBytes;
    f["sharedBytes"] = s.sharedBytes;
    return f;
}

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
    for (const std::string& name : scenes::SceneNames())
    {
        if (const std::optional<renderer::SceneDesc> builtin = scenes::MakeBuiltinScene(name))
        {
            out.Push(DescribeScene(name, *builtin));
            continue;
        }
        // A file scene (SceneFiles.h): loaded when its assets are there (seconds), else what is missing.
        std::string problem;
        const std::optional<renderer::SceneDesc> found = scenes::MakeFileScene(name, &problem);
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

// One skin, clip and rest mesh set shared by the whole crowd, from the pinned validation asset
// (tools/air.py fetch-scenes skinned). `skinned` and `skinned_sample` name the same scene.
std::optional<renderer::SceneDesc> MakeSkinnedScene(const std::string& name, u32 count, std::string* error)
{
    const auto model = renderer::SceneAssetsDirectory() / "skinned/Models/CesiumMan/glTF-Binary/CesiumMan.glb";
    if (!std::filesystem::is_regular_file(model))
    {
        *error = std::format("{} missing. Run python tools/air.py fetch-scenes skinned", model.string());
        return std::nullopt;
    }
    AIR_LOG(Info, "aircli", "{}: {} figures from {}", name, count, model.string());
    renderer::SceneDesc scene;
    scene.name = name;
    scene.sky = {.physical = true, .sunElevation = 36.0f, .sunAzimuth = -42.0f};
    scene.camera.ev100 = 14.0f;
    scene.textureSets.push_back(renderer::MakePavingTextures(512));
    scene.materials.push_back({.name = "Paving", .baseColor = {1, 1, 1}, .roughness = 1, .textures = 0, .uvScale = 64});
    scene.meshes.push_back(
        renderer::MakeQuad("Ground", {-64, 0, 64}, {64, 0, 64}, {64, 0, -64}, {-64, 0, -64}, {0, 1, 0}));
    scene.instances.push_back({.name = "Ground"});
    const auto imported = renderer::ImportModel(scene, model, {}, error);
    if (!imported)
    {
        return std::nullopt;
    }
    if (scene.figures.size() != 1 || scene.figures.front().InstanceCount() != imported->instanceCount ||
        scene.figures.front().levels.size() != 1 || scene.clips.empty())
    {
        *error = std::format("{}: expected one animated figure with one level", model.string());
        return std::nullopt;
    }
    scene.figures.reserve(count);
    renderer::Figure& prototype = scene.figures.front();
    const u32 columns = std::min(count, u32(std::ceil(std::sqrt(1.5f * float(count)))));
    const u32 rows = (count + columns - 1) / columns;
    const float distance = count == 1 ? 4.0f : 1.9f * float(columns) + 0.85f * float(rows);
    const float yaw = count == 1 ? 0.65f : 0.0f;
    const float lift = count == 1 ? 0.38f : 0.38f * distance;
    scene.camera.position = {distance * std::sin(yaw), 0.92f + lift, distance * std::cos(yaw)};
    scene.camera.yaw = yaw;
    scene.camera.pitch = -std::atan2(lift, distance);
    scene.instances.reserve(scene.instances.size() + (count - 1) * imported->instanceCount);
    for (u32 i = 0; i < count; ++i)
    {
        if (i != 0)
        {
            scene.figures.push_back(prototype);
            scene.figures.back().levels.front().firstInstance = u32(scene.instances.size());
            for (u32 j = 0; j < imported->instanceCount; ++j)
            {
                scene.instances.push_back(scene.instances[imported->firstInstance + j]);
            }
            scene.moverCount += imported->instanceCount;
        }
        const u32 column = i % columns, row = i / columns;
        const float x = 1.25f * (float(column) - 0.5f * float(columns - 1));
        const float z = 2.10f * (0.5f * float(rows - 1) - float(row));
        for (u32 j = 0; j < imported->instanceCount; ++j)
        {
            renderer::SetTransform(scene.instances[scene.figures.back().FirstInstance() + j], {x, 0, z});
        }
    }
    return scene;
}

template <typename T> bool ParseNonNegative(std::string_view value, T& out)
{
    if (value.empty())
    {
        return false;
    }
    const char* begin = value.data();
    const char* end = begin + value.size();
    const auto parsed = std::from_chars(begin, end, out);
    return parsed.ec == std::errc{} && parsed.ptr == end && std::isfinite(out) && double(out) >= 0;
}

// Changes to a built-in scene:
//   --sun ELEVATION,AZIMUTH (degrees) and --aerosols DEPTH give it the physical sky (Sky.h);
//   --clouds COVERAGE[,BOTTOM,TOP[,WIND[,HEADING[,TOWERING[,SCALE,EXTINCTION]]]]] adds a layer, 0 removes it.
//   --clouds-maritime and --clouds-stratocumulus select the profile. Extinction is in inverse metres.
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
//   --fog DENSITY[,HEIGHT[,FALLOFF[,ALBEDO[,ANISOTROPY[,NOISE]]]]] gives it a height fog (Fog.h: extinction per metre
//   at HEIGHT metres and below, 0; falling off by e every FALLOFF metres above, 25; its albedo 0.95, phase anisotropy
//   0.6 and patchiness 0 - 1, 0.5), --fog off takes the scene's fog and its gas volumes away; --fog-volume
//   X,Y,Z,SX,SY,SZ[,DENSITY[,EDGE[,SHAPE[,YAW]]]] adds a fog bank centred on the point, SX x SY x SZ metres (DENSITY
//   0.1 per metre, fading in over EDGE metres, 2; SHAPE box or ellipsoid; YAW degrees about +y); --fluid
//   X,Y,Z,SX,SY,SZ[,RESOLUTION[,INITIAL]] adds a gas volume (Particles.h; its bottom centred on the point; RESOLUTION
//   cells along its longest side, 64; INITIAL density in its lowest third, 0.6), which the bodies (--walker, --throw)
//   stir; --fluid-source X,Y,Z[,RADIUS[,RATE[,HEAT[,VX,VY,VZ]]]] gives the last one an emitter that feeds it
//   (metres, density and heat per second, m/s);
//   --model FILE[,X,Y,Z[,HEIGHT[,YAW]]] adds a model file (glTF, FBX, OBJ; SceneFiles.h) standing on the
//   point (the origin), HEIGHT metres tall (its own size: 0), turned YAW degrees about +y; repeated for
//   several; --cluster-meshes (render) makes the scene's mesh instances, the models' among them, clustered meshes
//   (ClusterSceneMeshes: textures, normal maps and cutouts included), kept in --cluster-cache FILE if given.
// Its dynamics (Dynamics.h, docs/architecture.md §8.28; the GPU simulates them, render only):
//   --wind SPEED[,HEADING[,GUSTINESS[,TURBULENCE]]] the wind (m/s at 2 m above the ground, degrees from +x
//   towards +z, Wind.h); --leaves X,Y,Z,RADIUS,COUNT[,SEED] drops COUNT dry leaves from height Y onto what lies
//   below a disc of RADIUS metres around (X, Z), repeated for several; --walker puts walking feet under the
//   camera; --balls N adds balls to throw (render --throw); render --walker-path X0,Y0,Z0,X1,Y1,Z1[,SPEED[,FRAME]]
//   walks them from under the first point to under the second at SPEED m/s of simulated time (1.4), from frame
//   FRAME on (0), whatever the camera does: a still camera watches the feet.
//   --figure-path X,Z[,SPEED[,FRAME]] takes the first animated figure (--model FILE,X,Y,Z,HEIGHT,YAW) from where it
//   stands to (X, Z) in the same way, on a terrain over its ground: its legs part the grass (--anim-step moves them).
// A sea (OceanSettings.h, docs/architecture.md §8.36; the GPU makes it, render only): --sea LEVEL[,FETCH_KM[,CHOPPINESS
// [,DEPTH]]] gives the scene a sea at LEVEL metres (or sets the scene's), its waves raised by the scene's wind (--wind)
// over FETCH_KM kilometres of open water (100), CHOPPINESS (1) sharpening their crests, DEPTH metres deep (0: deep
// water), --sea off takes the scene's sea away (to compare); --swell HEIGHT,PERIOD[,HEADING[,SPREAD]] adds a swell
// (significant height in metres, peak period in seconds, where it travels to in degrees from +x towards +z, its
// spreading exponent).
// Particle effects (ParticleFiles.h, docs/playbooks/particles.md): --particles FILE[@X,Y,Z[,YAW[,SCALE]]], any number
// of times, adds a file's effect at X,Y,Z (the scene's origin), turned by YAW degrees about +y and SCALE times the
// size. A world of cells (World.h, docs/architecture.md §8.29): --world-size KM makes prop_world KM x KM kilometres;
// --world-fixed makes the cells within reach of the camera fixed clustered instances (the world without streaming).
// --world-hlod on makes it with its cells' HLODs (PropWorldOptions::hlod, off), --world-drop PIXELS sets the size under
// which its instances leave the TLAS (WorldDesc::dropPixels; 0: never).
// --world-offset X,Y,Z puts the scene that far from the world's zero (SceneDesc::origin): the GPU sees it relative to
// the render origin near the camera (or, with --origin-reach 0, relative to the world's zero).
struct SceneOptions
{
    std::optional<std::pair<float, float>> sun;
    std::optional<float> aerosols;
    std::vector<std::string> clouds;
    bool cloudsExact = false;
    std::optional<renderer::CloudProfile> cloudProfile;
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
    std::optional<float> animationTime;
    std::optional<std::string> animationClip;
    std::optional<float> animationStep;
    u32 animationFrames = ~0u;
    std::optional<u32> figureCount;
    bool clusterMeshes = false;
    std::string clusterCache;
    std::vector<std::string> wind;
    std::vector<std::string> sea;
    std::vector<std::string> swell;
    std::vector<std::vector<std::string>> leaves;
    std::vector<std::string> fog;
    std::vector<std::vector<std::string>> fogVolumes;
    std::vector<std::vector<std::string>> fluids;
    std::vector<std::vector<std::vector<std::string>>> fluidSources; // per --fluid
    std::vector<renderer::ParticleSpec> particles;
    u32 balls = 0;
    bool walker = false;
    std::optional<float> worldSize;
    bool worldFixed = false;
    std::optional<bool> worldHlod;
    std::optional<float> worldDrop;
    std::optional<renderer::WorldPosition> worldOffset;

    // True when `arg` was one of these options.
    bool Parse(std::string_view arg, Args& args)
    {
        if (arg == "--anim-time")
        {
            args.error |= !ParseNonNegative(args.Next(), animationTime.emplace());
            return true;
        }
        if (arg == "--figures")
        {
            args.error |=
                !ParseNonNegative(args.Next(), figureCount.emplace()) || *figureCount < 1 || *figureCount > 50;
            return true;
        }
        if (arg == "--anim-clip")
        {
            animationClip = std::string(args.Next());
            args.error = args.error || animationClip->empty();
            return true;
        }
        if (arg == "--world-offset")
        {
            const std::vector<std::string> v = Split(args.Next(), ',');
            if (v.size() == 3)
            {
                worldOffset = renderer::WorldPosition{std::stod(v[0]), std::stod(v[1]), std::stod(v[2])};
            }
            else
            {
                args.error = true;
            }
            return true;
        }
        if (arg == "--world-size")
        {
            worldSize = std::stof(std::string(args.Next()));
            return true;
        }
        if (arg == "--world-fixed")
        {
            worldFixed = true;
            return true;
        }
        if (arg == "--world-hlod")
        {
            const std::string_view v = args.Next();
            worldHlod = v != "off" && v != "0";
            args.error = args.error || (v != "on" && v != "off" && v != "1" && v != "0");
            return true;
        }
        if (arg == "--world-drop")
        {
            worldDrop = std::stof(std::string(args.Next()));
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
            float scale = 0.0f;
            float extinction = 0.0f;
            if (clouds.size() > 6 && (clouds.size() != 8 || !ParseNonNegative(clouds[6], scale) || scale == 0.0f ||
                                      !ParseNonNegative(clouds[7], extinction)))
            {
                AIR_LOG(Error, "aircli", "--clouds expects a positive scale and a non-negative extinction together");
                return false;
            }
            return true;
        }
        if (arg == "--clouds-maritime" || arg == "--clouds-stratocumulus")
        {
            cloudProfile =
                arg == "--clouds-maritime" ? renderer::CloudProfile::Maritime : renderer::CloudProfile::Stratocumulus;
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
        if (arg == "--cluster-meshes")
        {
            clusterMeshes = true;
            return true;
        }
        if (arg == "--cluster-cache")
        {
            clusterCache = std::string(args.Next());
            return true;
        }
        if (arg == "--wind")
        {
            wind = Split(args.Next(), ',');
            return true;
        }
        if (arg == "--particles")
        {
            if (const std::optional<renderer::ParticleSpec> spec = renderer::ParseParticleSpec(args.NextUtf8()))
            {
                particles.push_back(*spec);
            }
            else
            {
                AIR_LOG(Error, "aircli", "--particles expects FILE[@X,Y,Z[,YAW[,SCALE]]] with a scale above 0");
                args.error = true;
            }
            return true;
        }
        if (arg == "--leaves")
        {
            leaves.push_back(Split(args.Next(), ','));
            return true;
        }
        if (arg == "--sea")
        {
            sea = Split(args.Next(), ',');
            return true;
        }
        if (arg == "--fog")
        {
            fog = Split(args.Next(), ',');
            return true;
        }
        if (arg == "--fog-volume")
        {
            fogVolumes.push_back(Split(args.Next(), ','));
            return true;
        }
        if (arg == "--fluid")
        {
            fluids.push_back(Split(args.Next(), ','));
            fluidSources.emplace_back();
            return true;
        }
        if (arg == "--fluid-source")
        {
            if (fluidSources.empty())
            {
                args.error = true; // a source for no fluid
                return true;
            }
            fluidSources.back().push_back(Split(args.Next(), ','));
            return true;
        }
        if (arg == "--swell")
        {
            swell = Split(args.Next(), ',');
            return true;
        }
        if (arg == "--balls")
        {
            balls = u32(std::stoul(std::string(args.Next())));
            return true;
        }
        if (arg == "--walker")
        {
            walker = true;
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

    // The scene by name (--world-size, --world-hlod, --world-drop: prop_world so made; --world-fixed: without the
    // HLODs, which only streamed cells show).
    std::optional<renderer::SceneDesc> MakeScene(const std::string& name, std::string* error,
                                                 bool reference = false) const
    {
        const bool skinned = name == "skinned" || name == "skinned_sample";
        if (figureCount && !skinned)
        {
            *error = "--figures requires --scene skinned or skinned_sample";
            return std::nullopt;
        }
        const bool fixedPropWorld = worldFixed && name == "prop_world";
        if (reference || (!worldSize && !worldHlod && !worldDrop && !fixedPropWorld))
        {
            return skinned ? MakeSkinnedScene(name, figureCount.value_or(1), error) : scenes::MakeScene(name, error);
        }
        if (name != "prop_world")
        {
            *error = "--world-size, --world-hlod, --world-drop: only prop_world is made with options";
            return std::nullopt;
        }
        scenes::PropWorldOptions options;
        options.sizeKm = worldSize.value_or(options.sizeKm);
        options.hlod = worldHlod.value_or(options.hlod) && !fixedPropWorld;
        options.dropPixels = worldDrop.value_or(options.dropPixels);
        return scenes::MakePropWorld(options);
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
        if (scene.figures.empty() && (animationTime || animationClip || animationStep))
        {
            AIR_LOG(Error, "aircli", "animation options require a skinned glTF model");
            return false;
        }
        for (u32 index = 0; index < scene.figures.size(); ++index)
        {
            renderer::Figure& f = scene.figures[index];
            if (animationClip)
            {
                f.clip = renderer::FindClip(scene, *animationClip, f.skeleton);
                if (f.clip == renderer::kNoClip)
                {
                    AIR_LOG(Error, "aircli", "figure '{}' has no clip '{}'", f.name, *animationClip);
                    return false;
                }
            }
            if (animationTime)
            {
                f.time = *animationTime;
                f.loop = false; // allow sampling the last key
            }
            // Stagger copies after choosing the clip. The first figure stays at the exact requested time.
            if (index > 0 && index < figureCount.value_or(1) && f.clip != renderer::kNoClip)
            {
                f.time += scene.clips[f.clip].duration * (float(index) / float(figureCount.value_or(1)));
                f.loop = true;
            }
            if (animationStep.value_or(0) > 0)
            {
                if (f.clip == renderer::kNoClip)
                {
                    AIR_LOG(Error, "aircli", "--anim-step: figure '{}' has no clip", f.name);
                    return false;
                }
                f.loop = true;
            }
        }
        if (!scene.figures.empty())
        {
            if (const std::string problem = renderer::Validate(scene); !problem.empty())
            {
                AIR_LOG(Error, "aircli", "invalid animated scene: {}", problem);
                return false;
            }
        }
        return true;
    }

    // --cluster-meshes: the scene's mesh instances become clustered meshes. False (logged) when they cannot.
    bool ClusterMeshes(renderer::SceneDesc& scene) const
    {
        if (!clusterMeshes)
        {
            return true;
        }
        if (animationStep.value_or(0) > 0)
        {
            AIR_LOG(Error, "aircli", "--cluster-meshes requires a fixed pose, omit --anim-step");
            return false;
        }
        renderer::PoseFigures(scene); // clusters use the same fixed snapshot as reference
        renderer::ClusterMeshOptions options;
        options.cache = clusterCache;
        std::string problem;
        if (!renderer::ClusterSceneMeshes(scene, options, &problem))
        {
            AIR_LOG(Error, "aircli", "--cluster-meshes: {}", problem);
            return false;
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
            if (clouds.size() >= 6)
            {
                scene.clouds.towering = std::stof(clouds[5]);
            }
            if (clouds.size() >= 8)
            {
                scene.clouds.scale = std::stof(clouds[6]);
                scene.clouds.extinction = std::stof(clouds[7]);
            }
            // Clouds in a uniform environment would have no sun to light them.
            scene.sky.physical = scene.sky.physical || scene.clouds.enabled;
        }
        scene.clouds.exactPhase = scene.clouds.exactPhase || cloudsExact;
        if (cloudProfile)
        {
            scene.clouds.profile = *cloudProfile;
        }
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
        ApplyFog(scene);
        if (worldFixed)
        {
            const hlsl::float3 eye = scene.camera.position;
            renderer::FlattenWorld(scene, {eye.x, eye.y, eye.z});
        }
        if (worldOffset)
        {
            scene.origin = *worldOffset;
        }
    }

    // --fog, --fog-volume (Fog.h), --fluid, --fluid-source (Particles.h: a gas volume, emitters that feed it).
    void ApplyFog(renderer::SceneDesc& scene) const
    {
        const auto f = [](const std::vector<std::string>& v, size_t i, float otherwise)
        { return v.size() > i ? std::stof(v[i]) : otherwise; };
        renderer::Fog& fogDesc = scene.fog;
        if (!fog.empty() && fog[0] == "off")
        {
            fogDesc = {};
            for (renderer::ParticleGas& gas : scene.particles.gases)
            {
                gas.enabled = false;
            }
        }
        else if (!fog.empty())
        {
            renderer::FogLayer& l = fogDesc.layer;
            l.enabled = true;
            l.density = f(fog, 0, l.density);
            l.height = f(fog, 1, l.height);
            l.falloff = f(fog, 2, l.falloff);
            l.albedo = f(fog, 3, l.albedo);
            l.anisotropy = f(fog, 4, l.anisotropy);
            l.noise = f(fog, 5, l.noise);
        }
        for (const std::vector<std::string>& v : fogVolumes)
        {
            if (v.size() < 6)
            {
                AIR_LOG(Error, "aircli", "--fog-volume expects X,Y,Z,SX,SY,SZ[,DENSITY[,EDGE[,SHAPE[,YAW]]]]");
                continue;
            }
            renderer::FogVolume volume;
            volume.position = {f(v, 0, 0.0f), f(v, 1, 0.0f), f(v, 2, 0.0f)};
            volume.size = {f(v, 3, 1.0f), f(v, 4, 1.0f), f(v, 5, 1.0f)};
            volume.density = f(v, 6, volume.density);
            volume.edge = f(v, 7, volume.edge);
            volume.shape =
                v.size() > 8 && v[8] == "ellipsoid" ? renderer::FogShape::Ellipsoid : renderer::FogShape::Box;
            volume.yaw = f(v, 9, 0.0f);
            fogDesc.volumes.push_back(volume);
        }
        for (size_t i = 0; i < fluids.size(); ++i)
        {
            const std::vector<std::string>& v = fluids[i];
            if (v.size() < 6)
            {
                AIR_LOG(Error, "aircli", "--fluid expects X,Y,Z,SX,SY,SZ[,RESOLUTION[,INITIAL]]");
                continue;
            }
            renderer::ParticleGas gas;
            gas.name = std::format("Fluid {}", i);
            gas.position = {f(v, 0, 0.0f), f(v, 1, 0.0f), f(v, 2, 0.0f)};
            gas.size = {f(v, 3, 1.0f), f(v, 4, 1.0f), f(v, 5, 1.0f)};
            gas.resolution = v.size() > 6 ? u32(std::stoul(v[6])) : gas.resolution;
            gas.initialDensity = f(v, 7, 0.6f);
            const u32 index = u32(scene.particles.gases.size());
            scene.particles.gases.push_back(gas);
            for (const std::vector<std::string>& src : fluidSources[i])
            {
                if (src.size() < 3)
                {
                    AIR_LOG(Error, "aircli", "--fluid-source expects X,Y,Z[,RADIUS[,RATE[,HEAT[,VX,VY,VZ]]]]");
                    continue;
                }
                scene.particles.emitters.push_back(renderer::MakeGasSource(
                    gas, index, {f(src, 0, 0.0f), f(src, 1, 0.0f), f(src, 2, 0.0f)}, f(src, 3, 0.5f), f(src, 4, 1.0f),
                    f(src, 5, 1.0f), {f(src, 6, 0.0f), f(src, 7, 0.0f), f(src, 8, 0.0f)}));
            }
        }
    }

    // --particles: false (logged) when a file's effect cannot be added.
    bool AddParticles(renderer::SceneDesc& scene) const
    {
        for (const renderer::ParticleSpec& spec : particles)
        {
            std::string problem = spec.file + ": this is no file's name";
            const std::optional<std::filesystem::path> file = renderer::PathFromUtf8(spec.file);
            if (!file || !renderer::AddParticleFile(scene, *file, spec.pose, &problem))
            {
                AIR_LOG(Error, "aircli", "--particles: {}", problem);
                return false;
            }
        }
        return true;
    }

    bool HasBodies() const { return !leaves.empty() || balls > 0 || walker; }

    // --sea and --swell: false (logged) when they cannot be applied.
    bool ApplySea(renderer::SceneDesc& scene) const
    {
        if (sea.empty() && swell.empty())
        {
            return true;
        }
        if (!sea.empty() && sea[0] == "off")
        {
            scene.sea.enabled = false; // the scene without its sea
            return true;
        }
        if (sea.empty() && !scene.sea.enabled)
        {
            AIR_LOG(Error, "aircli", "--swell: scene '{}' has no sea (add one with --sea LEVEL)", scene.name);
            return false;
        }
        renderer::OceanDesc o = scene.sea;
        if (!sea.empty())
        {
            o.level = std::stof(sea[0]);
            o.waves.fetch = sea.size() > 1 ? std::stof(sea[1]) * 1000.0f : o.waves.fetch;
            o.waves.choppiness = sea.size() > 2 ? std::stof(sea[2]) : o.waves.choppiness;
            o.waves.depth = sea.size() > 3 ? std::stof(sea[3]) : o.waves.depth;
        }
        if (!swell.empty())
        {
            o.waves.swell.height = std::stof(swell[0]);
            o.waves.swell.period = swell.size() > 1 ? std::stof(swell[1]) : o.waves.swell.period;
            o.waves.swell.heading = swell.size() > 2 ? std::stof(swell[2]) : o.waves.swell.heading;
            o.waves.swell.spread = swell.size() > 3 ? std::stof(swell[3]) : o.waves.swell.spread;
        }
        if (const std::string problem = renderer::ValidateOcean(o); !problem.empty())
        {
            AIR_LOG(Error, "aircli", "--sea / --swell: {}", problem);
            return false;
        }
        if (scene.sea.enabled)
        {
            scene.sea = o;
        }
        else
        {
            renderer::AddSea(scene, o);
        }
        return true;
    }

    // --wind: the scene's wind, which also raises its water's ripples (renderer::Material::ripples).
    void ApplyWind(renderer::SceneDesc& scene) const
    {
        renderer::Wind& w = scene.dynamics.wind;
        if (!wind.empty())
        {
            w.speed = std::stof(wind[0]);
            if (wind.size() >= 2)
            {
                w.heading = std::stof(wind[1]);
            }
            if (wind.size() >= 3)
            {
                w.gustiness = std::stof(wind[2]);
            }
            if (wind.size() >= 4)
            {
                w.turbulence = std::stof(wind[3]);
            }
        }
    }

    // The dynamics' options: false (logged) when they cannot be applied.
    bool ApplyDynamics(renderer::SceneDesc& scene) const
    {
        ApplyWind(scene);
        renderer::Dynamics& d = scene.dynamics;
        d.walker = d.walker || walker;
        if (!leaves.empty())
        {
            const renderer::ParticleEmitter* laid = renderer::FindLeaves(scene);
            if (laid && u64(laid->firstInstance) + laid->instanceCount != scene.instances.size())
            {
                AIR_LOG(Error, "aircli", "--leaves: the leaves of scene '{}' are not its last instances", scene.name);
                return false;
            }
            const renderer::LeafKinds kinds = renderer::AddLeafKinds(scene);
            for (const std::vector<std::string>& spec : leaves)
            {
                if (spec.size() < 5)
                {
                    AIR_LOG(Error, "aircli", "--leaves expects X,Y,Z,RADIUS,COUNT[,SEED]");
                    return false;
                }
                renderer::ScatterLeaves(scene, kinds, {std::stof(spec[0]), std::stof(spec[1]), std::stof(spec[2])},
                                        std::stof(spec[3]), u32(std::stoul(spec[4])),
                                        spec.size() >= 6 ? u32(std::stoul(spec[5])) : 1u);
            }
        }
        if (balls > 0)
        {
            renderer::AddBalls(scene, balls);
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
            settings.cloudEvents = u32(std::stoul(std::string(args.Next()))); // as raytracing.cloudEvents
        }
        else if (arg == "--volume-events")
        {
            settings.volumeEvents = u32(std::stoul(std::string(args.Next()))); // as raytracing.volumeEvents
        }
        else if (arg == "--subsurface-model")
        {
            settings.subsurfaceModel = u32(std::stoul(std::string(args.Next()))); // as raytracing.subsurfaceModel
            args.error |= settings.subsurfaceModel < 1 || settings.subsurfaceModel > 2;
        }
        else if (arg == "--regularize")
        {
            settings.regularization = std::stof(std::string(args.Next())); // as raytracing.regularizeShare
        }
        else if (arg == "--light-tree-bounces")
        {
            settings.lightTreeBounces = u32(std::stoul(std::string(args.Next()))); // as raytracing.lightTreeBounces
        }
        else if (arg == "--water-shadows")
        {
            settings.waterShadows = std::stoul(std::string(args.Next())) != 0; // as raytracing.waterShadows
        }
        else if (arg == "--air-shadows")
        {
            settings.airShadows = std::stoul(std::string(args.Next())) != 0; // as raytracing.airShadows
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
            march.march.step = std::stof(std::string(args.Next())); // as raytracing.volumeStep
        }
        else if (arg == "--volume-shadow-size")
        {
            march.march.shadowSize = u32(std::stoul(std::string(args.Next()))); // as raytracing.volumeShadowSize
        }
        else if (arg == "--volume-lights")
        {
            march.march.lights = u32(std::stoul(std::string(args.Next()))); // as raytracing.volumeLights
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
    if (args.error || outputPath.empty())
    {
        return Usage();
    }
    std::string sceneError;
    std::optional<renderer::SceneDesc> scene = sceneOptions.MakeScene(sceneName, &sceneError, true);
    if (!scene && !sceneError.empty())
    {
        AIR_LOG(Error, "aircli", "{}", sceneError);
        return kExitUsage;
    }
    if (!scene)
    {
        return Usage();
    }
    if (scene->terrain)
    {
        // Its clusters are made on the GPU (docs/architecture.md §8.30): the reference renders a plain mesh of it.
        AIR_LOG(
            Error, "aircli",
            "reference: scene '{}' has a terrain, which only the GPU draws (render terrain_patch_mesh, a plain mesh "
            "of terrain_patch's samples)",
            sceneName);
        return kExitUsage;
    }
    if (!sceneOptions.AddModels(*scene))
    {
        return kExitUsage;
    }
    renderer::PoseFigures(*scene); // reference bakes the same clip and time as the GPU's initial pose
    sceneOptions.Apply(*scene);
    if (sceneOptions.clusterMeshes)
    {
        AIR_LOG(Warning, "aircli", "reference: --cluster-meshes is left out (it reads no clustered meshes)");
    }
    // The wind raises the ripples, which the reference draws as the GPU does when it accumulates; the bodies it moves
    // are the GPU's alone.
    sceneOptions.ApplyWind(*scene);
    if (sceneOptions.HasBodies())
    {
        AIR_LOG(Warning, "aircli",
                "reference: --leaves, --balls and --walker are left out (only the GPU simulates them)");
    }
    if (!sceneOptions.particles.empty())
    {
        AIR_LOG(Warning, "aircli", "reference: --particles are left out (only the GPU simulates them)");
    }
    const bool seaOff = !sceneOptions.sea.empty() && sceneOptions.sea[0] == "off";
    if (!seaOff && (scene->sea.enabled || !sceneOptions.sea.empty()))
    {
        // Its surface is made on the GPU every frame (docs/architecture.md §8.36).
        AIR_LOG(Error, "aircli", "reference: scene '{}' has a sea, which only the GPU draws", sceneName);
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
// The regions of one chromaticity of a raytracing.debugView=20 image (ChromaticityRegions: a hash colour per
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
// The terrain's streaming and cut (docs/architecture.md §8.30): `frame` the counts of one frame, else the pools.
json::Value TerrainJson(const renderer::TerrainStats& s, bool frame)
{
    json::Value t = json::Value::MakeObject();
    t["nodes"] = u64(s.nodes);
    t["triangles"] = s.triangles;
    t["lodScale"] = double(s.lodScale);
    t["neededFill"] = double(s.neededFill);
    t["made"] = u64(s.madeThisFrame);
    t["restitched"] = u64(s.restitched);
    t["left"] = u64(s.leftThisFrame);
    t["resting"] = u64(s.restingSlots);
    t["built"] = s.built;
    t["pagesUploaded"] = u64(s.pagesUploaded);
    t["pagesEvicted"] = u64(s.pagesEvicted);
    t["pagesWanted"] = u64(s.pagesWanted);
    t["bakedTiles"] = u64(s.bakedTiles);
    t["pendingTiles"] = u64(s.pendingTiles);
    if (s.detailLevels > 0)
    {
        json::Value d = json::Value::MakeObject();
        d["detailNodes"] = u64(s.detailNodes);
        d["pressedTiles"] = u64(s.deformTiles);
        d["clearedTiles"] = u64(s.clearedTiles);
        d["remade"] = u64(s.remade);
        d["deformedCells"] = u64(s.deformedCells);
        d["deepest"] = double(s.deepest);
        if (!frame)
        {
            d["detailLevels"] = u64(s.detailLevels);
        }
        t["deformation"] = std::move(d);
    }
    t["cpuMs"] = s.cpuMs;
    if (!frame)
    {
        json::Value levels = json::Value::MakeArray();
        for (u32 count : s.levels)
        {
            levels.Push(u64(count));
        }
        t["levels"] = std::move(levels);
        t["visited"] = u64(s.visited);
        t["forced"] = u64(s.forced);
        t["slotFill"] = double(s.slotFill);
        t["residentPages"] = u64(s.residentPages);
        t["pageCapacity"] = u64(s.pageCapacity);
        t["pagePoolBytes"] = s.pagePoolBytes;
        t["vertexPoolBytes"] = s.vertexPoolBytes;
        t["clasPoolBytes"] = s.clasPoolBytes;
        t["blasBytes"] = s.blasBytes;
        t["virtualTextureBytes"] = s.vtBytes;
        t["deformationBytes"] = s.deformationBytes;
    }
    return t;
}

// The particles, as counted in the last frame read back (a few frames late): how many live, per emitter, what those
// with meshes do, and the scene's gases.
json::Value ParticlesJson(const renderer::ParticleStats& s)
{
    json::Value p = json::Value::MakeObject();
    p["simulated"] = s.simulated;
    p["capacity"] = u64(s.capacity);
    p["births"] = u64(s.births);
    p["stepped"] = u64(s.stepped);
    json::Value alive = json::Value::MakeArray();
    for (const u32 n : s.alive)
    {
        alive.Push(u64(n));
    }
    p["alive"] = std::move(alive);
    if (s.bodiesFrame > 0)
    {
        p["bodiesFrame"] = s.bodiesFrame;
        p["awakeBodies"] = u64(s.awakeBodies);
        p["airborneBodies"] = u64(s.airborneBodies);
        p["movedBodies"] = u64(s.movedBodies);
        p["fastestBody"] = double(s.fastestBody);
    }
    json::Value gases = json::Value::MakeArray();
    for (const renderer::ParticleGasStats& gas : s.gases)
    {
        json::Value g = json::Value::MakeObject();
        g["cells"] = u64(gas.cells);
        g["steps"] = u64(gas.steps);
        g["smoke"] = double(gas.smoke);
        g["heat"] = double(gas.heat);
        gases.Push(std::move(g));
    }
    p["gases"] = std::move(gases);
    return p;
}

// A forest's plants on the GPU (Scene::GetForestStats; docs/architecture.md §8.42).
json::Value ForestJson(const renderer::ForestStats& s)
{
    json::Value f = json::Value::MakeObject();
    f["frame"] = s.frame;
    f["plants"] = u64(s.plants);
    f["nearPlants"] = u64(s.nearPlants);
    f["nearChunks"] = u64(s.nearChunks);
    f["nearWaiting"] = u64(s.nearWaiting);
    f["capacity"] = u64(s.capacity);
    f["live"] = u64(s.live);
    f["fullDetail"] = u64(s.fullDetail);
    f["requests"] = u64(s.requests);
    f["failed"] = u64(s.failed);
    f["overflow"] = u64(s.overflow);
    f["writes"] = u64(s.writes);
    f["posed"] = u64(s.posed);
    f["cells"] = u64(s.cells);
    return f;
}

// A sea's stats (OceanStats); `frame`: one frame's (the counts that change), else the run's last with its sizes.
json::Value OceanJson(const renderer::OceanStats& s, bool frame)
{
    json::Value t = json::Value::MakeObject();
    t["nodes"] = u64(s.nodes);
    t["triangles"] = u64(s.triangles);
    t["made"] = u64(s.madeThisFrame);
    t["entered"] = u64(s.entered);
    t["left"] = u64(s.leftThisFrame);
    t["simulated"] = s.simulated;
    t["built"] = s.built;
    t["anchorMoved"] = s.anchorMoved;
    t["depthBaked"] = u64(s.depthBaked);
    t["lodScale"] = double(s.lodScale);
    t["cpuMs"] = double(s.cpuMs);
    if (!frame)
    {
        json::Value levels = json::Value::MakeArray();
        for (u32 count : s.levels)
        {
            levels.Push(u64(count));
        }
        t["levels"] = std::move(levels);
        t["flatLevel"] = u64(s.flatLevel);
        t["resting"] = u64(s.restingSlots);
        t["visited"] = u64(s.visited);
        t["forced"] = u64(s.forced);
        t["seabed"] = s.seabed;
        t["time"] = s.time;
        t["anchorX"] = s.anchorX;
        t["anchorZ"] = s.anchorZ;
        t["windSpeed"] = double(s.windSpeed);
        t["significantHeight"] = double(s.significantHeight);
        t["vertexPoolBytes"] = s.vertexPoolBytes;
        t["clasPoolBytes"] = s.clasPoolBytes;
        t["blasBytes"] = s.blasBytes;
        t["textureBytes"] = s.textureBytes;
    }
    return t;
}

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
        double over[3] = {};           // area leaning over 30, 60, 90 degrees
        double flat = 0.0;             // area of the corners that take their face's normal (across a crease)
        std::vector<double> partAreas; // m^2 per part: leaf cards keep theirs from level to level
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
                    l.partAreas.resize(std::max<size_t>(l.partAreas.size(), r.part + 1));
                    l.partAreas[r.part] += area;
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
            json::Value parts = json::Value::MakeArray();
            for (const double a : l.partAreas)
            {
                parts.Push(a);
            }
            item["partAreas"] = std::move(parts);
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
        else if (arg == "--leaf-cards")
        {
            options.leafCards = true;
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
    u64 textured = 0;
    for (const renderer::ClusteredMesh& m : geometry.meshes)
    {
        original += m.originalTriangles;
        nodes += m.nodes.size();
        textured += u64(std::ranges::count_if(m.clusters, [](const renderer::ClusterRecord& r) { return r.HasUvs(); }));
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
    out["texturedClusters"] = textured; // with texture coordinates (gpu::kClusterUvs)
    if (imported->built)
    {
        // Groups whose simplification moved the surface (or, of those, its texture) further than the simplifier
        // estimated; the texture coordinates' largest quantization error.
        u64 raised = 0;
        u64 textureRaised = 0;
        float uvError = 0.0f;
        for (const renderer::ClusteredMesh& m : geometry.meshes)
        {
            raised += m.errorsRaised;
            textureRaised += m.textureErrorsRaised;
            uvError = std::max(uvError, m.uvError);
        }
        out["errorsRaised"] = raised;
        out["textureErrorsRaised"] = textureRaised;
        out["uvError"] = double(uvError);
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

// A plant model of the forest pack (PlantModel.h): what it holds and how deep its skeleton goes.
int CommandPlant(Args& args)
{
    std::string path;
    bool lods = false;
    while (!args.Done())
    {
        const std::string_view arg = args.Take();
        if (arg == "--lods")
        {
            lods = true;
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
    const auto start = std::chrono::steady_clock::now();
    const std::optional<renderer::PlantModel> model = renderer::LoadPlantModel(path, &error);
    if (!model)
    {
        AIR_LOG(Error, "aircli", "{}", error);
        return kExitCheckFailed;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    auto vec3 = [](hlsl::float3 v)
    {
        json::Value out = json::Value::MakeArray();
        out.Push(v.x);
        out.Push(v.y);
        out.Push(v.z);
        return out;
    };
    std::vector<u32> depth(model->bones.size(), 0);
    u32 roots = 0, maxDepth = 0;
    for (size_t b = 0; b < model->bones.size(); ++b)
    {
        const u32 parent = model->bones[b].parent;
        depth[b] = parent == renderer::kNoBone ? 0 : depth[parent] + 1;
        roots += parent == renderer::kNoBone ? 1 : 0;
        maxDepth = std::max(maxDepth, depth[b]);
    }
    std::vector<u32> twigsOfBone(model->bones.size(), 0), branchesOfBone(model->bones.size(), 0);
    for (const renderer::PlantTwig& t : model->twigs)
    {
        ++twigsOfBone[t.bone];
    }
    for (const renderer::PlantBranch& b : model->branches)
    {
        ++branchesOfBone[b.bone];
    }
    u32 bonesWithGeometry = 0;
    for (size_t b = 0; b < model->bones.size(); ++b)
    {
        bonesWithGeometry += twigsOfBone[b] + branchesOfBone[b] > 0 ? 1 : 0;
    }
    json::Value out = json::Value::MakeObject();
    out["file"] = path;
    out["name"] = model->name;
    out["seconds"] = seconds;
    out["bones"] = u64(model->bones.size());
    out["roots"] = roots;
    out["maxDepth"] = maxDepth;
    out["bonesWithGeometry"] = bonesWithGeometry;
    out["branches"] = u64(model->branches.size());
    out["branchTriangles"] = model->BranchTriangles();
    out["twigs"] = u64(model->twigs.size());
    out["twigTriangles"] = model->TwigTriangles();
    out["boundsMin"] = vec3(model->boundsMin);
    out["boundsMax"] = vec3(model->boundsMax);
    json::Value templates = json::Value::MakeArray();
    std::vector<u32> uses(model->templates.size(), 0);
    for (const renderer::PlantTwig& t : model->twigs)
    {
        ++uses[t.templ];
    }
    for (size_t i = 0; i < model->templates.size(); ++i)
    {
        const renderer::PlantTemplate& t = model->templates[i];
        json::Value item = json::Value::MakeObject();
        item["name"] = t.name;
        item["material"] = t.material;
        item["triangles"] = u64(t.indices.size() / 3);
        item["uses"] = uses[i];
        templates.Push(std::move(item));
    }
    out["templates"] = std::move(templates);
    json::Value materials = json::Value::MakeArray();
    for (const renderer::PlantMaterial& m : model->materials)
    {
        json::Value item = json::Value::MakeObject();
        item["twoSided"] = m.twoSided;
        item["color"] = m.color;
        item["normal"] = m.normal;
        item["opacity"] = m.opacity;
        item["roughness"] = m.roughness;
        item["metallic"] = m.metallic;
        item["specular"] = m.specular;
        materials.Push(std::move(item));
    }
    out["materials"] = std::move(materials);
    if (lods)
    {
        // Its levels of detail as a scene would make them (MakePlantLods): per level its error, the distance it is
        // drawn from, its motion groups and triangles (of cards, of branches kept or simplified).
        const auto lodStart = std::chrono::steady_clock::now();
        const renderer::PlantLods made = renderer::MakePlantLods(*model, {});
        json::Value levels = json::Value::MakeArray();
        for (const renderer::PlantLodLevel& level : made.levels)
        {
            json::Value item = json::Value::MakeObject();
            item["error"] = level.error;
            item["arc"] = level.arc;
            item["distance"] = level.distance;
            item["bounds"] = level.bounds;
            item["groups"] = u64(level.groupRoots.size());
            item["parts"] = u64(level.parts.size());
            item["triangles"] = level.Triangles();
            item["cardTriangles"] = level.CardTriangles();
            // The triangles of each of the model's materials (kept leaves, simplified branches).
            json::Value byMaterial = json::Value::MakeArray();
            for (u32 m = 0; m < model->materials.size(); ++m)
            {
                u64 triangles = 0;
                for (const renderer::PlantLodPart& part : level.parts)
                {
                    triangles += part.material == m ? part.indices.size() / 3 : 0;
                }
                byMaterial.Push(triangles);
            }
            item["materialTriangles"] = std::move(byMaterial);
            levels.Push(std::move(item));
        }
        // Per bone how the wind moves it (AnalyzePlantBones): its size, its largest angle and frequency.
        json::Value bones = json::Value::MakeArray();
        const std::vector<renderer::PlantBoneMotion> motion = renderer::AnalyzePlantBones(*model);
        for (size_t b = 0; b < motion.size(); ++b)
        {
            const renderer::PlantBoneMotion& m = motion[b];
            json::Value item = json::Value::MakeObject();
            item["parent"] = model->bones[b].parent == renderer::kNoBone ? -1.0 : double(model->bones[b].parent);
            item["start"] = vec3(model->bones[b].start);
            item["end"] = vec3(model->bones[b].end);
            item["limb"] = m.limb;
            item["depth"] = m.depth;
            item["length"] = m.length;
            item["radius"] = m.radius;
            item["reach"] = m.reach;
            item["maxAngle"] = m.maxAngle;
            item["frequency"] = m.frequency;
            bones.Push(std::move(item));
        }
        json::Value cards = json::Value::MakeObject();
        cards["triangles"] = made.cards.Triangles();
        cards["records"] = u64(made.cards.records.size());
        cards["boxes"] = made.cards.boxes;
        cards["tableBytes"] = u64(renderer::PlantCardTableWords(made.cards).size() * 4);
        json::Value result = json::Value::MakeObject();
        result["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - lodStart).count();
        result["levels"] = std::move(levels);
        result["cards"] = std::move(cards);
        result["bones"] = std::move(bones);
        out["lods"] = std::move(result);
    }
    std::printf("%s\n", out.Dump().c_str());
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
// ocean-check
// ---------------------------------------------------------------------------
int CommandOceanCheck(Args& args)
{
    rhi::Backend backend = rhi::Backend::D3D12;
    std::filesystem::path shaderRoot = renderer::FrameRunnerDesc{}.shaderRoot;
    u32 frames = 30;
    bool shelter = false;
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
        else if (arg == "--shelter")
        {
            shelter = true;
        }
        else if (arg == "--frames")
        {
            frames = std::max(u32(std::stoul(std::string(args.Next()))), 1u);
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
    const std::optional<renderer::SceneDesc> ocean = scenes::MakeBuiltinScene("ocean");
    AIR_CHECK(ocean.has_value(), "the scene 'ocean' is built in");
    const renderer::OceanCheckResult r =
        renderer::CheckOcean(*device, TaskSystem::Global(), shaderRoot, *ocean, frames, shelter);
    json::Value report = json::Value::MakeObject();
    report["adapter"] = device->GetCapabilities().adapterName;
    report["ran"] = r.ran;
    report["shelter"] = shelter;
    if (!r.ran)
    {
        report["why"] = r.why;
    }
    report["time"] = r.time;
    report["fieldError"] = double(r.fieldError);
    report["shadingError"] = double(r.shadingError);
    report["vertexError"] = double(r.vertexError);
    report["normalError"] = double(r.normalError);
    report["nodes"] = u64(r.nodes);
    report["vertexScale"] = r.vertexScale;
    report["waterError"] = double(r.waterError);
    report["waterPoints"] = u64(r.waterPoints);
    report["passed"] = r.passed;
    std::puts(report.Dump().c_str());
    return !r.ran ? kExitUsage : r.passed ? kExitOk : kExitCheckFailed;
}

// ---------------------------------------------------------------------------
// render
// ---------------------------------------------------------------------------
// Copy the actual RG16F denoiser guide (previous pixel minus current pixel) into the two
// first channels of a float output. At 1:1 the existing upscale kernel samples texel centres.
class MotionVectors final : public renderer::RenderFeature
{
public:
    ~MotionVectors() override
    {
        if (mPipeline.IsValid())
        {
            mDevice->DestroyPipeline(mPipeline);
        }
    }

    bool Initialize(const renderer::FeatureInitContext& context) override
    {
        if (context.width != context.renderWidth || context.height != context.renderHeight)
        {
            AIR_LOG(Error, "aircli", "motion_vectors requires native resolution");
            return false;
        }
        mDevice = &context.device;
        mPipeline = mDevice->CreateComputePipeline(
            {.shader =
                 renderer::LoadShader(*mDevice, context.shaderDir.parent_path() / "renderer", "Upscale.cs", "Main"),
             .pushConstantBytes = sizeof(gpu::UpscaleConstants),
             .debugName = "MotionVectors.Copy"});
        return mPipeline.IsValid();
    }

    std::vector<std::string_view> ConsumedSlots() const override { return {renderer::slots::kMotionVectors}; }

    void AddPasses(renderer::FrameContext& context) override
    {
        const auto motion = context.blackboard.FindTexture(renderer::slots::kMotionVectors);
        if (!motion)
        {
            missing = true;
            return;
        }
        const auto output = context.output;
        const auto pipeline = mPipeline;
        gpu::UpscaleConstants c{};
        c.sourceWidth = c.destinationWidth = context.width;
        c.sourceHeight = c.destinationHeight = context.height;
        context.graph.AddPass(
            "MotionVectors.Copy", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(*motion, rhi::Access::SRVCompute);
                b.Write(output, rhi::Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx) mutable
            {
                c.source = ctx.SRV(*motion);
                c.destination = ctx.UAV(output);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch((c.destinationWidth + 7) / 8, (c.destinationHeight + 7) / 8, 1);
            });
    }

    bool missing = false;

private:
    rhi::Device* mDevice = nullptr;
    rhi::PipelineHandle mPipeline;
};

// A motion of the camera (--camera-motion): `move` metres a frame along its own axes (right, up, forward), then turned
// by `yaw` and `pitch` radians, for `frames` frames (0: to the end) after `start` still ones.
struct CameraMotion
{
    hlsl::float3 move{};
    float yaw = 0.0f;
    float pitch = 0.0f;
    float frames = 0.0f;
    float start = 0.0f;
};

// Moves the camera into frame `frame` by the motion that holds it: the motions follow one another, each one's still
// frames counted from the end of the one before.
void MoveCamera(std::span<const CameraMotion> motions, u32 frame, renderer::Camera& camera)
{
    float at = float(frame);
    for (const CameraMotion& m : motions)
    {
        if (at <= m.start)
        {
            return;
        }
        if (m.frames <= 0.0f || at <= m.start + m.frames)
        {
            camera.position += camera.Right() * m.move.x + camera.Up() * m.move.y + camera.Forward() * m.move.z;
            camera.yaw += m.yaw;
            camera.pitch += m.pitch;
            return;
        }
        at -= m.start + m.frames;
    }
}

int CommandRender(Args& args)
{
    rhi::Backend backend = rhi::Backend::Null;
    bool validation = true;
    bool tightAlignment = true;
    bool clusteredGeometry = true;
    bool opacityMicromaps = true;
    bool gpuValidation = false;
    rhi::CrashDumps crashDumps = rhi::CrashDumps::On;
    u32 frames = 4;
    renderer::FrameRunnerDesc desc;
    std::vector<std::string> featureNames = {"raytracing"};
    std::vector<std::string> sets;
    std::string dumpGraph;
    std::string reportPath;
    std::string htmlPath;
    std::string sceneName;
    cli::GameOptions gameOptions;
    std::string outputPath;
    u32 outputFrames = 0;
    // Per frame: metres right, up, forward; degrees of yaw, pitch; then the frames it moves for (0: all) and the
    // frames it stands still before (what a move does to a converged image, not to one still starting).
    std::vector<CameraMotion> cameraMotions; // --camera-motion, one after another
    // Balls thrown (Scene::Throw) before a frame, and the seconds of simulation per frame.
    struct Throw
    {
        hlsl::float3 position{};
        hlsl::float3 velocity{};
        float radius = 0.11f;
        u32 frame = 0;
    };
    std::vector<Throw> throws;
    float simStep = 1.0f / 60.0f;
    std::string_view animationRebuild;
    // --walker-path: the walker's eyes from `from` to `to` at `speed` m/s, from frame `start` on.
    struct WalkerPath
    {
        hlsl::float3 from{};
        hlsl::float3 to{};
        float speed = 1.4f;
        u32 start = 0;
    };
    std::optional<WalkerPath> walkerPath;
    // --figure-path: the first figure from where it stands to (x, z) at `speed` m/s, over a terrain on its ground.
    struct FigurePath
    {
        float x = 0.0f;
        float z = 0.0f;
        float speed = 1.0f;
        u32 start = 0;
    };
    std::optional<FigurePath> figurePath;
    std::filesystem::path leafDump; // --leaf-dump: every leaf's state after the last frame, as CSV
    SceneOptions sceneOptions;
    bool dumpCommands = false;
    u32 allocSites = 0;        // --alloc-sites: the last frame's busiest allocation call sites
    u64 videoMemoryBudget = 0; // --vram-budget
    renderer::ClusterSettings clusterSettings;
    renderer::TerrainSettings terrainSettings;
    renderer::OceanSettings oceanSettings;
    u32 streamFrames = 600;          // --stream-frames: at most this many frames to let clustered meshes stream in
    std::optional<u32> captureFrame; // --capture-frame: sampling starts here after the streaming warm-up
    u32 minimumStreamFrames = 4;     // --stream-min-frames: a floor, in addition to stable feedback
    double originReach = renderer::Scene::kOriginStep; // --origin-reach: metres before the render origin follows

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
            if (pixels.size() > 3)
            {
                clusterSettings.motionLod = std::stof(pixels[3]); // 0: the requests ignore the camera's motion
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
        else if (arg == "--capture-frame")
        {
            if (!ParseNonNegative(args.Next(), captureFrame.emplace()))
            {
                AIR_LOG(Error, "aircli", "--capture-frame expects an unsigned frame index");
                return kExitUsage;
            }
        }
        else if (arg == "--stream-min-frames")
        {
            if (!ParseNonNegative(args.Next(), minimumStreamFrames))
            {
                AIR_LOG(Error, "aircli", "--stream-min-frames expects an unsigned frame count");
                return kExitUsage;
            }
        }
        else if (arg == "--origin-reach")
        {
            originReach = std::stod(std::string(args.Next()));
        }
        else if (arg == "--sea-time")
        {
            oceanSettings.startTime = std::stod(std::string(args.Next()));
        }
        else if (arg == "--terrain-detail")
        {
            const std::string value(args.Next());
            terrainSettings.deformation = value != "off";
            terrainSettings.detailLevels = value != "off" ? u32(std::stoul(value)) : 0u;
        }
        else if (arg == "--terrain-memory")
        {
            const std::vector<std::string> sizes = Split(args.Next(), ',');
            terrainSettings.maxNodes = std::max(u32(std::stoul(sizes[0])), 64u);
            if (sizes.size() > 1)
            {
                terrainSettings.pagePoolBytes = std::max<u64>(std::stoull(sizes[1]), 1) << 20;
            }
        }
        else if (arg == "--cluster-validate")
        {
            clusterSettings.validate = true;
        }
        else if (arg == "--shared-levels")
        {
            const std::vector<std::string> v = Split(args.Next(), ',');
            clusterSettings.sharedLevels = u32(std::stoul(v[0]));
            if (v.size() > 1)
            {
                clusterSettings.sharedTriangles = u32(std::stoul(v[1]));
            }
            if (v.size() > 2)
            {
                clusterSettings.sharedTrianglesPerInstance = u32(std::stoul(v[2]));
            }
        }
        else if (arg == "--partitioned-tlas")
        {
            clusterSettings.partitionedTlas = true;
        }
        else if (arg == "--tlas-refits")
        {
            clusterSettings.tlasRefits = u32(std::stoul(std::string(args.Next())));
        }
        else if (arg == "--no-direct-storage")
        {
            clusterSettings.fileReads = renderer::ClusterSettings::FileReads::Off;
        }
        else if (arg == "--detail-error")
        {
            clusterSettings.detailError = std::stof(std::string(args.Next()));
        }
        else if (arg == "--throw")
        {
            const std::vector<std::string> spec = Split(args.Next(), ',');
            if (spec.size() < 6)
            {
                AIR_LOG(Error, "aircli", "--throw expects X,Y,Z,VX,VY,VZ[,RADIUS[,FRAME]]");
                return kExitUsage;
            }
            Throw t;
            t.position = {std::stof(spec[0]), std::stof(spec[1]), std::stof(spec[2])};
            t.velocity = {std::stof(spec[3]), std::stof(spec[4]), std::stof(spec[5])};
            t.radius = spec.size() >= 7 ? std::stof(spec[6]) : 0.11f;
            t.frame = spec.size() >= 8 ? u32(std::stoul(spec[7])) : 0u;
            throws.push_back(t);
        }
        else if (arg == "--sim-step")
        {
            simStep = std::stof(std::string(args.Next()));
        }
        else if (arg == "--anim-step")
        {
            const std::string_view value = args.Next();
            const size_t comma = value.find(',');
            sceneOptions.animationFrames = ~0u;
            if (!ParseNonNegative(value.substr(0, comma), sceneOptions.animationStep.emplace()) ||
                (comma != std::string_view::npos &&
                 (!ParseNonNegative(value.substr(comma + 1), sceneOptions.animationFrames) ||
                  sceneOptions.animationFrames == 0)))
            {
                AIR_LOG(Error, "aircli", "--anim-step expects SECONDS[,FRAMES], with FRAMES positive");
                return kExitUsage;
            }
        }
        else if (arg == "--anim-rebuild")
        {
            animationRebuild = args.Next();
            args.error |= animationRebuild != "all" && animationRebuild != "refit";
        }
        else if (arg == "--leaf-dump")
        {
            leafDump = std::string(args.Next());
        }
        else if (arg == "--walker-path")
        {
            const std::vector<std::string> spec = Split(args.Next(), ',');
            if (spec.size() < 6)
            {
                AIR_LOG(Error, "aircli", "--walker-path expects X0,Y0,Z0,X1,Y1,Z1[,SPEED[,FRAME]]");
                return kExitUsage;
            }
            WalkerPath w;
            w.from = {std::stof(spec[0]), std::stof(spec[1]), std::stof(spec[2])};
            w.to = {std::stof(spec[3]), std::stof(spec[4]), std::stof(spec[5])};
            w.speed = spec.size() >= 7 ? std::stof(spec[6]) : 1.4f;
            w.start = spec.size() >= 8 ? u32(std::stoul(spec[7])) : 0u;
            walkerPath = w;
            sceneOptions.walker = true;
        }
        else if (arg == "--figure-path")
        {
            const std::vector<std::string> spec = Split(args.Next(), ',');
            if (spec.size() < 2)
            {
                AIR_LOG(Error, "aircli", "--figure-path expects X,Z[,SPEED[,FRAME]]");
                return kExitUsage;
            }
            figurePath = {.x = std::stof(spec[0]),
                          .z = std::stof(spec[1]),
                          .speed = spec.size() >= 3 ? std::stof(spec[2]) : 1.0f,
                          .start = spec.size() >= 4 ? u32(std::stoul(spec[3])) : 0u};
        }
        else if (arg == "--camera-motion")
        {
            std::vector<float> values;
            for (const std::string& value : Split(args.Next(), ','))
            {
                values.push_back(std::stof(value));
            }
            values.resize(7, 0.0f);
            cameraMotions.push_back({.move = {values[0], values[1], values[2]},
                                     .yaw = values[3] * 3.14159265f / 180.0f,
                                     .pitch = values[4] * 3.14159265f / 180.0f,
                                     .frames = values[5],
                                     .start = values[6]});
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
        else if (arg == "--no-opacity-micromaps")
        {
            opacityMicromaps = false; // D3D12: every cutout triangle's candidates reach the alpha test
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
        else if (sceneOptions.Parse(arg, args) || gameOptions.Parse(arg, [&] { return args.Next(); }))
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
    if (const std::string fault = gameOptions.FindFault(); !fault.empty())
    {
        AIR_LOG(Error, "aircli", "{}", fault);
        return kExitUsage;
    }
    gameOptions.camera = {!sceneOptions.camera.empty(), !cameraMotions.empty(), sceneOptions.ev100};
    if (!gameOptions.scripts.empty() && !sceneName.empty())
    {
        AIR_LOG(Error, "aircli", "--scripts: the game says itself what its scene is, without --scene");
        return kExitUsage;
    }
    sceneName = !gameOptions.scripts.empty() ? gameOptions.scripts : sceneName.empty() ? "cornell_box" : sceneName;
    desc.captureCommands = dumpCommands;
    Profiler::Get().SetEnabled(desc.profile);
    Profiler::Get().SetThreadName("Main");

    auto device = rhi::CreateDevice({.backend = backend,
                                     .enableValidation = validation || gpuValidation,
                                     .enableGpuValidation = gpuValidation,
                                     .clusteredGeometry = clusteredGeometry,
                                     .opacityMicromaps = opacityMicromaps,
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
        std::optional<renderer::SceneDesc> sceneDesc;
        std::unique_ptr<cli::RenderedGame> game;
        if (gameOptions.scripts.empty())
        {
            sceneDesc = sceneOptions.MakeScene(sceneName, &sceneError);
        }
        else
        {
            game = cli::RenderedGame::Open(gameOptions, sets, sceneError);
            sceneDesc = game ? game->Load() : std::nullopt;
            if (game && !sceneDesc)
            {
                return kExitCheckFailed; // why is in the log
            }
        }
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
        // Particles last: their meshes have no instances, which clustering would drop.
        if (!sceneOptions.ApplyDynamics(*sceneDesc) || !sceneOptions.ApplySea(*sceneDesc) ||
            !sceneOptions.ClusterMeshes(*sceneDesc) || !sceneOptions.AddParticles(*sceneDesc))
        {
            return kExitUsage;
        }
        if (!throws.empty() && sceneDesc->dynamics.ballCount == 0)
        {
            renderer::AddBalls(*sceneDesc, u32(std::min<size_t>(throws.size(), gpu::kMaxBalls)));
        }
        if ((!sceneDesc->clusterInstances.empty() || sceneDesc->world || sceneDesc->terrain ||
             sceneDesc->sea.enabled) &&
            !device->GetCapabilities().clusteredGeometry)
        {
            AIR_LOG(Error, "aircli",
                    "scene '{}' has clustered meshes, a terrain or a sea (docs/architecture.md §8.22, §8.30, §8.36): "
                    "they need DXR clustered geometry (D3D12 with the preview Agility SDK, a driver that supports it; "
                    "not --no-clustered-geometry)",
                    sceneName);
            return kExitUsage;
        }
        // The time base is immutable. Stream warm-up and the time spent rendering never advance a clip.
        std::vector<float> initialTimes;
        const float step = sceneOptions.animationStep.value_or(0);
        if (step > 0)
        {
            const u32 last = std::min(frames > 0 ? frames - 1 : 0u, sceneOptions.animationFrames);
            for (const renderer::Figure& f : sceneDesc->figures)
            {
                if (!std::isfinite(f.time + step * float(last)))
                {
                    AIR_LOG(Error, "aircli", "--anim-step exceeds the representable time range");
                    return kExitUsage;
                }
                initialTimes.push_back(f.time);
            }
        }
        renderer::Scene scene(*device, std::move(*sceneDesc), clusterSettings, terrainSettings);
        if (!animationRebuild.empty())
        {
            if (scene.Desc().figures.empty())
            {
                AIR_LOG(Error, "aircli", "--anim-rebuild requires a scene with animated figures");
                return kExitUsage;
            }
            if (animationRebuild == "all")
            {
                scene.SetFigureRebuildPolicy(0.0f, ~0u);
            }
            else
            {
                scene.SetFigureRebuildPolicy(1.0e20f, 0);
            }
        }
        if (initialTimes.size() > scene.Desc().figures.size())
        {
            AIR_LOG(Error, "aircli", "--anim-step requires a scene that supports real-time skinning");
            return kExitUsage;
        }
        if (figurePath && scene.Desc().figures.empty())
        {
            AIR_LOG(Error, "aircli", "--figure-path requires a scene with animated figures");
            return kExitUsage;
        }
        const renderer::Instance figureStart =
            figurePath ? scene.Desc().instances[scene.Desc().figures[0].FirstInstance()] : renderer::Instance{};
        renderer::Camera camera = scene.Desc().camera;
        scene.SetOriginReach(originReach);
        u32 originMoves = 0;
        scene.SetTimeStep(simStep);
        scene.SetOceanSettings(oceanSettings);
        report["scene"] = sceneName;

        MotionVectors* motion = nullptr;
        for (const std::string& name : featureNames)
        {
            auto feature = registry.Create(name);
            if (name == "motion_vectors")
            {
                auto guide = std::make_unique<MotionVectors>();
                motion = guide.get();
                feature = std::move(guide);
            }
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

        if (game)
        {
            if (!game->Start())
            {
                return kExitCheckFailed;
            }
            game->Update(0.0, {scene, camera, runner});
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

        // Clustered meshes stream their detail in over the first frames (a terrain its pages and clusters): those
        // are rendered before the measured ones, until nothing is coming in any more (or --stream-frames of them).
        u32 streamed = 0;
        const auto streamStart = std::chrono::steady_clock::now();
        const bool streams = scene.Get().clustered || scene.Desc().terrain;
        cli::CaptureWarmup warmup(device->GetFramesInFlight(), minimumStreamFrames);
        while (streams && streamed < streamFrames && !warmup.IsSettled())
        {
            originMoves += scene.FollowCamera(camera) ? 1u : 0u;
            scene.Update();
            const renderer::FrameResult result = runner.RenderFrame(scene.Get(), camera);
            for (const std::string& e : result.validationErrors)
            {
                errors.Push(std::string("streaming frame ") + std::to_string(streamed) + ": " + e);
                failed = true;
            }
            ++streamed;
            warmup.Observe(scene.IsStreamingClusters() || scene.IsStreamingTerrain(), scene.Get().geometryVersion);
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
        if (streams)
        {
            json::Value streaming = json::Value::MakeObject();
            streaming["frames"] = u64(streamed);
            streaming["seconds"] =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - streamStart).count();
            streaming["settled"] = warmup.IsSettled();
            streaming["stableFrames"] = warmup.GetStableFrames();
            streaming["requiredStableFrames"] = warmup.GetRequiredStableFrames();
            streaming["minimumFrames"] = minimumStreamFrames;
            report["clusterStreaming"] = std::move(streaming);
        }

        // Warm-up chooses residency, never the measured frames' seeds or accumulated samples.
        // The upload ring keeps advancing; only sampling and temporal histories restart.
        if (auto* tracer = runner.FindFeature("raytracing"))
        {
            if (captureFrame)
            {
                runner.SetParameter("raytracing.captureFrame", std::to_string(*captureFrame));
            }
            runner.SetParameter("raytracing.captureReset", "1");
            json::Value sampling = json::Value::MakeObject();
            sampling["firstFrameIndex"] = tracer->Parameters().ToJson()["captureFrame"]["value"];
            sampling["warmupFrames"] = streamed;
            sampling["measuredFrames"] = frames;
            sampling["resetAfterStreaming"] = true;
            sampling["simulationStep"] = simStep;
            report["captureSampling"] = std::move(sampling);
        }

        json::Value frameReports = json::Value::MakeArray();
        json::Value commands = json::Value::MakeArray();
        std::shared_ptr<const renderer::FrameCapture> capture; // the last frame's, for --html
        struct History
        {
            double reset = -1.0;
            double jitterX = 0.0;
            double jitterY = 0.0;
        } history;
        std::function<void(renderer::FrameContext&)> readHistory;
        if (!scene.Desc().figures.empty())
        {
            readHistory = [&](renderer::FrameContext& context)
            {
                history.reset = context.blackboard.GetValue(renderer::slots::kHistoryReset, -1.0);
                history.jitterX = context.blackboard.GetValue(renderer::slots::kJitterX);
                history.jitterY = context.blackboard.GetValue(renderer::slots::kJitterY);
            };
        }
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
            MoveCamera(cameraMotions, frame, camera);
            Profiler::Get().BeginFrame();
            const bool trackSites = allocSites > 0 && frame + 1 == frames;
            if (trackSites)
            {
                memory::TakeCallSites(0); // count this frame alone
                memory::SetCallSiteTracking(true);
            }
            if (game && frame > 0)
            {
                game->Update(simStep, {scene, camera, runner});
            }
            // (Given in the scene's coordinates: the scene takes them relative to the render origin, like the camera.)
            const auto local = [&](hlsl::float3 p)
            { return (renderer::WorldPosition{} + p - scene.RenderOrigin()).ToFloat(); };
            for (const Throw& t : throws)
            {
                if (t.frame == frame && !scene.Throw(local(t.position), t.velocity, t.radius))
                {
                    AIR_LOG(Warning, "aircli", "frame {}: the ball was not thrown (no ball free this frame)", frame);
                }
            }
            if (walkerPath)
            {
                const hlsl::float3 way = walkerPath->to - walkerPath->from;
                const float length = hlsl::length(way);
                const float walked =
                    std::min(length, float(frame > walkerPath->start ? frame - walkerPath->start : 0u) * simStep *
                                         walkerPath->speed);
                scene.SetWalker(true,
                                local(length > 0.0f ? walkerPath->from + way * (walked / length) : walkerPath->from));
            }
            if (figurePath)
            {
                renderer::Instance figure = figureStart;
                const float x = figure.transform[0][3];
                const float z = figure.transform[2][3];
                const float length = std::hypot(figurePath->x - x, figurePath->z - z);
                const float walked =
                    std::min(length, float(frame > figurePath->start ? frame - figurePath->start : 0u) * simStep *
                                         figurePath->speed);
                if (length > 0.0f)
                {
                    figure.transform[0][3] += (figurePath->x - x) * walked / length;
                    figure.transform[2][3] += (figurePath->z - z) * walked / length;
                }
                if (const std::shared_ptr<const renderer::Terrain>& terrain = scene.Desc().terrain)
                {
                    figure.transform[1][3] = terrain->HeightAt(figure.transform[0][3], figure.transform[2][3]);
                }
                scene.SetMoverTransform(scene.Desc().figures[0].FirstInstance(), figure.transform);
            }
            // The render origin follows the camera (docs/architecture.md §8.29): it may move it back by its step.
            const bool originMoved = scene.FollowCamera(camera);
            originMoves += originMoved ? 1u : 0u;
            if (frame != 0 && frame <= sceneOptions.animationFrames)
            {
                for (u32 i = 0; i < initialTimes.size(); ++i)
                {
                    scene.SetFigureTime(i, initialTimes[i] + step * float(frame));
                }
            }
            scene.Update();
            renderer::FrameResult result = runner.RenderFrame(scene.Get(), camera, readHistory);
            if (motion && motion->missing)
            {
                AIR_LOG(Error, "aircli", "motion_vectors requires a producer of the motion guide");
                return kExitUsage;
            }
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
            if (game)
            {
                frameJson["game"] = game->DescribeFrame();
            }
            if (!scene.Desc().figures.empty())
            {
                const float time =
                    initialTimes.empty()
                        ? scene.Desc().figures.front().time
                        : initialTimes.front() + step * float(std::min(frame, sceneOptions.animationFrames));
                frameJson["figures"] = FiguresJson(scene.GetFigureStats(), time);
                if (history.reset >= 0.0)
                {
                    frameJson["figures"]["historyReset"] = history.reset != 0.0;
                    frameJson["figures"]["jitterX"] = history.jitterX;
                    frameJson["figures"]["jitterY"] = history.jitterY;
                }
                if (frame + 1 == frames)
                {
                    report["figures"] = frameJson["figures"];
                }
            }
            if (scene.Get().clustered)
            {
                // Streaming frame by frame (a moving camera's cut catching up; the level of detail's scale).
                const renderer::ClusterStats s = scene.GetClusterStats();
                json::Value c = json::Value::MakeObject();
                c["lodScale"] = double(s.lodScale);
                c["neededFill"] = double(s.neededFill);
                // What the requests leave out while the camera moves (ClusterSettings::motionLod): errors below
                // motionError metres (its translation) and motionPixels pixels (its rotation).
                c["motionError"] = double(s.motionError);
                c["motionPixels"] = double(s.motionPixels);
                c["requested"] = u64(s.requested);
                c["loading"] = u64(s.loading);
                c["loaded"] = u64(s.loadedThisFrame);
                c["evicted"] = u64(s.evictedThisFrame);
                c["built"] = s.builtThisFrame; // the cluster BLAS and TLAS (else last frame's were kept)
                c["tlasRefit"] = s.tlasRefit;  // the TLAS refit, not built anew (ClusterSettings::tlasRefits)
                // The cluster BLAS of the last feedback: built again (of them in the arena), kept, clusters built.
                c["blasRebuilt"] = u64(s.blasRebuilt);
                c["blasArena"] = u64(s.blasArena);
                c["blasKept"] = u64(s.blasKept);
                c["blasClusters"] = u64(s.blasRebuiltClusters);
                c["sharedInstances"] = u64(s.sharedInstances); // took a shared level's BLAS
                // The partitioned TLAS's operations: instances written, BLAS addresses updated.
                c["tlasWrites"] = u64(s.tlasWrites);
                c["tlasUpdates"] = u64(s.tlasUpdates);
                c["residentTriangles"] = s.residentTriangles;
                // Streaming's costs: bytes read from the cache and put into the pool, its CPU time, and the loads made
                // resident (their mean latency from the start of their loads); whether anything still streams.
                c["readBytes"] = s.readBytesThisFrame;
                c["uploadedBytes"] = s.uploadedBytesThisFrame;
                c["streamCpuMs"] = double(s.streamCpuMilliseconds);
                c["latencyMs"] = double(s.latencyMilliseconds);
                c["latencyFrames"] = double(s.latencyFrames);
                c["streaming"] = scene.IsStreamingClusters();
                frameJson["clusters"] = std::move(c);
            }
            if (scene.Desc().world)
            {
                json::Value world = WorldJson(scene.GetWorldStats());
                world["originMoved"] = originMoved;
                frameJson["world"] = std::move(world);
            }
            if (scene.Desc().sea.enabled)
            {
                frameJson["ocean"] = OceanJson(scene.GetOceanStats(), true);
            }
            if (scene.Desc().terrain)
            {
                json::Value terrain = TerrainJson(scene.GetTerrainStats(), true);
                terrain["originMoved"] = originMoved; // the render origin moved before this frame
                frameJson["terrain"] = std::move(terrain);
            }
            if (const std::optional<renderer::ForestStats> forest = scene.GetForestStats())
            {
                // The forest's plants on the GPU, read back a few frames late (`frame`: the frame they describe).
                frameJson["forest"] = ForestJson(*forest);
            }
            if (scene.Desc().particles.Any())
            {
                frameJson["particles"] = ParticlesJson(scene.GetParticleStats());
            }
            // The sun's virtual shadow pages (raytracing.virtualShadows), read back a few frames late.
            if (const renderer::RenderFeature* tracer = runner.FindFeature("raytracing"))
            {
                const json::Value status = tracer->GetStatus();
                if (const json::Value* pages = status.Find("virtualShadows"))
                {
                    frameJson["virtualShadows"] = *pages;
                }
            }
            frameReports.Push(std::move(frameJson));
        }
        report["frames"] = std::move(frameReports);
        if (game)
        {
            report["game"] = game->Describe();
            for (const script::Error& error : game->GetErrors())
            {
                errors.Push("the game: " + error.message);
                failed = true;
            }
        }
        // Positions in the scene's coordinates (the GPU's are relative to the render origin).
        const renderer::WorldPosition renderOrigin = scene.RenderOrigin();
        const renderer::ParticleStats particles = scene.GetParticleStats();
        if (scene.Desc().particles.Any())
        {
            report["particles"] = ParticlesJson(particles);
        }
        if (const renderer::ParticleEmitter* laid = renderer::FindLeaves(scene.Desc()); laid && !leafDump.empty())
        {
            std::ofstream csv(leafDump);
            csv << "leaf,x,y,z,vx,vy,vz,speed,still,asleep,contact,lost\n";
            const std::vector<gpu::BodyState> leaves =
                scene.ReadBodies(u32(laid - scene.Desc().particles.emitters.data()));
            for (size_t i = 0; i < leaves.size(); ++i)
            {
                const gpu::BodyState& l = leaves[i];
                const renderer::WorldPosition p = renderOrigin + l.position;
                csv << std::format("{},{},{},{},{},{},{},{},{},{},{},{}\n", i, p.x, p.y, p.z, l.velocity.x,
                                   l.velocity.y, l.velocity.z, hlsl::length(l.velocity), l.still,
                                   (l.flags & gpu::kBodyAsleep) != 0, (l.flags & gpu::kBodyContact) != 0,
                                   (l.flags & gpu::kBodyLost) != 0);
            }
            AIR_LOG(Info, "aircli", "wrote {} ({} leaves)", leafDump.string(), leaves.size());
        }
        // What the wind moves and what falls: balls and the walker, bodies with meshes (leaves), the other particles.
        const bool steps = scene.Desc().dynamics.Any() || scene.Desc().HasBodies();
        if (steps || scene.Desc().particles.Any() || scene.Desc().dynamics.wind.speed > 0.0f)
        {
            const renderer::DynamicsStats s = scene.GetDynamicsStats();
            const bool simulated = (!steps || s.simulated) && (!scene.Desc().particles.Any() || particles.simulated);
            json::Value d = json::Value::MakeObject();
            d["simulated"] = simulated;
            d["frame"] = s.frame;
            // As the GPU counted them where it steps balls or bodies, else the time the frames were given.
            d["simulatedSeconds"] = steps       ? double(s.simulatedSeconds)
                                    : simulated ? double(streamed + frames) * double(simStep)
                                                : 0.0;
            json::Value balls = json::Value::MakeArray();
            for (const gpu::BallState& b : s.balls)
            {
                json::Value ball = json::Value::MakeObject();
                ball["thrown"] = b.radius > 0.0f;
                const renderer::WorldPosition p = renderOrigin + b.position;
                ball["position"] = std::format("{},{},{}", p.x, p.y, p.z);
                ball["velocity"] = std::format("{},{},{}", b.velocity.x, b.velocity.y, b.velocity.z);
                ball["asleep"] = (b.flags & gpu::kBodyAsleep) != 0u;
                ball["lost"] = (b.flags & gpu::kBodyLost) != 0u;
                balls.Push(std::move(ball));
            }
            d["balls"] = std::move(balls);
            const renderer::Wind& w = scene.Desc().dynamics.wind;
            d["wind"] = std::format("{},{},{},{}", w.speed, w.heading, w.gustiness, w.turbulence);
            d["walker"] = scene.Desc().dynamics.walker;
            report["dynamics"] = std::move(d);
            if (!simulated)
            {
                AIR_LOG(Warning, "aircli",
                        "the dynamics and particles are not all simulated here (balls and what has a mesh need ray "
                        "tracing, D3D12)");
            }
        }
        if (scene.Get().clustered)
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
            c["sharedLevels"] = u64(s.sharedLevels);
            c["sharedGeometryBytes"] = s.sharedGeometryBytes;
            c["sharedReady"] = s.sharedReady;
            c["blasPoolBytes"] = s.blasPoolBytes;
            c["blasPoolUsed"] = s.blasPoolUsed;
            c["tlasPartitions"] = u64(s.tlasPartitions);
            c["tlasGlobalInstances"] = u64(s.tlasGlobalInstances);
            // How groups were read (docs/architecture.md §8.33), and over the run: loads made resident, their latency
            // from the start of their loads, bytes read from the cache and put into the pool, streaming's CPU time.
            using Reads = renderer::ClusterStats::Reads;
            c["reads"] = s.reads == Reads::FileReader   ? "fileReader"
                         : s.reads == Reads::MappedFile ? "mappedFile"
                                                        : "memory";
            c["loads"] = s.loads;
            c["meanLatencyMs"] = s.loads > 0 ? s.latencyMillisecondsSum / double(s.loads) : 0.0;
            c["meanLatencyFrames"] = s.loads > 0 ? s.latencyFramesSum / double(s.loads) : 0.0;
            c["maxLatencyMs"] = double(s.latencyMillisecondsMax);
            c["readBytes"] = s.readBytes;
            c["streamedBytes"] = s.streamedBytes;
            c["streamCpuMs"] = s.streamCpuMillisecondsSum;
            c["validationErrors"] = s.validationErrors;
            if (s.validationErrors > 0)
            {
                errors.Push(std::format("clustered meshes: {} BLAS validation errors", s.validationErrors));
                failed = true;
            }
            report["clusters"] = std::move(c);
        }
        if (scene.Desc().world)
        {
            report["world"] = WorldJson(scene.GetWorldStats());
            // Its cells' HLODs as built or read (renderer::AddWorldHlods).
            const renderer::WorldHlodSummary& h = scene.Desc().world->hlodSummary;
            json::Value hlod = json::Value::MakeObject();
            hlod["meshes"] = u64(h.meshes);
            hlod["instances"] = h.instances;
            hlod["baseTriangles"] = h.baseTriangles;
            hlod["triangles"] = h.triangles;
            hlod["geometryBytes"] = h.geometryBytes;
            hlod["built"] = h.built;
            hlod["seconds"] = h.seconds;
            report["world"]["hlod"] = std::move(hlod);
        }
        if (scene.Desc().terrain)
        {
            report["terrain"] = TerrainJson(scene.GetTerrainStats(), false);
        }
        if (const std::optional<renderer::ForestStats> forest = scene.GetForestStats())
        {
            report["forest"] = ForestJson(*forest);
        }
        if (scene.Desc().sea.enabled)
        {
            report["ocean"] = OceanJson(scene.GetOceanStats(), false);
        }
        // The render origin (the world position of the GPU's zero) and how often it moved.
        {
            const renderer::WorldPosition o = scene.Get().origin;
            json::Value origin = json::Value::MakeObject();
            origin["x"] = o.x;
            origin["y"] = o.y;
            origin["z"] = o.z;
            origin["moves"] = u64(originMoves);
            report["renderOrigin"] = std::move(origin);
        }
        // Where the last frame's camera was, as --camera takes it (the description's coordinates, not the GPU's):
        // render a static camera there to compare with a moving one's last frame.
        const renderer::WorldPosition eye = scene.RenderOrigin() + camera.position;
        const renderer::WorldPosition target = scene.RenderOrigin() + (camera.position + camera.Forward());
        auto number = [](double v) // a float's shortest digits where it is one
        { return double(float(v)) == v ? std::format("{}", float(v)) : std::format("{}", v); };
        report["finalCamera"] =
            std::format("{},{},{},{},{},{},{}", number(eye.x), number(eye.y), number(eye.z), number(target.x),
                        number(target.y), number(target.z), camera.verticalFov * 180.0f / 3.14159265f);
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

// The command line's arguments in UTF-8, the program's name left out. Windows hands main() them in the system's code
// page.
std::vector<std::string> Utf8Arguments(int argc, char** argv)
{
    std::vector<std::string> arguments;
#ifdef _WIN32
    int count = 0;
    if (LPWSTR* wide = CommandLineToArgvW(GetCommandLineW(), &count))
    {
        for (int i = 1; i < count; ++i)
        {
            const int size = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr);
            std::string text(size_t(std::max(size, 1)), '\0');
            WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, text.data(), size, nullptr, nullptr);
            text.pop_back(); // its zero
            arguments.push_back(std::move(text));
        }
        LocalFree(static_cast<HLOCAL>(wide));
    }
    if (count == argc)
    {
        return arguments;
    }
    arguments.clear();
#endif
    for (int i = 1; i < argc; ++i)
    {
        arguments.emplace_back(argv[i]);
    }
    return arguments;
}

} // namespace

int main(int argc, char** argv)
{
    InstallCrashHandler(kCrashDumpDirectory); // a CPU crash leaves a minidump there too (docs/architecture.md §9.3)
    Args args;
    gCommandLine = "aircli";
    for (int i = 1; i < argc; ++i)
    {
        args.items.emplace_back(argv[i]);
        gCommandLine += std::string(" ") + argv[i];
    }
    args.utf8 = Utf8Arguments(argc, argv);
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
    if (command == "ocean-check")
    {
        return CommandOceanCheck(args);
    }
    if (command == "vdb")
    {
        return CommandVdb(args);
    }
    if (command == "plant")
    {
        return CommandPlant(args);
    }
    if (command == "clusters")
    {
        return CommandClusters(args);
    }
    if (command == "script")
    {
        return gameplay::RunTool(std::span(args.items).subspan(args.index), gameplay::GetApi(),
                                 [](const std::filesystem::path& assets)
                                 { return stage::LoadLevels({.assets = assets, .makeLevel = scenes::MakeScene}); });
    }
    if (command == "tasks-bench")
    {
        return CommandTasksBench(args);
    }
    return Usage();
}
