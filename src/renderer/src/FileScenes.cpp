// The file scenes (SceneFiles.h): models from .deps/scenes composed under a sky, and the one list of
// every scene by name.

#include "air/renderer/SceneFiles.h"

#include "air/core/Log.h"
#include "air/renderer/ClusterGeometry.h"

#include "SceneBuilders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <map>
#include <numbers>

namespace air::renderer
{
namespace
{

using detail::AddInstance;
using detail::AddMaterial;
using detail::AddMesh;
using detail::LookAt;

// The physical sky with its sun at elevation / azimuth (degrees).
void AddSun(SceneDesc& scene, float elevation, float azimuth)
{
    scene.sky.physical = true;
    scene.sky.sunElevation = elevation;
    scene.sky.sunAzimuth = azimuth;
}

float3 Srgb(float r, float g, float b)
{
    auto linear = [](float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); };
    return float3(linear(r), linear(g), linear(b));
}

bool Contains(std::string_view name, std::string_view part)
{
    return name.find(part) != std::string_view::npos;
}

// --- picapica --------------------------------------------------------------------------------------
// The PICA PICA files carry geometry and material names only: the names say what the demo's materials
// were (coloured plastics in matte, satin and glossy finishes, a few metals, rubber, glass), so this
// table makes physically based materials of them.
std::optional<Material> PicaMaterial(std::string_view name)
{
    Material m;
    m.roughness = Contains(name, "Matte")    ? 0.6f
                  : Contains(name, "Satin")  ? 0.38f
                  : Contains(name, "Glossy") ? 0.12f
                                             : 0.3f;
    struct Colour
    {
        std::string_view word;
        float3 srgb;
    };
    // The most specific word first.
    static const Colour kColours[] = {
        {"Blue_ExtraLight", {0.62f, 0.78f, 0.95f}},
        {"MediumGrey", {0.45f, 0.46f, 0.48f}},
        {"Grey_Dark", {0.16f, 0.16f, 0.17f}},
        {"Brown_Dark", {0.3f, 0.19f, 0.12f}},
        {"Wall", {0.85f, 0.85f, 0.83f}},
        {"Blue", {0.15f, 0.42f, 0.86f}},
        {"Red", {0.85f, 0.16f, 0.12f}},
        {"White", {0.9f, 0.9f, 0.88f}},
        {"Dark", {0.08f, 0.08f, 0.09f}},
        {"Brown", {0.58f, 0.38f, 0.22f}},
        {"Orange", {0.98f, 0.55f, 0.12f}},
        {"Pink", {0.98f, 0.55f, 0.68f}},
        {"Yellow", {0.98f, 0.8f, 0.2f}},
        {"Tape", {0.92f, 0.86f, 0.68f}},
        {"StickyNote", {0.98f, 0.86f, 0.3f}},
    };
    m.baseColor = Srgb(0.7f, 0.7f, 0.7f);
    for (const Colour& c : kColours)
    {
        if (Contains(name, c.word))
        {
            m.baseColor = Srgb(c.srgb.x, c.srgb.y, c.srgb.z);
            break;
        }
    }
    if (name.starts_with("Metal_"))
    {
        m.metallic = 1.0f;
        m.roughness = Contains(name, "HeatSink") ? 0.45f : 0.28f;
        m.baseColor = Contains(name, "Copper")       ? float3(0.95f, 0.64f, 0.54f)
                      : Contains(name, "CarbonCoat") ? float3(0.05f, 0.05f, 0.06f)
                      : Contains(name, "Blue")       ? float3(0.12f, 0.3f, 0.85f)
                                                     : float3(0.91f, 0.92f, 0.92f); // aluminium, the pen's tip
    }
    else if (name.starts_with("Rubber_"))
    {
        m.baseColor = float3(0.02f);
        m.roughness = 0.85f;
    }
    else if (name.starts_with("Glass_"))
    {
        m.baseColor = float3(0.005f);
        m.roughness = 0.03f;
    }
    else if (name.starts_with("Coated_"))
    {
        m.baseColor = float3(0.01f);
        m.roughness = 0.45f;
        m.coat = true;
        m.coatRoughness = 0.03f;
    }
    else if (name.starts_with("Paper_"))
    {
        m.roughness = 0.8f;
    }
    else if (Contains(name, "Pen_Ink") || Contains(name, "Pen_Plug"))
    {
        m.baseColor = Srgb(0.12f, 0.25f, 0.85f);
    }
    else if (Contains(name, "Transparent") || Contains(name, "InkTube"))
    {
        m.roughness = 0.1f; // not transmissive: a clear lacquered look instead
    }
    else if (name == "Lights")
    {
        m.baseColor = float3(0.9f, 0.74f, 0.35f);
        m.emissionColor = float3(1.0f, 0.75f, 0.35f);
        m.emissionNits = 2000.0f;
    }
    else if (name == "LED")
    {
        m.baseColor = float3(0.9f);
        m.emissionColor = float3(0.55f, 0.85f, 1.0f);
        m.emissionNits = 3000.0f;
    }
    return m;
}

SceneDesc MakePicaPica(const std::filesystem::path& root, std::string* error)
{
    SceneDesc scene;
    scene.name = "picapica";
    bool ok = true;
    auto fail = [&](const std::string& problem)
    {
        if (ok && error)
        {
            *error = problem;
        }
        ok = false;
    };
    // Texture sets the files do not name: the mug's, the books', the crayons' labels and the decals.
    auto textureSet = [&](const std::string& name, const char* color, const char* normal, const char* roughness)
    {
        std::string problem;
        std::optional<TextureImage> c = LoadTextureImage(root / color, &problem);
        std::optional<TextureImage> n = normal ? LoadTextureImage(root / normal, &problem) : std::nullopt;
        std::optional<TextureImage> r = roughness ? LoadTextureImage(root / roughness, &problem) : std::nullopt;
        if (!c || (normal && !n) || (roughness && !r))
        {
            fail(problem);
            return kNoTextures;
        }
        scene.textureSets.push_back(
            PackMaterialTextures(name, &*c, n ? &*n : nullptr, true, r ? &*r : nullptr, 0, nullptr, 0, 1024));
        return u32(scene.textureSets.size() - 1);
    };
    const u32 mug = textureSet("Mug", "pica-pica-seed-coffee-mug/Mug_01_D.tga",
                               "pica-pica-seed-coffee-mug/Mug_01_N.tga", "pica-pica-seed-coffee-mug/Mug_01_R.tga");
    const u32 pages = textureSet("Pages", "pica-pica-book-pile/Paper_Pages_01_D.tga", nullptr, nullptr);
    u32 covers[4];
    for (u32 i = 0; i < 4; ++i)
    {
        covers[i] =
            textureSet(std::format("Cover{}", i + 1),
                       std::format("pica-pica-book-pile/Paper_Book_Cover_0{}_D.tga", i + 1).c_str(), nullptr, nullptr);
    }
    const u32 labels[3] = {
        textureSet("LabelBlue", "pica-pica-floor-junk-clutter-02/Wax_Pastel_Label_Blue_01.png", nullptr, nullptr),
        textureSet("LabelRed", "pica-pica-floor-junk-clutter-02/Wax_Pastel_Label_Red_01.png", nullptr, nullptr),
        textureSet("LabelYellow", "pica-pica-floor-junk-clutter-02/Wax_Pastel_Label_Yellow_01.png", nullptr, nullptr)};
    const u32 caution = textureSet("Caution", "pica-pica-mini-diorama-01/Caution_Decal_01_D.tga", nullptr, nullptr);
    const u32 firstAid =
        textureSet("FirstAid", "pica-pica-mini-diorama-01/First_Aid_Wall_Kit_01_D.tga", nullptr, nullptr);
    const u32 note = textureSet("Note", "pica-pica-mini-diorama-01/StickyNote_02.tga", nullptr, nullptr);
    const u32 keyboard = textureSet("Keyboard", "pica-pica-mini-diorama-01/Decal_Keyboard_01_D.tga", nullptr, nullptr);
    if (!ok)
    {
        return scene;
    }
    auto textured = [](u32 set, float roughness, float cutoff)
    {
        Material m;
        m.baseColor = float3(1.0f);
        m.roughness = roughness;
        m.textures = set;
        m.alphaCutoff = cutoff;
        return m;
    };
    ImportOptions options;
    options.materialFor = [&](std::string_view name) -> std::optional<Material>
    {
        if (name == "Mug_01")
        {
            return textured(mug, 1.0f, 0.0f);
        }
        if (name == "lambert43SG")
        {
            return textured(pages, 0.8f, 0.0f);
        }
        if (name.starts_with("lambert4") && name.size() == 11 && name[8] >= '4' && name[8] <= '7')
        {
            return textured(covers[name[8] - '4'], 0.55f, 0.0f);
        }
        if (name.starts_with("Wax_Pastel_Label_0"))
        {
            return textured(labels[(name.back() - '1') % 3], 0.5f, 0.0f);
        }
        if (name == "Decal_Caution")
        {
            return textured(caution, 0.5f, 0.5f);
        }
        if (name == "Decal_First_Aid_Kit")
        {
            return textured(firstAid, 0.5f, 0.5f);
        }
        if (name == "Decal_Note_01")
        {
            return textured(note, 0.7f, 0.5f);
        }
        if (name == "Decal_Keyboard_01")
        {
            return textured(keyboard, 0.4f, 0.5f);
        }
        return PicaMaterial(name);
    };
    // The decals of the machines (Plastic_Decals) have no texture in the release.
    options.skipMaterial = [](std::string_view name) { return name == "Plastic_Decals"; };
    struct Asset
    {
        const char* file;
        float metresPerUnit; // 0: the file's
        float yaw;           // degrees
        float3 at;
        bool stand; // keep its display stand (the diorama's is its floor)
    };
    // A toy factory on a table top: the diorama in the middle, machines and parts around it, the books
    // (the processing unit on them) and the mug as the giants of this scale.
    const Asset assets[] = {
        {"pica-pica-mini-diorama-01/Mini_Diorama_01.fbx", 0.0f, 0.0f, {0.0f, 0.0f, 0.0f}, true},
        {"pica-pica-machines/Machines.fbx", 0.0f, -25.0f, {0.5f, 0.0f, 0.02f}, false},
        {"pica-pica-factory-central-processing-unit-01/Factory_Central_Processing_Unit_01.fbx",
         0.0f,
         15.0f,
         {-0.55f, 0.058f, 0.02f},
         false}, // on the books
        {"pica-pica-pallet-stack-01/Pallet_Stack_01.fbx", 0.0f, 10.0f, {0.36f, 0.0f, 0.36f}, false},
        {"pica-pica-floor-junk-clutter-01/Floor_Junk_Cluster_01.fbx", 0.0f, -20.0f, {-0.3f, 0.0f, 0.38f}, false},
        {"pica-pica-floor-junk-clutter-02/Floor_Junk_Cluster_02b.fbx", 0.0f, 40.0f, {0.02f, 0.0f, 0.48f}, false},
        {"pica-pica-book-pile/Book_Pile_04.obj", 0.01f, 105.0f, {-0.55f, 0.0f, 0.02f}, true},
        {"pica-pica-seed-coffee-mug/Mug_01.fbx", 0.01f, -60.0f, {0.58f, 0.0f, -0.36f}, true},
    };
    for (const Asset& a : assets)
    {
        options.metresPerUnit = a.metresPerUnit;
        // The stands are the plain blue plates a model was shown on (Mesh4 ... Mesh8).
        options.skipNode = [&a](std::string_view node)
        { return !a.stand && node.starts_with("Mesh") && node.size() <= 6; };
        std::string problem;
        const std::optional<ImportedModel> model = ImportModel(scene, root / a.file, options, &problem);
        if (!model)
        {
            fail(problem);
            return scene;
        }
        PlaceModel(scene, *model, 1.0f, a.yaw, a.at);
    }
    // The robots, several of one model, out and about.
    struct Robot
    {
        float3 at;
        float yaw;
    };
    const Robot robots[] = {{{0.16f, 0.0f, 0.27f}, 200.0f}, {{-0.1f, 0.0f, 0.24f}, 150.0f},
                            {{0.29f, 0.0f, 0.16f}, 250.0f}, {{-0.38f, 0.0f, 0.24f}, 120.0f},
                            {{0.06f, 0.0f, 0.36f}, 175.0f}, {{0.48f, 0.0f, 0.24f}, 230.0f},
                            {{-0.08f, 0.0f, 0.06f}, 90.0f}};
    options.metresPerUnit = 0.0f;
    options.skipNode = nullptr;
    std::string problem;
    const std::optional<ImportedModel> robot =
        ImportModel(scene, root / "pica-pica-robot-01/Robot_01.fbx", options, &problem);
    if (!robot)
    {
        fail(problem);
        return scene;
    }
    // One import, the others instances of its meshes.
    const std::vector<Instance> original(scene.instances.begin() + robot->firstInstance,
                                         scene.instances.begin() + robot->firstInstance + robot->instanceCount);
    for (size_t i = 0; i < std::size(robots); ++i)
    {
        ImportedModel copy = *robot;
        if (i > 0)
        {
            copy.firstInstance = u32(scene.instances.size());
            scene.instances.insert(scene.instances.end(), original.begin(), original.end());
        }
        PlaceModel(scene, copy, 1.0f, robots[i].yaw, robots[i].at);
    }
    // The table top.
    const u32 table = AddMaterial(scene, {.name = "Table", .baseColor = Srgb(0.82f, 0.8f, 0.76f), .roughness = 0.5f});
    AddInstance(scene, "Table",
                AddMesh(scene, MakeQuad("Table", {-20.0f, 0.0f, 20.0f}, {20.0f, 0.0f, 20.0f}, {20.0f, 0.0f, -20.0f},
                                        {-20.0f, 0.0f, -20.0f}, {0.0f, 1.0f, 0.0f})),
                table);
    AddSun(scene, 35.0f, 225.0f);
    LookAt(scene.camera, {0.32f, 0.2f, 0.95f}, {-0.02f, 0.05f, 0.0f});
    scene.camera.verticalFov = 0.8f;
    scene.camera.ev100 = 14.0f;
    return scene;
}

// --- sponza ----------------------------------------------------------------------------------------
SceneDesc MakeSponza(const std::filesystem::path& root, std::string* error)
{
    SceneDesc scene;
    scene.name = "sponza";
    ImportOptions options;
    options.maxTextureSize = 1024;
    if (!ImportModel(scene, root / "Sponza/Sponza.gltf", options, error))
    {
        return scene;
    }
    // Every material of the file scales its texture by 0.588 (a constant diffuse factor the original
    // export carried): its stone then reflects 10-20%, where limestone reflects 40-60%, and the light
    // that reaches the arcades only by bouncing (most of it) falls by that factor per bounce. The
    // textures alone (stone 25-36%) are kept.
    for (Material& m : scene.materials)
    {
        if (m.textures != kNoTextures)
        {
            m.baseColor = float3(1.0f);
        }
    }
    AddSun(scene, 62.0f, 110.0f);
    LookAt(scene.camera, {-10.5f, 1.7f, -0.4f}, {4.0f, 3.2f, 0.6f});
    scene.camera.verticalFov = 1.0f;
    scene.camera.ev100 = 11.0f; // the arcades' shade fills the view
    return scene;
}

// --- zorah -----------------------------------------------------------------------------------------
// The geometry export of NVIDIA's RTX Kit Zorah sample (MIT): a palace courtyard of 1.6 billion triangles
// (19 billion instanced) in 2068 meshes, clustered at many levels of detail (ClusterGeometry.h). The
// file has positions only and material names: these make physically based materials of the names.

// Still water, the ponds' and the fountains': a smooth surface's reflection over a dark base, the light that the
// water and the floor under it send back through the surface. A mirror (Material::mirror) where the mirror feature
// draws the reflection, which reads ordinary meshes only: clustered ones keep the path tracer's.
Material ZorahWater(bool mirror)
{
    Material m;
    m.name = "Water";
    m.baseColor = Srgb(0.1f, 0.17f, 0.16f);
    m.roughness = 0.03f;
    m.mirror = mirror;
    // A breeze's ripples on the ponds; the fountains' basins, stirred by their jets, more.
    m.ripples = mirror ? 0.05f : 0.08f;
    return m;
}

Material ZorahMaterial(std::string_view name)
{
    if (name.starts_with("Water")) // the fountains' water (WaterMID_1, WaterMID_4), clustered meshes
    {
        return ZorahWater(false);
    }
    struct Look
    {
        std::string_view word;
        float3 srgb;
        float roughness;
        float metallic;
    };
    // The most specific word first; the colours are those of the demo's published renders and asset sheets.
    // Ornamental metal (most grates, rails, lamps) is gilded brass, as the many gold parts beside it: grey steel at
    // this roughness mirrored the dark arcades and read as black patches. The grilles, the portals' slender columns
    // and the fire pots are patinated bronze, as in the demo, the dormers' caps slate. A clustered mesh emits no
    // light (docs/architecture.md §8.22): the lamps' glass and the fire pots' coal are unlit.
    static const Look kLooks[] = {
        // Glass, mirrors, the fountain's orb.
        {"Mirror", {0.92f, 0.92f, 0.9f}, 0.04f, 1.0f}, // the walls' and portals' mirrors, the dormers' glass
        {"StainedGlass", {0.12f, 0.22f, 0.45f}, 0.05f, 0.0f},
        {"Glass", {0.62f, 0.42f, 0.16f}, 0.1f, 0.0f}, // the lamps' amber glass
        {"EmissiveSphericalLamp", {0.62f, 0.42f, 0.16f}, 0.1f, 0.0f},
        {"Fountain_Rings_Gem", {0.5f, 0.04f, 0.06f}, 0.05f, 0.0f},
        {"Fountain_Rings", {1.0f, 0.86f, 0.57f}, 0.25f, 1.0f},
        {"CourtyardFountain_Sphere", {0.1f, 0.17f, 0.16f}, 0.03f, 0.0f}, // a ball of water
        // Fabrics: dragon kites of brown leather, peacock silk ribbons, teal banners, canvas awnings.
        {"Kite_VAT_Cloth", {0.44f, 0.28f, 0.15f}, 0.7f, 0.0f},
        {"Kite_VAT_Ropes", {0.72f, 0.66f, 0.55f}, 0.8f, 0.0f},
        {"Kite_Frame", {0.28f, 0.2f, 0.13f}, 0.6f, 0.0f},
        {"Ribbon", {0.07f, 0.36f, 0.45f}, 0.35f, 0.0f},
        {"FlagStaff", {0.9f, 0.76f, 0.5f}, 0.35f, 1.0f},
        {"Flag", {0.12f, 0.42f, 0.47f}, 0.6f, 0.0f},
        {"Banner", {0.12f, 0.42f, 0.47f}, 0.6f, 0.0f},
        {"Cape", {0.12f, 0.42f, 0.47f}, 0.6f, 0.0f},
        {"Tarp", {0.8f, 0.74f, 0.62f}, 0.8f, 0.0f},
        // Metal.
        {"FloatingBowl", {0.92f, 0.76f, 0.46f}, 0.3f, 1.0f},
        {"Coal", {0.04f, 0.04f, 0.04f}, 0.9f, 0.0f},
        {"FirePot", {0.42f, 0.36f, 0.27f}, 0.45f, 1.0f},
        {"FireGrate", {0.42f, 0.36f, 0.27f}, 0.45f, 1.0f},
        {"A1_Candles", {0.88f, 0.82f, 0.68f}, 0.5f, 0.0f}, // wax
        {"CandlesHanging", {0.92f, 0.76f, 0.46f}, 0.3f, 1.0f},
        {"Incen", {0.6f, 0.6f, 0.58f}, 0.35f, 1.0f}, // the incense holders' silver
        {"MetalGrate", {0.42f, 0.36f, 0.27f}, 0.45f, 1.0f},
        {"VerticalGrate", {0.42f, 0.36f, 0.27f}, 0.45f, 1.0f},
        {"ColumnPart1_Metal", {0.42f, 0.36f, 0.27f}, 0.45f, 1.0f},
        {"ColumnPart3_Metal", {0.42f, 0.36f, 0.27f}, 0.45f, 1.0f},
        {"Lucarne_Metal", {0.42f, 0.47f, 0.52f}, 0.55f, 0.0f},
        // Stone: pale limestone, grey-white and green marble (its floor inlaid with gold), a turquoise fountain.
        {"MarbleFloor", {0.2f, 0.42f, 0.38f}, 0.15f, 0.0f},
        {"MarbleDarkGrey", {0.16f, 0.16f, 0.17f}, 0.2f, 0.0f},
        {"Marble", {0.77f, 0.78f, 0.78f}, 0.25f, 0.0f},     // the facades' grey-white slabs
        {"Mosaic_Wall", {0.82f, 0.62f, 0.3f}, 0.35f, 0.5f}, // the facades' gilded mosaics
        {"Fountain_Mid2_White", {0.86f, 0.84f, 0.79f}, 0.22f, 0.0f},
        {"Courtyard_Fountain", {0.36f, 0.6f, 0.64f}, 0.2f, 0.0f},
        {"Gold", {1.0f, 0.86f, 0.57f}, 0.3f, 1.0f},
        {"Copper", {0.3f, 0.4f, 0.45f}, 0.5f, 0.0f}, // oxidised: a blue-green patina
        {"Oxidised", {0.3f, 0.4f, 0.45f}, 0.5f, 0.0f},
        {"Grate", {0.94f, 0.84f, 0.6f}, 0.5f, 1.0f},
        {"Metal", {0.94f, 0.84f, 0.6f}, 0.45f, 1.0f},
        {"Iron", {0.62f, 0.6f, 0.56f}, 0.6f, 1.0f},
        {"HandRail", {0.94f, 0.84f, 0.6f}, 0.45f, 1.0f},
        {"Lamp", {0.94f, 0.84f, 0.6f}, 0.45f, 1.0f},
        {"Guard", {0.62f, 0.52f, 0.38f}, 0.4f, 1.0f}, // the guards' bronze armour
        {"TreeOrnament", {1.0f, 0.86f, 0.57f}, 0.3f, 1.0f},
        // Roofs of slate round the copper's patina, the dome and the dormers of grey-white stone.
        {"Roof", {0.42f, 0.47f, 0.52f}, 0.55f, 0.0f},
        {"Courtyard_Dome", {0.72f, 0.73f, 0.73f}, 0.5f, 0.0f},
        {"Lucarne_Stone", {0.8f, 0.8f, 0.78f}, 0.55f, 0.0f},
        {"TreePlatform", {0.76f, 0.72f, 0.64f}, 0.65f, 0.0f}, // stone, the trees' planters
        // Plants and ground; MI_Leaves are the fallen leaves of the leaf piles. The potted palms (Howea, Dypsis,
        // Strelitzia) and ferns (Dryopteris) are named by their species.
        {"MI_Leaves", {0.5f, 0.36f, 0.2f}, 0.7f, 0.0f},
        {"DryLEaves", {0.5f, 0.38f, 0.22f}, 0.7f, 0.0f},
        {"LeafPile", {0.5f, 0.38f, 0.22f}, 0.7f, 0.0f},
        {"Flower", {0.62f, 0.36f, 0.42f}, 0.6f, 0.0f},
        {"Bark", {0.33f, 0.27f, 0.21f}, 0.85f, 0.0f},
        {"Trunk", {0.33f, 0.27f, 0.21f}, 0.85f, 0.0f},
        {"Roots", {0.33f, 0.27f, 0.21f}, 0.85f, 0.0f},
        {"Howea", {0.2f, 0.35f, 0.13f}, 0.55f, 0.0f},
        {"Dypsis", {0.26f, 0.4f, 0.15f}, 0.55f, 0.0f},
        {"Strelitzia", {0.2f, 0.36f, 0.16f}, 0.55f, 0.0f},
        {"Dryopteris", {0.22f, 0.38f, 0.14f}, 0.6f, 0.0f},
        {"WoodSorrel", {0.24f, 0.4f, 0.14f}, 0.6f, 0.0f},
        {"Hedge", {0.2f, 0.33f, 0.12f}, 0.65f, 0.0f},
        {"Bush", {0.22f, 0.36f, 0.13f}, 0.65f, 0.0f},
        {"Leaves", {0.2f, 0.34f, 0.12f}, 0.6f, 0.0f},
        {"Leaf", {0.2f, 0.34f, 0.12f}, 0.6f, 0.0f},
        {"Grass", {0.27f, 0.4f, 0.14f}, 0.7f, 0.0f},
        {"Algae", {0.35f, 0.42f, 0.25f}, 0.7f, 0.0f},
        {"Tree", {0.24f, 0.36f, 0.14f}, 0.65f, 0.0f},
        {"Soil", {0.33f, 0.27f, 0.22f}, 0.9f, 0.0f},
        {"Dirt", {0.36f, 0.3f, 0.24f}, 0.9f, 0.0f},
        {"Wood", {0.42f, 0.3f, 0.2f}, 0.75f, 0.0f},
        {"Branches", {0.4f, 0.3f, 0.2f}, 0.8f, 0.0f},
        {"Firewood", {0.4f, 0.3f, 0.2f}, 0.8f, 0.0f},
        {"Stem", {0.3f, 0.36f, 0.18f}, 0.7f, 0.0f},
        {"Palm", {0.22f, 0.36f, 0.14f}, 0.55f, 0.0f},
        {"Mountain", {0.8f, 0.81f, 0.84f}, 0.85f, 0.0f}, // snow and rock
        {"StoneFloor", {0.7f, 0.67f, 0.61f}, 0.7f, 0.0f},
        {"Stairs", {0.74f, 0.7f, 0.62f}, 0.7f, 0.0f},
    };
    Material m;
    m.baseColor = Srgb(0.76f, 0.72f, 0.64f); // limestone: walls, arches, columns, cornices
    m.roughness = 0.65f;
    for (const Look& look : kLooks)
    {
        if (Contains(name, look.word))
        {
            m.baseColor = Srgb(look.srgb.x, look.srgb.y, look.srgb.z);
            m.roughness = look.roughness;
            m.metallic = look.metallic;
            break;
        }
    }
    // Plants (opaque blades of ground cover and hedges among them) and the cards of the leaf piles (up to 30 cm deep)
    // are loose: the simulated leaves settle in among them, where a leaf tumbled from card to card for seconds, never
    // at rest. Trunks, bark, stems and roots hold them, and so do the planters' stone ("Plant_", not "Plant": as
    // loose, their rims let the leaves that lay on them through to nothing).
    static constexpr std::string_view kLoose[] = {"Leaves",     "Leaf",       "Grass",  "Hedge",  "Bush",
                                                  "Plant_",     "Branches",   "Howea",  "Dypsis", "Strelitzia",
                                                  "Dryopteris", "WoodSorrel", "Flower", "Palm"};
    static constexpr std::string_view kFirm[] = {"Trunk", "Bark", "Stem", "Root"};
    m.foliage = std::ranges::any_of(kLoose, [&](std::string_view w) { return Contains(name, w); }) &&
                std::ranges::none_of(kFirm, [&](std::string_view w) { return Contains(name, w); });
    return m;
}

// Whether all of a clustered instance's mesh is of one material.
bool AllOfMaterial(const SceneDesc& scene, const ClusterInstance& in, std::string_view material)
{
    const std::vector<u32>& parts = scene.clusterGeometry->meshes[in.mesh].partMaterials;
    return !parts.empty() && std::ranges::all_of(parts, [&](u32 part)
                                                 { return scene.materials[in.materialBase + part].name == material; });
}

// The demo's water bodies (three reflection ponds, the sunken pond round the central fountain) came as boxes of its
// placeholder material named after the component that made them, their tops the water's surface (the floating
// bowls rest on it): each becomes that surface, a quad of still water. Some came two or three times over. Returns
// the surfaces.
std::vector<std::array<float3, 4>> AddZorahWater(SceneDesc& scene)
{
    const ClusterGeometry& geometry = *scene.clusterGeometry;
    auto waterBox = [&](const ClusterInstance& in)
    { return in.name == "CustomMeshComponent" && AllOfMaterial(scene, in, "Placeholder"); };
    std::vector<std::array<float3, 4>> surfaces;
    for (const ClusterInstance& in : scene.clusterInstances)
    {
        if (!waterBox(in))
        {
            continue;
        }
        const float3 lo = geometry.meshes[in.mesh].boundsMin;
        const float3 hi = geometry.meshes[in.mesh].boundsMax;
        const std::array<float3, 4> top = {TransformPoint(in.transform, float3(lo.x, hi.y, lo.z)),
                                           TransformPoint(in.transform, float3(hi.x, hi.y, lo.z)),
                                           TransformPoint(in.transform, float3(hi.x, hi.y, hi.z)),
                                           TransformPoint(in.transform, float3(lo.x, hi.y, hi.z))};
        auto same = [&](const std::array<float3, 4>& s)
        { return hlsl::length(s[0] - top[0]) + hlsl::length(s[2] - top[2]) < 1e-3f; };
        if (std::ranges::none_of(surfaces, same))
        {
            surfaces.push_back(top);
        }
    }
    std::erase_if(scene.clusterInstances, waterBox);
    if (surfaces.empty())
    {
        return surfaces;
    }
    const u32 water = AddMaterial(scene, ZorahWater(true));
    for (const std::array<float3, 4>& s : surfaces)
    {
        const std::string name = std::format("Water{}", scene.meshes.size());
        AddInstance(scene, name, AddMesh(scene, MakeQuad(name, s[0], s[1], s[2], s[3], float3(0.0f, 1.0f, 0.0f))),
                    water);
    }
    return surfaces;
}

// The demo's fallen leaves came as patches of a few hundred modelled dry leaves each, over its terraces, planters and
// walks: each becomes leaves the dynamics move (Dynamics.h, docs/architecture.md §8.28), over the ellipse in its
// footprint, as dense as a carpet with gaps in it (kLeavesPerSquareMetre, fewer where they would pass kMaxLeaves).
// Besides them, single leaves strewn over its floors and steps came as meshes of thousands (material MI_Leaves alone,
// read as triangles at the import: `strewn`): each of their leaves becomes one the dynamics move where it lay, of the
// kind closest to its shape (LeafPosesOf, PlaceLeaves; some 21000, a share of them at random where they would pass
// kMaxStrewn). Those modelled into one mesh with twigs (MI_SmallWoodenBranches_A) stay as they are. Returns how many.
u32 AddZorahLeaves(SceneDesc& scene, const std::map<u32, ImportedClusters::Triangles>& strewn)
{
    constexpr u32 kMaxStrewn = 24000;
    constexpr float kLeavesPerSquareMetre = 260.0f;
    constexpr float kMaxLeaves = 20000.0f;
    const ClusterGeometry& geometry = *scene.clusterGeometry;
    auto dryLeaves = [&](const ClusterInstance& in)
    {
        const std::vector<u32>& parts = geometry.meshes[in.mesh].partMaterials;
        return !parts.empty() &&
               std::ranges::all_of(parts,
                                   [&](u32 part)
                                   {
                                       const std::string& name = scene.materials[in.materialBase + part].name;
                                       return Contains(name, "DryLEaves") || Contains(name, "DryLeaves");
                                   });
    };
    std::vector<LeafPatch> patches;
    float area = 0.0f;
    for (const ClusterInstance& in : scene.clusterInstances)
    {
        if (!dryLeaves(in))
        {
            continue;
        }
        const float3 lo = geometry.meshes[in.mesh].boundsMin;
        const float3 hi = geometry.meshes[in.mesh].boundsMax;
        const float3 middle((lo.x + hi.x) * 0.5f, hi.y, (lo.z + hi.z) * 0.5f);
        const float3 centre = TransformPoint(in.transform, middle);
        const float3 u = TransformPoint(in.transform, middle + float3((hi.x - lo.x) * 0.5f, 0.0f, 0.0f)) - centre;
        const float3 v = TransformPoint(in.transform, middle + float3(0.0f, 0.0f, (hi.z - lo.z) * 0.5f)) - centre;
        LeafPatch patch;
        patch.centre = centre + float3(0.0f, 0.3f, 0.0f); // dropped from just above the patch
        patch.reach = 1.0f; // onto what the patch lay on: the ellipse's edge past a ledge drops none to the valley
        patch.u = hlsl::float2(u.x, u.z);
        patch.v = hlsl::float2(v.x, v.z);
        const float patchArea = std::numbers::pi_v<float> * std::abs(u.x * v.z - u.z * v.x);
        patch.count = u32(patchArea * kLeavesPerSquareMetre + 0.5f);
        area += patchArea;
        patches.push_back(patch);
    }
    std::erase_if(scene.clusterInstances, dryLeaves);
    // The strewn leaves where they lay.
    std::vector<LeafPose> poses;
    for (const ClusterInstance& in : scene.clusterInstances)
    {
        const auto at = strewn.find(in.mesh);
        if (at != strewn.end())
        {
            const std::vector<LeafPose> mesh = LeafPosesOf(at->second.positions, at->second.indices, in.transform);
            poses.insert(poses.end(), mesh.begin(), mesh.end());
        }
    }
    const size_t pieces = poses.size();
    std::erase_if(scene.clusterInstances, [&](const ClusterInstance& in) { return strewn.contains(in.mesh); });
    if (pieces > kMaxStrewn)
    {
        const float keep = float(kMaxStrewn) / float(pieces);
        detail::Random random(0x57e1u);
        std::erase_if(poses, [&](const LeafPose&) { return random.Next() >= keep; });
    }
    const float total = area * kLeavesPerSquareMetre;
    if (total > kMaxLeaves)
    {
        for (LeafPatch& patch : patches)
        {
            patch.count = u32(float(patch.count) * kMaxLeaves / total);
        }
    }
    if (patches.empty() && poses.empty())
    {
        return 0;
    }
    const u32 before = scene.dynamics.leafCount;
    const LeafKinds kinds = AddLeafKinds(scene);
    ScatterLeaves(scene, kinds, patches, 0x1eafu);
    const u32 scattered = scene.dynamics.leafCount - before;
    PlaceLeaves(scene, kinds, poses, 0.3f, 0x57e2u);
    AIR_LOG(Info, "Scene",
            "'{}': {} leaf patches ({:.1f} square metres) became {} leaves the dynamics move, {} meshes of strewn "
            "leaves {} more where they lay ({} found)",
            scene.name, patches.size(), area, scattered, strewn.size(), scene.dynamics.leafCount - before - scattered,
            pieces);
    return scene.dynamics.leafCount - before;
}

SceneDesc MakeZorahScene(const std::filesystem::path& root, std::string* error, bool mountains)
{
    SceneDesc scene;
    scene.name = mountains ? "zorah" : "zorah_courtyard";
    ClusterImportOptions options;
    options.materialFor = ZorahMaterial;
    // Fog cards are volumes' stand-ins of the demo and decals its dirt, both blended through their textures: without
    // those, walls and dark slabs over the stone.
    options.skipNode = [mountains](std::string_view node) {
        return node.starts_with("FogCard") || Contains(node, "Decal") ||
               (!mountains && node.starts_with("SM_Mountains"));
    };
    // The fallen leaves strewn over floors and steps, which become leaves the dynamics move (AddZorahLeaves).
    options.readMeshesOf = [](std::string_view material) { return material == "MI_Leaves"; };
    const std::optional<ImportedClusters> imported =
        ImportClusteredModel(scene, root / "zorah_main_public.v2.gltf", options, error);
    if (!imported)
    {
        return scene;
    }
    const std::vector<std::array<float3, 4>> ponds = AddZorahWater(scene);
    // Cards of an animated texture (flickering reflections, as their material's name says) by its lamps and pools.
    std::erase_if(scene.clusterInstances,
                  [&](const ClusterInstance& in) { return AllOfMaterial(scene, in, "M_Subuvreflections_01"); });
    // The demo's ponds hold water lilies among the floating bowls, which its public export leaves out: instances of
    // the templates made from photos where they are built, else meshes made here.
    std::string lilyProblem;
    const std::optional<SceneDesc> lilies = ponds.empty() ? std::nullopt : LoadLilyModels(&lilyProblem);
    if (!ponds.empty() && !lilies)
    {
        AIR_LOG(Info, "Scene", "'{}': lily pads made here: {}", scene.name, lilyProblem);
    }
    const size_t meshesBefore = scene.meshes.size();
    const size_t instancesBefore = scene.instances.size();
    u32 pads = 0;
    for (size_t i = 0; i < ponds.size(); ++i)
    {
        pads += AddLilyPads(scene, ponds[i], 0x7ad5u + i, lilies ? &*lilies : nullptr);
    }
    size_t triangles = 0;
    for (size_t i = instancesBefore; i < scene.instances.size(); ++i)
    {
        triangles += scene.meshes[scene.instances[i].mesh].indices.size() / 3;
    }
    AIR_LOG(Info, "Scene", "'{}': {} lily pads on {} ponds ({}), {} instances of {} meshes, {} triangles", scene.name,
            pads, ponds.size(), lilies ? "templates made from photos" : "made here",
            scene.instances.size() - instancesBefore, scene.meshes.size() - meshesBefore, triangles);
    // The leaves last (the dynamics keep them at the end of the instances), stirred by a light breeze's gusts.
    AddZorahLeaves(scene, imported->meshTriangles);
    scene.dynamics.wind.speed = 4.0f;
    scene.dynamics.wind.heading = 35.0f;
    // The demo's view and sun (its configuration file): eye, target, 60 degrees; sun towards (0.6, 0.7, 0.36). The
    // air of a mountain valley's summer day, hazy enough to pale the sky and fade the mountains. A depth of 0.4
    // veiled the courtyard itself: its shade's darkest pixels showed at 35 of 255 (24 at 0.2) and its upper floors
    // read washed out. The exposure is the view's, framed by a shaded arcade: views of sunlit stone alone take one
    // stop less light (EV100 13.5).
    AddSun(scene, 45.0f, 59.0f);
    scene.sky.aerosolDepth = 0.25f;
    LookAt(scene.camera, {55.34291f, 6.4527273f, 0.32432523f}, {46.38051f, 5.7994967f, 0.5308178f});
    scene.camera.verticalFov = 60.0f * std::numbers::pi_v<float> / 180.0f;
    scene.camera.ev100 = 12.5f;
    return scene;
}

SceneDesc MakeZorah(const std::filesystem::path& root, std::string* error)
{
    return MakeZorahScene(root, error, true);
}

SceneDesc MakeZorahCourtyard(const std::filesystem::path& root, std::string* error)
{
    return MakeZorahScene(root, error, false);
}

struct FileScene
{
    std::string_view name;
    SceneDesc (*make)(const std::filesystem::path& root, std::string* error);
    std::string_view assets; // their folder in the assets directory (empty: the name)
};

const FileScene kFileScenes[] = {
    {"picapica", MakePicaPica, {}},
    {"sponza", MakeSponza, {}},
    {"zorah", MakeZorah, {}},
    {"zorah_courtyard", MakeZorahCourtyard, "zorah"},
};

} // namespace

void PlaceModel(SceneDesc& scene, const ImportedModel& model, float scale, float yawDegrees, float3 at)
{
    const float yaw = yawDegrees * std::numbers::pi_v<float> / 180.0f;
    const float c = std::cos(yaw) * scale;
    const float s = std::sin(yaw) * scale;
    const float turn[3][4] = {{c, 0.0f, s, 0.0f}, {0.0f, scale, 0.0f, 0.0f}, {-s, 0.0f, c, 0.0f}};
    float3 lo(1e30f);
    float3 hi(-1e30f);
    for (u32 i = model.firstInstance; i < model.firstInstance + model.instanceCount; ++i)
    {
        Instance& instance = scene.instances[i];
        float moved[3][4];
        for (int r = 0; r < 3; ++r)
        {
            for (int k = 0; k < 4; ++k)
            {
                moved[r][k] = turn[r][0] * instance.transform[0][k] + turn[r][1] * instance.transform[1][k] +
                              turn[r][2] * instance.transform[2][k];
            }
        }
        std::memcpy(instance.transform, moved, sizeof(moved));
        for (const gpu::Vertex& v : scene.meshes[instance.mesh].vertices)
        {
            const float3 p = TransformPoint(instance.transform, v.position);
            lo = hlsl::min(lo, p);
            hi = hlsl::max(hi, p);
        }
    }
    const float3 offset = at - float3((lo.x + hi.x) * 0.5f, lo.y, (lo.z + hi.z) * 0.5f);
    for (u32 i = model.firstInstance; i < model.firstInstance + model.instanceCount; ++i)
    {
        Instance& instance = scene.instances[i];
        instance.transform[0][3] += offset.x;
        instance.transform[1][3] += offset.y;
        instance.transform[2][3] += offset.z;
    }
}

std::vector<std::string> FileSceneNames()
{
    std::vector<std::string> names;
    for (const FileScene& scene : kFileScenes)
    {
        names.emplace_back(scene.name);
    }
    return names;
}

std::optional<SceneDesc> MakeFileScene(std::string_view name, std::string* error)
{
    for (const FileScene& scene : kFileScenes)
    {
        if (name != scene.name)
        {
            continue;
        }
        const std::string_view folder = scene.assets.empty() ? scene.name : scene.assets;
        const std::filesystem::path root = SceneAssetsDirectory() / folder;
        std::error_code ec;
        if (!std::filesystem::exists(root / ".complete", ec))
        {
            if (error)
            {
                *error = std::format("scene '{}' needs its assets in {}: run `python3 tools/air.py fetch-scenes {}`",
                                     name, root.string(), folder);
            }
            return std::nullopt;
        }
        std::string problem;
        SceneDesc desc = scene.make(root, &problem);
        if (!problem.empty())
        {
            if (error)
            {
                *error = std::format("scene '{}': {}", name, problem);
            }
            return std::nullopt;
        }
        return desc;
    }
    if (error)
    {
        *error = std::format("unknown scene '{}'", name);
    }
    return std::nullopt;
}

std::vector<std::string> SceneNames()
{
    std::vector<std::string> names;
    for (std::string& name : BuiltinSceneNames())
    {
        if (!IsTestScene(name))
        {
            names.push_back(std::move(name));
        }
    }
    for (std::string& name : FileSceneNames())
    {
        names.push_back(std::move(name));
    }
    return names;
}

std::optional<SceneDesc> MakeModelScene(const std::filesystem::path& file, std::string* error)
{
    SceneDesc scene;
    scene.name = file.stem().string();
    const std::optional<ImportedModel> model = ImportModel(scene, file, {}, error);
    if (!model)
    {
        return std::nullopt;
    }
    auto number = [](const json::Value& object, const char* key, float fallback)
    {
        const json::Value* v = object.Find(key);
        return v ? float(v->AsNumber(fallback)) : fallback;
    };
    const json::Value& settings = model->settings;
    if (model->sun)
    {
        constexpr float kDegrees = 180.0f / std::numbers::pi_v<float>;
        const float3 d = *model->sun;
        AddSun(scene, std::asin(std::clamp(d.y, -1.0f, 1.0f)) * kDegrees, std::atan2(d.x, d.z) * kDegrees);
        scene.sky.sunAngularRadius = number(model->sunSettings, "angularRadius", scene.sky.sunAngularRadius);
        scene.sky.aerosolDepth = number(settings, "aerosolDepth", scene.sky.aerosolDepth);
        scene.sky.altitude = number(settings, "altitude", scene.sky.altitude);
        scene.sky.groundAlbedo = number(settings, "groundAlbedo", scene.sky.groundAlbedo);
        if (const json::Value* clouds = settings.Find("clouds"); clouds && clouds->IsObject())
        {
            scene.clouds.enabled = true;
            scene.clouds.coverage = number(*clouds, "coverage", scene.clouds.coverage);
            scene.clouds.bottom = number(*clouds, "bottom", scene.clouds.bottom);
            scene.clouds.top = std::max(number(*clouds, "top", scene.clouds.top), scene.clouds.bottom + 100.0f);
            scene.clouds.towering = number(*clouds, "towering", scene.clouds.towering);
        }
    }
    else
    {
        // Without a sun: the uniform environment the settings give (nits), else an overcast one.
        const json::Value* environment = settings.Find("environment");
        const bool given = environment && environment->AsArray().size() == 3;
        scene.environment =
            given ? float3(float(environment->AsArray()[0].AsNumber()), float(environment->AsArray()[1].AsNumber()),
                           float(environment->AsArray()[2].AsNumber()))
                  : float3(1000.0f);
    }
    if (model->camera)
    {
        scene.camera = *model->camera;
    }
    else
    {
        // A view of the whole model from above one corner.
        const float3 centre = (model->boundsMin + model->boundsMax) * 0.5f;
        const float radius = std::max(hlsl::length(model->boundsMax - model->boundsMin) * 0.5f, 0.01f);
        LookAt(scene.camera, centre + hlsl::normalize(float3(0.8f, 0.5f, 1.2f)) * radius * 2.2f, centre);
        scene.camera.verticalFov = 0.7f;
    }
    scene.camera.ev100 = number(settings, "ev100", model->sun ? 14.0f : 10.0f);
    return scene;
}

std::optional<SceneDesc> MakeScene(std::string_view name, std::string* error)
{
    if (IsModelFile(name))
    {
        return MakeModelScene(std::string(name), error);
    }
    if (std::optional<SceneDesc> builtin = MakeBuiltinScene(name))
    {
        return builtin;
    }
    return MakeFileScene(name, error);
}

} // namespace air::renderer
