#pragma once

// Deterministic optical fixtures. Separate the closed dielectric test from the thin-pane
// benchmarks so that a water kernel cannot change which passes the latter exercise.
#include "SceneBuilders.h"
#include "air/renderer/Glass.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

namespace air::renderer::detail
{
namespace glass
{

// Reuse the same box, sheet and sphere BLAS for all instances of a shape. The opaque
// controls keep the exact same geometry, transforms, material indices and mover slots.
struct Set
{
    SceneDesc scene;
    bool opaque;
    u32 box;
    u32 sheet;
    u32 sphere;
    u32 frame;
    u32 stone;
    u32 floor;

    Set(const char* name, bool control) : opaque(control)
    {
        scene.name = name;
        scene.sky = {.physical = true, .sunElevation = 26.0f, .sunAzimuth = -28.0f};
        scene.camera.ev100 = 14.0f;
        scene.camera.verticalFov = 40.0f * std::numbers::pi_v<float> / 180.0f;
        box = AddMesh(scene, MakeBox("Box", {0.5f, 0.5f, 0.5f}));
        sheet = AddMesh(
            scene, MakeQuad("Pane", {-0.5f, -0.5f, 0}, {0.5f, -0.5f, 0}, {0.5f, 0.5f, 0}, {-0.5f, 0.5f, 0}, {0, 0, 1}));
        sphere = AddMesh(scene, MakeSphere("Sphere", 0.5f, 32));
        frame = Paint("Lacquered iron", {0.045f, 0.078f, 0.075f}, 0.33f, 0.35f);
        stone = Paint("Limestone", {0.61f, 0.54f, 0.43f}, 0.83f);
        scene.textureSets.push_back(MakePavingTextures(256));
        floor =
            AddMaterial(scene, {.name = "Setts", .baseColor = {1, 1, 1}, .roughness = 1, .textures = 0, .uvScale = 10});
    }

    u32 Paint(const char* name, float3 colour, float roughness, float metallic = 0)
    {
        return AddMaterial(scene, {.name = name, .baseColor = colour, .roughness = roughness, .metallic = metallic});
    }

    u32 Pane(const char* name, float3 tint, float roughness)
    {
        const u32 id = Paint(name, tint, roughness);
        if (!opaque)
            SetThinGlass(scene.materials[id]);
        return id;
    }

    Instance& Place(const char* name, u32 mesh, u32 material, float3 center, float3 size)
    {
        auto& i = AddInstance(scene, name, mesh, material);
        SetTransform(i, center);
        i.transform[0][0] = size.x;
        i.transform[1][1] = size.y;
        i.transform[2][2] = size.z;
        return i;
    }

    void Box(const char* name, u32 material, float3 center, float3 size) { Place(name, box, material, center, size); }

    void Ground()
    {
        Box("Footway", floor, {0, -0.10f, 4}, {26, 0.20f, 26});
        // The reflected building is behind the camera. The sun clears its roof.
        const u32 brick = Paint("Oxide", {0.38f, 0.105f, 0.056f}, 0.72f);
        Box("Opposite wall", brick, {0, 1.55f, 13}, {23, 3.1f, 0.3f});
        Box("Cornice", stone, {0, 3.1f, 12.84f}, {23, 0.19f, 0.24f});
        for (int i = -4; i <= 4; ++i)
        {
            const float x = float(i) * 2.45f;
            Box("Recess", frame, {x, 1.43f, 12.83f}, {1.48f, 2.18f, 0.08f});
            Box("Sill", stone, {x, 0.32f, 12.80f}, {1.72f, 0.13f, 0.18f});
            Box("Transom", stone, {x, 1.96f, 12.77f}, {1.48f, 0.06f, 0.06f});
        }
    }
};

inline SceneDesc Showroom(bool opaque)
{
    Set s(opaque ? "glass_opaque" : "glass", opaque);
    s.scene.camera.position = {0, 1.4f, 4.5f};
    s.Ground();
    const u32 clear = s.Pane("Low iron", {0.98f, 0.989f, 0.985f}, 0.03f);
    const u32 blue = s.Pane("Sea green", {0.44f, 0.78f, 0.73f}, 0.065f);
    const u32 amber = s.Pane("Amber", {0.85f, 0.53f, 0.26f}, 0.23f);
    const u32 ochre = s.Paint("Ochre enamel", {0.94f, 0.31f, 0.045f}, 0.28f);
    const u32 navy = s.Paint("Indigo", {0.032f, 0.084f, 0.18f}, 0.46f);
    const u32 cream = s.Paint("Canvas", {0.82f, 0.76f, 0.56f}, 0.69f);
    const u32 brass = s.Paint("Brass", {0.78f, 0.53f, 0.21f}, 0.27f, 1);
    const u32 lamp =
        AddMaterial(s.scene, {.name = "Shelf strip", .emissionColor = {1.0f, 0.72f, 0.47f}, .emissionNits = 6800});
    s.scene.textureSets.push_back(MakeTileTextures(512));
    const u32 wall =
        AddMaterial(s.scene, {.name = "Tile", .baseColor = {1, 1, 1}, .roughness = 1, .textures = 1, .uvScale = 2});
    s.Box("Recess back", wall, {0, 1.39f, -1.88f}, {7.60f, 2.78f, 0.16f});
    s.Box("Roof", s.frame, {0, 2.74f, -0.90f}, {7.60f, 0.20f, 1.96f});
    s.Box("Apron", s.stone, {0, 0.15f, -0.90f}, {7.60f, 0.30f, 1.88f});
    s.Box("Head", s.frame, {0, 2.57f, -0.03f}, {7.60f, 0.14f, 0.17f});
    for (float side : {-1.0f, 1.0f})
    {
        s.Box("Pier", s.stone, {side * 3.19f, 1.40f, -0.065f}, {1.22f, 2.20f, 0.18f});
        s.Box("Return", s.stone, {side * 3.73f, 1.47f, -0.98f}, {0.14f, 2.34f, 1.64f});
    }
    for (float x : {-2.58f, -0.86f, 0.86f, 2.58f})
        s.Box("Mullion", s.frame, {x, 1.40f, 0}, {0.072f, 2.20f, 0.14f});
    for (float y : {0.64f, 1.42f})
        s.Box("Counter", s.frame, {0, y, -1.26f}, {6.84f, 0.064f, 0.92f});

    // Identical displays behind all three sheets make colour, shadow and parallax differences legible.
    const std::array<u32, 3> colors = {ochre, cream, navy};
    const u32 lightMesh = AddMesh(s.scene, MakeQuad("Strip", {-0.54f, 0, -0.06f}, {0.54f, 0, -0.06f}, {0.54f, 0, 0.06f},
                                                    {-0.54f, 0, 0.06f}, {0, -1, 0}));
    for (int bay = -1; bay <= 1; ++bay)
    {
        const float x = 2.15f * float(bay);
        SetTransform(AddInstance(s.scene, "Strip", lightMesh, lamp), {x, 2.37f, -0.94f});
        for (int j = 0; j < 9; ++j)
        {
            const float h = 0.30f + 0.075f * float((j * 7) % 5);
            s.Box("Binding", colors[j % 3], {x - 0.74f + 0.185f * float(j), 0.672f + 0.5f * h, -1.10f},
                  {0.164f, h, 0.34f});
            s.Box("Stamp", brass, {x - 0.74f + 0.185f * float(j), 0.776f, -0.925f}, {0.115f, 0.022f, 0.008f});
        }
        for (int j = 0; j < 3; ++j)
        {
            const float px = x + 0.55f * float(j - 1);
            s.Place("Buoy", s.sphere, colors[j], {px, 1.78f, -1.12f}, {0.38f, 0.58f, 0.38f});
            s.Box("Ferrule", brass, {px, 2.08f, -1.12f}, {0.092f, 0.045f, 0.092f});
            s.Box("Cord", s.frame, {px, 2.37f, -1.12f}, {0.012f, 0.54f, 0.012f});
        }
    }
    s.Place("Clear", s.sheet, clear, {-1.72f, 1.4f, 0}, {1.65f, 2.2f, 1});
    // The middle sheet presents its back to the camera.
    auto& reverse = s.Place("Tinted", s.sheet, blue, {0, 1.4f, 0}, {1.65f, 2.2f, 1});
    reverse.transform[0][0] *= -1;
    reverse.transform[2][2] = -1;
    s.scene.firstMover = u32(s.scene.instances.size());
    s.scene.moverCount = 1;
    s.Place("Sliding pane", s.sheet, amber, {1.72f, 1.4f, 0}, {1.65f, 2.2f, 1});
    return std::move(s.scene);
}

// Revolve an ordered radius/height section around Y. The common vertex at each pole and
// wrapped indexing at the seam make the medium boundary closed, including the inside of the neck.
struct Section
{
    float radius;
    float y;
};
inline Mesh Revolve(const char* name, std::span<const Section> profile)
{
    constexpr u32 sides = 64;
    Mesh mesh;
    mesh.name = name;
    std::vector<u32> rings;
    for (size_t r = 0; r < profile.size(); ++r)
    {
        const auto [radius, y] = profile[r];
        rings.push_back(u32(mesh.vertices.size()));
        const auto& a = profile[r == 0 ? 0 : r - 1];
        const auto& b = profile[std::min(r + 1, profile.size() - 1)];
        const float dr = b.radius - a.radius;
        const float dy = b.y - a.y;
        for (u32 j = 0; j < (radius == 0 ? 1u : sides); ++j)
        {
            const float u = float(j) / float(sides);
            const float theta = u * 2.0f * std::numbers::pi_v<float>;
            const float x = std::cos(theta);
            const float z = std::sin(theta);
            const float3 n = hlsl::normalize(float3{dy * x, -dr, dy * z});
            mesh.vertices.push_back({{radius * x, y, radius * z}, u, n, y});
        }
        if (r == 0)
            continue;
        for (u32 j = 0; j < sides; ++j)
        {
            const u32 k = (j + 1) % sides;
            const u32 p = rings[r - 1], q = rings[r];
            if (radius > 0)
                mesh.indices.insert(mesh.indices.end(), {p + (a.radius > 0 ? j : 0), q + j, q + k});
            if (a.radius > 0)
                mesh.indices.insert(mesh.indices.end(), {p + j, q + (radius > 0 ? k : 0), p + k});
        }
    }
    return mesh;
}

inline SceneDesc Solids()
{
    Set s("glass_solid", false);
    s.scene.camera.position = {0, 0.20f, 0.70f};
    s.scene.sky.sunElevation = 36;
    s.scene.textureSets.push_back(MakeTileTextures(256));
    const u32 pattern =
        AddMaterial(s.scene, {.name = "Tile", .baseColor = {1, 1, 1}, .roughness = 1, .textures = 1, .uvScale = 4});
    s.Box("Base", s.stone, {0, -0.05f, 0}, {4, 0.10f, 4});
    s.Box("Backdrop", pattern, {0, 0.55f, -0.35f}, {2, 1.1f, 0.08f});

    // Reuse the engine's closed dielectric medium with zero scattering. Both objects
    // share one index and one absorption coefficient per channel (in inverse metres).
    const u32 medium = AddMaterial(s.scene, {.name = "Bottle green",
                                             .baseColor = {0.25f, 0.66f, 0.43f},
                                             .roughness = 0.03f,
                                             .water = true,
                                             .waterIor = 1.51f,
                                             .waterAbsorption = {7.0f, 1.45f, 3.7f}});
    const u32 block = AddMesh(s.scene, MakeBox("Block", {0.102f, 0.114f, 0.047f}));
    SetTransform(AddInstance(s.scene, "Block", block, medium), {-0.155f, 0.1141f, 0}, -0.38f);
    constexpr Section bottle[] = {
        {0, 0},           {0.048f, 0},      {0.055f, 0.004f}, {0.057f, 0.011f}, {0.057f, 0.199f},
        {0.056f, 0.208f}, {0.050f, 0.223f}, {0.028f, 0.253f}, {0.022f, 0.269f}, {0.020f, 0.327f},
        {0.024f, 0.330f}, {0.024f, 0.341f}, {0.022f, 0.343f}, {0.016f, 0.343f}, {0.015f, 0.341f},
        {0.016f, 0.327f}, {0.018f, 0.269f}, {0.024f, 0.251f}, {0.046f, 0.221f}, {0.052f, 0.206f},
        {0.053f, 0.199f}, {0.053f, 0.018f}, {0.050f, 0.012f}, {0.044f, 0.010f}, {0, 0.010f}};
    const u32 bottleMesh = AddMesh(s.scene, Revolve("Bottle", bottle));
    SetTransform(AddInstance(s.scene, "Bottle", bottleMesh, medium), {0.109f, 0.0001f, 0.05f});
    return std::move(s.scene);
}

// A reproducible close-range workload, independent of installed vehicle exports.
// The eye sees the seats through the near glass and the facade through both sides.
inline void Car(Set& s)
{
    const u32 body = s.Paint("Saloon enamel", {0.088f, 0.225f, 0.245f}, 0.26f, 0.38f);
    const u32 rubber = s.Paint("Rubber", {0.025f, 0.024f, 0.023f}, 0.82f);
    const u32 alloy = s.Paint("Alloy", {0.68f, 0.70f, 0.71f}, 0.24f, 0.91f);
    const u32 cloth = s.Paint("Seats", {0.19f, 0.145f, 0.108f}, 0.91f);
    const u32 tint = s.Pane("Side glass", {0.68f, 0.78f, 0.74f}, 0.04f);
    const u32 privacy = s.Pane("Privacy", {0.28f, 0.36f, 0.35f}, 0.045f);
    const u32 wind = s.Pane("Windscreen", {0.83f, 0.88f, 0.86f}, 0.032f);
    constexpr float z = 5.9f;
    s.Box("Body", body, {-0.65f, 0.595f, z}, {4.1f, 0.68f, 1.70f});
    s.Box("Roof", body, {-0.91f, 1.482f, z}, {2.30f, 0.076f, 1.52f});
    s.Box("Bumper", rubber, {-0.65f, 0.347f, z}, {4.20f, 0.15f, 1.735f});
    s.Box("Belt", rubber, {-1.02f, 0.938f, z}, {2.91f, 0.044f, 1.706f});

    constexpr Section tyreProfile[] = {{0, -0.102f},     {0.275f, -0.102f}, {0.319f, -0.078f},
                                       {0.319f, 0.078f}, {0.275f, 0.102f},  {0, 0.102f}};
    const u32 tyre = AddMesh(s.scene, Revolve("Tyre", tyreProfile));
    for (float side : {-1.0f, 1.0f})
    {
        const float nearZ = z + side * 0.815f;
        for (float x : {-1.98f, 0.68f})
        {
            auto& wheel = AddInstance(s.scene, "Tyre", tyre, rubber);
            SetTransform(wheel, {x, 0.319f, nearZ});
            wheel.transform[1][1] = 0;
            wheel.transform[1][2] = -1;
            wheel.transform[2][1] = 1;
            wheel.transform[2][2] = 0;
            s.Place("Alloy wheel", s.sphere, alloy, {x, 0.319f, nearZ + side * 0.101f}, {0.41f, 0.41f, 0.042f});
            s.Place("Hub", s.sphere, rubber, {x, 0.319f, nearZ + side * 0.125f}, {0.11f, 0.11f, 0.024f});
        }
        for (float x : {-1.76f, -0.56f})
        {
            s.Box("Seat back", cloth, {x, 1.02f, z + side * 0.42f}, {0.154f, 0.35f, 0.49f});
            s.Box("Headrest", cloth, {x, 1.274f, z + side * 0.42f}, {0.13f, 0.19f, 0.22f});
        }
        const float top = z + side * 0.75f;
        const float low = z + side * 0.84f;
        const auto sideWindow = [&](const char* name, u32 glass, float left, float right, float ltop, float rtop)
        {
            const u32 mesh =
                AddMesh(s.scene, MakeQuad(name, {left, 0.96f, low}, {right, 0.96f, low}, {rtop, 1.444f, top},
                                          {ltop, 1.444f, top}, {0, 0.09f, side * 0.484f}));
            AddInstance(s.scene, name, mesh, glass);
        };
        sideWindow("Rear side", privacy, -2.43f, -0.956f, -2.034f, -0.956f);
        sideWindow("Front side", tint, -0.864f, 0.746f, -0.864f, 0.194f);
        s.Box("Centre pillar", rubber, {-0.91f, 1.202f, nearZ}, {0.092f, 0.484f, 0.08f});
        for (float x : {-2.27f, -0.72f})
            s.Box("Pull", alloy, {x, 0.812f, z + side * 0.86f}, {0.163f, 0.037f, 0.038f});
    }
    const auto sloped = [&](const char* name, float base, float top, float sign, u32 glass)
    {
        const u32 mesh = AddMesh(s.scene, MakeQuad(name, {base, 0.96f, z - 0.84f}, {base, 0.96f, z + 0.84f},
                                                   {top, 1.444f, z + 0.75f}, {top, 1.444f, z - 0.75f},
                                                   {sign * 0.484f, sign * (base - top), 0}));
        AddInstance(s.scene, name, mesh, glass);
    };
    sloped("Windscreen", 0.746f, 0.194f, 1, wind);
    sloped("Tailgate", -2.43f, -2.034f, -1, privacy);
}

inline SceneDesc Street(bool opaque)
{
    Set s(opaque ? "glass_street_opaque" : "glass_street", opaque);
    LookAt(s.scene.camera, {0, 1.72f, 10.8f}, {0, 2.48f, 0});
    s.scene.camera.verticalFov = 45.0f * std::numbers::pi_v<float> / 180.0f;
    s.Ground();
    s.scene.textureSets.push_back(MakeBrickTextures(512));
    const u32 brick =
        AddMaterial(s.scene, {.name = "Brick", .baseColor = {1, 1, 1}, .roughness = 1, .textures = 1, .uvScale = 8});
    const u32 clear = s.Pane("Clear facade", {0.9f, 0.95f, 0.93f}, 0.035f);
    const u32 tint = s.Pane("Tinted facade", {0.72f, 0.84f, 0.89f}, 0.06f);
    const u32 blind = s.Paint("Linen", {0.75f, 0.68f, 0.51f}, 0.8f);
    s.Box("Interior", brick, {0, 3.45f, -1.39f}, {19, 6.9f, 0.18f});
    s.Box("Parapet", s.stone, {0, 6.445f, -0.60f}, {19, 0.89f, 1.54f});
    s.Box("Skirting", s.frame, {0, 0.028f, -0.60f}, {15.1f, 0.056f, 1.34f});
    for (int col = 0; col <= 12; ++col)
        s.Box("Pier", s.stone, {float(col - 6) * 1.24f, 3.10f, -0.12f}, {0.22f, 6.20f, 0.36f});
    for (int row = 0; row < 4; ++row)
    {
        const float y = 0.99f + 1.49f * float(row);
        s.Box("Spandrel", s.frame, {0, y - 0.745f, -0.60f}, {15.1f, 0.38f, 1.34f});
        for (int col = 0; col < 12; ++col)
        {
            const float x = (float(col) - 5.5f) * 1.24f;
            s.Place("Window", s.sheet, (row + col) % 3 ? clear : tint, {x, y, 0}, {1.02f, 1.11f, 1});
            const float drop = 0.12f + 0.155f * float((3 * col + row * 5) % 6);
            s.Box("Roller shade", blind, {x, y + 0.555f - 0.5f * drop, -0.45f}, {1.08f, drop, 0.036f});
        }
    }
    Car(s);
    return std::move(s.scene);
}

} // namespace glass
} // namespace air::renderer::detail
