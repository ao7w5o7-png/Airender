// The water's test scene (docs/architecture.md §8.37): a calm sea over a sandy beach. Generated with fixed seeds,
// textured with MaterialTextures.cpp's patterns.

#include "air/renderer/SceneDesc.h"
#include "air/renderer/Water.h"
#include "air/renderer/detail/SceneBuilders.h"

#include "BuiltinScenes.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <string>
#include <tuple>

namespace air::scenes
{

using namespace renderer;
using namespace renderer::detail;

namespace
{

using hlsl::cross;
using hlsl::dot;
using hlsl::length;
using hlsl::normalize;

constexpr float kPi = std::numbers::pi_v<float>;

// A quad whose texture coordinates run in metres over metresPerRepeat (one repeat of its textures).
Mesh MetreQuad(std::string name, float3 p0, float3 p1, float3 p2, float3 p3, float3 normal, float metresPerRepeat)
{
    Mesh mesh = MakeQuad(std::move(name), p0, p1, p2, p3, normal);
    const float width = length(p1 - p0) / metresPerRepeat;
    const float height = length(p3 - p0) / metresPerRepeat;
    for (gpu::Vertex& v : mesh.vertices)
    {
        v.u *= width;
        v.v *= height;
    }
    return mesh;
}

// Value noise in [0, 1) on the integer lattice, smoothly interpolated, and its fractal sum.
float Lattice(int x, int y, u32 seed)
{
    u32 h = u32(x) * 0x8DA6B343u ^ u32(y) * 0xD8163841u ^ seed * 0xCB1AB31Fu;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return float(h >> 8) * (1.0f / 16777216.0f);
}

float Noise(float x, float y, u32 seed)
{
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    const int x0 = int(fx);
    const int y0 = int(fy);
    auto smooth = [](float t) { return t * t * (3.0f - 2.0f * t); };
    const float tx = smooth(x - fx);
    const float ty = smooth(y - fy);
    const float a = Lattice(x0, y0, seed);
    const float b = Lattice(x0 + 1, y0, seed);
    const float c = Lattice(x0, y0 + 1, seed);
    const float d = Lattice(x0 + 1, y0 + 1, seed);
    return a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
}

float Fbm(float x, float y, int octaves, u32 seed)
{
    float sum = 0.0f;
    float amplitude = 0.5f;
    float total = 0.0f;
    for (int o = 0; o < octaves; ++o)
    {
        sum += Noise(x, y, seed + u32(o) * 977u) * amplitude;
        total += amplitude;
        amplitude *= 0.5f;
        x *= 2.0f;
        y *= 2.0f;
    }
    return sum / total;
}

// Smooth vertex normals: the area-weighted normals of the triangles around each position (vertices at the same
// position, a sphere's seam and poles, share theirs).
void SmoothNormals(Mesh& mesh)
{
    // Positions to 0.1 mm: the two columns of a sphere's seam differ in the last bits.
    std::map<std::tuple<int, int, int>, float3> sums;
    auto key = [](float3 p) {
        return std::make_tuple(int(std::lround(p.x * 1e4f)), int(std::lround(p.y * 1e4f)),
                               int(std::lround(p.z * 1e4f)));
    };
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3)
    {
        const float3 a = mesh.vertices[mesh.indices[i]].position;
        const float3 b = mesh.vertices[mesh.indices[i + 1]].position;
        const float3 c = mesh.vertices[mesh.indices[i + 2]].position;
        const float3 n = cross(b - a, c - a);
        for (const float3& p : {a, b, c})
        {
            sums[key(p)] = sums[key(p)] + n;
        }
    }
    for (gpu::Vertex& v : mesh.vertices)
    {
        const float3 n = sums[key(v.position)];
        v.normal = dot(n, n) > 0.0f ? normalize(n) : float3(0.0f, 1.0f, 0.0f);
    }
}

// A boulder: a sphere of `radius` squashed to `flatten` of its height and roughened by noise over its surface, its
// texture coordinates in metres (around and up).
Mesh MakeBoulder(std::string name, float radius, float flatten, u32 seed)
{
    Mesh mesh = MakeSphere(std::move(name), 1.0f, 48);
    for (gpu::Vertex& v : mesh.vertices)
    {
        const float3 n = v.position;
        // Noise over the sphere from two projections, blended by the normal (no seam: a function of the position).
        const float a = Fbm(n.x * 1.7f + 11.0f, n.z * 1.7f + 5.0f, 4, seed);
        const float b = Fbm(n.y * 1.7f + 3.0f, n.x * 1.7f + 7.0f, 4, seed + 31u);
        const float bump = a * (0.6f + 0.4f * n.y * n.y) + b * (1.0f - (0.6f + 0.4f * n.y * n.y));
        const float r = radius * (0.72f + 0.55f * bump);
        v.position = float3(n.x * r, n.y * r * flatten, n.z * r);
        v.u *= 2.0f * kPi * radius;
        v.v *= kPi * radius;
    }
    SmoothNormals(mesh);
    return mesh;
}

// A height field over [x0, x1] x [z0, z1] in steps of `step` metres, texture coordinates in metres, normals from the
// heights.
template <typename Height>
Mesh MakeHeightField(std::string name, float x0, float x1, float z0, float z1, float step, const Height& height)
{
    Mesh mesh;
    mesh.name = std::move(name);
    const u32 columns = u32(std::ceil((x1 - x0) / step));
    const u32 rows = u32(std::ceil((z1 - z0) / step));
    for (u32 r = 0; r <= rows; ++r)
    {
        for (u32 c = 0; c <= columns; ++c)
        {
            const float x = x0 + (x1 - x0) * float(c) / float(columns);
            const float z = z0 + (z1 - z0) * float(r) / float(rows);
            const float e = 0.25f * step;
            const float3 n =
                normalize(float3(height(x - e, z) - height(x + e, z), 2.0f * e, height(x, z - e) - height(x, z + e)));
            mesh.vertices.push_back({{x, height(x, z), z}, x, n, z});
        }
    }
    const u32 stride = columns + 1;
    for (u32 r = 0; r < rows; ++r)
    {
        for (u32 c = 0; c < columns; ++c)
        {
            const u32 a = r * stride + c;
            // Counter-clockwise from above: cross(e1, e2) points up.
            mesh.indices.insert(mesh.indices.end(), {a, a + stride, a + 1, a + 1, a + stride, a + stride + 1});
        }
    }
    return mesh;
}

void AddDaylight(SceneDesc& scene, float elevation, float azimuth)
{
    scene.sky = {.physical = true, .sunElevation = elevation, .sunAzimuth = azimuth};
}

} // namespace

// A calm sea over a sandy beach: the sand slopes from the dry beach into the water over a sand bar 18 m out to 12 m
// deep 100 m out, boulders on the beach and in the shallows, foam along the waterline, ripples on the water. Clear
// water shows the floor's depth by its colour; the sea's surface reflects the sky beyond.
SceneDesc MakeStillSea()
{
    SceneDesc scene;
    scene.name = "still_sea";
    scene.textureSets.push_back(MakeSandTextures(1024));
    scene.textureSets.push_back(MakeRockTextures(512));
    scene.textureSets.push_back(MakeWaterRippleTextures(512));
    scene.textureSets.push_back(MakeShoreFoamTextures(512));
    const u32 sand = AddMaterial(
        scene, {.name = "Sand", .baseColor = {1.0f, 1.0f, 1.0f}, .roughness = 1.0f, .textures = 0, .uvScale = 0.5f});
    const WaterMedium medium = MakeWaterMedium(WaterKind::Sea);
    Material sea = MakeWaterMaterial("Sea", medium, 0.03f);
    sea.textures = 2;
    sea.uvScale = 0.25f;
    const u32 seaMaterial = AddMaterial(scene, sea);
    Material shore = MakeWaterMaterial("ShoreFoam", medium, 0.03f, 1.0f);
    shore.textures = 3;
    shore.foamColor = {0.92f, 0.92f, 0.9f};
    const u32 shoreMaterial = AddMaterial(scene, shore);

    // The floor: dry beach above the water (z > 0), a bar at z = -18, then deeper; low dunes of noise.
    auto floor = [](float x, float z)
    {
        float y;
        if (z >= 0.0f)
        {
            y = 0.045f * z + 0.25f * Fbm(x * 0.08f, z * 0.08f, 3, 7u) * std::min(z * 0.2f, 1.0f);
        }
        else
        {
            const float d = -z;
            y = -(0.035f * d + 0.0009f * d * d) +
                0.45f * std::exp(-(z + 18.0f) * (z + 18.0f) / 25.0f) * (1.0f - std::exp(-d));
            y += (0.35f * Fbm(x * 0.06f, z * 0.06f, 4, 11u) - 0.175f) * std::min(d * 0.15f, 1.0f);
        }
        return y;
    };
    AddInstance(scene, "SeaFloor",
                AddMesh(scene, MakeHeightField("SeaFloor", -70.0f, 70.0f, -150.0f, 25.0f, 0.5f, floor)), sand);
    // Boulders, each of its own shape, on the beach and in the water.
    Random random(20260512u);
    const float3 places[] = {{-6.0f, 0.0f, 3.5f},    {-4.6f, 0.0f, 1.0f},  {7.5f, 0.0f, -2.0f},   {9.0f, 0.0f, 0.5f},
                             {-11.0f, 0.0f, -6.0f},  {4.0f, 0.0f, -9.0f},  {-2.5f, 0.0f, -14.0f}, {14.0f, 0.0f, -12.0f},
                             {-16.0f, 0.0f, -24.0f}, {6.0f, 0.0f, -30.0f}, {-24.0f, 0.0f, 2.0f},  {20.0f, 0.0f, 4.0f}};
    u32 index = 0;
    for (float3 place : places)
    {
        const float radius = random.Range(0.45f, 1.6f) * (place.z < -20.0f ? 2.0f : 1.0f);
        Material rock = {.name = "Rock" + std::to_string(index),
                         .baseColor = float3(1.0f, 1.0f, 1.0f) * random.Range(0.8f, 1.1f),
                         .roughness = 1.0f,
                         .textures = 1,
                         .uvScale = 0.5f};
        Instance& boulder = AddInstance(
            scene, rock.name, AddMesh(scene, MakeBoulder(rock.name, radius, random.Range(0.45f, 0.8f), 900u + index)),
            AddMaterial(scene, rock));
        SetTransform(boulder, {place.x, floor(place.x, place.z) + 0.15f * radius, place.z},
                     random.Range(0.0f, 2.0f * kPi));
        ++index;
    }
    // The water: the sea's surface out to 30 km (ending at 1.2 km, its edge showed as a dark line under the horizon),
    // and a strip along the waterline with the foam's texture (its v across the strip, the waterline at its middle).
    // The two share an edge at z = -3 and the medium. The sea is six quads sharing their corners (no cracks), the
    // middle one 1.2 km wide in front of the beach: their texture coordinates stay small where the ripples are seen
    // (a 60 km quad's lost a texel's precision there), whole repeats across every shared edge.
    const float xs[4] = {-30000.0f, -600.0f, 600.0f, 30000.0f};
    const float zs[3] = {-3.0f, -1203.0f, -30000.0f};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            AddInstance(scene, "Sea",
                        AddMesh(scene, MetreQuad("Sea", {xs[i], 0.0f, zs[j]}, {xs[i + 1], 0.0f, zs[j]},
                                                 {xs[i + 1], 0.0f, zs[j + 1]}, {xs[i], 0.0f, zs[j + 1]},
                                                 {0.0f, 1.0f, 0.0f}, 1.0f)),
                        seaMaterial);
        }
    }
    Mesh strip = MakeQuad("ShoreFoam", {-600.0f, 0.0f, -3.0f}, {600.0f, 0.0f, -3.0f}, {600.0f, 0.0f, 3.0f},
                          {-600.0f, 0.0f, 3.0f}, {0.0f, 1.0f, 0.0f});
    for (gpu::Vertex& v : strip.vertices)
    {
        v.u *= 1200.0f / 6.0f;
    }
    AddInstance(scene, "ShoreFoam", AddMesh(scene, std::move(strip)), shoreMaterial);
    AddDaylight(scene, 42.0f, 330.0f);
    LookAt(scene.camera, {0.0f, 2.1f, 8.0f}, {-3.0f, -0.8f, -25.0f});
    scene.camera.verticalFov = 0.85f;
    scene.camera.ev100 = 14.5f;
    return scene;
}

} // namespace air::scenes
