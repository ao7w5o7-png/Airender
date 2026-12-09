// Opacity micromaps (docs/architecture.md §8.31, OpacityMicromaps.h): the micro-triangles of every level tile their
// triangle along a vertex-connected curve; the bake is conservative (no opaque micro-triangle where the alpha test can
// cut out, no transparent one where it can keep the surface) and leaves few to the alpha test; triangles wholly in one
// state take special indices and identical micromaps are stored once; only meshes whose instances cut out alike get
// them; the Null device validates arrays, links and instances; a scene with cutouts builds them before its BLAS; cut
// out clusters of every level link theirs, shared by a card's copies and conservative for each of them.

#include "TestHelpers.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/OpacityMicromaps.h"

#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

using namespace air;
using namespace airtest;

namespace
{

using hlsl::float2;

float Cross(float2 a, float2 b, float2 c)
{
    return (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
}

// Whether p lies inside triangle (a, b, c), its edges within `eps`.
bool Inside(float2 p, const std::array<float2, 3>& t, float eps)
{
    const float area = Cross(t[0], t[1], t[2]);
    const float s = area < 0.0f ? -1.0f : 1.0f;
    return s * Cross(t[0], t[1], p) >= -eps && s * Cross(t[1], t[2], p) >= -eps && s * Cross(t[2], t[0], p) >= -eps;
}

// A size x size texture whose alpha is opaque inside a disc of `radius` texels around its middle.
renderer::MaterialTextures DiscTexture(u32 size, float radius)
{
    renderer::MaterialTextures t;
    t.name = "Disc";
    t.width = size;
    t.height = size;
    t.color.resize(size_t(size) * size);
    t.surface.assign(t.color.size(), 0xFF00FF80u);
    for (u32 y = 0; y < size; ++y)
    {
        for (u32 x = 0; x < size; ++x)
        {
            const float dx = float(x) + 0.5f - 0.5f * float(size);
            const float dy = float(y) + 0.5f - 0.5f * float(size);
            const bool inside = dx * dx + dy * dy < radius * radius;
            t.color[size_t(y) * size + x] = (inside ? 0xFF000000u : 0u) | 0x00306020u;
        }
    }
    return t;
}

// The alpha the GPU's alpha test reads at uv (bilinear at level 0, repeating; texel centres at (i + 0.5) / size).
float BilinearAlpha(const renderer::MaterialTextures& t, float2 uv)
{
    const float x = uv.x * float(t.width) - 0.5f;
    const float y = uv.y * float(t.height) - 0.5f;
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    auto at = [&](float i, float j)
    {
        const i64 w = t.width;
        const i64 h = t.height;
        const i64 ii = ((i64(i) % w) + w) % w;
        const i64 jj = ((i64(j) % h) + h) % h;
        return float(t.color[size_t(jj * w + ii)] >> 24) / 255.0f;
    };
    const float ax = x - fx;
    const float ay = y - fy;
    const float top = at(fx, fy) * (1.0f - ax) + at(fx + 1.0f, fy) * ax;
    const float bottom = at(fx, fy + 1.0f) * (1.0f - ax) + at(fx + 1.0f, fy + 1.0f) * ax;
    return top * (1.0f - ay) + bottom * ay;
}

// A card: two triangles over (x0, y0) .. (x0 + 1, y0 + 1) at depth z, texture coordinates over [0, 1]^2.
void AddCard(renderer::Mesh& mesh, float x0, float y0, float z)
{
    const u32 base = u32(mesh.vertices.size());
    for (int k = 0; k < 4; ++k)
    {
        const float u = float(k & 1);
        const float v = float(k >> 1);
        mesh.vertices.push_back({{x0 + u, y0 + v, z}, u, {0.0f, 0.0f, 1.0f}, v});
    }
    for (u32 i : {0u, 1u, 2u, 2u, 1u, 3u})
    {
        mesh.indices.push_back(base + i);
    }
}

// Cards cut out by a disc (mesh 0: three cards with the same texture coordinates) and two small triangles (mesh 1),
// one in the disc's middle, one in a corner outside it.
renderer::SceneDesc CutoutScene()
{
    renderer::SceneDesc desc;
    desc.name = "cutouts";
    desc.textureSets.push_back(DiscTexture(64, 24.0f));
    renderer::Material leaf;
    leaf.name = "Leaf";
    leaf.baseColor = {1.0f, 1.0f, 1.0f};
    leaf.textures = 0;
    leaf.alphaCutoff = 0.5f;
    desc.materials.push_back(leaf);
    renderer::Mesh cards;
    cards.name = "Cards";
    for (int i = 0; i < 3; ++i)
    {
        AddCard(cards, float(i) * 1.5f - 2.0f, 0.0f, -3.0f);
    }
    desc.meshes.push_back(cards);
    renderer::Mesh small;
    small.name = "Small";
    auto vertex = [](float x, float y, float u, float v) { return gpu::Vertex{{x, y, -3.0f}, u, {0, 0, 1}, v}; };
    small.vertices = {vertex(0.0f, 1.2f, 0.45f, 0.45f), vertex(0.1f, 1.2f, 0.55f, 0.45f),
                      vertex(0.0f, 1.3f, 0.45f, 0.55f), vertex(0.5f, 1.2f, 0.01f, 0.01f),
                      vertex(0.6f, 1.2f, 0.06f, 0.01f), vertex(0.5f, 1.3f, 0.01f, 0.06f)};
    small.indices = {0, 1, 2, 3, 4, 5};
    desc.meshes.push_back(small);
    desc.instances.push_back({.name = "Cards", .mesh = 0, .material = 0});
    desc.instances.push_back({.name = "Small", .mesh = 1, .material = 0});
    desc.camera.position = {0.0f, 0.5f, 0.0f};
    return desc;
}

u32 State(const renderer::OpacityMicromaps& m, i32 micromap, u32 i)
{
    const rhi::OpacityMicromapDesc& d = m.descs[size_t(micromap)];
    return (m.data[d.byteOffset + (i >> 2)] >> ((i & 3) * 2)) & 3u;
}

} // namespace

TEST(OpacityMicromap_MicroTrianglesTileTheTriangle)
{
    for (u32 level = 0; level <= 4; ++level)
    {
        const u32 count = 1u << (2 * level);
        const float grid = float(1u << level);
        std::vector<std::array<float2, 3>> micro(count);
        for (u32 i = 0; i < count; ++i)
        {
            micro[i] = renderer::OpacityMicroTriangle(i, level);
            // Its corners on the level's grid, inside the triangle; its area a 4^level-th of it.
            for (const float2& c : micro[i])
            {
                EXPECT(c.x >= 0.0f && c.y >= 0.0f && c.x + c.y <= 1.0f + 1e-6f);
                EXPECT(std::abs(c.x * grid - std::round(c.x * grid)) < 1e-4f);
                EXPECT(std::abs(c.y * grid - std::round(c.y * grid)) < 1e-4f);
            }
            EXPECT(std::abs(std::abs(Cross(micro[i][0], micro[i][1], micro[i][2])) - 1.0f / float(count)) < 1e-6f);
            // The curve steps from one micro-triangle to one that touches it.
            if (i > 0)
            {
                u32 shared = 0;
                for (const float2& a : micro[i])
                {
                    for (const float2& b : micro[i - 1])
                    {
                        shared += std::abs(a.x - b.x) < 1e-6f && std::abs(a.y - b.y) < 1e-6f ? 1 : 0;
                    }
                }
                EXPECT(shared >= 1);
            }
        }
        // Every point of the triangle lies in exactly one of them.
        for (u32 s = 0; s < 500; ++s)
        {
            const float a = std::fmod(float(s) * 0.618034f, 1.0f);
            const float b = std::fmod(float(s) * 0.414214f + 0.13f, 1.0f);
            const float2 p = a + b < 1.0f ? float2(a, b) : float2(1.0f - a, 1.0f - b);
            u32 holders = 0;
            for (const auto& t : micro)
            {
                holders += Inside(p, t, -1e-5f) ? 1 : 0; // strictly inside: points on edges are left out
            }
            const bool onEdge =
                std::ranges::any_of(micro, [&](const auto& t) { return Inside(p, t, 1e-5f); }) && holders == 0;
            EXPECT(holders == 1 || onEdge);
        }
    }
    // Level 1 in the API's order: the corner at vertex 0, the middle, the corners at vertices 1 and 2.
    EXPECT(renderer::OpacityMicroTriangle(0, 1)[0] == float2(0.0f, 0.0f));
    EXPECT(renderer::OpacityMicroTriangle(1, 1)[0] == float2(0.5f, 0.5f));
    EXPECT(renderer::OpacityMicroTriangle(2, 1)[1] == float2(1.0f, 0.0f));
    EXPECT(renderer::OpacityMicroTriangle(3, 1)[2] == float2(0.0f, 1.0f));
}

TEST(OpacityMicromap_BakeIsConservative)
{
    const renderer::SceneDesc desc = CutoutScene();
    const renderer::OpacityMicromaps m = renderer::BakeOpacityMicromaps(desc);
    const renderer::Mesh& cards = desc.meshes[0];
    const renderer::MaterialTextures& t = desc.textureSets[0];
    EXPECT(m.indices[0].size() == cards.indices.size() / 3);
    EXPECT(m.usage.size() == 1 && m.usage[0].level == 5); // 2048 texels a triangle: 2 per micro-triangle
    std::array<u64, 4> states = {};
    for (size_t tri = 0; tri < 2; ++tri)
    {
        const i32 micromap = m.indices[0][tri];
        EXPECT(micromap >= 0);
        if (micromap < 0)
        {
            continue;
        }
        const u32 level = m.descs[size_t(micromap)].level;
        float2 uv[3];
        for (int k = 0; k < 3; ++k)
        {
            const gpu::Vertex& v = cards.vertices[cards.indices[tri * 3 + size_t(k)]];
            uv[k] = {v.u, v.v};
        }
        for (u32 i = 0; i < (1u << (2 * level)); ++i)
        {
            const u32 state = State(m, micromap, i);
            ++states[state];
            if (state != rhi::kOpacityMicromapOpaque && state != rhi::kOpacityMicromapTransparent)
            {
                continue;
            }
            // Its corners, edges and inside, as the hardware may assign them: every alpha test there agrees.
            const std::array<float2, 3> c = renderer::OpacityMicroTriangle(i, level);
            for (int a = 0; a <= 4; ++a)
            {
                for (int b = 0; a + b <= 4; ++b)
                {
                    const float wa = float(a) / 4.0f;
                    const float wb = float(b) / 4.0f;
                    const float wc = 1.0f - wa - wb;
                    const float2 bary = {c[0].x * wa + c[1].x * wb + c[2].x * wc,
                                         c[0].y * wa + c[1].y * wb + c[2].y * wc};
                    const float2 at = {uv[0].x + (uv[1].x - uv[0].x) * bary.x + (uv[2].x - uv[0].x) * bary.y,
                                       uv[0].y + (uv[1].y - uv[0].y) * bary.x + (uv[2].y - uv[0].y) * bary.y};
                    const bool solid = BilinearAlpha(t, at) >= desc.materials[0].alphaCutoff;
                    EXPECT(solid == (state == rhi::kOpacityMicromapOpaque));
                }
            }
        }
    }
    // The alpha test is left the disc's rim: a small share.
    const u64 total = states[0] + states[1] + states[2] + states[3];
    EXPECT(states[rhi::kOpacityMicromapOpaque] > total / 4 && states[rhi::kOpacityMicromapTransparent] > total / 4);
    EXPECT(states[rhi::kOpacityMicromapUnknownOpaque] + states[rhi::kOpacityMicromapUnknownTransparent] < total / 4);
    EXPECT(m.microTriangles[0] + m.microTriangles[1] + m.microTriangles[2] + m.microTriangles[3] == total);
}

TEST(OpacityMicromap_SpecialIndicesAndSharedMicromaps)
{
    renderer::SceneDesc desc = CutoutScene();
    const renderer::OpacityMicromaps m = renderer::BakeOpacityMicromaps(desc);
    // The three cards share their two micromaps; the small triangles are wholly opaque and wholly transparent.
    EXPECT(m.descs.size() == 2);
    EXPECT(m.indices[0][0] == m.indices[0][2] && m.indices[0][0] == m.indices[0][4]);
    EXPECT(m.indices[0][1] == m.indices[0][3] && m.indices[0][1] == m.indices[0][5]);
    EXPECT(m.indices[0][0] != m.indices[0][1]);
    EXPECT(m.indices[1].size() == 2);
    EXPECT(m.indices[1][0] == rhi::kOpacityMicromapFullyOpaque);
    EXPECT(m.indices[1][1] == rhi::kOpacityMicromapFullyTransparent);
    EXPECT(m.triangles == 8 && m.opaqueTriangles == 1 && m.transparentTriangles == 1);
    EXPECT(m.data.size() == 2 * 256); // level 5: 1024 micro-triangles of 2 bits each
    EXPECT(m.materials.size() == 1 && m.materials[0]);
    // A budget lowers the levels.
    const renderer::OpacityMicromaps small = renderer::BakeOpacityMicromaps(desc, {.maxBytes = 100});
    EXPECT(small.usage.size() == 1 && small.usage[0].level == 3 && small.data.size() <= 100);
}

TEST(OpacityMicromap_OnlyMeshesThatCutOutAlike)
{
    renderer::SceneDesc desc = CutoutScene();
    // Another material with the same cutout shares the micromaps.
    renderer::Material same = desc.materials[0];
    same.name = "Same";
    same.baseColor = {0.5f, 0.5f, 0.5f};
    desc.materials.push_back(same);
    desc.instances.push_back({.name = "Cards2", .mesh = 0, .material = 1});
    renderer::OpacityMicromaps m = renderer::BakeOpacityMicromaps(desc);
    EXPECT(!m.indices[0].empty() && m.materials[0] && m.materials[1]);
    // A different scale, or an instance that does not cut out, leaves the mesh without.
    desc.materials[1].uvScale = 2.0f;
    m = renderer::BakeOpacityMicromaps(desc);
    EXPECT(m.indices[0].empty() && !m.indices[1].empty() && !m.materials[1]);
    desc.materials[1].uvScale = 1.0f;
    desc.materials[1].alphaCutoff = 0.0f;
    m = renderer::BakeOpacityMicromaps(desc);
    EXPECT(m.indices[0].empty() && !m.indices[1].empty());
}

TEST(OpacityMicromap_NullDeviceValidates)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    EXPECT(device->GetCapabilities().opacityMicromaps);
    device->SetCommandCapture(true);
    const rhi::BufferUsage input = rhi::BufferUsage::AccelStructBuildInput | rhi::BufferUsage::ShaderResource;
    const rhi::BufferHandle data = device->CreateBuffer({.size = 256, .usage = input, .debugName = "Data"});
    const rhi::BufferHandle descs = device->CreateBuffer({.size = 64, .usage = input, .debugName = "Descs"});
    const rhi::BufferHandle indices = device->CreateBuffer({.size = 4, .usage = input, .debugName = "Indices"});
    const rhi::BufferHandle vertices = device->CreateBuffer({.size = 36, .usage = input, .debugName = "Vertices"});
    const rhi::BufferHandle scratch =
        device->CreateBuffer({.size = 1 << 16, .usage = rhi::BufferUsage::UnorderedAccess, .debugName = "Scratch"});
    // A histogram that counts three micromaps of an array of two, and an array never built.
    const rhi::AccelStructHandle wrong = device->CreateOpacityMicromapArray(
        {.data = data, .dataBytes = 256, .descs = descs, .count = 2, .usage = {{3, 4}}, .debugName = "Wrong"});
    const rhi::AccelStructHandle unbuilt = device->CreateOpacityMicromapArray(
        {.data = data, .dataBytes = 256, .descs = descs, .count = 1, .usage = {{1, 4}}, .debugName = "Unbuilt"});
    rhi::BlasDesc blas{.debugName = "Card"};
    blas.geometries.push_back({.vertexBuffer = vertices,
                               .vertexCount = 3,
                               .opaque = false,
                               .opacityMicromaps = unbuilt,
                               .opacityMicromapIndices = indices});
    const rhi::AccelStructHandle card = device->CreateBlas(blas);
    // An opaque BLAS instanced without forcing an opacity: its cutouts would be solid.
    rhi::BlasDesc plain{.debugName = "Plain"};
    plain.geometries.push_back({.vertexBuffer = vertices, .vertexCount = 3});
    const rhi::AccelStructHandle solid = device->CreateBlas(plain);
    const rhi::AccelStructHandle tlas = device->CreateTlas({.maxInstances = 2, .debugName = "Tlas"});
    auto cmd = device->CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->Barriers(std::array{rhi::Barrier::Buf(scratch, rhi::Access::None, rhi::Access::UAVCompute),
                             rhi::Barrier::Buf(data, rhi::Access::None, rhi::Access::SRVCompute),
                             rhi::Barrier::Buf(descs, rhi::Access::None, rhi::Access::SRVCompute),
                             rhi::Barrier::Buf(indices, rhi::Access::None, rhi::Access::SRVCompute)});
    cmd->BuildOpacityMicromapArray(wrong, scratch);
    cmd->BuildBlas(card, scratch);
    cmd->BuildBlas(solid, scratch);
    const rhi::TlasInstance instances[] = {{.opaque = false, .forceNonOpaque = false, .blas = card},
                                           {.opaque = false, .forceNonOpaque = false, .blas = solid}};
    cmd->BuildTlas(tlas, instances, scratch);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    device->Submit(rhi::QueueType::Graphics, lists);
    const std::vector<std::string> lines = device->TakeCapturedCommands();
    EXPECT(ContainsLine(lines, "VALIDATION: BuildOpacityMicromapArray: its histogram counts 3 micromaps, not 2"));
    EXPECT(
        ContainsLine(lines, "VALIDATION: BuildBlas: BLAS 'Card' links opacity micromaps 'Unbuilt', which was never"));
    EXPECT(ContainsLine(lines, "VALIDATION: BuildTlas: instance 1 forces no opacity"));
    EXPECT(!ContainsLine(lines, "VALIDATION: BuildTlas: instance 0 forces no opacity"));
    for (rhi::AccelStructHandle as : {wrong, unbuilt, card, solid, tlas})
    {
        device->DestroyAccelStruct(as);
    }
    for (rhi::BufferHandle buffer : {data, descs, indices, vertices, scratch})
    {
        device->DestroyBuffer(buffer);
    }
    device->WaitIdle();
}

TEST(OpacityMicromap_SceneBuildsThemBeforeItsBlas)
{
    Headless h({"pathtracer", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, CutoutScene());
    h.camera = h.scene->Desc().camera;
    std::vector<std::string> commands;
    for (int frame = 0; frame < 2; ++frame)
    {
        const renderer::FrameResult result = h.Frame();
        EXPECT(result.validationErrors.empty());
        commands.insert(commands.end(), result.commands.begin(), result.commands.end());
    }
    const auto at = [&](std::string_view needle) {
        return std::ranges::find_if(commands,
                                    [&](const std::string& l) { return l.find(needle) != std::string::npos; });
    };
    EXPECT(at("BuildOpacityMicromapArray opacity micromaps 'cutouts.OpacityMicromaps'") != commands.end());
    EXPECT(at("BuildOpacityMicromapArray") < at("BuildBlas blas 'Cards.BLAS'"));
    // A cut out material keeps the textures its micromaps were baked from.
    renderer::Material changed = h.scene->Desc().materials[0];
    changed.uvScale = 3.0f;
    changed.baseColor = {0.2f, 0.4f, 0.6f};
    h.scene->SetMaterial(0, changed);
    EXPECT(h.scene->Desc().materials[0].uvScale == 1.0f && h.scene->Desc().materials[0].baseColor.y == 0.4f);

    // Without them (a device that has none, aircli --no-opacity-micromaps) the cutouts are forced non-opaque.
    auto plain = rhi::CreateDevice({.backend = rhi::Backend::Null, .opacityMicromaps = false});
    plain->SetCommandCapture(true);
    {
        renderer::Scene scene(*plain, CutoutScene());
        plain->WaitIdle();
    }
    const std::vector<std::string> lines = plain->TakeCapturedCommands();
    EXPECT(ContainsLine(lines, "BuildBlas blas 'Cards.BLAS'") && !ContainsLine(lines, "BuildOpacityMicromapArray"));
    EXPECT(!ContainsLine(lines, "VALIDATION"));
}

namespace
{

// A clustered mesh of 600 cut out cards (the disc's coordinates on each, aggregated as leaf cards over its levels)
// strewn through a 6 m box, marked for opacity micromaps, and an instance of it.
renderer::SceneDesc ClusterCutoutScene()
{
    renderer::SceneDesc desc;
    desc.name = "clustercards";
    desc.textureSets.push_back(DiscTexture(64, 24.0f));
    renderer::Material leaf;
    leaf.name = "Leaf";
    leaf.textures = 0;
    leaf.alphaCutoff = 0.5f;
    desc.materials.push_back(leaf);
    auto positions = std::make_shared<std::vector<renderer::float3>>();
    auto uvs = std::make_shared<std::vector<float2>>();
    auto indices = std::make_shared<std::vector<u32>>();
    u32 seed = 12345u;
    const auto next = [&]
    {
        seed = seed * 1664525u + 1013904223u;
        return float(seed >> 8) / 16777216.0f;
    };
    for (u32 card = 0; card < 600; ++card)
    {
        const renderer::float3 at = {next() * 6.0f - 3.0f, next() * 6.0f, next() * 6.0f - 3.0f};
        const float angle = next() * 6.2831853f;
        const float tilt = next() - 0.5f;
        const renderer::float3 u = {std::cos(angle) * 0.25f, 0.0f, std::sin(angle) * 0.25f};
        const renderer::float3 v = {-std::sin(angle) * 0.25f * tilt, 0.25f, std::cos(angle) * 0.25f * tilt};
        const u32 base = u32(positions->size());
        for (u32 k = 0; k < 4; ++k)
        {
            const float a = float(k & 1u);
            const float b = float(k >> 1u);
            positions->push_back(at + u * a + v * b);
            uvs->push_back({a, b});
        }
        for (u32 i : {0u, 1u, 2u, 2u, 1u, 3u})
        {
            indices->push_back(base + i);
        }
    }
    desc.clusterGeometry = renderer::BuildClusterGeometry(
        1,
        [&](u32, std::vector<renderer::ClusterMeshPart>& parts)
        {
            parts.push_back({.positions = *positions, .uvs = *uvs, .indices = *indices, .leafCards = true});
            return std::string("Cards");
        });
    desc.clusterInstances.push_back({.name = "Cards", .mesh = 0, .materialBase = 0});
    desc.clusterMicromaps.push_back({.mesh = 0, .materialBase = 0});
    desc.camera.position = {0.0f, 3.0f, 9.0f};
    return desc;
}

// The texture coordinates the GPU decodes for triangle `tri` of cluster `record` (its group's geometry `bytes`).
std::array<float2, 3> ClusterTriangleUvs(std::span<const u8> bytes, const renderer::ClusterRecord& record, u32 tri)
{
    gpu::ClusterUvRange range;
    std::memcpy(&range, bytes.data() + record.UvOffset(), sizeof(range));
    std::array<float2, 3> uv;
    for (u32 k = 0; k < 3; ++k)
    {
        const u32 corner = bytes[record.indexOffset + tri * 3 + k];
        u32 word = 0;
        std::memcpy(&word, bytes.data() + record.UvOffset() + sizeof(range) + corner * 4u, 4);
        uv[k] = gpu::ClusterDecodeUv(range, word);
    }
    return uv;
}

} // namespace

// Every cluster of every level of a clustered mesh of cut out cards links micromaps, an index per triangle; the cards'
// copies (their coordinates quantized over each cluster's own range) share a few; and each triangle's states hold for
// the coordinates its own cluster decodes: no opaque micro-triangle where the alpha test can cut out, no transparent
// one where it can keep the surface.
TEST(OpacityMicromap_ClustersShareTheirCardsMicromaps)
{
    const renderer::SceneDesc desc = ClusterCutoutScene();
    const renderer::ClusterOpacityMicromaps m = renderer::BakeClusterOpacityMicromaps(desc);
    const renderer::ClusteredMesh& mesh = desc.clusterGeometry->meshes[0];
    const renderer::MaterialTextures& t = desc.textureSets[0];
    EXPECT(m.offsets.size() == 1 && m.offsets[0].size() == mesh.clusters.size());
    EXPECT(m.materials.size() == 1 && m.materials[0] && m.materialBases[0] == 0u);
    u64 triangles = 0;
    u32 levels = 0;
    for (const renderer::ClusterRecord& record : mesh.clusters)
    {
        triangles += record.triangleCount;
    }
    EXPECT(m.indices.size() == triangles && m.micromaps.triangles == triangles);
    EXPECT(m.micromaps.descs.size() <= 16); // 1200 x some levels of triangles, few distinct bakes
    std::array<u64, 4> states = {};
    u64 checked = 0;
    for (const renderer::ClusterGroup& group : mesh.groups)
    {
        const std::span<const u8> bytes = desc.clusterGeometry->GroupGeometry(group);
        levels = std::max(levels, group.depth + 1u);
        for (u32 i = 0; i < group.clusterCount; ++i)
        {
            const u32 c = group.firstCluster + i;
            const renderer::ClusterRecord& record = mesh.clusters[c];
            EXPECT(record.HasUvs() && m.offsets[0][c] != gpu::kInvalidIndex);
            if (m.offsets[0][c] == gpu::kInvalidIndex)
            {
                continue;
            }
            for (u32 tri = c % 5; tri < record.triangleCount; tri += 5)
            {
                const i32 index = m.indices[m.offsets[0][c] + tri];
                const std::array<float2, 3> uv = ClusterTriangleUvs(bytes, record, tri);
                const u32 level = index >= 0 ? m.micromaps.descs[size_t(index)].level : 0u;
                for (u32 micro = 0; micro < (1u << (2 * level)); ++micro)
                {
                    const u32 state = index >= 0                                  ? State(m.micromaps, index, micro)
                                      : index == rhi::kOpacityMicromapFullyOpaque ? rhi::kOpacityMicromapOpaque
                                      : index == rhi::kOpacityMicromapFullyTransparent
                                          ? rhi::kOpacityMicromapTransparent
                                          : rhi::kOpacityMicromapUnknownOpaque;
                    ++states[state];
                    if (state != rhi::kOpacityMicromapOpaque && state != rhi::kOpacityMicromapTransparent)
                    {
                        continue;
                    }
                    const std::array<float2, 3> corners = renderer::OpacityMicroTriangle(micro, level);
                    for (int a = 0; a <= 3; ++a)
                    {
                        for (int b = 0; a + b <= 3; ++b)
                        {
                            const float wa = float(a) / 3.0f;
                            const float wb = float(b) / 3.0f;
                            const float wc = 1.0f - wa - wb;
                            const float2 bary = {corners[0].x * wa + corners[1].x * wb + corners[2].x * wc,
                                                 corners[0].y * wa + corners[1].y * wb + corners[2].y * wc};
                            const float2 at = {uv[0].x + (uv[1].x - uv[0].x) * bary.x + (uv[2].x - uv[0].x) * bary.y,
                                               uv[0].y + (uv[1].y - uv[0].y) * bary.x + (uv[2].y - uv[0].y) * bary.y};
                            const bool solid = BilinearAlpha(t, at) >= desc.materials[0].alphaCutoff;
                            EXPECT(solid == (state == rhi::kOpacityMicromapOpaque));
                            ++checked;
                        }
                    }
                }
            }
        }
    }
    EXPECT(levels > 2 && checked > 10000);
    const u64 total = states[0] + states[1] + states[2] + states[3];
    EXPECT(states[rhi::kOpacityMicromapUnknownOpaque] + states[rhi::kOpacityMicromapUnknownTransparent] < total / 4);
}

// A scene of cut out clusters builds their micromaps before its first frame, whose CLAS builds (and the cluster BLAS
// over them) allow them, without validation errors; a device without micromaps builds none and allows none.
TEST(OpacityMicromap_ClusterSceneLinksThem)
{
    Headless h({"pathtracer", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, ClusterCutoutScene());
    h.camera = h.scene->Desc().camera;
    std::vector<std::string> commands;
    for (int frame = 0; frame < 3; ++frame)
    {
        const renderer::FrameResult result = h.Frame();
        EXPECT(result.validationErrors.empty());
        commands.insert(commands.end(), result.commands.begin(), result.commands.end());
    }
    EXPECT(ContainsLine(commands, "ClusterOperation BuildClas") && ContainsLine(commands, "micromaps"));
    for (const std::string& line : commands)
    {
        if (line.find("ClusterOperation") != std::string::npos)
        {
            EXPECT(line.find(" micromaps") != std::string::npos);
        }
    }
    renderer::Material changed = h.scene->Desc().materials[0];
    changed.uvScale = 2.0f;
    h.scene->SetMaterial(0, changed);
    EXPECT(h.scene->Desc().materials[0].uvScale == 1.0f); // its micromaps' textures stay

    auto plain = rhi::CreateDevice({.backend = rhi::Backend::Null, .opacityMicromaps = false});
    plain->SetCommandCapture(true);
    {
        renderer::Scene scene(*plain, ClusterCutoutScene());
        plain->WaitIdle();
    }
    const std::vector<std::string> lines = plain->TakeCapturedCommands();
    EXPECT(!ContainsLine(lines, "BuildOpacityMicromapArray") && !ContainsLine(lines, "VALIDATION"));
}
