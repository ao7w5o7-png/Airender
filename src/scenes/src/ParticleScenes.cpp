// The particles' scenes (Particles.h, docs/architecture.md §8.44), registered in BuiltinScenes.cpp.

#include "air/renderer/Terrain.h"
#include "air/renderer/detail/SceneBuilders.h"

#include "BuiltinScenes.h"

#include <format>

namespace air::scenes
{

using namespace renderer;
using namespace renderer::detail;

namespace
{

// One colour throughout a life.
ParticleColors Of(float3 color)
{
    return {{{0.0f, color}}};
}

// A broken piece of something: a box of 3 x 3 squares a side whose corners and edges are broken off, every facet flat.
// Its texture coordinates run in metres.
Mesh MakeRubble(std::string name, float3 half, u64 seed)
{
    Random random(seed);
    constexpr u32 kSide = 4; // points along an edge
    float3 points[kSide][kSide][kSide];
    for (u32 z = 0; z < kSide; ++z)
    {
        for (u32 y = 0; y < kSide; ++y)
        {
            for (u32 x = 0; x < kSide; ++x)
            {
                float3 p = float3(float(x), float(y), float(z)) * (2.0f / float(kSide - 1)) - float3(1.0f);
                // The farther out, the more is gone.
                const float out = (std::abs(p.x) + std::abs(p.y) + std::abs(p.z)) / 3.0f;
                p = p * (1.0f - random.Range(0.0f, 0.55f) * out * out * out);
                const float3 off{random.Range(-0.08f, 0.08f), random.Range(-0.08f, 0.08f), random.Range(-0.08f, 0.08f)};
                points[z][y][x] = (p + off) * half;
            }
        }
    }
    Mesh mesh;
    mesh.name = std::move(name);
    const auto facet = [&](float3 a, float3 b, float3 c, u32 axis)
    {
        const float3 n = hlsl::normalize(hlsl::cross(b - a, c - a));
        for (const float3& p : {a, b, c})
        {
            mesh.indices.push_back(u32(mesh.vertices.size()));
            mesh.vertices.push_back({p, axis == 0 ? p.z : p.x, n, axis == 1 ? p.z : p.y});
        }
    };
    for (u32 axis = 0; axis < 3; ++axis)
    {
        for (u32 end = 0; end < 2; ++end)
        {
            for (u32 v = 0; v + 1 < kSide; ++v)
            {
                for (u32 u = 0; u + 1 < kSide; ++u)
                {
                    const auto at = [&](u32 a, u32 b)
                    {
                        const u32 fixed = end * (kSide - 1);
                        return axis == 0 ? points[b][a][fixed] : axis == 1 ? points[a][fixed][b] : points[fixed][b][a];
                    };
                    const float3 p00 = at(u, v);
                    const float3 p10 = at(u + 1, v);
                    const float3 p11 = at(u + 1, v + 1);
                    const float3 p01 = at(u, v + 1);
                    if (end == 1)
                    {
                        facet(p00, p10, p11, axis);
                        facet(p00, p11, p01, axis);
                    }
                    else
                    {
                        facet(p00, p11, p10, axis);
                        facet(p00, p01, p11, axis);
                    }
                }
            }
        }
    }
    return mesh;
}

// An open pipe on end, from y = 0 up: its outside, a collar around it, its rim and its inside. Its texture coordinates
// run in metres.
Mesh MakePipe(std::string name, float radius, float wall, float height)
{
    constexpr u32 kSegments = 32;
    Mesh mesh;
    mesh.name = std::move(name);
    float along = 0.0f;
    // From one circle to the next, seen from the left of the way.
    const auto band = [&](float r0, float y0, float r1, float y1)
    {
        const float length = std::hypot(r1 - r0, y1 - y0);
        const float out = (y1 - y0) / length;
        const float up = (r0 - r1) / length;
        const u32 first = u32(mesh.vertices.size());
        for (u32 k = 0; k <= kSegments; ++k)
        {
            const float around = 6.2831853f * float(k) / float(kSegments);
            const float c = std::cos(around);
            const float s = std::sin(around);
            const float3 normal{out * c, up, out * s};
            mesh.vertices.push_back({{r0 * c, y0, r0 * s}, around * radius, normal, along});
            mesh.vertices.push_back({{r1 * c, y1, r1 * s}, around * radius, normal, along + length});
            if (k > 0)
            {
                const u32 at = first + 2 * k;
                mesh.indices.insert(mesh.indices.end(), {at - 2, at - 1, at + 1, at - 2, at + 1, at});
            }
        }
        along += length;
    };
    const float collar = 1.7f * radius;
    const float low = 0.72f * height;
    const float high = 0.8f * height;
    band(radius, 0.0f, radius, low);
    band(radius, low, collar, low);
    band(collar, low, collar, high);
    band(collar, high, radius, high);
    band(radius, high, radius, height);
    band(radius, height, radius - wall, height);
    band(radius - wall, height, radius - wall, 0.0f);
    return mesh;
}

u32 Textured(SceneDesc& scene, std::string name, u32 set, float3 tint, float metallic = 0.0f)
{
    return AddMaterial(
        scene, {.name = std::move(name), .baseColor = tint, .roughness = 1.0f, .metallic = metallic, .textures = set});
}

// A quad whose textures repeat every `metres`.
void AddSurface(SceneDesc& scene, const char* name, float3 p0, float3 p1, float3 p2, float3 p3, float3 normal,
                u32 material, float metres)
{
    Mesh mesh = MakeQuad(name, p0, p1, p2, p3, normal);
    const float width = hlsl::length(p1 - p0) / metres;
    const float height = hlsl::length(p3 - p0) / metres;
    for (gpu::Vertex& v : mesh.vertices)
    {
        v.u *= width;
        v.v *= height;
    }
    AddInstance(scene, name, AddMesh(scene, std::move(mesh)), material);
}

// A turn by `roll` about x, then `yaw` about y.
void Place(Instance& instance, float3 at, float yaw, float roll, float scale)
{
    SetTransform(instance, at, yaw, scale);
    const float c = std::cos(roll);
    const float s = std::sin(roll);
    for (auto& row : instance.transform)
    {
        const float y = row[1];
        const float z = row[2];
        row[1] = c * y + s * z;
        row[2] = c * z - s * y;
    }
}

} // namespace

// A yard in the evening, its wall between it and the low sun. In its middle an iron brazier: flames, the smoke they
// give off, which the sun lights above the wall and the wind bends over, and embers that ride on the hot air. On the
// right a grinder's sparks, which bounce off the ground, and a burst water pipe; on the left steam from a drain, out of
// the shade into the light; dust in the air wherever the camera goes.
SceneDesc MakeParticleYard()
{
    SceneDesc scene;
    scene.name = "particles";
    scene.textureSets.push_back(MakePavingTextures(512));
    scene.textureSets.push_back(MakeBrickTextures(512));
    scene.textureSets.push_back(MakeMetalPlateTextures(512));
    const u32 paving = Textured(scene, "Paving", 0, {0.75f, 0.74f, 0.74f});
    const u32 bricks = Textured(scene, "Bricks", 1, {1.0f, 1.0f, 1.0f});
    const u32 iron = Textured(scene, "Iron", 2, {0.36f, 0.32f, 0.3f}, 1.0f);
    AddSurface(scene, "Ground", {-15.0f, 0.0f, 15.0f}, {15.0f, 0.0f, 15.0f}, {15.0f, 0.0f, -15.0f},
               {-15.0f, 0.0f, -15.0f}, {0.0f, 1.0f, 0.0f}, paving, 2.0f);
    AddSurface(scene, "BackWall", {-15.0f, 0.0f, -4.5f}, {15.0f, 0.0f, -4.5f}, {15.0f, 3.2f, -4.5f},
               {-15.0f, 3.2f, -4.5f}, {0.0f, 0.0f, 1.0f}, bricks, 0.8f);
    const u32 block = AddMesh(scene, MakeBox("Block", {0.45f, 0.3f, 0.3f}));
    const float3 blocks[] = {{-3.6f, 0.3f, -3.2f}, {-3.2f, 0.9f, -3.3f}, {3.3f, 0.3f, -3.0f}, {4.3f, 0.3f, -2.4f}};
    for (size_t i = 0; i < std::size(blocks); ++i)
    {
        SetTransform(AddInstance(scene, std::format("Block{}", i), block, bricks), blocks[i]);
    }
    // The brazier.
    const float3 fire{0.0f, 0.62f, 0.0f};
    SetTransform(AddInstance(scene, "Brazier", AddMesh(scene, MakeBox("Brazier", {0.34f, 0.3f, 0.34f})), iron),
                 {0.0f, 0.3f, 0.0f});
    // Its coals: a glowing bed under black ones and ash, so that the glow shows between them.
    const auto coal = [&](const char* name, float3 color, float3 glow, float nits)
    {
        return AddMaterial(
            scene, {.name = name, .baseColor = color, .roughness = 0.95f, .emissionColor = glow, .emissionNits = nits});
    };
    const u32 coals[] = {coal("HotCoal", {0.05f, 0.04f, 0.04f}, {1.0f, 0.42f, 0.1f}, 7000.0f),
                         coal("DullCoal", {0.05f, 0.04f, 0.04f}, {1.0f, 0.2f, 0.03f}, 700.0f),
                         coal("Coal", {0.03f, 0.03f, 0.03f}, {0.0f, 0.0f, 0.0f}, 0.0f),
                         coal("Ash", {0.35f, 0.33f, 0.31f}, {0.0f, 0.0f, 0.0f}, 0.0f)};
    u32 pieces[4];
    for (u32 k = 0; k < 4; ++k)
    {
        pieces[k] = AddMesh(scene, MakeRubble(std::format("Coal{}", k), {0.034f, 0.024f, 0.028f}, 11 + k));
    }
    Random random(7);
    constexpr u32 kBed = 60;
    for (u32 k = 0; k < 260; ++k)
    {
        const float out = (k < kBed ? 0.27f : 0.32f) * std::sqrt(random.Next());
        const float around = 6.2831853f * random.Next();
        const float heap = 0.06f - 0.5f * out * out; // the bed's top, highest in the middle
        const float height = k < kBed ? heap - 0.04f : heap + 0.03f * random.Next();
        const float turn = 6.2831853f * random.Next();
        const float size = k < kBed ? 1.7f : random.Range(0.6f, 1.3f);
        const float kind = random.Next() + 1.5f * (out - 0.2f); // the edge has burnt down
        const u32 material = k < kBed ? 0 : (kind < 0.22f ? 1 : (kind < 0.75f ? 2 : 3));
        SetTransform(AddInstance(scene, std::format("Coal{}", k), pieces[k % 4], coals[material]),
                     fire + float3(out * std::cos(around), height, out * std::sin(around)), turn, size);
    }
    SetTransform(AddInstance(scene, "Grinder", AddMesh(scene, MakeBox("Grinder", {0.12f, 0.45f, 0.12f})), iron),
                 {2.9f, 0.45f, 0.2f});
    SetTransform(AddInstance(scene, "Drain", AddMesh(scene, MakeBox("Drain", {0.35f, 0.02f, 0.35f})), iron),
                 {-2.7f, 0.0f, 0.4f});
    const float3 mouth{5.0f, 0.55f, -1.0f};
    SetTransform(AddInstance(scene, "Pipe", AddMesh(scene, MakePipe("Pipe", 0.045f, 0.01f, mouth.y)), iron),
                 {mouth.x, 0.0f, mouth.z});

    std::vector<ParticleEmitter>& emitters = scene.particles.emitters;
    ParticleEmitter flames;
    flames.name = "Flames";
    flames.position = fire;
    flames.shape = ParticleShape::Disc;
    flames.extent = {0.23f, 0.02f, 0.23f};
    flames.rate = 100.0f;
    flames.warmUp = 1.0f;
    flames.lifetime = {0.33f, 0.7f};
    flames.speed = {0.4f, 0.7f};
    flames.spread = 10.0f;
    flames.radial = -0.35f;
    flames.size = {0.09f, 0.17f};
    flames.gravity = 0.0f;
    flames.buoyancy = 5.0f;
    flames.drag = 2.0f;
    flames.eddies = 0.45f;
    flames.eddySize = 0.6f;
    flames.eddyRate = 1.5f;
    flames.look = ParticleLook::Flame;
    flames.stretch = 0.14f;
    flames.lit = false;
    flames.color = Of({0.0f, 0.0f, 0.0f});
    flames.opacity = 0.35f;
    flames.opacityCurve = {{{0.0f, 0.0f}, {0.1f, 1.0f}, {0.55f, 0.8f}, {1.0f, 0.0f}}};
    flames.sizeCurve = {{{0.0f, 0.7f}, {0.3f, 1.0f}, {1.0f, 0.55f}}};
    flames.emission = {{{0.0f, {1.0f, 0.55f, 0.2f}}, {0.35f, {1.0f, 0.4f, 0.09f}}, {1.0f, {1.0f, 0.2f, 0.025f}}}};
    flames.emissionNits = 26000.0f;
    emitters.push_back(flames);

    ParticleEmitter smoke;
    smoke.name = "Smoke";
    smoke.position = fire + float3(0.0f, 0.7f, 0.0f);
    smoke.shape = ParticleShape::Disc;
    smoke.extent = {0.12f, 0.0f, 0.12f};
    smoke.rate = 14.0f;
    smoke.warmUp = 8.0f;
    smoke.lifetime = {5.0f, 8.0f};
    smoke.speed = {0.8f, 1.2f};
    smoke.spread = 10.0f;
    smoke.size = {0.16f, 0.24f};
    smoke.gravity = 0.0f;
    smoke.buoyancy = 1.6f;
    smoke.cooling = 0.35f;
    smoke.drag = 1.1f;
    smoke.eddies = 0.35f;
    smoke.eddySize = 1.4f;
    smoke.look = ParticleLook::Smoke;
    smoke.color = {{{0.0f, {0.28f, 0.26f, 0.25f}}, {0.35f, {0.52f, 0.51f, 0.5f}}, {1.0f, {0.66f, 0.66f, 0.66f}}}};
    smoke.opacity = 2.4f;
    smoke.opacityCurve = {{{0.0f, 0.0f}, {0.06f, 1.0f}, {0.5f, 0.8f}, {1.0f, 0.0f}}};
    smoke.sizeCurve = {{{0.0f, 1.0f}, {0.3f, 2.6f}, {1.0f, 6.0f}}};
    smoke.spin = {-20.0f, 20.0f};
    smoke.shadow = 1.0f;
    emitters.push_back(smoke);

    ParticleEmitter ashes;
    ashes.name = "Embers";
    ashes.position = fire;
    ashes.shape = ParticleShape::Disc;
    ashes.extent = {0.18f, 0.0f, 0.18f};
    ashes.rate = 35.0f;
    ashes.warmUp = 3.0f;
    ashes.lifetime = {0.8f, 2.6f};
    ashes.speed = {0.8f, 2.4f};
    ashes.spread = 20.0f;
    ashes.size = {0.0025f, 0.005f};
    ashes.gravity = 0.15f;
    ashes.buoyancy = 4.0f;
    ashes.cooling = 0.8f;
    ashes.drag = 2.5f;
    ashes.eddies = 1.1f;
    ashes.eddySize = 0.6f;
    ashes.look = ParticleLook::Streak;
    ashes.lit = false;
    ashes.stretch = 0.02f;
    ashes.color = Of({0.0f, 0.0f, 0.0f});
    ashes.opacity = 4.0f;
    ashes.emission = {{{0.0f, {1.0f, 0.55f, 0.2f}}, {1.0f, {1.0f, 0.22f, 0.03f}}}};
    ashes.emissionNits = 60000.0f;
    ashes.emissionCurve = {{{0.0f, 1.0f}, {0.7f, 0.6f}, {1.0f, 0.0f}}};
    emitters.push_back(ashes);

    ParticleEmitter sparks;
    sparks.name = "Sparks";
    sparks.position = {2.75f, 0.95f, 0.2f};
    sparks.direction = hlsl::normalize(float3(-0.85f, 0.35f, 0.25f));
    sparks.rate = 900.0f;
    sparks.warmUp = 1.5f;
    sparks.lifetime = {0.5f, 1.3f};
    sparks.speed = {3.0f, 6.5f};
    sparks.spread = 14.0f;
    sparks.size = {0.002f, 0.004f};
    sparks.drag = 0.4f;
    sparks.collide = true;
    sparks.bounce = 0.45f;
    sparks.friction = 0.25f;
    sparks.look = ParticleLook::Streak;
    sparks.lit = false;
    sparks.stretch = 0.02f;
    sparks.color = Of({0.0f, 0.0f, 0.0f});
    sparks.opacity = 4.0f;
    sparks.emission = {{{0.0f, {1.0f, 0.8f, 0.5f}}, {0.5f, {1.0f, 0.5f, 0.15f}}, {1.0f, {1.0f, 0.2f, 0.03f}}}};
    sparks.emissionNits = 150000.0f;
    sparks.emissionCurve = {{{0.0f, 1.0f}, {0.6f, 0.4f}, {1.0f, 0.0f}}};
    emitters.push_back(sparks);

    ParticleEmitter steam;
    steam.name = "Steam";
    steam.position = {-2.7f, 0.05f, 0.4f};
    steam.shape = ParticleShape::Box;
    steam.extent = {0.25f, 0.0f, 0.25f};
    steam.rate = 40.0f;
    steam.warmUp = 5.0f;
    steam.lifetime = {2.0f, 3.6f};
    steam.speed = {0.5f, 0.9f};
    steam.spread = 14.0f;
    steam.size = {0.1f, 0.16f};
    steam.gravity = 0.0f;
    steam.buoyancy = 1.0f;
    steam.cooling = 0.6f;
    steam.drag = 1.4f;
    steam.eddies = 0.3f;
    steam.eddySize = 0.8f;
    steam.look = ParticleLook::Smoke;
    steam.color = Of({0.95f, 0.95f, 0.95f});
    steam.opacity = 0.7f;
    steam.opacityCurve = {{{0.0f, 0.0f}, {0.1f, 1.0f}, {0.5f, 0.6f}, {1.0f, 0.0f}}};
    steam.sizeCurve = {{{0.0f, 1.0f}, {1.0f, 4.5f}}};
    steam.shadow = 1.0f;
    emitters.push_back(steam);

    // The pipe's water: the jet in strands, clear and drawn out, the drops it breaks up into, those they throw up where
    // they hit, and the finest of it, which the air carries off.
    ParticleEmitter jet;
    jet.name = "Jet";
    jet.position = mouth;
    jet.direction = {-0.16f, 1.0f, 0.1f};
    jet.shape = ParticleShape::Disc;
    jet.extent = {0.022f, 0.0f, 0.022f};
    jet.rate = 1100.0f;
    jet.warmUp = 1.0f;
    jet.lifetime = {0.4f, 0.75f};
    jet.speed = {5.4f, 6.3f};
    jet.spread = 3.0f;
    jet.size = {0.005f, 0.015f};
    jet.sizeCurve = {{{0.0f, 0.8f}, {0.4f, 1.2f}, {1.0f, 1.5f}}};
    jet.drag = 0.12f;
    jet.wind = 0.4f;
    jet.look = ParticleLook::Spray;
    jet.stretch = 0.022f;
    jet.color = Of({0.62f, 0.66f, 0.7f});
    jet.anisotropy = 0.75f;
    jet.opacity = 0.8f;
    jet.opacityCurve = {{{0.0f, 1.0f}, {0.5f, 0.7f}, {1.0f, 0.0f}}};
    jet.detail = 0.9f;
    emitters.push_back(jet);

    ParticleEmitter drops = jet;
    drops.name = "Drops";
    drops.rate = 7000.0f;
    drops.warmUp = 2.0f;
    drops.lifetime = {1.7f, 2.2f};
    drops.speed = {4.4f, 6.5f};
    drops.spread = 8.0f;
    drops.size = {0.0006f, 0.0032f};
    drops.sizeCurve = {};
    drops.drag = 0.2f;
    drops.wind = 0.6f;
    drops.eddies = 0.25f;
    drops.eddySize = 0.4f;
    drops.collide = true;
    drops.dieOnHit = true;
    drops.hitEmitter = i32(emitters.size()) + 1;
    drops.hits = 1;
    drops.look = ParticleLook::Streak;
    drops.stretch = 0.011f;
    drops.color = Of({0.7f, 0.74f, 0.78f});
    drops.anisotropy = 0.78f;
    drops.opacity = 0.85f;
    drops.opacityCurve = {};
    emitters.push_back(drops);

    ParticleEmitter splash;
    splash.name = "Splash";
    splash.lifetime = {0.15f, 0.4f};
    splash.speed = {0.6f, 1.9f};
    splash.spread = 70.0f;
    splash.size = {0.0008f, 0.0026f};
    splash.drag = 0.5f;
    splash.look = ParticleLook::Streak;
    splash.stretch = 0.012f;
    splash.color = drops.color;
    splash.anisotropy = 0.75f;
    splash.opacity = 0.8f;
    splash.opacityCurve = {{{0.0f, 1.0f}, {0.6f, 0.9f}, {1.0f, 0.0f}}};
    emitters.push_back(splash);

    ParticleEmitter mist;
    mist.name = "Mist";
    mist.position = mouth + float3(-0.3f, 1.25f, 0.18f);
    mist.direction = {-0.6f, -0.7f, 0.2f};
    mist.shape = ParticleShape::Sphere;
    mist.extent = {0.32f, 0.4f, 0.3f};
    mist.rate = 160.0f;
    mist.warmUp = 2.0f;
    mist.lifetime = {0.8f, 1.7f};
    mist.speed = {0.1f, 0.6f};
    mist.spread = 70.0f;
    mist.size = {0.06f, 0.16f};
    mist.sizeCurve = {{{0.0f, 1.0f}, {1.0f, 3.0f}}};
    mist.gravity = 0.08f;
    mist.drag = 2.5f;
    mist.eddies = 0.4f;
    mist.eddySize = 0.6f;
    mist.look = ParticleLook::Smoke;
    mist.detail = 0.9f;
    mist.color = Of({0.9f, 0.93f, 0.97f});
    mist.anisotropy = 0.75f;
    mist.opacity = 0.022f;
    mist.opacityCurve = {{{0.0f, 0.0f}, {0.25f, 1.0f}, {1.0f, 0.0f}}};
    emitters.push_back(mist);

    ParticleEmitter dust;
    dust.name = "Dust";
    dust.around = {6.0f, 4.0f, 6.0f};
    dust.capacity = 3000;
    dust.bursts = {{.count = 3000}};
    dust.lifetime = 0.0f;
    dust.size = {0.0006f, 0.0014f};
    dust.gravity = 0.02f;
    dust.drag = 20.0f;
    dust.eddies = 0.12f;
    dust.eddySize = 1.5f;
    dust.color = Of({0.8f, 0.76f, 0.7f});
    dust.anisotropy = 0.7f;
    dust.opacity = 2.0f;
    emitters.push_back(dust);

    scene.dynamics.wind = {.speed = 0.7f, .heading = 100.0f, .gustiness = 0.35f, .turbulence = 0.25f};
    SetSun(scene, 18.0f, 138.0f);
    LookAt(scene.camera, {0.4f, 1.6f, 6.6f}, {0.1f, 1.45f, 0.0f});
    scene.camera.verticalFov = 0.88f;
    scene.camera.ev100 = 11.5f;
    return scene;
}

// The snow of terrain_snow in a storm: a million flakes in the gusts, wherever the camera goes, the drift that runs
// over the ground, and the far side of the valley lost in it; the low sun behind lights them.
SceneDesc MakeParticleSnow()
{
    SceneDesc scene = MakeTerrainSnow();
    scene.name = "particles_snow";
    scene.sky.sunElevation = 16.0f;
    const Terrain& terrain = *scene.terrain;
    const float3 eye = terrain.Drop({104.0f, 0.0f, 15.0f}, 1.6f);
    LookAt(scene.camera, eye, terrain.Drop({97.0f, 0.0f, 3.0f}, 1.2f));
    scene.camera.verticalFov = 0.8f;
    scene.camera.ev100 = 12.6f;
    scene.dynamics.wind = {.speed = 4.5f, .heading = 75.0f, .gustiness = 0.5f, .turbulence = 0.3f};
    scene.fog.layer = {.enabled = true,
                       .density = 0.009f,
                       .height = eye.y,
                       .falloff = 25.0f,
                       .albedo = 0.98f,
                       .anisotropy = 0.7f,
                       .noise = 0.4f,
                       .noiseScale = 22.0f};

    std::vector<ParticleEmitter>& emitters = scene.particles.emitters;
    ParticleEmitter flakes;
    flakes.name = "Flakes";
    flakes.around = {14.0f, 7.0f, 14.0f};
    flakes.capacity = 1'000'000;
    flakes.bursts = {{.count = 1'000'000}};
    flakes.lifetime = 0.0f;
    flakes.size = {0.001f, 0.0028f};
    flakes.dragSquared = 7.0f; // 1.2 m/s in still air
    flakes.eddies = 0.5f;
    flakes.eddySize = 1.2f;
    flakes.flutter = 0.5f;
    flakes.look = ParticleLook::Streak;
    flakes.stretch = 0.01f;
    flakes.color = Of({0.95f, 0.96f, 0.98f});
    flakes.anisotropy = 0.5f;
    flakes.opacity = 2.0f;
    emitters.push_back(flakes);

    ParticleEmitter drift;
    drift.name = "Drift";
    drift.position = terrain.Drop({99.0f, 0.0f, 6.0f}, 0.12f);
    drift.shape = ParticleShape::Box;
    drift.extent = {14.0f, 0.12f, 14.0f};
    drift.rate = 260.0f;
    drift.warmUp = 4.0f;
    drift.lifetime = {1.2f, 3.0f};
    drift.size = {0.25f, 0.6f};
    drift.gravity = 0.0f;
    drift.drag = 5.0f;
    drift.eddies = 0.35f;
    drift.eddySize = 1.0f;
    drift.color = Of({0.95f, 0.96f, 0.98f});
    drift.anisotropy = 0.5f;
    drift.opacity = 0.09f;
    drift.opacityCurve = {{{0.0f, 0.0f}, {0.3f, 1.0f}, {0.6f, 0.8f}, {1.0f, 0.0f}}};
    drift.sizeCurve = {{{0.0f, 0.7f}, {1.0f, 1.6f}}};
    drift.stretch = 0.15f;
    drift.softness = 0.35f;
    emitters.push_back(drift);
    return scene;
}

// A charge that goes off before a brick wall every seven seconds: the flash, the ball of fire that rolls up into its
// smoke, bricks and stones flung over the lot, each drawing its own trail of dust until it lies still, grit, sparks,
// and the dust the blast drives over the ground. Everything in it passes through everything else.
SceneDesc MakeParticleBlast()
{
    SceneDesc scene;
    scene.name = "particles_blast";
    scene.textureSets.push_back(MakeGravelTextures(1024));
    scene.textureSets.push_back(MakeBrickTextures(512));
    scene.textureSets.push_back(MakeStoneTextures(512));
    const u32 gravel = Textured(scene, "Gravel", 0, {0.8f, 0.76f, 0.7f});
    const u32 wall = Textured(scene, "Wall", 1, {1.0f, 1.0f, 1.0f});
    const u32 concrete = Textured(scene, "Concrete", 2, {0.9f, 0.88f, 0.84f});
    const float3 clays[] = {{0.34f, 0.13f, 0.08f},
                            {0.42f, 0.18f, 0.11f},
                            {0.27f, 0.1f, 0.07f},
                            {0.46f, 0.24f, 0.16f},
                            {0.2f, 0.09f, 0.07f}};
    u32 bricks[std::size(clays)];
    for (size_t i = 0; i < std::size(clays); ++i)
    {
        bricks[i] = Textured(scene, std::format("Brick{}", i), 2, clays[i] * 1.7f);
    }
    const u32 mortar = Textured(scene, "Mortar", 2, {0.62f, 0.6f, 0.56f});
    AddSurface(scene, "Ground", {-40.0f, 0.0f, 40.0f}, {40.0f, 0.0f, 40.0f}, {40.0f, 0.0f, -40.0f},
               {-40.0f, 0.0f, -40.0f}, {0.0f, 1.0f, 0.0f}, gravel, 2.5f);
    // The hall behind: brick, on a concrete base, with dark windows.
    AddSurface(scene, "Hall", {-40.0f, 0.0f, -15.0f}, {40.0f, 0.0f, -15.0f}, {40.0f, 9.0f, -15.0f},
               {-40.0f, 9.0f, -15.0f}, {0.0f, 0.0f, 1.0f}, wall, 1.1f);
    const u32 base = AddMesh(scene, MakeBox("Base", {40.0f, 0.45f, 0.15f}));
    SetTransform(AddInstance(scene, "Base", base, concrete), {0.0f, 0.45f, -14.95f});
    const u32 dark = AddMaterial(scene, {.name = "Window", .baseColor = {0.02f, 0.022f, 0.025f}, .roughness = 0.15f});
    const u32 pane = AddMesh(scene, MakeBox("Pane", {0.95f, 1.3f, 0.02f}));
    const u32 sill = AddMesh(scene, MakeBox("Sill", {1.15f, 0.09f, 0.14f}));
    const u32 bar = AddMesh(scene, MakeBox("Bar", {0.03f, 1.3f, 0.04f}));
    for (int i = -6; i <= 6; ++i)
    {
        const float x = 4.2f * float(i) + 1.3f;
        SetTransform(AddInstance(scene, "Pane", pane, dark), {x, 3.6f, -14.98f});
        SetTransform(AddInstance(scene, "Sill", sill, concrete), {x, 2.2f, -14.95f});
        SetTransform(AddInstance(scene, "Lintel", sill, concrete), {x, 5.0f, -14.95f});
        SetTransform(AddInstance(scene, "Bar", bar, concrete), {x, 3.6f, -14.95f});
    }

    // What the charge stands before: a wall of loose courses, broken down to its left.
    Random random(23);
    const u32 brick = AddMesh(scene, MakeBox("Brick", {0.117f, 0.033f, 0.057f}));
    const u32 joint = AddMesh(scene, MakeBox("Joint", {0.126f, 0.039f, 0.05f}));
    const auto top = [](float x) // where the wall ends
    {
        return 2.1f - 1.5f * std::exp(-0.35f * (x + 2.6f) * (x + 2.6f)) -
               0.35f * std::sin(3.1f * x) * std::sin(1.3f * x);
    };
    for (u32 course = 0; course < 28; ++course)
    {
        const float y = 0.036f + 0.0745f * float(course);
        for (u32 i = 0; i < 34; ++i)
        {
            const float x = -4.6f + 0.25f * (float(i) + 0.5f * float(course & 1u));
            if (y > top(x) + 0.05f * random.Next())
            {
                continue;
            }
            const float3 at{x, y, -2.6f};
            SetTransform(AddInstance(scene, "Joint", joint, mortar), at);
            SetTransform(AddInstance(scene, "Brick", brick, bricks[random.NextU32() % std::size(clays)]),
                         at + float3(0.0f, 0.0f, random.Range(-0.003f, 0.003f)), random.Range(-0.012f, 0.012f));
        }
    }
    // What fell from it before, and the stones of the lot.
    u32 lumps[6];
    for (u32 i = 0; i < 6; ++i)
    {
        lumps[i] = AddMesh(scene, MakeRubble(std::format("Lump{}", i), {0.1f, 0.06f, 0.075f}, 40 + i));
    }
    for (u32 i = 0; i < 160; ++i)
    {
        const float x = random.Range(-5.2f, 1.0f) + random.Range(-1.0f, 1.0f);
        const float z = -2.4f + 1.9f * random.Next() * random.Next() * (random.Next() < 0.35f ? -1.0f : 1.0f);
        const u32 clay = bricks[random.NextU32() % std::size(clays)];
        const bool whole = random.Next() < 0.3f;
        Place(AddInstance(scene, "Fallen", whole ? brick : lumps[random.NextU32() % 6], clay),
              {x, whole ? 0.04f : 0.05f, z}, random.Range(0.0f, 6.28f), random.Range(-0.3f, 0.3f),
              whole ? 1.0f : random.Range(0.35f, 1.1f));
    }
    for (u32 i = 0; i < 500; ++i)
    {
        const float size = 0.12f * std::pow(random.Next(), 3.0f) + 0.02f;
        Place(AddInstance(scene, "Stone", lumps[random.NextU32() % 6], concrete),
              {random.Range(-9.0f, 9.0f), 0.3f * size, random.Range(-9.0f, 6.0f)}, random.Range(0.0f, 6.28f),
              random.Range(-0.4f, 0.4f), size * 9.0f);
    }

    const float3 charge{0.2f, 0.25f, -1.2f};
    constexpr float kEvery = 7.0f;
    const auto blast = [&](const char* name)
    {
        ParticleEmitter e;
        e.name = name;
        e.position = charge;
        e.duration = 1.5f;
        e.repeat = kEvery - e.duration;
        return e;
    };
    std::vector<ParticleEmitter>& emitters = scene.particles.emitters;

    ParticleEmitter flash = blast("Flash");
    // Glows of all sizes one in the other, the smaller the brighter: white in the middle, and no edge around it.
    flash.bursts = {{.count = 5}};
    flash.shape = ParticleShape::Sphere;
    flash.extent = {0.3f, 0.3f, 0.3f};
    flash.lifetime = {0.07f, 0.13f};
    flash.size = {0.3f, 1.1f};
    flash.sizeCurve = {{{0.0f, 0.5f}, {1.0f, 1.5f}}};
    flash.gravity = 0.0f;
    flash.lit = false;
    flash.color = Of({0.0f, 0.0f, 0.0f});
    flash.opacity = 0.3f;
    flash.opacityCurve = {{{0.0f, 1.0f}, {1.0f, 0.0f}}};
    flash.emission = {{{0.0f, {1.0f, 0.85f, 0.6f}}, {1.0f, {1.0f, 0.5f, 0.15f}}}};
    flash.emissionNits = 300'000.0f;
    emitters.push_back(flash);

    ParticleEmitter halo = flash;
    halo.name = "Halo";
    halo.bursts = {{.count = 7}};
    halo.size = {1.0f, 6.0f};
    halo.opacity = 0.06f;
    halo.emissionNits = 120'000.0f;
    emitters.push_back(halo);

    ParticleEmitter fire = blast("Fire");
    fire.bursts = {{.count = 60}, {.at = 0.06f, .count = 24}};
    fire.shape = ParticleShape::Sphere;
    fire.extent = {0.3f, 0.25f, 0.3f};
    fire.lifetime = {1.6f, 3.2f};
    fire.speed = {1.0f, 13.0f};
    fire.spread = 80.0f;
    fire.radial = 2.5f;
    fire.size = {0.3f, 0.55f};
    fire.sizeCurve = {{{0.0f, 0.4f}, {0.08f, 1.0f}, {0.4f, 1.9f}, {1.0f, 3.0f}}};
    fire.gravity = 0.0f;
    fire.buoyancy = 7.0f;
    fire.cooling = 1.3f;
    fire.drag = 4.5f;
    fire.eddies = 0.9f;
    fire.eddySize = 1.4f;
    fire.look = ParticleLook::Smoke;
    fire.color = {{{0.0f, {0.1f, 0.09f, 0.08f}}, {0.5f, {0.2f, 0.18f, 0.16f}}, {1.0f, {0.34f, 0.32f, 0.3f}}}};
    fire.opacity = 5.0f;
    fire.opacityCurve = {{{0.0f, 1.0f}, {0.45f, 0.7f}, {1.0f, 0.0f}}};
    fire.emission = {{{0.0f, {1.0f, 0.68f, 0.32f}}, {0.12f, {1.0f, 0.5f, 0.15f}}, {0.35f, {1.0f, 0.24f, 0.03f}}}};
    fire.emissionNits = 60'000.0f;
    fire.emissionCurve = {{{0.0f, 1.0f}, {0.06f, 0.6f}, {0.16f, 0.22f}, {0.32f, 0.03f}, {0.42f, 0.0f}}};
    fire.spin = {-50.0f, 50.0f};
    fire.shadow = 1.0f;
    emitters.push_back(fire);

    ParticleEmitter smoke = blast("Smoke");
    smoke.bursts = {{.at = 0.12f, .count = 26}, {.at = 0.3f, .count = 20}, {.at = 0.55f, .count = 14}};
    smoke.shape = ParticleShape::Sphere;
    smoke.extent = {0.7f, 0.5f, 0.7f};
    smoke.lifetime = {4.0f, 6.5f};
    smoke.speed = {1.5f, 6.0f};
    smoke.spread = 40.0f;
    smoke.size = {0.45f, 0.8f};
    smoke.sizeCurve = {{{0.0f, 0.6f}, {0.2f, 1.5f}, {1.0f, 3.2f}}};
    smoke.gravity = 0.0f;
    smoke.buoyancy = 3.0f;
    smoke.cooling = 0.7f;
    smoke.drag = 1.8f;
    smoke.eddies = 0.6f;
    smoke.eddySize = 2.0f;
    smoke.look = ParticleLook::Smoke;
    smoke.color = {{{0.0f, {0.24f, 0.22f, 0.2f}}, {1.0f, {0.5f, 0.48f, 0.46f}}}};
    smoke.opacity = 3.0f;
    smoke.opacityCurve = {{{0.0f, 0.0f}, {0.05f, 1.0f}, {0.4f, 0.6f}, {1.0f, 0.0f}}};
    smoke.spin = {-20.0f, 20.0f};
    smoke.shadow = 1.0f;
    emitters.push_back(smoke);

    ParticleEmitter skirt = blast("Dust");
    skirt.position = {charge.x, 0.2f, charge.z};
    skirt.bursts = {{.count = 150}};
    skirt.shape = ParticleShape::Ring;
    skirt.extent = {0.5f, 0.12f, 0.0f};
    skirt.lifetime = {2.0f, 5.0f};
    skirt.speed = {0.2f, 1.6f};
    skirt.radial = 14.0f;
    skirt.size = {0.25f, 0.5f};
    skirt.sizeCurve = {{{0.0f, 0.4f}, {0.15f, 1.3f}, {1.0f, 3.2f}}};
    skirt.gravity = 0.02f;
    skirt.drag = 3.4f;
    skirt.eddies = 0.5f;
    skirt.eddySize = 1.5f;
    skirt.look = ParticleLook::Smoke;
    skirt.color = Of({0.56f, 0.5f, 0.43f});
    skirt.opacity = 1.3f;
    skirt.opacityCurve = {{{0.0f, 0.2f}, {0.05f, 1.0f}, {0.35f, 0.6f}, {1.0f, 0.0f}}};
    skirt.shadow = 0.8f;
    emitters.push_back(skirt);

    const u32 debris = u32(emitters.size());
    ParticleEmitter chunks = blast("Debris");
    chunks.shape = ParticleShape::Sphere;
    chunks.extent = {0.35f, 0.15f, 0.35f};
    chunks.bursts = {{.count = 130}};
    chunks.capacity = 520; // what four blasts threw lies about
    chunks.lifetime = 0.0f;
    chunks.speed = {3.0f, 14.0f};
    chunks.spread = 62.0f;
    chunks.size = {0.3f, 1.25f};
    chunks.spin = {-900.0f, 900.0f};
    chunks.drag = 0.05f;
    chunks.collide = true;
    chunks.bounce = 0.28f;
    chunks.friction = 0.65f;
    chunks.look = ParticleLook::Mesh;
    chunks.bodyDensity = 1900.0f;
    for (u32 i = 0; i < 12; ++i)
    {
        chunks.meshes.push_back({.mesh = lumps[i % 6], .material = i < 8 ? bricks[i % std::size(clays)] : concrete});
    }
    emitters.push_back(chunks);

    ParticleEmitter trails;
    trails.name = "Trails";
    trails.parent = i32(debris);
    trails.parentAge = 1.1f;
    trails.rate = 75.0f;
    trails.lifetime = {0.5f, 1.5f};
    trails.inherit = 0.12f;
    trails.size = {0.03f, 0.06f};
    trails.sizeCurve = {{{0.0f, 1.0f}, {1.0f, 4.0f}}};
    trails.gravity = 0.0f;
    trails.drag = 3.0f;
    trails.eddies = 0.25f;
    trails.eddySize = 0.5f;
    trails.look = ParticleLook::Smoke;
    trails.color = Of({0.52f, 0.46f, 0.4f});
    trails.opacity = 0.7f;
    trails.opacityCurve = {{{0.0f, 1.0f}, {1.0f, 0.0f}}};
    trails.shadow = 0.5f;
    emitters.push_back(trails);

    ParticleEmitter grit = blast("Grit");
    grit.shape = ParticleShape::Sphere;
    grit.extent = {0.3f, 0.1f, 0.3f};
    grit.bursts = {{.count = 6000}};
    grit.lifetime = {1.5f, 6.0f};
    grit.speed = {2.0f, 17.0f};
    grit.spread = 70.0f;
    grit.size = {0.003f, 0.011f};
    grit.drag = 0.35f;
    grit.collide = true;
    grit.bounce = 0.3f;
    grit.friction = 0.5f;
    grit.look = ParticleLook::Streak;
    grit.stretch = 0.008f;
    grit.color = Of({0.3f, 0.24f, 0.19f});
    grit.anisotropy = 0.0f;
    grit.opacity = 8.0f;
    emitters.push_back(grit);

    ParticleEmitter sparks = blast("Sparks");
    sparks.bursts = {{.count = 700}};
    sparks.lifetime = {0.3f, 1.5f};
    sparks.speed = {5.0f, 24.0f};
    sparks.spread = 80.0f;
    sparks.size = {0.003f, 0.007f};
    sparks.drag = 1.2f;
    sparks.eddies = 0.8f;
    sparks.collide = true;
    sparks.look = ParticleLook::Streak;
    sparks.stretch = 0.016f;
    sparks.lit = false;
    sparks.color = Of({0.0f, 0.0f, 0.0f});
    sparks.opacity = 4.0f;
    sparks.emission = {{{0.0f, {1.0f, 0.75f, 0.4f}}, {0.5f, {1.0f, 0.45f, 0.12f}}, {1.0f, {1.0f, 0.18f, 0.02f}}}};
    sparks.emissionNits = 500'000.0f;
    sparks.emissionCurve = {{{0.0f, 1.0f}, {0.5f, 0.4f}, {1.0f, 0.0f}}};
    emitters.push_back(sparks);

    scene.dynamics.wind = {.speed = 1.2f, .heading = 20.0f, .gustiness = 0.3f, .turbulence = 0.25f};
    SetSun(scene, 27.0f, 60.0f);
    LookAt(scene.camera, {-1.6f, 1.7f, 9.5f}, {0.1f, 1.9f, -1.5f});
    scene.camera.verticalFov = 0.75f;
    scene.camera.ev100 = 13.6f;
    return scene;
}

} // namespace air::scenes
