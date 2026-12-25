#include "ParticlePanel.h"

#include "air/core/Log.h"
#include "air/renderer/SceneFiles.h"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>

namespace air::editor
{

namespace
{

using renderer::ParticleEmitter;
using renderer::ParticleForce;
using renderer::ParticleGas;
using renderer::Particles;
using renderer::ParticleUnit;

constexpr float kWatchSeconds = 0.5f;

float DragSpeed(float value)
{
    return std::max(std::abs(value) * 0.01f, 0.01f);
}

bool Drag(const char* label, float& value)
{
    return ImGui::DragFloat(label, &value, DragSpeed(value), 0.0f, 0.0f, "%.4g");
}

bool DragUnsigned(const char* label, u32& value)
{
    return ImGui::DragScalar(label, ImGuiDataType_U32, &value, 1.0f);
}

// A control for every field, from the list the files are read by (VisitParticleFields).
class Controls final : public renderer::ParticleFieldVisitor
{
public:
    explicit Controls(const Particles& particles) : mParticles(particles) {}
    bool Changed() const { return mChanged; }

    void Field(const char* key, bool& value) override { mChanged |= ImGui::Checkbox(key, &value); }
    void Field(const char* key, u32& value) override
    {
        // Which instances of the scene are an emitter's bodies is the description's to say.
        const bool fixed = std::string_view(key) == "firstInstance" || std::string_view(key) == "instanceCount";
        ImGui::BeginDisabled(fixed);
        mChanged |= DragUnsigned(key, value);
        ImGui::EndDisabled();
    }
    void Field(const char* key, float& value, ParticleUnit) override { mChanged |= Drag(key, value); }
    void Field(const char* key, renderer::float3& value, ParticleUnit) override
    {
        float v[3] = {value.x, value.y, value.z};
        if (ImGui::DragFloat3(key, v, DragSpeed(std::max({std::abs(v[0]), std::abs(v[1]), std::abs(v[2])})), 0.0f, 0.0f,
                              "%.4g"))
        {
            value = {v[0], v[1], v[2]};
            mChanged = true;
        }
    }
    void Field(const char* key, std::string& value) override
    {
        char text[128];
        std::snprintf(text, sizeof(text), "%s", value.c_str());
        // Taken when done: a name half typed may be another's.
        if (ImGui::InputText(key, text, sizeof(text), ImGuiInputTextFlags_EnterReturnsTrue))
        {
            value = text;
            mChanged = true;
        }
    }
    void Field(const char* key, renderer::ParticleRange& value, ParticleUnit) override
    {
        float v[2] = {value.min, value.max};
        if (ImGui::DragFloat2(key, v, DragSpeed(value.max), 0.0f, 0.0f, "%.4g"))
        {
            // The end being dragged takes the other with it.
            value = v[0] != value.min ? renderer::ParticleRange(v[0], std::max(v[0], v[1]))
                                      : renderer::ParticleRange(std::min(v[0], v[1]), v[1]);
            mChanged = true;
        }
    }
    void Field(const char* key, renderer::ParticleCurve& value) override
    {
        Keys(key, value.keys,
             [this](renderer::ParticleCurve::Key& k)
             {
                 float v[2] = {k.at, k.value};
                 if (ImGui::DragFloat2("at, value", v, 0.01f, 0.0f, 0.0f, "%.4g"))
                 {
                     k = {v[0], v[1]};
                     mChanged = true;
                 }
             });
    }
    void Field(const char* key, renderer::ParticleColors& value) override
    {
        Keys(key, value.keys,
             [this](renderer::ParticleColors::Key& k)
             {
                 ImGui::SetNextItemWidth(80.0f);
                 mChanged |= Drag("at", k.at);
                 ImGui::SameLine();
                 float c[3] = {k.color.x, k.color.y, k.color.z};
                 if (ImGui::ColorEdit3("color", c, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR))
                 {
                     k.color = {c[0], c[1], c[2]};
                     mChanged = true;
                 }
             });
    }
    void Field(const char* key, std::vector<renderer::ParticleBurst>& value) override
    {
        Keys(key, value, [this](renderer::ParticleBurst& b) { renderer::VisitParticleFields(b, *this); });
    }
    void Field(const char* key, std::vector<renderer::ParticleMesh>& value) override
    {
        Keys(key, value, [this](renderer::ParticleMesh& m) { renderer::VisitParticleFields(m, *this); });
    }
    // Per instance, filled by whatever placed them.
    void Field(const char* key, std::vector<u32>& value) override { ImGui::Text("%s: %zu", key, value.size()); }
    void Field(const char* key, std::vector<float>& value, ParticleUnit) override
    {
        ImGui::Text("%s: %zu", key, value.size());
    }
    void Choice(const char* key, u8& value, std::span<const char* const> names) override
    {
        int current = value;
        if (ImGui::Combo(key, &current, names.data(), int(names.size())))
        {
            value = u8(current);
            mChanged = true;
        }
    }
    void Emitter(const char* key, i32& index) override { OneOf(key, index, mParticles.emitters); }
    void Gas(const char* key, i32& index) override { OneOf(key, index, mParticles.gases); }
    void Index(const char* key, i32& index) override { mChanged |= ImGui::DragInt(key, &index, 0.1f, -1, 1 << 30); }

private:
    template <class Item> void OneOf(const char* key, i32& index, const std::vector<Item>& items)
    {
        const char* current = index >= 0 && size_t(index) < items.size() ? items[size_t(index)].name.c_str() : "none";
        if (ImGui::BeginCombo(key, current))
        {
            for (i32 i = -1; i < i32(items.size()); ++i)
            {
                ImGui::PushID(i);
                if (ImGui::Selectable(i < 0 ? "none" : items[size_t(i)].name.c_str(), i == index))
                {
                    index = i;
                    mChanged = true;
                }
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
    }
    // A list with its rows to add and remove.
    template <class Item, class Function> void Keys(const char* key, std::vector<Item>& items, Function&& row)
    {
        if (!ImGui::TreeNode(key, "%s (%zu)", key, items.size()))
        {
            return;
        }
        for (size_t i = 0; i < items.size(); ++i)
        {
            ImGui::PushID(int(i));
            if (ImGui::SmallButton("x"))
            {
                items.erase(items.begin() + std::ptrdiff_t(i));
                mChanged = true;
                ImGui::PopID();
                break;
            }
            ImGui::SameLine();
            ImGui::BeginGroup();
            row(items[i]);
            ImGui::EndGroup();
            ImGui::PopID();
        }
        if (ImGui::SmallButton("add"))
        {
            items.push_back(items.empty() ? Item{} : items.back());
            mChanged = true;
        }
        ImGui::TreePop();
    }

    const Particles& mParticles;
    bool mChanged = false;
};

// Where each of `count` things goes when `gone` of them from `first` on are taken out (-1: these).
std::vector<i32> Without(size_t count, u32 first, u32 gone)
{
    std::vector<i32> to;
    to.reserve(count);
    for (u32 i = 0; i < u32(count); ++i)
    {
        to.push_back(i >= first && i < first + gone ? -1 : i32(i < first ? i : i - gone));
    }
    return to;
}

// Where each goes when the last `moved` are put at `first`.
std::vector<i32> MovedBack(size_t count, u32 first, u32 moved)
{
    std::vector<i32> to;
    for (u32 i = 0; i < u32(count); ++i)
    {
        const u32 appended = u32(count) - moved;
        to.push_back(i32(i < first ? i : i < appended ? i + moved : first + (i - appended)));
    }
    return to;
}

// Keeps what an emitter names on the ones it meant after emitters and gases went where the lists say.
void Renumber(ParticleEmitter& e, const std::vector<i32>& to, const std::vector<i32>& gases)
{
    const auto follow = [](i32& index, const std::vector<i32>& where)
    { index = index < 0 || size_t(index) >= where.size() ? -1 : where[size_t(index)]; };
    follow(e.parent, to);
    follow(e.hitEmitter, to);
    follow(e.gas, gases);
    e.hits = e.hitEmitter < 0 ? 0 : e.hits;
}

void Remove(Particles& particles, const renderer::PlacedParticles& placed)
{
    const std::vector<i32> to = Without(particles.emitters.size(), placed.firstEmitter, placed.emitterCount);
    const std::vector<i32> gases = Without(particles.gases.size(), placed.firstGas, placed.gasCount);
    const auto erase = [](auto& items, u32 first, u32 count)
    {
        const auto at = items.begin() + std::ptrdiff_t(first);
        items.erase(at, at + std::ptrdiff_t(count));
    };
    erase(particles.emitters, placed.firstEmitter, placed.emitterCount);
    erase(particles.forces, placed.firstForce, placed.forceCount);
    erase(particles.gases, placed.firstGas, placed.gasCount);
    for (ParticleEmitter& e : particles.emitters)
    {
        Renumber(e, to, gases);
    }
}

// Moves what `placed` appended at the end to where `old`'s used to be.
void MoveBack(Particles& particles, const renderer::PlacedParticles& old, const renderer::PlacedParticles& placed)
{
    const auto rotate = [](auto& items, u32 first, u32 count)
    { std::rotate(items.begin() + std::ptrdiff_t(first), items.end() - std::ptrdiff_t(count), items.end()); };
    rotate(particles.emitters, old.firstEmitter, placed.emitterCount);
    rotate(particles.forces, old.firstForce, placed.forceCount);
    rotate(particles.gases, old.firstGas, placed.gasCount);
    const std::vector<i32> to = MovedBack(particles.emitters.size(), old.firstEmitter, placed.emitterCount);
    const std::vector<i32> gases = MovedBack(particles.gases.size(), old.firstGas, placed.gasCount);
    for (ParticleEmitter& e : particles.emitters)
    {
        Renumber(e, to, gases);
    }
}

// What emitters outside an effect name of it, while its own are exchanged for those of its changed file.
struct Link
{
    u32 emitter = 0;                        // whose it is, counted without the effect's
    i32 ParticleEmitter::*member = nullptr; // parent, hitEmitter or gas
    u32 target = 0;                         // of the effect's emitters or gases
    u32 hits = 0;                           // of the hitEmitter
};

std::vector<Link> LinksInto(const Particles& particles, const renderer::PlacedParticles& effect)
{
    std::vector<Link> links;
    u32 outside = 0;
    for (u32 i = 0; i < u32(particles.emitters.size()); ++i)
    {
        if (i >= effect.firstEmitter && i - effect.firstEmitter < effect.emitterCount)
        {
            continue;
        }
        const ParticleEmitter& e = particles.emitters[i];
        const auto note = [&](i32 ParticleEmitter::*member, u32 first, u32 count)
        {
            if (const i32 target = e.*member; target >= i32(first) && target < i32(first + count))
            {
                links.push_back({.emitter = outside, .member = member, .target = u32(target) - first, .hits = e.hits});
            }
        };
        note(&ParticleEmitter::parent, effect.firstEmitter, effect.emitterCount);
        note(&ParticleEmitter::hitEmitter, effect.firstEmitter, effect.emitterCount);
        note(&ParticleEmitter::gas, effect.firstGas, effect.gasCount);
        ++outside;
    }
    return links;
}

// Which of a changed file's things (`now`) is thing `target` of the file before: the one of its name (the same one of
// several), or where it had none the one in its place; -1 when there is none any more.
template <class Item> i32 SameThing(const std::vector<Item>& before, const std::vector<Item>& now, u32 target)
{
    const std::string& name = before[target].name;
    if (name.empty())
    {
        return target < now.size() ? i32(target) : -1;
    }
    const auto called = [&name](const Item& item) { return item.name == name; };
    auto left = std::count_if(before.begin(), before.begin() + std::ptrdiff_t(target), called);
    for (size_t i = 0; i < now.size(); ++i)
    {
        if (called(now[i]) && left-- == 0)
        {
            return i32(i);
        }
    }
    return -1;
}

// The number that thing `number` of a scene has in the scene loaded anew: the same where it has the same name, else
// that of the first of its name; nullopt when it is not there.
template <class Item>
std::optional<u32> NumberIn(const std::vector<Item>& now, const std::vector<Item>& before, u32 number)
{
    if (number >= before.size())
    {
        return std::nullopt;
    }
    const auto called = [&](const Item& item) { return item.name == before[number].name; };
    if (number < now.size() && called(now[number]))
    {
        return number;
    }
    const auto found = std::find_if(now.begin(), now.end(), called);
    return found != now.end() && !found->name.empty() ? std::optional(u32(found - now.begin())) : std::nullopt;
}

std::filesystem::file_time_type TimeOf(const std::filesystem::path& file)
{
    std::error_code ec;
    const std::filesystem::file_time_type time = std::filesystem::last_write_time(file, ec);
    return ec ? std::filesystem::file_time_type{} : time;
}

} // namespace

bool ParticlePanel::Fail(std::string what)
{
    mStatus = std::move(what);
    AIR_LOG(Error, "Particles", "{}", mStatus);
    return false;
}

// The effect onto `desc`, at the end of its particles.
bool ParticlePanel::Place(Effect& effect, renderer::SceneDesc& desc, std::vector<Made>& made)
{
    std::string problem;
    std::optional<renderer::PlacedParticles> placed =
        renderer::PlaceParticles(desc, effect.file, effect.path.parent_path(), effect.pose, &problem);
    if (!placed)
    {
        return Fail(std::format("{}: {}", renderer::PathToUtf8(effect.path), problem));
    }
    effect.placed = std::move(*placed);
    for (const renderer::ParticleAsset& a : effect.placed.assets)
    {
        const ParticleEmitter& e = desc.particles.emitters[a.emitter];
        Made m{.asset = a};
        if (a.mesh < 0)
        {
            m.material = e.material;
        }
        else
        {
            const renderer::ParticleMesh& worn = e.meshes[size_t(a.mesh)];
            m.mesh = a.solid != renderer::ParticleSolid::None ? i32(worn.mesh) : -1;
            m.material = a.makesMaterial ? i32(worn.material) : -1;
        }
        made.push_back(std::move(m));
    }
    return true;
}

const ParticlePanel::Made* ParticlePanel::MadeMesh(u32 mesh) const
{
    const auto at = std::find_if(mMade.begin(), mMade.end(), [&](const Made& m) { return m.mesh == i32(mesh); });
    return at != mMade.end() ? &*at : nullptr;
}

const ParticlePanel::Made* ParticlePanel::MadeMaterial(i32 material) const
{
    const auto at = std::find_if(mMade.begin(), mMade.end(),
                                 [&](const Made& m) { return material >= 0 && m.material == material; });
    return at != mMade.end() ? &*at : nullptr;
}

// Takes over a description that differs from the scene's in its particles and what they bring. The scene is made anew
// for meshes and materials it does not have, and for other bodies than it was made with.
void ParticlePanel::Apply(renderer::SceneDesc desc)
{
    renderer::Scene& scene = *mHost.scene();
    if (desc.meshes.size() == scene.Desc().meshes.size() && desc.materials.size() == scene.Desc().materials.size() &&
        scene.TakesParticles(desc.particles))
    {
        scene.SetParticles(desc.particles);
    }
    else
    {
        mHost.rebuild(std::move(desc));
    }
}

bool ParticlePanel::Add(Effect effect)
{
    renderer::SceneDesc desc = mHost.scene()->Desc();
    std::vector<Made> made = mMade;
    if (!Place(effect, desc, made))
    {
        return false;
    }
    mMade = std::move(made);
    mStatus = std::format("added {}: {} emitters", renderer::PathToUtf8(effect.path), effect.placed.emitterCount);
    AIR_LOG(Info, "Particles", "{}", mStatus);
    mEffects.push_back(std::move(effect));
    Apply(std::move(desc));
    return true;
}

bool ParticlePanel::AddFile(const std::filesystem::path& file, const renderer::ParticlePose& pose)
{
    Effect effect;
    effect.path = file;
    effect.time = TimeOf(file);
    effect.pose = pose;
    std::string problem;
    std::optional<renderer::ParticleFile> read = renderer::LoadParticleFile(file, &problem);
    if (!read)
    {
        return Fail(std::move(problem));
    }
    effect.file = std::move(*read);
    return Add(std::move(effect));
}

bool ParticlePanel::AddGas(renderer::float3 position)
{
    Effect effect;
    effect.path = "gas";
    effect.pose.position = position;
    ParticleGas gas;
    gas.name = "gas";
    gas.size = {8.0f, 6.0f, 8.0f};
    effect.file.particles.gases = {gas};
    effect.file.particles.emitters = {renderer::MakeGasSource(gas, 0, {0.0f, 0.5f, 0.0f})};
    return Add(std::move(effect));
}

bool ParticlePanel::RemoveEffect(size_t index)
{
    const renderer::PlacedParticles placed = mEffects.at(index).placed;
    Particles particles = mHost.scene()->Desc().particles;
    Remove(particles, placed);
    if (!SetParticles(particles))
    {
        return false;
    }
    Follow(index, placed, {});
    mEffects.erase(mEffects.begin() + std::ptrdiff_t(index));
    return true;
}

// The effects behind this one (added later) move by as much as it grew.
void ParticlePanel::Follow(size_t index, const renderer::PlacedParticles& before, const renderer::PlacedParticles& now)
{
    for (size_t i = index + 1; i < mEffects.size(); ++i)
    {
        renderer::PlacedParticles& p = mEffects[i].placed;
        p.firstEmitter += now.emitterCount - before.emitterCount;
        p.firstForce += now.forceCount - before.forceCount;
        p.firstGas += now.gasCount - before.gasCount;
    }
}

void ParticlePanel::Reload(Effect& effect)
{
    std::string problem;
    std::optional<renderer::ParticleFile> read = renderer::LoadParticleFile(effect.path, &problem);
    if (!read)
    {
        Fail(std::move(problem)); // what runs stays until the next change
        return;
    }
    renderer::SceneDesc desc = mHost.scene()->Desc();
    const renderer::PlacedParticles old = effect.placed;
    const std::vector<Link> links = LinksInto(desc.particles, old);
    Remove(desc.particles, old);
    Effect next = effect;
    next.file = std::move(*read);
    std::vector<Made> made = mMade;
    if (!Place(next, desc, made))
    {
        return;
    }
    MoveBack(desc.particles, old, next.placed);
    next.placed.firstEmitter = old.firstEmitter;
    next.placed.firstForce = old.firstForce;
    next.placed.firstGas = old.firstGas;
    std::string status = "reloaded " + renderer::PathToUtf8(effect.path);
    for (const Link& link : links)
    {
        const bool gas = link.member == &ParticleEmitter::gas;
        const i32 target = gas ? SameThing(effect.file.particles.gases, next.file.particles.gases, link.target)
                               : SameThing(effect.file.particles.emitters, next.file.particles.emitters, link.target);
        ParticleEmitter& e =
            desc.particles.emitters[link.emitter + (link.emitter >= old.firstEmitter ? next.placed.emitterCount : 0)];
        if (target < 0)
        {
            const std::string& name =
                gas ? effect.file.particles.gases[link.target].name : effect.file.particles.emitters[link.target].name;
            status += std::format("; it has no '{}' any more, which '{}' named", name, e.name);
            continue;
        }
        e.*link.member = i32(gas ? old.firstGas : old.firstEmitter) + target;
        e.hits = link.member == &ParticleEmitter::hitEmitter ? link.hits : e.hits;
    }
    if (const std::string wrong = renderer::ValidateSceneParticles(desc, desc.particles); !wrong.empty())
    {
        Fail(std::format("{}: {}", renderer::PathToUtf8(effect.path), wrong));
        return;
    }
    Follow(size_t(&effect - mEffects.data()), old, next.placed);
    effect.file = std::move(next.file);
    effect.placed = std::move(next.placed);
    mMade = std::move(made);
    mStatus = std::move(status);
    AIR_LOG(Info, "Particles", "{}", mStatus);
    Apply(std::move(desc));
}

void ParticlePanel::Poll(float deltaSeconds)
{
    mTimer += deltaSeconds;
    if (mTimer < kWatchSeconds)
    {
        return;
    }
    mTimer = 0.0f;
    for (Effect& effect : mEffects)
    {
        const std::filesystem::file_time_type time = TimeOf(effect.path);
        if (effect.time != std::filesystem::file_time_type{} && time != std::filesystem::file_time_type{} &&
            time != effect.time)
        {
            effect.time = time; // tried once a change
            Reload(effect);
        }
    }
}

void ParticlePanel::OnSceneLoad(renderer::SceneDesc& desc, bool sameScene)
{
    if (!sameScene || !mHost.scene())
    {
        mEffects.clear();
        mMade.clear();
        mEdited = false;
        mStatus.clear();
        return;
    }
    if (mEffects.empty() && !mEdited)
    {
        mMade.clear();
        return;
    }
    // The scene's own come first, as before (leaves dropped since are one more behind them). Each effect is placed
    // again behind these: what it makes of the scene's meshes and materials may have other numbers there.
    const renderer::SceneDesc& before = mHost.scene()->Desc();
    const Particles& kept = before.particles;
    renderer::PlacedParticles own{.emitterCount = u32(kept.emitters.size()),
                                  .forceCount = u32(kept.forces.size()),
                                  .gasCount = u32(kept.gases.size())};
    if (!mEffects.empty())
    {
        const renderer::PlacedParticles& first = mEffects.front().placed;
        own.emitterCount = first.firstEmitter;
        own.forceCount = first.firstForce;
        own.gasCount = first.firstGas;
    }
    own.emitterCount = std::min(own.emitterCount, u32(desc.particles.emitters.size()));
    own.forceCount = std::min(own.forceCount, u32(desc.particles.forces.size()));
    own.gasCount = std::min(own.gasCount, u32(desc.particles.gases.size()));
    std::vector<i32> emitters(kept.emitters.size(), -1); // where each is now
    std::vector<i32> forces(kept.forces.size(), -1);
    std::vector<i32> gases(kept.gases.size(), -1);
    const auto follow = [&](const renderer::PlacedParticles& was, const renderer::PlacedParticles& now)
    {
        const auto count = [](std::vector<i32>& to, u32 from, u32 at, u32 n)
        {
            for (u32 i = 0; i < n; ++i)
            {
                to[from + i] = i32(at + i);
            }
        };
        count(emitters, was.firstEmitter, now.firstEmitter, was.emitterCount);
        count(forces, was.firstForce, now.firstForce, was.forceCount);
        count(gases, was.firstGas, now.firstGas, was.gasCount);
    };
    follow(own, own);
    std::vector<Made> made; // in the scene loaded
    std::erase_if(mEffects,
                  [&](Effect& effect)
                  {
                      const renderer::PlacedParticles was = effect.placed;
                      if (!Place(effect, desc, made))
                      {
                          return true;
                      }
                      follow(was, effect.placed);
                      return false;
                  });
    // What an emitter wears has its number there: the scene's own and what the effects made again; what one made that
    // was taken out since comes over from the scene before.
    const auto meshNow = [&](u32 mesh)
    {
        std::optional<u32> now = NumberIn(desc.meshes, before.meshes, mesh);
        if (const Made* m = MadeMesh(mesh); m && !now)
        {
            now = u32(desc.meshes.size());
            desc.meshes.push_back(before.meshes[mesh]);
            made.push_back({.asset = m->asset, .mesh = i32(*now)});
        }
        return now;
    };
    const auto materialNow = [&](u32 material)
    {
        std::optional<u32> now = NumberIn(desc.materials, before.materials, material);
        if (const Made* m = MadeMaterial(i32(material)); m && !now)
        {
            now = u32(desc.materials.size());
            renderer::Material& copy = desc.materials.emplace_back(before.materials[material]);
            if (copy.textures != renderer::kNoTextures)
            {
                desc.textureSets.push_back(before.textureSets[copy.textures]);
                copy.textures = u32(desc.textureSets.size()) - 1;
            }
            made.push_back({.asset = m->asset, .material = i32(*now)});
        }
        return now;
    };
    Particles now = desc.particles;
    for (size_t i = 0; i < emitters.size(); ++i)
    {
        if (emitters[i] < 0)
        {
            continue;
        }
        const ParticleEmitter fresh = now.emitters[size_t(emitters[i])];
        ParticleEmitter e = kept.emitters[i];
        Renumber(e, emitters, gases);
        e.firstInstance = fresh.firstInstance;
        e.instanceCount = fresh.instanceCount;
        e.dropped = fresh.dropped;
        e.reach = fresh.reach;
        if (e.material >= 0)
        {
            const std::optional<u32> material = materialNow(u32(e.material));
            e.material = material ? i32(*material) : fresh.material;
        }
        for (renderer::ParticleMesh& worn : e.meshes)
        {
            const std::optional<u32> mesh = meshNow(worn.mesh);
            const std::optional<u32> material = materialNow(worn.material);
            if (!mesh || !material)
            {
                e.meshes = fresh.meshes;
                break;
            }
            worn = {.mesh = *mesh, .material = *material};
        }
        now.emitters[size_t(emitters[i])] = std::move(e);
    }
    for (size_t i = 0; i < forces.size(); ++i)
    {
        if (forces[i] >= 0)
        {
            now.forces[size_t(forces[i])] = kept.forces[i];
        }
    }
    for (size_t i = 0; i < gases.size(); ++i)
    {
        if (gases[i] >= 0)
        {
            now.gases[size_t(gases[i])] = kept.gases[i];
        }
    }
    mMade = std::move(made);
    if (const std::string problem = renderer::ValidateSceneParticles(desc, now); problem.empty())
    {
        desc.particles = std::move(now);
    }
    else
    {
        Fail("the particles are the scene's and the files' again, what was edited does not hold here: " + problem);
    }
}

bool ParticlePanel::SetParticles(const Particles& particles)
{
    renderer::Scene& scene = *mHost.scene();
    if (std::string problem = renderer::ValidateSceneParticles(scene.Desc(), particles); !problem.empty())
    {
        mStatus = std::move(problem); // (not logged: a drag past a limit says so once a frame)
        return false;
    }
    if (scene.TakesParticles(particles))
    {
        scene.SetParticles(particles);
    }
    else
    {
        renderer::SceneDesc desc = scene.Desc(); // (large: only where it has to be made anew)
        desc.particles = particles;
        mHost.rebuild(std::move(desc));
    }
    mEdited = true;
    mStatus.clear();
    return true;
}

bool ParticlePanel::Save(const std::filesystem::path& file)
{
    for (const Effect& effect : mEffects)
    {
        std::error_code ec;
        if (std::filesystem::equivalent(file, effect.path, ec))
        {
            // It would be placed once more on top of itself when the change is seen.
            return Fail(renderer::PathToUtf8(file) + " is an effect placed here: save under another name");
        }
    }
    renderer::ParticleFile out{.particles = mHost.scene()->Desc().particles, .assets = {}};
    std::string missing;
    for (u32 i = u32(out.particles.emitters.size()); i-- > 0;)
    {
        const std::string name = out.particles.emitters[i].name;
        std::string why = WhyNotWritten(out.particles.emitters[i]);
        if (why.empty())
        {
            continue;
        }
        for (const ParticleEmitter& other : out.particles.emitters)
        {
            why += other.parent == i32(i) || other.hitEmitter == i32(i)
                       ? std::format(", '{}' goes on without it", other.name)
                       : "";
        }
        missing = std::format("'{}' ({}){}{}", name, why, missing.empty() ? "" : ", ", missing); // (from the last on)
        Remove(out.particles, {.firstEmitter = i, .emitterCount = 1});
    }
    std::error_code ec;
    const std::filesystem::path folder = std::filesystem::absolute(file, ec).parent_path().lexically_normal();
    const auto relative = [&folder](const std::string& name)
    {
        const std::filesystem::path path = renderer::PathFromUtf8(name).value_or(std::filesystem::path());
        const std::filesystem::path from = path.lexically_relative(folder);
        return renderer::PathToUtf8(from.empty() ? path : from);
    };
    // What the files placed here made has its number in this session's scene only: it is written as they had it.
    for (u32 i = 0; i < u32(out.particles.emitters.size()); ++i)
    {
        ParticleEmitter& e = out.particles.emitters[i];
        if (const Made* material = MadeMaterial(e.material))
        {
            e.material = -1;
            if (e.look == renderer::ParticleLook::Image)
            {
                out.assets.push_back({.emitter = i,
                                      .image = relative(material->asset.image),
                                      .normalMap = relative(material->asset.normalMap)});
            }
        }
        for (u32 row = 0; row < u32(e.meshes.size()); ++row)
        {
            renderer::ParticleMesh& worn = e.meshes[row];
            const Made* mesh = MadeMesh(worn.mesh);
            const Made* material = MadeMaterial(i32(worn.material));
            if (!mesh && !material)
            {
                continue;
            }
            renderer::ParticleAsset a;
            if (material)
            {
                a = material->asset;
                a.image = relative(a.image);
                a.normalMap = relative(a.normalMap);
                a.roughness = a.mesh < 0 ? 1.0f : a.roughness; // (a sprite's picture says nothing of it)
                worn.material = 0;
            }
            a.emitter = i;
            a.mesh = i32(row);
            a.makesMaterial = material != nullptr;
            a.solid = mesh ? mesh->asset.solid : renderer::ParticleSolid::None;
            a.size = mesh ? mesh->asset.size : renderer::float3{};
            worn.mesh = mesh ? 0 : worn.mesh;
            out.assets.push_back(std::move(a));
        }
    }
    std::string problem;
    if (!renderer::SaveParticleFile(file, out, &problem))
    {
        return Fail(std::move(problem));
    }
    mStatus = "saved " + renderer::PathToUtf8(file) + (missing.empty() ? "" : " without " + missing);
    AIR_LOG(Info, "Particles", "{}", mStatus);
    return true;
}

std::string ParticlePanel::WhyNotWritten(const ParticleEmitter& e) const
{
    if (e.instanceCount > 0)
    {
        return "its bodies lie in this scene";
    }
    const Made* material = MadeMaterial(e.material);
    if (e.look == renderer::ParticleLook::Image && material && material->asset.image.empty() &&
        material->asset.normalMap.empty())
    {
        return "it wears the plain colour of a file's body";
    }
    return {};
}

void ParticlePanel::BuildEmitters(const renderer::Scene& scene, std::optional<Particles>& changed)
{
    const renderer::ParticleStats stats = scene.GetParticleStats();
    for (size_t i = 0; i < scene.Desc().particles.emitters.size(); ++i)
    {
        const ParticleEmitter& shown = scene.Desc().particles.emitters[i];
        const std::string alive = i < stats.alive.size() ? std::to_string(stats.alive[i]) : std::string("-");
        ImGui::PushID(int(i));
        if (ImGui::TreeNode("emitter", "%s: %s alive", shown.name.empty() ? "emitter" : shown.name.c_str(),
                            alive.c_str()))
        {
            ParticleEmitter e = shown;
            Controls controls(scene.Desc().particles);
            renderer::VisitParticleFields(e, controls);
            if (controls.Changed())
            {
                changed = scene.Desc().particles;
                changed->emitters[i] = std::move(e);
            }
            ImGui::TreePop();
        }
        ImGui::PopID();
    }
}

void ParticlePanel::BuildForces(const renderer::Scene& scene, std::optional<Particles>& changed)
{
    for (size_t i = 0; i < scene.Desc().particles.forces.size(); ++i)
    {
        ParticleForce f = scene.Desc().particles.forces[i];
        ImGui::PushID(int(i));
        if (ImGui::TreeNode("force", "force %zu", i))
        {
            Controls controls(scene.Desc().particles);
            renderer::VisitParticleFields(f, controls);
            if (controls.Changed())
            {
                changed = scene.Desc().particles;
                changed->forces[i] = f;
            }
            ImGui::TreePop();
        }
        ImGui::PopID();
    }
}

void ParticlePanel::BuildGases(const renderer::Scene& scene, std::optional<Particles>& changed)
{
    const renderer::ParticleStats stats = scene.GetParticleStats();
    for (size_t i = 0; i < scene.Desc().particles.gases.size(); ++i)
    {
        ParticleGas g = scene.Desc().particles.gases[i];
        const renderer::ParticleGasStats now = i < stats.gases.size() ? stats.gases[i] : renderer::ParticleGasStats{};
        ImGui::PushID(int(i));
        if (ImGui::TreeNode("gas", "%s: %u cells, %u steps, %.2f m2 of smoke", g.name.empty() ? "gas" : g.name.c_str(),
                            now.cells, now.steps, now.smoke))
        {
            Controls controls(scene.Desc().particles);
            renderer::VisitParticleFields(g, controls);
            if (controls.Changed())
            {
                changed = scene.Desc().particles;
                changed->gases[i] = std::move(g);
            }
            ImGui::TreePop();
        }
        ImGui::PopID();
    }
}

void ParticlePanel::BuildEffects()
{
    for (size_t i = 0; i < mEffects.size(); ++i)
    {
        ImGui::PushID(int(i));
        const bool remove = ImGui::SmallButton("remove");
        ImGui::SameLine();
        ImGui::TextUnformatted(renderer::PathToUtf8(mEffects[i].path).c_str());
        ImGui::PopID();
        if (remove)
        {
            RemoveEffect(i);
            break;
        }
    }
}

void ParticlePanel::Build(bool* open, renderer::float3 eye, renderer::float3 forward)
{
    if (!ImGui::Begin("Particles", open))
    {
        ImGui::End();
        return;
    }
    ImGui::InputText("effect file", mAddPath, sizeof(mAddPath));
    Drag("metres ahead", mDistance);
    Drag("yaw", mYaw);
    Drag("scale", mScale);
    const auto named = [this](const char* text, auto&& use) // ImGui's text is UTF-8
    {
        if (const std::optional<std::filesystem::path> path = renderer::PathFromUtf8(text))
        {
            use(*path);
        }
        else
        {
            Fail("this is no file's name");
        }
    };
    if (ImGui::Button("Add effect") && mAddPath[0] != '\0')
    {
        named(mAddPath,
              [&](const std::filesystem::path& file) {
                  return AddFile(
                      file, {.position = eye + forward * mDistance, .yaw = mYaw, .scale = std::max(mScale, 0.001f)});
              });
    }
    ImGui::SameLine();
    if (ImGui::Button("Add gas"))
    {
        AddGas(eye + forward * mDistance);
    }
    ImGui::SetItemTooltip("A box of gas a simulation moves, with a source of smoke in it: the wind carries it, bodies\n"
                          "stir it, particles bring smoke and heat into it (gasDensity, gasHeat) and ride on it.");
    BuildEffects();
    ImGui::Separator();
    ImGui::InputText("save as", mSavePath, sizeof(mSavePath));
    if (ImGui::Button("Save particles") && mSavePath[0] != '\0')
    {
        named(mSavePath, [this](const std::filesystem::path& file) { return Save(file); });
    }
    if (!mStatus.empty())
    {
        ImGui::TextWrapped("%s", mStatus.c_str());
    }
    ImGui::Separator();
    const renderer::Scene& scene = *mHost.scene(); // (after the buttons, which may make it anew)
    const renderer::ParticleStats stats = scene.GetParticleStats();
    ImGui::Text("%zu emitters, %u alive of %u", scene.Desc().particles.emitters.size(), stats.Alive(), stats.capacity);
    std::optional<Particles> changed; // (taken over after the last look at the scene, which may be made anew for it)
    BuildEmitters(scene, changed);
    BuildForces(scene, changed);
    BuildGases(scene, changed);
    if (changed)
    {
        SetParticles(*changed);
    }
    ImGui::End();
}

} // namespace air::editor
