#include "air/renderer/ParticleFiles.h"

#include "air/core/Json.h"
#include "air/renderer/SceneFiles.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <numbers>
#include <set>
#include <type_traits>
#include <utility>

namespace air::renderer
{

namespace
{

constexpr const char* kShapes[] = {"point", "sphere", "box", "disc", "ring"};
static_assert(std::size(kShapes) == size_t(ParticleShape::Ring) + 1);
constexpr const char* kLooks[] = {"soft", "image", "smoke", "streak", "spray", "mesh", "gas", "flame"};
static_assert(std::size(kLooks) == size_t(ParticleLook::Flame) + 1);
constexpr const char* kBodies[] = {"chunk", "plate"};
static_assert(std::size(kBodies) == size_t(ParticleBody::Plate) + 1);
constexpr const char* kForces[] = {"attract", "vortex", "fan", "blast"};
static_assert(std::size(kForces) == size_t(ParticleForceType::Blast) + 1);
constexpr const char* kSolids[] = {"box", "sphere", "quad"}; // ParticleSolid from Box on
constexpr const char* kMakings[] = {"color", "roughness", "metallic", "image", "normalMap"}; // of a body's material

constexpr u32 kMaxPictureSize = 4096; // a flipbook of 8 x 8 frames of 512

template <class Enum, size_t Count>
void Choice(ParticleFieldVisitor& v, const char* key, Enum& value, const char* const (&names)[Count])
{
    u8 number = u8(value);
    v.Choice(key, number, names);
    value = Enum(number);
}

} // namespace

// --- The fields ----------------------------------------------------------------------------------

void VisitParticleFields(ParticleEmitter& e, ParticleFieldVisitor& v)
{
    using Unit = ParticleUnit;
    v.Field("name", e.name);
    v.Field("enabled", e.enabled);
    v.Field("position", e.position, Unit::Length);
    v.Field("direction", e.direction, Unit::None);
    v.Field("turn", e.turn, Unit::None);
    Choice(v, "shape", e.shape, kShapes);
    v.Field("extent", e.extent, Unit::Length);
    v.Field("shell", e.shell, Unit::None);
    v.Field("rate", e.rate, Unit::PerTime);
    v.Field("perMetre", e.perMetre, Unit::PerLength);
    v.Field("bursts", e.bursts);
    v.Field("delay", e.delay, Unit::Time);
    v.Field("duration", e.duration, Unit::Time);
    v.Field("repeat", e.repeat, e.repeat < 0.0f ? Unit::None : Unit::Time); // -1: once
    v.Field("warmUp", e.warmUp, Unit::Time);
    v.Field("capacity", e.capacity);
    v.Field("seed", e.seed);
    v.Emitter("parent", e.parent);
    v.Field("parentAge", e.parentAge, Unit::Time);
    v.Field("lifetime", e.lifetime, Unit::Time);
    v.Field("speed", e.speed, Unit::Speed);
    v.Field("spread", e.spread, Unit::None);
    v.Field("radial", e.radial, Unit::Speed);
    v.Field("inherit", e.inherit, Unit::None);
    v.Field("size", e.size, Unit::Length);
    v.Field("gravity", e.gravity, Unit::None);
    v.Field("buoyancy", e.buoyancy, Unit::None);
    v.Field("cooling", e.cooling, Unit::PerTime);
    v.Field("drag", e.drag, Unit::PerTime);
    v.Field("dragSquared", e.dragSquared, Unit::PerLength);
    v.Field("wind", e.wind, Unit::None);
    v.Field("eddies", e.eddies, Unit::Speed);
    v.Field("eddySize", e.eddySize, Unit::Length);
    v.Field("eddyRate", e.eddyRate, Unit::None);
    v.Field("flutter", e.flutter, Unit::Speed);
    v.Field("ground", e.ground, Unit::Length);
    v.Field("forces", e.forces);
    v.Field("bodies", e.bodies);
    v.Field("around", e.around, Unit::Length);
    v.Field("collide", e.collide);
    v.Field("bounce", e.bounce, Unit::None);
    v.Field("friction", e.friction, Unit::None);
    v.Field("contact", e.contact, Unit::None);
    v.Field("stick", e.stick);
    v.Field("dieOnHit", e.dieOnHit);
    v.Emitter("hitEmitter", e.hitEmitter);
    v.Field("hits", e.hits);
    v.Field("hitAtEnd", e.hitAtEnd);
    v.Gas("gas", e.gas);
    v.Field("gasDensity", e.gasDensity, Unit::Area);
    v.Field("gasHeat", e.gasHeat, Unit::VolumePerTime);
    v.Field("gasPush", e.gasPush, Unit::VolumePerTime);
    Choice(v, "look", e.look, kLooks);
    v.Field("color", e.color);
    v.Field("opacity", e.opacity, Unit::None);
    v.Field("opacityCurve", e.opacityCurve);
    v.Field("sizeCurve", e.sizeCurve);
    v.Field("emission", e.emission);
    v.Field("emissionNits", e.emissionNits, Unit::None);
    v.Field("emissionCurve", e.emissionCurve);
    v.Field("forever", e.forever, Unit::Time);
    v.Field("rotation", e.rotation, Unit::None);
    v.Field("spin", e.spin, Unit::PerTime);
    v.Field("stretch", e.stretch, Unit::Time);
    v.Field("lit", e.lit);
    v.Field("anisotropy", e.anisotropy, Unit::None);
    v.Field("detail", e.detail, Unit::None);
    v.Field("softness", e.softness, Unit::None);
    v.Field("shadow", e.shadow, Unit::None);
    v.Index("material", e.material);
    v.Field("columns", e.columns);
    v.Field("rows", e.rows);
    v.Field("framesPerSecond", e.framesPerSecond, Unit::PerTime);
    v.Field("distance", e.distance, Unit::Length);
    v.Field("meshes", e.meshes);
    Choice(v, "body", e.body, kBodies);
    v.Field("bodyDensity", e.bodyDensity, e.body == ParticleBody::Plate ? Unit::Length : Unit::None); // (kg per m2)
    v.Field("firstInstance", e.firstInstance);
    v.Field("instanceCount", e.instanceCount);
    v.Field("dropped", e.dropped);
    v.Field("reach", e.reach, Unit::Length);
}

void VisitParticleFields(ParticleForce& f, ParticleFieldVisitor& v)
{
    using Unit = ParticleUnit;
    v.Field("enabled", f.enabled);
    Choice(v, "type", f.type, kForces); // first: what `strength` is measured in follows from it
    v.Field("position", f.position, Unit::Length);
    v.Field("axis", f.axis, Unit::None);
    v.Field("radius", f.radius, Unit::Length);
    v.Field("strength", f.strength, f.type == ParticleForceType::Attract ? Unit::None : Unit::Speed);
    v.Field("core", f.core, Unit::Length);
    v.Field("lift", f.lift, Unit::None);
    v.Field("pull", f.pull, Unit::None);
}

void VisitParticleFields(ParticleGas& g, ParticleFieldVisitor& v)
{
    using Unit = ParticleUnit;
    v.Field("name", g.name);
    v.Field("enabled", g.enabled);
    v.Field("position", g.position, Unit::Length);
    v.Field("size", g.size, Unit::Length);
    v.Field("resolution", g.resolution);
    v.Field("density", g.density, Unit::PerLength);
    v.Field("albedo", g.albedo, Unit::None);
    v.Field("anisotropy", g.anisotropy, Unit::None);
    v.Field("buoyancy", g.buoyancy, Unit::None);
    v.Field("weight", g.weight, Unit::None);
    v.Field("vorticity", g.vorticity, Unit::PerTime);
    v.Field("dissipation", g.dissipation, Unit::PerTime);
    v.Field("cooling", g.cooling, Unit::PerTime);
    v.Field("windDrag", g.windDrag, Unit::PerTime);
    v.Field("bodies", g.bodies);
    v.Field("initialDensity", g.initialDensity, Unit::None);
}

void VisitParticleFields(ParticleBurst& b, ParticleFieldVisitor& v)
{
    v.Field("at", b.at, ParticleUnit::Time);
    v.Field("count", b.count);
    v.Field("every", b.every, ParticleUnit::Time);
}

void VisitParticleFields(ParticleMesh& m, ParticleFieldVisitor& v)
{
    v.Field("mesh", m.mesh);
    v.Field("material", m.material);
}

namespace
{

// The lists a file holds: its key, what one of them is called, the list.
template <class Function> void ForEachList(Particles& p, Function&& function)
{
    function("emitters", "emitter", p.emitters);
    function("forces", "force", p.forces);
    function("gases", "gas", p.gases);
}

template <class Item> std::vector<std::string> NamesOf(const std::vector<Item>& items)
{
    std::vector<std::string> names;
    names.reserve(items.size());
    for (const Item& item : items)
    {
        names.push_back(item.name);
    }
    return names;
}

// --- Writing -------------------------------------------------------------------------------------

std::string Number(float v)
{
    return std::isfinite(v) ? std::format("{}", v) : std::string("0");
}

std::string Quoted(std::string_view text)
{
    return "\"" + json::Escape(text) + "\"";
}

std::string Triple(float3 v)
{
    return std::format("[{}, {}, {}]", Number(v.x), Number(v.y), Number(v.z));
}

template <class Item, class Function> std::string List(const std::vector<Item>& items, Function&& text)
{
    std::string out = "[";
    for (const Item& item : items)
    {
        out += out.size() > 1 ? ", " : "";
        out += text(item);
    }
    return out + "]";
}

using Fields = std::vector<std::pair<std::string, std::string>>; // key and value, as text

// Every field of one struct as text.
class Writer final : public ParticleFieldVisitor
{
public:
    // `emitters`, `gases`: what they are called by; `assets`: the file's, of the emitter written.
    Writer(const std::vector<std::string>& emitters, const std::vector<std::string>& gases,
           std::vector<const ParticleAsset*> assets)
        : mEmitters(emitters), mGases(gases), mAssets(std::move(assets))
    {
    }

    template <class T> Fields Of(T value)
    {
        mFields.clear();
        VisitParticleFields(value, *this);
        return std::move(mFields);
    }

    // What differs from a default T.
    template <class T> Fields Changed(const T& value)
    {
        const Fields all = Of(value);
        const Fields defaults = Writer(mEmitters, mGases, {}).Of(T{});
        Fields changed;
        // By key: an emitter's pictures are written in place of its material, so the two lists need not line up.
        for (const auto& field : all)
        {
            if (std::find(defaults.begin(), defaults.end(), field) == defaults.end())
            {
                changed.push_back(field);
            }
        }
        return changed;
    }

    void Field(const char* key, bool& value) override { Add(key, value ? "true" : "false"); }
    void Field(const char* key, u32& value) override { Add(key, std::to_string(value)); }
    void Field(const char* key, float& value, ParticleUnit) override { Add(key, Number(value)); }
    void Field(const char* key, float3& value, ParticleUnit) override { Add(key, Triple(value)); }
    void Field(const char* key, std::string& value) override { Add(key, Quoted(value)); }
    void Field(const char* key, ParticleRange& value, ParticleUnit) override
    {
        Add(key,
            value.min == value.max ? Number(value.min) : std::format("[{}, {}]", Number(value.min), Number(value.max)));
    }
    void Field(const char* key, ParticleCurve& value) override
    {
        if (value.keys.size() == 1 && value.keys[0].at == 0.0f)
        {
            Add(key, Number(value.keys[0].value));
            return;
        }
        Add(key, List(value.keys, [](const ParticleCurve::Key& k)
                      { return std::format("[{}, {}]", Number(k.at), Number(k.value)); }));
    }
    void Field(const char* key, ParticleColors& value) override
    {
        if (value.keys.size() == 1 && value.keys[0].at == 0.0f)
        {
            Add(key, Triple(value.keys[0].color));
            return;
        }
        Add(key, List(value.keys,
                      [](const ParticleColors::Key& k) {
                          return std::format("[{}, {}, {}, {}]", Number(k.at), Number(k.color.x), Number(k.color.y),
                                             Number(k.color.z));
                      }));
    }
    void Field(const char* key, std::vector<ParticleBurst>& value) override
    {
        Add(key,
            List(value, [this](const ParticleBurst& b) { return Object(Writer(mEmitters, mGases, {}).Changed(b)); }));
    }
    void Field(const char* key, std::vector<ParticleMesh>& value) override
    {
        std::string out = "[";
        for (size_t i = 0; i < value.size(); ++i)
        {
            const ParticleAsset* asset = AssetOf(i32(i));
            out += i > 0 ? ", " : "";
            out += Object(asset ? Body(*asset, value[i]) : Writer(mEmitters, mGases, {}).Changed(value[i]));
        }
        Add(key, out + "]");
    }
    void Field(const char* key, std::vector<u32>& value) override
    {
        Add(key, List(value, [](u32 v) { return std::to_string(v); }));
    }
    void Field(const char* key, std::vector<float>& value, ParticleUnit) override { Add(key, List(value, Number)); }
    void Choice(const char* key, u8& value, std::span<const char* const> names) override
    {
        Add(key, Quoted(value < names.size() ? names[value] : ""));
    }
    void Emitter(const char* key, i32& index) override { AddNamed(key, index, mEmitters); }
    void Gas(const char* key, i32& index) override { AddNamed(key, index, mGases); }
    void Index(const char* key, i32& index) override
    {
        if (std::string_view(key) == "material")
        {
            if (const ParticleAsset* asset = AssetOf(-1)) // the pictures take the number's place
            {
                Add("image", Quoted(asset->image));
                if (!asset->normalMap.empty())
                {
                    Add("normalMap", Quoted(asset->normalMap));
                }
                index = -1;
                return;
            }
        }
        Add(key, std::to_string(index));
    }

    static std::string Object(const Fields& fields)
    {
        std::string out = "{";
        for (const auto& [key, value] : fields)
        {
            out += out.size() > 1 ? ", " : "";
            out += Quoted(key) + ": " + value;
        }
        return out + "}";
    }

private:
    void Add(const char* key, std::string value) { mFields.emplace_back(key, std::move(value)); }
    // By name where that says which; else by its number in the file.
    void AddNamed(const char* key, i32 index, const std::vector<std::string>& names)
    {
        const bool named = index >= 0 && size_t(index) < names.size() && !names[size_t(index)].empty() &&
                           std::count(names.begin(), names.end(), names[size_t(index)]) == 1;
        Add(key, named ? Quoted(names[size_t(index)]) : std::to_string(index));
    }
    const ParticleAsset* AssetOf(i32 mesh) const
    {
        for (const ParticleAsset* asset : mAssets)
        {
            if (asset->mesh == mesh)
            {
                return asset;
            }
        }
        return nullptr;
    }
    static Fields Body(const ParticleAsset& a, const ParticleMesh& worn)
    {
        Fields fields;
        const ParticleAsset plain;
        if (a.solid == ParticleSolid::None)
        {
            fields.emplace_back("mesh", std::to_string(worn.mesh));
        }
        else if (a.solid == ParticleSolid::Sphere)
        {
            fields.emplace_back("sphere", Number(a.size.x));
        }
        else if (a.solid == ParticleSolid::Quad)
        {
            fields.emplace_back("quad", std::format("[{}, {}]", Number(a.size.x), Number(a.size.z)));
        }
        else
        {
            fields.emplace_back("box", Triple(a.size));
        }
        if (!a.makesMaterial)
        {
            fields.emplace_back("material", std::to_string(worn.material));
            return fields;
        }
        if (a.color.x != plain.color.x || a.color.y != plain.color.y || a.color.z != plain.color.z)
        {
            fields.emplace_back("color", Triple(a.color));
        }
        if (a.roughness != plain.roughness || a.solid == ParticleSolid::None) // (one of these keys says it is made)
        {
            fields.emplace_back("roughness", Number(a.roughness));
        }
        if (a.metallic != plain.metallic)
        {
            fields.emplace_back("metallic", Number(a.metallic));
        }
        if (!a.image.empty())
        {
            fields.emplace_back("image", Quoted(a.image));
        }
        if (!a.normalMap.empty())
        {
            fields.emplace_back("normalMap", Quoted(a.normalMap));
        }
        return fields;
    }

    const std::vector<std::string>& mEmitters;
    const std::vector<std::string>& mGases;
    std::vector<const ParticleAsset*> mAssets;
    Fields mFields;
};

// --- Reading -------------------------------------------------------------------------------------

// The number of single letter edits between two words.
size_t Distance(std::string_view a, std::string_view b)
{
    std::vector<size_t> row(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j)
    {
        row[j] = j;
    }
    for (size_t i = 1; i <= a.size(); ++i)
    {
        size_t diagonal = row[0];
        row[0] = i;
        for (size_t j = 1; j <= b.size(); ++j)
        {
            const size_t above = row[j];
            row[j] = std::min({row[j] + 1, row[j - 1] + 1, diagonal + (a[i - 1] == b[j - 1] ? 0 : 1)});
            diagonal = above;
        }
    }
    return row[b.size()];
}

std::string Nearest(std::string_view word, std::span<const std::string> known)
{
    std::string best;
    size_t least = ~size_t(0);
    for (const std::string& candidate : known)
    {
        if (const size_t d = Distance(word, candidate); d < least)
        {
            least = d;
            best = candidate;
        }
    }
    return best;
}

// An emitter or a gas named in the file, found once all are read.
struct Reference
{
    i32* index = nullptr;
    std::string name, where, key;
    bool gas = false;
};

struct Parse
{
    ParticleFile file;
    std::vector<Reference> references;
    std::string error; // the first

    void Fail(const std::string& where, std::string_view what)
    {
        if (error.empty())
        {
            error = where.empty() ? std::string(what) : std::format("{}: {}", where, what);
        }
    }
};

// One JSON object into the fields of a struct.
class Reader final : public ParticleFieldVisitor
{
public:
    // `emitter`: the one being read, where the object is one.
    Reader(Parse& parse, const json::Value::Object& object, std::string where, i32 emitter = -1)
        : mParse(parse), mObject(object), mWhere(std::move(where)), mEmitter(emitter)
    {
    }

    // The member `key`, which is known from now on; null without one, or after a mistake.
    const json::Value* Get(const char* key)
    {
        mKnown.emplace_back(key);
        const auto it = mObject.find(key);
        if (it == mObject.end() || !mParse.error.empty())
        {
            return nullptr;
        }
        if (Overflows(it->second))
        {
            Fail(key, "holds a number too large for a float");
            return nullptr;
        }
        return &it->second;
    }
    bool Has(const char* key) const { return mObject.contains(key); }
    void Fail(std::string_view key, std::string_view what) { mParse.Fail(mWhere, std::format("'{}' {}", key, what)); }
    // After every known key was asked for: any other is a mistake.
    void Finish()
    {
        for (const auto& [key, value] : mObject)
        {
            if (std::find(mKnown.begin(), mKnown.end(), key) == mKnown.end())
            {
                mParse.Fail(mWhere, std::format("unknown key '{}' (did you mean '{}'?)", key, Nearest(key, mKnown)));
            }
        }
    }

    bool Numbers(const json::Value& v, std::span<float> out) const
    {
        if (!v.IsArray() || v.AsArray().size() != out.size())
        {
            return false;
        }
        for (size_t i = 0; i < out.size(); ++i)
        {
            if (!v.AsArray()[i].IsNumber())
            {
                return false;
            }
            out[i] = float(v.AsArray()[i].AsNumber());
        }
        return true;
    }
    void Vector(const char* key, const json::Value& v, float3& out)
    {
        float n[3];
        if (!Numbers(v, n))
        {
            Fail(key, "expects [x, y, z]");
            return;
        }
        out = {n[0], n[1], n[2]};
    }
    void Text(const char* key, const json::Value& v, std::string& out)
    {
        if (!v.IsString())
        {
            Fail(key, "expects a string");
            return;
        }
        out = v.AsString();
    }
    bool Whole(const json::Value& v, double lowest, double highest, double& out) const
    {
        out = v.AsNumber();
        return v.IsNumber() && out == std::floor(out) && out >= lowest && out <= highest;
    }

    void Field(const char* key, bool& value) override
    {
        if (const json::Value* v = Get(key))
        {
            if (!v->IsBool())
            {
                Fail(key, "expects true or false");
            }
            value = v->AsBool(value);
        }
    }
    void Field(const char* key, u32& value) override
    {
        if (const json::Value* v = Get(key))
        {
            double n = 0.0;
            if (!Whole(*v, 0.0, 4294967295.0, n))
            {
                Fail(key, "expects a whole number, 0 or more");
                return;
            }
            value = u32(n);
        }
    }
    void Field(const char* key, float& value, ParticleUnit) override
    {
        if (const json::Value* v = Get(key))
        {
            if (!v->IsNumber())
            {
                Fail(key, "expects a number");
                return;
            }
            value = float(v->AsNumber());
        }
    }
    void Field(const char* key, float3& value, ParticleUnit) override
    {
        if (const json::Value* v = Get(key))
        {
            Vector(key, *v, value);
        }
    }
    void Field(const char* key, std::string& value) override
    {
        if (const json::Value* v = Get(key))
        {
            Text(key, *v, value);
        }
    }
    void Field(const char* key, ParticleRange& value, ParticleUnit) override
    {
        if (const json::Value* v = Get(key))
        {
            float ends[2];
            if (v->IsNumber())
            {
                value = float(v->AsNumber());
            }
            else if (Numbers(*v, ends))
            {
                value = {ends[0], ends[1]};
            }
            else
            {
                Fail(key, "expects a number or [min, max]");
            }
        }
    }
    void Field(const char* key, ParticleCurve& value) override
    {
        if (const json::Value* v = Get(key))
        {
            value.keys.clear();
            if (v->IsNumber())
            {
                value.keys.push_back({0.0f, float(v->AsNumber())});
                return;
            }
            for (const json::Value& item : v->AsArray())
            {
                float n[2];
                if (!Numbers(item, n))
                {
                    Fail(key, "expects a number or [[at, value], ...]");
                    return;
                }
                value.keys.push_back({n[0], n[1]});
            }
            if (!v->IsArray())
            {
                Fail(key, "expects a number or [[at, value], ...]");
            }
        }
    }
    void Field(const char* key, ParticleColors& value) override
    {
        if (const json::Value* v = Get(key))
        {
            constexpr std::string_view kWanted = "expects [r, g, b] or [[at, r, g, b], ...]";
            value.keys.clear();
            float one[3];
            if (Numbers(*v, one))
            {
                value.keys.push_back({0.0f, {one[0], one[1], one[2]}});
                return;
            }
            for (const json::Value& item : v->AsArray())
            {
                float n[4];
                if (!Numbers(item, n))
                {
                    Fail(key, kWanted);
                    return;
                }
                value.keys.push_back({n[0], {n[1], n[2], n[3]}});
            }
            if (!v->IsArray())
            {
                Fail(key, kWanted);
            }
        }
    }
    void Field(const char* key, std::vector<ParticleBurst>& value) override
    {
        Objects(key,
                [&](const json::Value::Object& object, const std::string& where, size_t)
                {
                    Reader reader(mParse, object, where);
                    VisitParticleFields(value.emplace_back(), reader);
                    reader.Finish();
                });
    }
    void Field(const char* key, std::vector<ParticleMesh>& value) override
    {
        Objects(key,
                [&](const json::Value::Object& object, const std::string& where, size_t i)
                {
                    Reader reader(mParse, object, where);
                    ReadBody(reader, i32(i), value.emplace_back());
                    reader.Finish();
                });
    }
    void Field(const char* key, std::vector<u32>& value) override
    {
        if (const json::Value* v = Get(key))
        {
            value.clear();
            for (const json::Value& item : v->AsArray())
            {
                double n = 0.0;
                if (!Whole(item, 0.0, 4294967295.0, n))
                {
                    Fail(key, "expects a list of whole numbers");
                    return;
                }
                value.push_back(u32(n));
            }
            if (!v->IsArray())
            {
                Fail(key, "expects a list of whole numbers");
            }
        }
    }
    void Field(const char* key, std::vector<float>& value, ParticleUnit) override
    {
        if (const json::Value* v = Get(key))
        {
            value.clear();
            for (const json::Value& item : v->AsArray())
            {
                if (!item.IsNumber())
                {
                    Fail(key, "expects a list of numbers");
                    return;
                }
                value.push_back(float(item.AsNumber()));
            }
            if (!v->IsArray())
            {
                Fail(key, "expects a list of numbers");
            }
        }
    }
    void Choice(const char* key, u8& value, std::span<const char* const> names) override
    {
        if (const json::Value* v = Get(key))
        {
            std::string known;
            for (size_t i = 0; i < names.size(); ++i)
            {
                if (v->IsString() && v->AsString() == names[i])
                {
                    value = u8(i);
                    return;
                }
                known += std::format("{}\"{}\"", i > 0 ? ", " : "", names[i]);
            }
            Fail(key, "expects one of " + known);
        }
    }
    void Emitter(const char* key, i32& index) override { Named(key, index, false); }
    void Gas(const char* key, i32& index) override { Named(key, index, true); }
    void Index(const char* key, i32& index) override
    {
        if (const json::Value* v = Get(key))
        {
            double n = 0.0;
            if (!Whole(*v, -1.0, 2147483647.0, n))
            {
                Fail(key, "expects a number of the scene's (-1: none)");
                return;
            }
            index = i32(n);
        }
    }

private:
    // Whether a value or a list of it holds a number beyond a float's (objects are read by readers of their own).
    static bool Overflows(const json::Value& v)
    {
        return std::ranges::any_of(v.AsArray(), Overflows) ||
               std::abs(v.AsNumber()) > double(std::numeric_limits<float>::max());
    }
    void Named(const char* key, i32& index, bool gas)
    {
        if (const json::Value* v = Get(key))
        {
            double n = 0.0;
            if (v->IsString())
            {
                mParse.references.push_back({&index, v->AsString(), mWhere, key, gas});
            }
            else if (Whole(*v, -1.0, double(gpu::kMaxParticleEmitters), n))
            {
                index = i32(n);
            }
            else
            {
                Fail(key, gas ? "expects a gas's name" : "expects an emitter's name");
            }
        }
    }
    template <class Function> void Objects(const char* key, Function&& read)
    {
        if (const json::Value* v = Get(key))
        {
            const json::Value::Array& items = v->AsArray();
            for (size_t i = 0; i < items.size(); ++i)
            {
                if (!items[i].IsObject())
                {
                    Fail(key, "expects a list of objects");
                    return;
                }
                read(items[i].AsObject(), std::format("{}: {}[{}]", mWhere, key, i), i);
            }
            if (!v->IsArray())
            {
                Fail(key, "expects a list of objects");
            }
        }
    }
    // {"mesh": n, "material": m}, the scene's; {"box": [x, y, z]}, {"sphere": r} or {"quad": [x, z]} in place of the
    // mesh, a colour and the like in place of the material (which a solid without either has as well).
    void ReadBody(Reader& reader, i32 mesh, ParticleMesh& worn)
    {
        VisitParticleFields(worn, reader);
        ParticleAsset a;
        a.emitter = u32(mEmitter);
        a.mesh = mesh;
        if (const json::Value* v = reader.Get("box"))
        {
            a.solid = ParticleSolid::Box;
            reader.Vector("box", *v, a.size);
        }
        if (const json::Value* v = reader.Get("sphere"))
        {
            if (a.solid != ParticleSolid::None || !v->IsNumber())
            {
                reader.Fail("sphere", "expects a radius, and no other shape beside it");
            }
            a.solid = ParticleSolid::Sphere;
            a.size = {float(v->AsNumber()), 0.0f, 0.0f};
        }
        if (const json::Value* v = reader.Get("quad"))
        {
            float n[2] = {};
            if (a.solid != ParticleSolid::None || !reader.Numbers(*v, n))
            {
                reader.Fail("quad", "expects [x, z], and no other shape beside it");
            }
            a.solid = ParticleSolid::Quad;
            a.size = {n[0], 0.0f, n[1]};
        }
        if (const json::Value* v = reader.Get("color"))
        {
            reader.Vector("color", *v, a.color);
        }
        reader.Field("roughness", a.roughness, ParticleUnit::None);
        reader.Field("metallic", a.metallic, ParticleUnit::None);
        reader.Field("image", a.image);
        reader.Field("normalMap", a.normalMap);
        const bool solid = a.solid != ParticleSolid::None;
        const bool made = std::ranges::any_of(kMakings, [&](const char* key) { return reader.Has(key); });
        if (solid && reader.Has("mesh"))
        {
            reader.Fail("mesh", "and a shape of the file's say the same twice");
        }
        if (made && reader.Has("material"))
        {
            reader.Fail("material", "and a colour, roughness, metallic or picture say the same twice");
        }
        if (!solid && !made)
        {
            return;
        }
        if (a.solid == ParticleSolid::Box      ? !(a.size.x > 0.0f && a.size.y > 0.0f && a.size.z > 0.0f)
            : a.solid == ParticleSolid::Quad   ? !(a.size.x > 0.0f && a.size.z > 0.0f)
            : a.solid == ParticleSolid::Sphere ? !(a.size.x > 0.0f)
                                               : false)
        {
            mParse.Fail(reader.mWhere, "a body's size must be above 0");
        }
        a.makesMaterial = made || !reader.Has("material");
        mParse.file.assets.push_back(std::move(a));
    }

    Parse& mParse;
    const json::Value::Object& mObject;
    std::string mWhere;
    i32 mEmitter = -1;
    std::vector<std::string> mKnown;
};

// --- Scaling -------------------------------------------------------------------------------------

class Scaler final : public ParticleFieldVisitor
{
public:
    explicit Scaler(float scale) : mScale(scale), mTime(std::sqrt(scale)) {}

    void Field(const char*, float& value, ParticleUnit unit) override { value *= Of(unit); }
    void Field(const char*, float3& value, ParticleUnit unit) override { value = value * Of(unit); }
    void Field(const char*, ParticleRange& value, ParticleUnit unit) override
    {
        value = {value.min * Of(unit), value.max * Of(unit)};
    }
    void Field(const char*, std::vector<float>& value, ParticleUnit unit) override
    {
        for (float& v : value)
        {
            v *= Of(unit);
        }
    }
    void Field(const char*, std::vector<ParticleBurst>& value) override
    {
        for (ParticleBurst& b : value)
        {
            VisitParticleFields(b, *this);
        }
    }
    void Field(const char*, bool&) override {}
    void Field(const char*, u32&) override {}
    void Field(const char*, std::string&) override {}
    void Field(const char*, ParticleCurve&) override {}
    void Field(const char*, ParticleColors&) override {}
    void Field(const char*, std::vector<ParticleMesh>&) override {}
    void Field(const char*, std::vector<u32>&) override {}
    void Choice(const char*, u8&, std::span<const char* const>) override {}
    void Emitter(const char*, i32&) override {}
    void Gas(const char*, i32&) override {}
    void Index(const char*, i32&) override {}

private:
    float Of(ParticleUnit unit) const
    {
        switch (unit)
        {
        case ParticleUnit::None: return 1.0f;
        case ParticleUnit::Length: return mScale;
        case ParticleUnit::PerLength: return 1.0f / mScale;
        case ParticleUnit::Time:
        case ParticleUnit::Speed: return mTime;
        case ParticleUnit::PerTime: return 1.0f / mTime;
        case ParticleUnit::Area: return mScale * mScale;
        case ParticleUnit::VolumePerTime: return mScale * mScale * mTime; // s^3 / sqrt(s)
        }
        return 1.0f;
    }
    float mScale;
    float mTime;
};

// --- Placing -------------------------------------------------------------------------------------

// The file an effect in `folder` names; empty where it names none, nullopt where the name is no text.
std::optional<std::filesystem::path> FileOf(const std::filesystem::path& folder, const std::string& name)
{
    if (name.empty())
    {
        return std::filesystem::path();
    }
    const std::optional<std::filesystem::path> file = PathFromUtf8(name);
    if (!file)
    {
        return std::nullopt;
    }
    std::error_code ec;
    const std::filesystem::path path = folder / *file;
    const std::filesystem::path whole = std::filesystem::absolute(path, ec);
    return (ec ? path : whole).lexically_normal();
}

template <class T> std::optional<u32> Named(const std::vector<T>& list, const std::string& name)
{
    for (size_t i = 0; i < list.size(); ++i)
    {
        if (list[i].name == name)
        {
            return u32(i);
        }
    }
    return std::nullopt;
}

// The meshes, materials and texture sets the assets add to a scene, held until the whole effect is known to be good.
// What they are made from is their name, so that the same is made once however often it is asked for.
struct Additions
{
    const SceneDesc& scene;
    std::vector<Mesh> meshes;
    std::vector<Material> materials;
    std::vector<MaterialTextures> textures;

    // `image`, `normalMap`: the files the asset names.
    std::optional<u32> AddMaterial(const ParticleAsset& a, const std::filesystem::path& image,
                                   const std::filesystem::path& normalMap, std::string* error)
    {
        const bool body = a.mesh >= 0;
        std::string name = "particles:" + a.image + "|" + a.normalMap;
        if (body)
        {
            name += std::format("|body {} {} {} {} {}", a.color.x, a.color.y, a.color.z, a.roughness, a.metallic);
        }
        if (const auto found = Named(scene.materials, name))
        {
            return *found;
        }
        if (const auto found = Named(materials, name))
        {
            return u32(scene.materials.size()) + *found;
        }
        Material m;
        m.name = name;
        m.baseColor = body ? a.color : float3(1.0f, 1.0f, 1.0f);
        m.roughness = body ? a.roughness : 1.0f;
        m.metallic = body ? a.metallic : 0.0f;
        if (!image.empty() || !normalMap.empty())
        {
            std::optional<TextureImage> color;
            std::optional<TextureImage> normal;
            const auto load = [error](const auto& picture, std::optional<TextureImage>& to)
            {
                if (picture.empty())
                {
                    return true;
                }
                to = LoadTextureImage(picture, error);
                return to.has_value();
            };
            if (!load(image, color) || !load(normalMap, normal))
            {
                return std::nullopt;
            }
            if (body && color) // cut out below: its levels of detail mix in what stands under the holes
            {
                FillUnderCutout(*color);
            }
            m.textures = u32(scene.textureSets.size() + textures.size());
            textures.push_back(PackMaterialTextures(name, color ? &*color : nullptr, normal ? &*normal : nullptr, true,
                                                    nullptr, 1, nullptr, 2, kMaxPictureSize));
            if (body) // a leaf is cut out of its picture
            {
                m.alphaCutoff = 0.5f;
                m.foliage = true;
            }
        }
        materials.push_back(std::move(m));
        return u32(scene.materials.size() + materials.size() - 1);
    }

    u32 AddBody(const ParticleAsset& a)
    {
        const float3 s = a.size;
        const std::string name = std::format("particles:{} {} {} {}", kSolids[size_t(a.solid) - 1], s.x, s.y, s.z);
        if (const auto found = Named(scene.meshes, name))
        {
            return *found;
        }
        if (const auto found = Named(meshes, name))
        {
            return u32(scene.meshes.size()) + *found;
        }
        if (a.solid == ParticleSolid::Sphere)
        {
            meshes.push_back(MakeSphere(name, s.x, 12));
        }
        else if (a.solid == ParticleSolid::Quad)
        {
            meshes.push_back(MakeQuad(name, {-s.x, 0.0f, s.z}, {s.x, 0.0f, s.z}, {s.x, 0.0f, -s.z}, {-s.x, 0.0f, -s.z},
                                      {0.0f, 1.0f, 0.0f}));
        }
        else
        {
            meshes.push_back(MakeBox(name, s));
        }
        return u32(scene.meshes.size() + meshes.size() - 1);
    }
};

} // namespace

// --- Text ----------------------------------------------------------------------------------------

std::optional<ParticleFile> ParseParticleFile(std::string_view text, std::string* error)
{
    Parse parse;
    const auto failed = [&]() -> std::optional<ParticleFile>
    {
        if (error)
        {
            *error = parse.error;
        }
        return std::nullopt;
    };
    std::string problem;
    const std::optional<json::Value> root = json::Parse(text, &problem);
    if (!root || !root->IsObject())
    {
        parse.Fail("", root ? "a particle file is an object: {\"emitters\": [...]}" : "not JSON: " + problem);
        return failed();
    }
    Reader top(parse, root->AsObject(), "");
    ForEachList(parse.file.particles,
                [&](const char* key, const char* what, auto& list)
                {
                    const json::Value* v = top.Get(key);
                    if (!v)
                    {
                        return;
                    }
                    if (!v->IsArray())
                    {
                        top.Fail(key, "expects a list");
                        return;
                    }
                    list.reserve(v->AsArray().size()); // references point into it
                    for (const json::Value& item : v->AsArray())
                    {
                        const size_t i = list.size();
                        std::string where = std::format("{} {}", what, i);
                        if (const json::Value* name = item.Find("name"); name && name->IsString())
                        {
                            where += std::format(" ('{}')", name->AsString());
                        }
                        if (!item.IsObject())
                        {
                            parse.Fail(where, "expects an object");
                            return;
                        }
                        const bool emitter = std::string_view(key) == "emitters";
                        Reader reader(parse, item.AsObject(), where, emitter ? i32(i) : -1);
                        auto& value = list.emplace_back();
                        VisitParticleFields(value, reader);
                        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(value)>, ParticleEmitter>)
                        {
                            ParticleAsset a;
                            a.emitter = u32(i);
                            reader.Field("image", a.image);
                            reader.Field("normalMap", a.normalMap);
                            if (!a.image.empty() || !a.normalMap.empty())
                            {
                                if (value.look != ParticleLook::Image)
                                {
                                    reader.Fail("image", "is for an emitter of look \"image\"");
                                }
                                if (value.material >= 0)
                                {
                                    reader.Fail("image", "and 'material' say the same twice");
                                }
                                parse.file.assets.push_back(std::move(a));
                            }
                        }
                        reader.Finish();
                    }
                });
    top.Finish();
    const std::vector<ParticleEmitter>& emitters = parse.file.particles.emitters;
    const std::vector<std::string> names = NamesOf(emitters);
    const std::vector<std::string> gases = NamesOf(parse.file.particles.gases);
    for (const Reference& r : parse.references)
    {
        const std::vector<std::string>& among = r.gas ? gases : names;
        const auto first = std::find(among.begin(), among.end(), r.name);
        if (first == among.end() || std::find(first + 1, among.end(), r.name) != among.end())
        {
            parse.Fail(r.where,
                       std::format("'{}' names '{}', which {} is called", r.key, r.name,
                                   first == among.end() ? (r.gas ? "no gas of the file" : "no emitter of the file")
                                                        : (r.gas ? "more than one gas" : "more than one emitter")));
            break;
        }
        *r.index = i32(first - among.begin());
    }
    for (size_t i = 0; i < emitters.size(); ++i)
    {
        const ParticleEmitter& e = emitters[i];
        if (std::max(e.parent, e.hitEmitter) >= i32(emitters.size()) || e.gas >= i32(gases.size()))
        {
            parse.Fail(std::format("emitter {} ('{}')", i, e.name), e.gas >= i32(gases.size())
                                                                        ? "names a gas that is not in the file"
                                                                        : "names an emitter that is not in the file");
        }
    }
    if (!parse.error.empty())
    {
        return failed();
    }
    return std::move(parse.file);
}

std::string WriteParticleFile(const ParticleFile& file)
{
    const std::vector<std::string> names = NamesOf(file.particles.emitters);
    const std::vector<std::string> gases = NamesOf(file.particles.gases);
    Particles particles = file.particles;
    std::string out = "{";
    ForEachList(particles,
                [&](const char* key, const char*, auto& list)
                {
                    if (list.empty())
                    {
                        return;
                    }
                    out += out.size() > 1 ? ",\n" : "\n";
                    out += "  " + Quoted(key) + ": [";
                    for (size_t i = 0; i < list.size(); ++i)
                    {
                        std::vector<const ParticleAsset*> assets;
                        if (std::string_view(key) == "emitters")
                        {
                            for (const ParticleAsset& a : file.assets)
                            {
                                // Pictures of an emitter whose look was changed since are of no use to it.
                                if (a.emitter == i &&
                                    (a.mesh >= 0 || file.particles.emitters[i].look == ParticleLook::Image))
                                {
                                    assets.push_back(&a);
                                }
                            }
                        }
                        const Fields fields = Writer(names, gases, std::move(assets)).Changed(list[i]);
                        out += i > 0 ? ",\n    {" : "\n    {";
                        for (size_t n = 0; n < fields.size(); ++n)
                        {
                            out += n > 0 ? ",\n      " : "\n      ";
                            out += Quoted(fields[n].first) + ": " + fields[n].second;
                        }
                        out += fields.empty() ? "}" : "\n    }";
                    }
                    out += "\n  ]";
                });
    return out + (out.size() > 1 ? "\n}\n" : "}\n");
}

std::optional<ParticleFile> LoadParticleFile(const std::filesystem::path& path, std::string* error)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        if (error)
        {
            *error = std::format("{}: cannot be read", PathToUtf8(path));
        }
        return std::nullopt;
    }
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    std::string problem;
    std::optional<ParticleFile> file = ParseParticleFile(text, &problem);
    if (!file && error)
    {
        *error = std::format("{}: {}", PathToUtf8(path), problem);
    }
    return file;
}

bool SaveParticleFile(const std::filesystem::path& path, const ParticleFile& file, std::string* error)
{
    std::error_code ec;
    if (!path.parent_path().empty())
    {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::binary);
    out << WriteParticleFile(file);
    out.close();
    if (!out && error)
    {
        *error = std::format("{}: cannot be written", PathToUtf8(path));
    }
    return bool(out);
}

// --- Into a scene --------------------------------------------------------------------------------

Particles PoseParticles(const Particles& particles, const ParticlePose& pose)
{
    Particles posed = particles;
    if (pose.scale != 1.0f)
    {
        Scaler scaler(pose.scale);
        ForEachList(posed,
                    [&](const char*, const char*, auto& list)
                    {
                        for (auto& value : list)
                        {
                            VisitParticleFields(value, scaler);
                        }
                    });
    }
    const float radians = pose.yaw * std::numbers::pi_v<float> / 180.0f;
    const float c = std::cos(radians);
    const float s = std::sin(radians);
    const auto turned = [&](float3 v)
    { return pose.yaw == 0.0f ? v : float3(c * v.x + s * v.z, v.y, c * v.z - s * v.x); };
    for (ParticleEmitter& e : posed.emitters)
    {
        // The shape turns with it: ParticleTurn's frame of the turned direction. Straight down, that frame is half a
        // turn about x, against which a yaw runs backwards.
        const bool down = e.direction.y < 0.0f && e.direction.x * e.direction.x + e.direction.z * e.direction.z <=
                                                      2e-6f * e.direction.y * e.direction.y;
        e.turn += down ? -pose.yaw : pose.yaw;
        e.direction = turned(e.direction);
        e.position = turned(e.position) + (e.FollowsCamera() ? float3{} : pose.position);
    }
    for (ParticleForce& f : posed.forces)
    {
        f.axis = turned(f.axis);
        f.position = turned(f.position) + pose.position;
    }
    for (ParticleGas& g : posed.gases)
    {
        g.position = turned(g.position) + pose.position;
        if (std::abs(s) > std::abs(c))
        {
            std::swap(g.size.x, g.size.z);
        }
    }
    return posed;
}

std::optional<ParticleSpec> ParseParticleSpec(std::string_view spec)
{
    ParticleSpec result;
    const size_t at = spec.rfind('@');
    // (an '@' in a folder's name is part of the path)
    if (at == std::string_view::npos || spec.find_first_of("/\\", at) != std::string_view::npos)
    {
        result.file = spec;
        return result.file.empty() ? std::nullopt : std::optional(result);
    }
    result.file = spec.substr(0, at);
    float n[5] = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    size_t count = 0;
    for (std::string_view rest = spec.substr(at + 1);;)
    {
        const size_t comma = rest.find(',');
        const std::string_view word = rest.substr(0, comma);
        const auto [end, ec] = std::from_chars(word.data(), word.data() + word.size(), n[std::min<size_t>(count, 4)]);
        if (count >= 5 || word.empty() || ec != std::errc() || end != word.data() + word.size())
        {
            return std::nullopt;
        }
        ++count;
        if (comma == std::string_view::npos)
        {
            break;
        }
        rest = rest.substr(comma + 1);
    }
    if (result.file.empty() || count < 3 || !(n[4] > 0.0f))
    {
        return std::nullopt;
    }
    result.pose = {.position = {n[0], n[1], n[2]}, .yaw = n[3], .scale = n[4]};
    return result;
}

std::optional<PlacedParticles> PlaceParticles(SceneDesc& scene, const ParticleFile& file,
                                              const std::filesystem::path& folder, const ParticlePose& pose,
                                              std::string* error)
{
    const auto failed = [&](std::string what) -> std::optional<PlacedParticles>
    {
        if (error)
        {
            *error = std::move(what);
        }
        return std::nullopt;
    };
    if (!(pose.scale > 0.0f) || !std::isfinite(pose.scale + pose.yaw) ||
        !std::isfinite(pose.position.x + pose.position.y + pose.position.z))
    {
        return failed("a particle effect's scale must be above 0, its place finite");
    }
    Particles effect = PoseParticles(file.particles, pose);
    PlacedParticles placed;
    placed.firstEmitter = u32(scene.particles.emitters.size());
    placed.emitterCount = u32(effect.emitters.size());
    placed.firstForce = u32(scene.particles.forces.size());
    placed.forceCount = u32(effect.forces.size());
    placed.firstGas = u32(scene.particles.gases.size());
    placed.gasCount = u32(effect.gases.size());

    Additions additions{.scene = scene, .meshes = {}, .materials = {}, .textures = {}};
    for (ParticleAsset a : file.assets)
    {
        if (a.emitter >= effect.emitters.size() ||
            (a.mesh >= 0 && size_t(a.mesh) >= effect.emitters[a.emitter].meshes.size()))
        {
            return failed("a picture or body of no emitter");
        }
        ParticleEmitter& e = effect.emitters[a.emitter];
        if (a.mesh >= 0 && a.solid != ParticleSolid::None)
        {
            e.meshes[size_t(a.mesh)].mesh = additions.AddBody(a);
        }
        if (a.mesh < 0 || a.makesMaterial)
        {
            const std::optional<std::filesystem::path> image = FileOf(folder, a.image);
            const std::optional<std::filesystem::path> normalMap = FileOf(folder, a.normalMap);
            if (!image || !normalMap)
            {
                return failed(std::format("particle emitter '{}': the name of its picture is not UTF-8", e.name));
            }
            a.image = PathToUtf8(*image);
            a.normalMap = PathToUtf8(*normalMap);
            std::string problem;
            const std::optional<u32> material = additions.AddMaterial(a, *image, *normalMap, &problem);
            if (!material)
            {
                return failed(std::format("particle emitter '{}': {}", e.name, problem));
            }
            if (a.mesh < 0)
            {
                e.material = i32(*material);
            }
            else
            {
                e.meshes[size_t(a.mesh)].material = *material;
            }
        }
        a.emitter += placed.firstEmitter;
        placed.assets.push_back(std::move(a));
    }

    Particles combined = scene.particles;
    std::set<std::string> names;
    for (const ParticleEmitter& e : combined.emitters)
    {
        names.insert(e.name);
    }
    for (ParticleEmitter& e : effect.emitters)
    {
        if (e.instanceCount > 0)
        {
            return failed(
                std::format("particle emitter '{}': its bodies are instances of the scene it was saved from", e.name));
        }
        const std::string base = e.name.empty() ? std::string("emitter") : e.name;
        e.name = base;
        for (u32 n = 2; !names.insert(e.name).second; ++n)
        {
            e.name = std::format("{} {}", base, n);
        }
        e.parent = e.parent < 0 ? -1 : e.parent + i32(placed.firstEmitter);
        e.hitEmitter = e.hitEmitter < 0 ? -1 : e.hitEmitter + i32(placed.firstEmitter);
        e.gas = e.gas < 0 ? -1 : e.gas + i32(placed.firstGas);
        combined.emitters.push_back(std::move(e));
    }
    combined.forces.insert(combined.forces.end(), effect.forces.begin(), effect.forces.end());
    std::move(effect.gases.begin(), effect.gases.end(), std::back_inserter(combined.gases));
    // What is wrong with the whole is what a Scene made of it would stop at. Then all of it goes out again.
    const auto append = [](auto& list, auto& added)
    {
        const size_t before = list.size();
        list.insert(list.end(), std::move_iterator(added.begin()), std::move_iterator(added.end()));
        return before;
    };
    Particles own = std::exchange(scene.particles, std::move(combined));
    const size_t meshes = append(scene.meshes, additions.meshes);
    const size_t materials = append(scene.materials, additions.materials);
    const size_t textures = append(scene.textureSets, additions.textures);
    if (std::string problem = Validate(scene); !problem.empty())
    {
        scene.particles = std::move(own);
        scene.meshes.erase(scene.meshes.begin() + std::ptrdiff_t(meshes), scene.meshes.end());
        scene.materials.erase(scene.materials.begin() + std::ptrdiff_t(materials), scene.materials.end());
        scene.textureSets.erase(scene.textureSets.begin() + std::ptrdiff_t(textures), scene.textureSets.end());
        return failed(std::move(problem));
    }
    return placed;
}

std::optional<PlacedParticles> AddParticleFile(SceneDesc& scene, const std::filesystem::path& path,
                                               const ParticlePose& pose, std::string* error)
{
    const std::optional<ParticleFile> file = LoadParticleFile(path, error);
    if (!file)
    {
        return std::nullopt;
    }
    std::string problem;
    std::optional<PlacedParticles> placed = PlaceParticles(scene, *file, path.parent_path(), pose, &problem);
    if (!placed && error)
    {
        *error = std::format("{}: {}", PathToUtf8(path), problem);
    }
    return placed;
}

} // namespace air::renderer
