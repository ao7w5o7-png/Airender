#include "air/renderer/PlantModel.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <span>
#include <unordered_map>

namespace air::renderer
{
namespace
{

using hlsl::float3;
using hlsl::float4;

// The export's frame (z up) in the renderer's (y up), right-handed both: a quarter turn about x.
float3 FromFile(float x, float y, float z)
{
    return {x, z, -y};
}

// A small XML tree over the text (views into it): elements, their attributes and their text. Enough for the plant
// exports, which hold no comments within elements, no CDATA and no entities in what is read.
struct XmlElement
{
    std::string_view name;
    std::vector<std::pair<std::string_view, std::string_view>> attributes;
    std::string_view text;
    std::vector<XmlElement> children;

    const XmlElement* Child(std::string_view n) const
    {
        for (const XmlElement& c : children)
        {
            if (c.name == n)
            {
                return &c;
            }
        }
        return nullptr;
    }
    std::string_view Attribute(std::string_view n) const
    {
        for (const auto& [key, value] : attributes)
        {
            if (key == n)
            {
                return value;
            }
        }
        return {};
    }
};

class XmlReader
{
public:
    explicit XmlReader(std::string_view text) : mText(text) {}

    bool ReadDocument(XmlElement& root, std::string& error)
    {
        SkipProlog();
        if (!ReadElement(root, 0))
        {
            error = mError.empty() ? "malformed XML" : mError;
            error += " at byte " + std::to_string(mPos);
            return false;
        }
        return true;
    }

private:
    static bool IsSpace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
    static bool IsNameChar(char c) { return !IsSpace(c) && c != '>' && c != '/' && c != '=' && c != '<'; }

    void SkipSpace()
    {
        while (mPos < mText.size() && IsSpace(mText[mPos]))
        {
            ++mPos;
        }
    }

    // The declaration (<?xml ...?>), comments and anything else before the root element.
    void SkipProlog()
    {
        for (;;)
        {
            SkipSpace();
            if (mText.compare(mPos, 2, "<?") == 0)
            {
                size_t end = mText.find("?>", mPos);
                mPos = end == std::string_view::npos ? mText.size() : end + 2;
            }
            else if (mText.compare(mPos, 4, "<!--") == 0)
            {
                size_t end = mText.find("-->", mPos);
                mPos = end == std::string_view::npos ? mText.size() : end + 3;
            }
            else
            {
                return;
            }
        }
    }

    std::string_view ReadName()
    {
        size_t start = mPos;
        while (mPos < mText.size() && IsNameChar(mText[mPos]))
        {
            ++mPos;
        }
        return mText.substr(start, mPos - start);
    }

    bool Fail(std::string message)
    {
        if (mError.empty())
        {
            mError = std::move(message);
        }
        return false;
    }

    bool ReadElement(XmlElement& element, u32 depth)
    {
        if (depth > 64)
        {
            return Fail("elements nested too deep");
        }
        if (mPos >= mText.size() || mText[mPos] != '<')
        {
            return Fail("expected an element");
        }
        ++mPos;
        element.name = ReadName();
        if (element.name.empty())
        {
            return Fail("an element without a name");
        }
        for (;;)
        {
            SkipSpace();
            if (mPos >= mText.size())
            {
                return Fail("the text ends inside a tag");
            }
            if (mText[mPos] == '/')
            {
                if (mText.compare(mPos, 2, "/>") != 0)
                {
                    return Fail("a stray '/'");
                }
                mPos += 2;
                return true;
            }
            if (mText[mPos] == '>')
            {
                ++mPos;
                break;
            }
            std::string_view key = ReadName();
            SkipSpace();
            if (key.empty() || mPos >= mText.size() || mText[mPos] != '=')
            {
                return Fail("an attribute without a value");
            }
            ++mPos;
            SkipSpace();
            if (mPos >= mText.size() || (mText[mPos] != '"' && mText[mPos] != '\''))
            {
                return Fail("an attribute's value without quotes");
            }
            char quote = mText[mPos++];
            size_t end = mText.find(quote, mPos);
            if (end == std::string_view::npos)
            {
                return Fail("an attribute's value without its closing quote");
            }
            element.attributes.emplace_back(key, mText.substr(mPos, end - mPos));
            mPos = end + 1;
        }
        // Content: text and child elements until the closing tag.
        size_t textStart = mPos;
        for (;;)
        {
            size_t open = mText.find('<', mPos);
            if (open == std::string_view::npos)
            {
                return Fail("the text ends inside an element");
            }
            if (element.children.empty() && element.text.empty() && open > textStart)
            {
                element.text = mText.substr(textStart, open - textStart);
            }
            mPos = open;
            if (mText.compare(mPos, 2, "</") == 0)
            {
                mPos += 2;
                std::string_view closing = ReadName();
                SkipSpace();
                if (closing != element.name || mPos >= mText.size() || mText[mPos] != '>')
                {
                    return Fail("a closing tag that does not match");
                }
                ++mPos;
                return true;
            }
            if (mText.compare(mPos, 4, "<!--") == 0)
            {
                size_t end = mText.find("-->", mPos);
                if (end == std::string_view::npos)
                {
                    return Fail("a comment without its end");
                }
                mPos = end + 3;
                continue;
            }
            element.children.emplace_back();
            if (!ReadElement(element.children.back(), depth + 1))
            {
                return false;
            }
        }
    }

    std::string_view mText;
    size_t mPos = 0;
    std::string mError;
};

template <typename T> bool ParseNumber(std::string_view text, T& value)
{
    const char* begin = text.data();
    const char* end = begin + text.size();
    while (begin < end && (*begin == ' ' || *begin == '\t' || *begin == '\n' || *begin == '\r'))
    {
        ++begin;
    }
    auto [ptr, ec] = std::from_chars(begin, end, value);
    return ec == std::errc{} && ptr != begin;
}

// The numbers an element's text lists, separated by white space.
bool ParseNumbers(const XmlElement* element, std::vector<float>& out)
{
    out.clear();
    if (!element)
    {
        return false;
    }
    const char* p = element->text.data();
    const char* end = p + element->text.size();
    for (;;)
    {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'))
        {
            ++p;
        }
        if (p >= end)
        {
            return true;
        }
        float value = 0.0f;
        auto [next, ec] = std::from_chars(p, end, value);
        if (ec != std::errc{} || next == p)
        {
            return false;
        }
        out.push_back(value);
        p = next;
    }
}

bool ParseIndices(const XmlElement* element, std::vector<u32>& out)
{
    std::vector<float> values;
    if (!ParseNumbers(element, values))
    {
        return false;
    }
    out.resize(values.size());
    for (size_t i = 0; i < values.size(); ++i)
    {
        if (!(values[i] >= 0.0f) || values[i] > float(1u << 24) || values[i] != std::floor(values[i]))
        {
            return false;
        }
        out[i] = u32(values[i]);
    }
    return true;
}

float ChildNumber(const XmlElement& element, std::string_view name, float fallback)
{
    const XmlElement* child = element.Child(name);
    float value = fallback;
    if (child && !ParseNumber(child->text, value))
    {
        value = fallback;
    }
    return value;
}

float3 Normalize(float3 v)
{
    float length = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    return length > 0.0f ? float3{v.x / length, v.y / length, v.z / length} : float3{0.0f, 1.0f, 0.0f};
}

float3 Cross(float3 a, float3 b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float3 Sub(float3 a, float3 b)
{
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

// Area-weighted vertex normals of a triangle list over `points` (shared positions), the vertices taking their
// points' (`pointOf`: per vertex, its point).
std::vector<float3> SmoothNormals(const std::vector<float3>& points, std::span<const u32> pointOf,
                                  std::span<const u32> indices)
{
    std::vector<float3> sum(points.size(), float3{0.0f, 0.0f, 0.0f});
    for (size_t t = 0; t + 2 < indices.size(); t += 3)
    {
        u32 a = pointOf[indices[t]], b = pointOf[indices[t + 1]], c = pointOf[indices[t + 2]];
        float3 n = Cross(Sub(points[b], points[a]), Sub(points[c], points[a])); // twice the area
        for (u32 p : {a, b, c})
        {
            sum[p] = {sum[p].x + n.x, sum[p].y + n.y, sum[p].z + n.z};
        }
    }
    std::vector<float3> normals(pointOf.size());
    for (size_t v = 0; v < pointOf.size(); ++v)
    {
        normals[v] = Normalize(sum[pointOf[v]]);
    }
    return normals;
}

float4 AxisAngle(float3 axis, float degrees)
{
    axis = Normalize(axis);
    float half = degrees * (3.14159265358979f / 360.0f);
    float s = std::sin(half);
    return {axis.x * s, axis.y * s, axis.z * s, std::cos(half)};
}

float3 Rotate(float4 q, float3 v)
{
    // v + 2 w (u x v) + 2 u x (u x v), u = q.xyz
    float3 u{q.x, q.y, q.z};
    float3 t = Cross(u, v);
    t = {2.0f * t.x, 2.0f * t.y, 2.0f * t.z};
    float3 c = Cross(u, t);
    return {v.x + q.w * t.x + c.x, v.y + q.w * t.y + c.y, v.z + q.w * t.z + c.z};
}

bool ReadMaterials(const XmlElement* materials, PlantModel& model, std::string& error)
{
    if (!materials)
    {
        error = "no Materials";
        return false;
    }
    for (const XmlElement& m : materials->children)
    {
        u32 id = 0;
        if (m.name != "Material" || !ParseNumber(m.Attribute("ID"), id) || id > 4096)
        {
            error = "a material without an ID";
            return false;
        }
        if (model.materials.size() <= id)
        {
            model.materials.resize(id + 1);
        }
        PlantMaterial& material = model.materials[id];
        material.twoSided = m.Attribute("TwoSided") == "1";
        for (const XmlElement& map : m.children)
        {
            std::string_view mapName = map.Attribute("Name");
            std::string file(map.Attribute("File"));
            if (mapName == "Color")
            {
                material.color = file;
            }
            else if (mapName == "Normal")
            {
                material.normal = file;
            }
            else if (mapName == "Opacity")
            {
                material.opacity = file;
            }
            else if (mapName == "Roughness")
            {
                material.roughness = file;
            }
            else if (mapName == "Metallic")
            {
                material.metallic = file;
            }
            else if (mapName == "Specular")
            {
                material.specular = file;
            }
        }
    }
    return true;
}

bool ReadTemplates(const XmlElement* meshes, PlantModel& model, std::string& error)
{
    if (!meshes)
    {
        return true; // a plant of branches alone
    }
    std::vector<float> x, y, z, u, v;
    for (const XmlElement& m : meshes->children)
    {
        u32 id = 0;
        if (m.name != "Mesh" || !ParseNumber(m.Attribute("ID"), id) || id > (1u << 20))
        {
            error = "a mesh without an ID";
            return false;
        }
        if (model.templates.size() <= id)
        {
            model.templates.resize(id + 1);
        }
        PlantTemplate& t = model.templates[id];
        t.name = std::string(m.Attribute("Name"));
        if (!ParseNumber(m.Attribute("Material"), t.material) || t.material >= model.materials.size())
        {
            error = "mesh " + t.name + ": no such material";
            return false;
        }
        // The finest level of detail the export holds: the levels are made here.
        const XmlElement* lod = nullptr;
        for (const XmlElement& c : m.children)
        {
            u32 level = 0;
            if (c.name == "LOD" && ParseNumber(c.Attribute("Level"), level) && level == 0)
            {
                lod = &c;
            }
        }
        const XmlElement* vertices = lod ? lod->Child("Vertices") : nullptr;
        if (!vertices || !ParseNumbers(vertices->Child("X"), x) || !ParseNumbers(vertices->Child("Y"), y) ||
            !ParseNumbers(vertices->Child("Z"), z) || !ParseNumbers(vertices->Child("TexcoordU"), u) ||
            !ParseNumbers(vertices->Child("TexcoordV"), v) || y.size() != x.size() || z.size() != x.size() ||
            u.size() != x.size() || v.size() != x.size() || !ParseIndices(lod->Child("TriangleIndices"), t.indices) ||
            t.indices.size() % 3 != 0)
        {
            error = "mesh " + t.name + ": malformed vertices or triangles";
            return false;
        }
        t.positions.resize(x.size());
        t.uvs.resize(x.size());
        for (size_t i = 0; i < x.size(); ++i)
        {
            t.positions[i] = FromFile(x[i], y[i], z[i]);
            t.uvs[i] = {u[i], v[i]};
        }
        for (u32 index : t.indices)
        {
            if (index >= x.size())
            {
                error = "mesh " + t.name + ": a triangle's vertex out of range";
                return false;
            }
        }
        std::vector<u32> identity(x.size());
        for (u32 i = 0; i < identity.size(); ++i)
        {
            identity[i] = i;
        }
        t.normals = SmoothNormals(t.positions, identity, t.indices);
    }
    for (size_t i = 0; i < model.templates.size(); ++i)
    {
        if (model.templates[i].positions.empty())
        {
            error = "mesh " + std::to_string(i) + " is missing";
            return false;
        }
    }
    return true;
}

bool ReadBones(const XmlElement* bones, PlantModel& model, std::string& error)
{
    if (!bones || bones->children.empty())
    {
        error = "no Bones";
        return false;
    }
    model.bones.resize(bones->children.size());
    std::vector<bool> seen(model.bones.size(), false);
    for (const XmlElement& b : bones->children)
    {
        u32 id = 0;
        int parent = -1;
        float sx = 0, sy = 0, sz = 0, ex = 0, ey = 0, ez = 0;
        if (b.name != "Bone" || !ParseNumber(b.Attribute("ID"), id) || id >= model.bones.size() || seen[id] ||
            !ParseNumber(b.Attribute("ParentID"), parent) || !ParseNumber(b.Attribute("StartX"), sx) ||
            !ParseNumber(b.Attribute("StartY"), sy) || !ParseNumber(b.Attribute("StartZ"), sz) ||
            !ParseNumber(b.Attribute("EndX"), ex) || !ParseNumber(b.Attribute("EndY"), ey) ||
            !ParseNumber(b.Attribute("EndZ"), ez))
        {
            error = "a malformed bone";
            return false;
        }
        seen[id] = true;
        PlantBone& bone = model.bones[id];
        bone.parent = parent < 0 ? kNoBone : u32(parent);
        bone.start = FromFile(sx, sy, sz);
        bone.end = FromFile(ex, ey, ez);
    }
    for (u32 i = 0; i < model.bones.size(); ++i)
    {
        // Parents come first, so that a bone's chain can be walked and its transforms composed in order.
        u32 parent = model.bones[i].parent;
        if (parent != kNoBone && parent >= i)
        {
            error = "bone " + std::to_string(i) + "'s parent does not come before it";
            return false;
        }
    }
    return true;
}

bool ReadBranch(const XmlElement& object, PlantModel& model, std::string& error)
{
    const XmlElement* points = object.Child("Points");
    const XmlElement* vertices = object.Child("Vertices");
    std::vector<float> x, y, z, boneIds, u, v, geometry;
    if (!points || !vertices || !ParseNumbers(points->Child("X"), x) || !ParseNumbers(points->Child("Y"), y) ||
        !ParseNumbers(points->Child("Z"), z) || y.size() != x.size() || z.size() != x.size() ||
        !ParseNumbers(vertices->Child("BoneID"), boneIds) || !ParseNumbers(vertices->Child("TexcoordU"), u) ||
        !ParseNumbers(vertices->Child("TexcoordV"), v) || u.size() != boneIds.size() || v.size() != boneIds.size())
    {
        error = "a branch with malformed points or vertices";
        return false;
    }
    ParseNumbers(vertices->Child("GeometryType"), geometry);
    std::vector<float3> pointPositions(x.size());
    for (size_t i = 0; i < x.size(); ++i)
    {
        pointPositions[i] = FromFile(x[i], y[i], z[i]);
    }
    std::vector<u32> pointIndices, vertexIndices;
    for (const XmlElement& triangles : object.children)
    {
        if (triangles.name != "Triangles")
        {
            continue;
        }
        u32 material = 0;
        if (!ParseNumber(triangles.Attribute("Material"), material) || material >= model.materials.size() ||
            !ParseIndices(triangles.Child("PointIndices"), pointIndices) ||
            !ParseIndices(triangles.Child("VertexIndices"), vertexIndices) ||
            pointIndices.size() != vertexIndices.size() || pointIndices.size() % 3 != 0)
        {
            error = "a branch with malformed triangles";
            return false;
        }
        // A vertex of the result per (point, vertex) pair: the point's position, the vertex's texture coordinates.
        // Branches split by bone: the export attaches a whole object to one, but nothing here relies on it.
        std::unordered_map<u64, u32> pairs;
        std::unordered_map<u32, size_t> branchOfBone;
        size_t firstBranch = model.branches.size();
        std::vector<std::vector<u32>> pointOfVertex;
        for (size_t i = 0; i < pointIndices.size(); ++i)
        {
            u32 p = pointIndices[i], vi = vertexIndices[i];
            if (p >= x.size() || vi >= boneIds.size())
            {
                error = "a branch's triangle refers to a point or vertex it lacks";
                return false;
            }
            u32 bone = u32(boneIds[vi]);
            if (bone >= model.bones.size())
            {
                error = "a branch on a bone the skeleton lacks";
                return false;
            }
            auto [found, added] = branchOfBone.try_emplace(bone, model.branches.size());
            if (added)
            {
                PlantBranch& branch = model.branches.emplace_back();
                branch.bone = bone;
                branch.material = material;
                branch.geometryType = geometry.size() > vi ? u32(geometry[vi]) : 0u;
                pointOfVertex.emplace_back();
            }
            PlantBranch& branch = model.branches[found->second];
            u64 key = (u64(found->second) << 48) ^ (u64(p) << 24) ^ u64(vi);
            auto [pair, fresh] = pairs.try_emplace(key, u32(branch.positions.size()));
            if (fresh)
            {
                branch.positions.push_back(pointPositions[p]);
                branch.uvs.push_back({u[vi], v[vi]});
                pointOfVertex[found->second - firstBranch].push_back(p);
            }
            branch.indices.push_back(pair->second);
        }
        for (size_t b = firstBranch; b < model.branches.size(); ++b)
        {
            PlantBranch& branch = model.branches[b];
            branch.normals = SmoothNormals(pointPositions, pointOfVertex[b - firstBranch], branch.indices);
        }
    }
    return true;
}

bool ReadTwig(const XmlElement& reference, PlantModel& model, std::string& error)
{
    PlantTwig twig;
    float mesh = ChildNumber(reference, "MeshID", -1.0f);
    float bone = ChildNumber(reference, "BoneID", -1.0f);
    if (!(mesh >= 0.0f) || u32(mesh) >= model.templates.size() || !(bone >= 0.0f) || u32(bone) >= model.bones.size())
    {
        error = "a twig of a mesh or on a bone the plant lacks";
        return false;
    }
    twig.templ = u32(mesh);
    twig.bone = u32(bone);
    twig.position = FromFile(ChildNumber(reference, "X", 0.0f), ChildNumber(reference, "Y", 0.0f),
                             ChildNumber(reference, "Z", 0.0f));
    float3 axis = FromFile(ChildNumber(reference, "RotAxisX", 0.0f), ChildNumber(reference, "RotAxisY", 0.0f),
                           ChildNumber(reference, "RotAxisZ", 1.0f));
    twig.rotation = AxisAngle(axis, ChildNumber(reference, "RotAngle", 0.0f)); // degrees in the export
    twig.scale = ChildNumber(reference, "Scale", 1.0f);
    model.twigs.push_back(twig);
    return true;
}

void Grow(float3& lo, float3& hi, float3 p)
{
    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
}

} // namespace

float3 PlaceTwigPoint(const PlantTwig& twig, float3 p)
{
    float3 r = Rotate(twig.rotation, {p.x * twig.scale, p.y * twig.scale, p.z * twig.scale});
    return {twig.position.x + r.x, twig.position.y + r.y, twig.position.z + r.z};
}

float3 PlaceTwigNormal(const PlantTwig& twig, float3 n)
{
    return Rotate(twig.rotation, n);
}

u64 PlantModel::BranchTriangles() const
{
    u64 n = 0;
    for (const PlantBranch& b : branches)
    {
        n += b.indices.size() / 3;
    }
    return n;
}

u64 PlantModel::TwigTriangles() const
{
    u64 n = 0;
    for (const PlantTwig& t : twigs)
    {
        n += templates[t.templ].indices.size() / 3;
    }
    return n;
}

std::optional<PlantModel> ParsePlantModel(std::string_view xml, std::string_view name, std::string* error)
{
    std::string message;
    XmlElement root;
    PlantModel model;
    model.name = std::string(name);
    auto fail = [&](const std::string& what) -> std::optional<PlantModel>
    {
        if (error)
        {
            *error = std::string(name) + ": " + what;
        }
        return std::nullopt;
    };
    if (!XmlReader(xml).ReadDocument(root, message))
    {
        return fail(message);
    }
    if (root.name != "SpeedTreeRaw")
    {
        return fail("not a plant export (its root is <" + std::string(root.name) + ">)");
    }
    if (!ReadMaterials(root.Child("Materials"), model, message) ||
        !ReadTemplates(root.Child("Meshes"), model, message) || !ReadBones(root.Child("Bones"), model, message))
    {
        return fail(message);
    }
    if (const XmlElement* objects = root.Child("Objects"))
    {
        for (const XmlElement& object : objects->children)
        {
            const XmlElement* reference = object.Child("LeafReferences");
            bool ok = reference ? ReadTwig(*reference, model, message) : ReadBranch(object, model, message);
            if (!ok)
            {
                return fail(message);
            }
        }
    }
    if (model.branches.empty() && model.twigs.empty())
    {
        return fail("no branches and no twigs");
    }
    float big = std::numeric_limits<float>::max();
    float3 lo{big, big, big}, hi{-big, -big, -big};
    for (const PlantBranch& b : model.branches)
    {
        for (float3 p : b.positions)
        {
            Grow(lo, hi, p);
        }
    }
    for (const PlantTwig& t : model.twigs)
    {
        for (float3 p : model.templates[t.templ].positions)
        {
            Grow(lo, hi, PlaceTwigPoint(t, p));
        }
    }
    model.boundsMin = lo;
    model.boundsMax = hi;
    return model;
}

std::optional<PlantModel> LoadPlantModel(const std::filesystem::path& file, std::string* error)
{
    std::ifstream in(file, std::ios::binary);
    if (!in)
    {
        if (error)
        {
            *error = file.string() + ": cannot open";
        }
        return std::nullopt;
    }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return ParsePlantModel(text, file.stem().string(), error);
}

} // namespace air::renderer
