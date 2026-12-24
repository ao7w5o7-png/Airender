#include "air/physics/Shapes.h"

#include "Library.h"

#include "air/core/Log.h"

#include <Jolt/Geometry/IndexedTriangle.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/ScaledShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>

#include <Jolt/Core/StreamIn.h>
#include <Jolt/Core/StreamOut.h>
#include <Jolt/Core/UnorderedMap.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <tuple>
#include <utility>

namespace air::physics
{
namespace
{
using detail::FromJolt;
using detail::MaterialOf;
using detail::ShapeAccess;
using detail::ToJolt;

// The shape the settings describe, or an empty reference and a logged reason.
ShapeRef Create(const JPH::ShapeSettings& settings, const char* what)
{
    const JPH::ShapeSettings::ShapeResult result = settings.Create();
    if (result.HasError())
    {
        AIR_LOG(Error, "Physics", "{}: {}", what, result.GetError().c_str());
        return {};
    }
    return ShapeAccess::Make(result.Get().GetPtr());
}

// The library's mass properties belong to the shape's own density.
constexpr float kShapeDensity = 1000.0f; // kg/m^3

// The principal moments of a symmetric tensor, the largest first, and the rotation from their axes to the tensor's:
// Jacobi's method. The library does the same in 32 bits, where the smallest moment of a long, thin hull that lies
// across the axes drowns in the rounding of the largest.
void FindMoments(const JPH::Mat44& tensor, detail::BodyMass& mass)
{
    double a[3][3];
    double axes[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}; // in the columns
    for (JPH::uint row = 0; row < 3; ++row)
    {
        for (JPH::uint column = 0; column < 3; ++column)
        {
            a[row][column] = tensor(row, column);
        }
    }
    bool turned = true;
    for (int sweep = 0; turned && sweep < 16; ++sweep) // each doubles the digits: five or so are enough
    {
        turned = false;
        for (const auto [p, q] : {std::pair(0, 1), std::pair(0, 2), std::pair(1, 2)})
        {
            if (std::abs(a[p][q]) <= 1e-18 * (std::abs(a[p][p]) + std::abs(a[q][q])))
            {
                continue;
            }
            turned = true;
            const double slope = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            const double tangent = std::copysign(1.0 / (std::abs(slope) + std::sqrt(slope * slope + 1.0)), slope);
            const double cosine = 1.0 / std::sqrt(tangent * tangent + 1.0), sine = tangent * cosine;
            const auto turn = [&](double& x, double& y)
            { std::tie(x, y) = std::pair(cosine * x - sine * y, sine * x + cosine * y); };
            for (int k = 0; k < 3; ++k)
            {
                turn(a[k][p], a[k][q]);
                turn(axes[k][p], axes[k][q]);
            }
            for (int k = 0; k < 3; ++k)
            {
                turn(a[p][k], a[q][k]);
            }
        }
    }
    int order[3] = {0, 1, 2};
    std::ranges::stable_sort(order, [&](int x, int y) { return a[x][x] > a[y][y]; });
    // The tensor itself has 32 bits: a smaller moment than this is what they rounded off.
    const double least = 1e-6 * a[order[0]][order[0]];
    JPH::Vec3 columns[3];
    for (int i = 0; i < 3; ++i)
    {
        const int from = order[i];
        mass.moments.SetComponent(JPH::uint(i), float(std::max(a[from][from], least)));
        columns[i] = JPH::Vec3(float(axes[0][from]), float(axes[1][from]), float(axes[2][from]));
    }
    columns[2] = columns[0].Cross(columns[1]); // the order may have made it a mirrored frame
    mass.axes = JPH::Mat44(JPH::Vec4(columns[0], 0.0f), JPH::Vec4(columns[1], 0.0f), JPH::Vec4(columns[2], 0.0f),
                           JPH::Vec4(0.0f, 0.0f, 0.0f, 1.0f))
                    .GetQuaternion()
                    .Normalized();
}
} // namespace

detail::BodyMass detail::BodyMassOf(const JPH::Shape& shape, float mass)
{
    JPH::MassProperties properties = shape.GetMassProperties();
    properties.ScaleToMass(mass);
    const JPH::Mat44& tensor = properties.mInertia;
    BodyMass made;
    made.mass = mass;
    made.inertia = made.moments = JPH::Vec3(tensor(0, 0), tensor(1, 1), tensor(2, 2));
    if (tensor(0, 1) != 0.0f || tensor(0, 2) != 0.0f || tensor(1, 2) != 0.0f)
    {
        FindMoments(tensor, made);
    }
    return made;
}

ShapeRef::ShapeRef(const ShapeRef& other) : mShape(other.mShape)
{
    if (mShape != nullptr)
    {
        ShapeAccess::Get(*this)->AddRef();
    }
}

ShapeRef& ShapeRef::operator=(const ShapeRef& other)
{
    ShapeRef copy(other);
    std::swap(mShape, copy.mShape);
    return *this;
}

ShapeRef& ShapeRef::operator=(ShapeRef&& other) noexcept
{
    std::swap(mShape, other.mShape);
    return *this;
}

ShapeRef::~ShapeRef()
{
    if (mShape != nullptr)
    {
        ShapeAccess::Get(*this)->Release();
    }
}

ShapeRef MakeBox(Vec3 halfExtents, Surface surface, float rounding)
{
    detail::EnsureLibrary();
    const float smallest = std::min({halfExtents.x, halfExtents.y, halfExtents.z});
    JPH::BoxShapeSettings settings(ToJolt(halfExtents), std::clamp(rounding, 0.0f, 0.5f * smallest),
                                   MaterialOf(surface));
    settings.SetEmbedded();
    return Create(settings, "box");
}

ShapeRef MakeSphere(float radius, Surface surface)
{
    detail::EnsureLibrary();
    JPH::SphereShapeSettings settings(radius, MaterialOf(surface));
    settings.SetEmbedded();
    return Create(settings, "sphere");
}

ShapeRef MakeCapsule(float halfHeight, float radius, Surface surface)
{
    detail::EnsureLibrary();
    if (halfHeight <= 0.0f)
    {
        return MakeSphere(radius, surface);
    }
    JPH::CapsuleShapeSettings settings(halfHeight, radius, MaterialOf(surface));
    settings.SetEmbedded();
    return Create(settings, "capsule");
}

ShapeRef MakeCylinder(float halfHeight, float radius, Surface surface, float rounding)
{
    detail::EnsureLibrary();
    JPH::CylinderShapeSettings settings(
        halfHeight, radius, std::clamp(rounding, 0.0f, 0.5f * std::min(halfHeight, radius)), MaterialOf(surface));
    settings.SetEmbedded();
    return Create(settings, "cylinder");
}

ShapeRef MakeConvexHull(std::span<const Vec3> points, Surface surface, float rounding)
{
    detail::EnsureLibrary();
    JPH::Array<JPH::Vec3> hull;
    hull.reserve(points.size());
    for (const Vec3 point : points)
    {
        hull.push_back(ToJolt(point));
    }
    JPH::ConvexHullShapeSettings settings(hull, rounding, MaterialOf(surface));
    settings.SetEmbedded();
    ShapeRef shape = Create(settings, "convex hull");
    if (shape)
    {
        // The library makes a face of points in one plane, which has no mass. What rounding leaves of one is no
        // thicker.
        const auto& made = static_cast<const JPH::ConvexHullShape&>(*ShapeAccess::Get(shape));
        double area = 0.0;
        for (JPH::uint face = 0; face < made.GetNumFaces(); ++face)
        {
            std::array<JPH::uint, JPH::ConvexHullShape::cMaxPointsInHull> corners;
            const JPH::uint count = made.GetFaceVertices(face, JPH::uint(corners.size()), corners.data());
            const JPH::Vec3 first = made.GetPoint(corners[0]);
            for (JPH::uint i = 2; i < count; ++i)
            {
                const JPH::Vec3 side = made.GetPoint(corners[i - 1]) - first;
                area += 0.5 * side.Cross(made.GetPoint(corners[i]) - first).Length();
            }
        }
        const double thickness = 2.0 * made.GetVolume() / area;
        if (!(thickness > 1e-6 * made.GetLocalBounds().GetSize().Length()))
        {
            AIR_LOG(Error, "Physics", "convex hull: the points lie in one plane");
            return {};
        }
    }
    return shape;
}

ShapeRef MakeCompound(std::span<const CompoundPart> parts)
{
    detail::EnsureLibrary();
    JPH::StaticCompoundShapeSettings settings;
    settings.SetEmbedded();
    for (const CompoundPart& part : parts)
    {
        if (!part.shape)
        {
            AIR_LOG(Error, "Physics", "compound: an empty part");
            return {};
        }
        settings.AddShape(ToJolt(part.pose.position), ToJolt(part.pose.orientation), ShapeAccess::Get(part.shape));
    }
    return Create(settings, "compound");
}

ShapeRef MakeTransformed(const ShapeRef& shape, const Pose& pose)
{
    if (!shape)
    {
        return {};
    }
    JPH::RotatedTranslatedShapeSettings settings(ToJolt(pose.position), ToJolt(pose.orientation),
                                                 ShapeAccess::Get(shape));
    settings.SetEmbedded();
    return Create(settings, "transformed shape");
}

ShapeRef MakeScaled(const ShapeRef& shape, Vec3 scale)
{
    if (!shape)
    {
        return {};
    }
    JPH::ScaledShapeSettings settings(ShapeAccess::Get(shape), ToJolt(scale));
    settings.SetEmbedded();
    return Create(settings, "scaled shape");
}

// The library leaves triangles out whose Cross(v1 - v0, v2 - v0) is no longer than this. A mesh that would lose more by
// it than the share is made larger, and scaled back.
constexpr float kLostTriangle = 1e-6f;
constexpr double kLostShare = 1e-3;
constexpr float kFineMesh = 1000.0f;

ShapeRef MakeMesh(const MeshDesc& desc)
{
    detail::EnsureLibrary();
    const size_t triangleCount = desc.indices.size() / 3;
    if (triangleCount == 0 || desc.vertices.empty() ||
        (!desc.triangleSurfaces.empty() && desc.triangleSurfaces.size() != triangleCount))
    {
        AIR_LOG(Error, "Physics", "mesh: {} vertices, {} indices, {} surfaces", desc.vertices.size(),
                desc.indices.size(), desc.triangleSurfaces.size());
        return {};
    }
    // The surfaces in use, in the order of the enumeration, become the mesh's materials.
    std::array<int, size_t(Surface::Count)> materialOf;
    materialOf.fill(-1);
    JPH::PhysicsMaterialList materials;
    const auto material = [&](Surface surface)
    {
        int& index = materialOf[size_t(surface)];
        if (index < 0)
        {
            index = int(materials.size());
            materials.push_back(MaterialOf(surface));
        }
        return JPH::uint32(index);
    };
    JPH::IndexedTriangleList triangles;
    triangles.reserve(triangleCount * (desc.twoSided ? 2 : 1));
    double area = 0.0, lost = 0.0;
    for (size_t i = 0; i < triangleCount; ++i)
    {
        const u32 a = desc.indices[3 * i], b = desc.indices[3 * i + 1], c = desc.indices[3 * i + 2];
        if (a >= desc.vertices.size() || b >= desc.vertices.size() || c >= desc.vertices.size())
        {
            AIR_LOG(Error, "Physics", "mesh: triangle {} indexes past its {} vertices", i, desc.vertices.size());
            return {};
        }
        const Vec3 corner = desc.vertices[a];
        const float size = Length(Cross(desc.vertices[b] - corner, desc.vertices[c] - corner));
        area += size;
        lost += size <= kLostTriangle ? size : 0.0f;
        const JPH::uint32 surface = material(desc.triangleSurfaces.empty() ? desc.surface : desc.triangleSurfaces[i]);
        triangles.push_back(JPH::IndexedTriangle(a, b, c, surface));
        if (desc.twoSided)
        {
            triangles.push_back(JPH::IndexedTriangle(a, c, b, surface));
        }
    }
    const float enlarged = lost > kLostShare * area ? kFineMesh : 1.0f;
    JPH::VertexList vertices;
    vertices.reserve(desc.vertices.size());
    for (const Vec3 vertex : desc.vertices)
    {
        vertices.push_back(JPH::Float3(vertex.x * enlarged, vertex.y * enlarged, vertex.z * enlarged));
    }
    JPH::MeshShapeSettings settings(std::move(vertices), std::move(triangles), std::move(materials));
    settings.SetEmbedded();
    const ShapeRef mesh = Create(settings, "mesh");
    return enlarged == 1.0f ? mesh : MakeScaled(mesh, Vec3{1.0f, 1.0f, 1.0f} / enlarged);
}

ShapeRef MakeHeightField(const HeightFieldDesc& desc)
{
    detail::EnsureLibrary();
    const size_t cells = size_t(desc.size - 1) * (desc.size - 1);
    if (desc.size < 4 || desc.heights.size() != size_t(desc.size) * desc.size ||
        (!desc.cellSurfaces.empty() && desc.cellSurfaces.size() != cells))
    {
        AIR_LOG(Error, "Physics", "height field: size {} (at least 4), {} heights, {} surfaces", desc.size,
                desc.heights.size(), desc.cellSurfaces.size());
        return {};
    }
    std::array<int, size_t(Surface::Count)> materialOf;
    materialOf.fill(-1);
    JPH::PhysicsMaterialList materials;
    std::vector<JPH::uint8> materialIndices;
    if (desc.cellSurfaces.empty())
    {
        // Cells of one surface need their indices too: without them the library drops the materials.
        materials.push_back(MaterialOf(desc.surface));
        materialIndices.assign(cells, 0);
    }
    else
    {
        materialIndices.resize(cells);
        for (size_t i = 0; i < cells; ++i)
        {
            int& index = materialOf[size_t(desc.cellSurfaces[i])];
            if (index < 0)
            {
                index = int(materials.size());
                materials.push_back(MaterialOf(desc.cellSurfaces[i]));
            }
            materialIndices[i] = JPH::uint8(index);
        }
    }
    JPH::HeightFieldShapeSettings settings(desc.heights.data(), JPH::Vec3::sZero(),
                                           JPH::Vec3(desc.spacing, 1.0f, desc.spacing), desc.size,
                                           materialIndices.data(), materials);
    settings.SetEmbedded();
    // The smallest blocks and the most bits: heights are stored against their block's range, and a block of
    // 2 x 2 cells on a slope spans little of it.
    settings.mBlockSize = 2;
    settings.mBitsPerSample = 8;
    return Create(settings, "height field");
}

MassProperties MassOf(const ShapeRef& shape, float density)
{
    MassProperties properties;
    if (!shape || ShapeAccess::Get(shape)->MustBeStatic())
    {
        return properties;
    }
    const JPH::Shape* jolt = ShapeAccess::Get(shape);
    const JPH::MassProperties own = jolt->GetMassProperties();
    const detail::BodyMass mass = detail::BodyMassOf(*jolt, own.mMass * density / kShapeDensity);
    properties.mass = mass.mass;
    properties.centreOfMass = FromJolt(jolt->GetCenterOfMass());
    // Most shapes are symmetric about their own axes: the moments are then the tensor's diagonal, about
    // those axes. Only a lopsided shape (a hull, a compound of turned parts) needs axes of its own.
    const JPH::Mat44& tensor = own.mInertia;
    const float skew = std::max({std::abs(tensor(0, 1)), std::abs(tensor(0, 2)), std::abs(tensor(1, 2))});
    if (skew <= 1e-4f * std::max({tensor(0, 0), tensor(1, 1), tensor(2, 2)}))
    {
        properties.inertia = FromJolt(mass.inertia);
    }
    else
    {
        properties.inertia = FromJolt(mass.moments);
        properties.inertiaFrame = FromJolt(mass.axes);
    }
    return properties;
}

void BoundsOf(const ShapeRef& shape, Vec3& min, Vec3& max)
{
    min = max = {};
    if (shape)
    {
        const JPH::Shape* jolt = ShapeAccess::Get(shape);
        const JPH::AABox bounds = jolt->GetLocalBounds();
        min = FromJolt(bounds.mMin + jolt->GetCenterOfMass());
        max = FromJolt(bounds.mMax + jolt->GetCenterOfMass());
    }
}

namespace
{
// A cooked shape's bytes begin with what they were cooked by: another library version, another list of surfaces or
// another way of ours to cook (the format's first number) reads as "cook again".
constexpr u32 kShapeMagic = 0x48535041u; // "APSH"
constexpr u32 kShapeFormat = (2u << 24) | (JPH_VERSION_MAJOR << 16) | (JPH_VERSION_MINOR << 8) | JPH_VERSION_PATCH;

class BytesOut final : public JPH::StreamOut
{
public:
    explicit BytesOut(std::vector<u8>& bytes) : mBytes(bytes) {}
    void WriteBytes(const void* data, size_t count) override
    {
        const u8* begin = static_cast<const u8*>(data);
        mBytes.insert(mBytes.end(), begin, begin + count);
    }
    bool IsFailed() const override { return false; }

private:
    std::vector<u8>& mBytes;
};

class BytesIn final : public JPH::StreamIn
{
public:
    explicit BytesIn(std::span<const u8> bytes) : mBytes(bytes) {}
    void ReadBytes(void* data, size_t count) override
    {
        if (count > mBytes.size() - mAt)
        {
            mEnd = true;
            std::memset(data, 0, count);
            mAt = mBytes.size();
            return;
        }
        std::memcpy(data, mBytes.data() + mAt, count);
        mAt += count;
    }
    bool IsEOF() const override { return mEnd; }
    bool IsFailed() const override { return false; }

private:
    std::span<const u8> mBytes;
    size_t mAt = 0;
    bool mEnd = false;
};
} // namespace

std::vector<u8> SaveShape(const ShapeRef& shape)
{
    std::vector<u8> bytes;
    if (!shape)
    {
        return bytes;
    }
    BytesOut out(bytes);
    out.Write(kShapeMagic);
    out.Write(kShapeFormat);
    out.Write(u32(Surface::Count));
    // Materials are written as their surfaces' numbers: the maps know every one before the shape asks.
    JPH::Shape::ShapeToIDMap shapes;
    JPH::Shape::MaterialToIDMap materials;
    for (u32 i = 0; i < u32(Surface::Count); ++i)
    {
        materials[MaterialOf(Surface(i))] = i;
    }
    ShapeAccess::Get(shape)->SaveWithChildren(out, shapes, materials);
    return bytes;
}

ShapeRef LoadShape(std::span<const u8> bytes)
{
    detail::EnsureLibrary();
    BytesIn in(bytes);
    u32 magic = 0, format = 0, surfaces = 0;
    in.Read(magic);
    in.Read(format);
    in.Read(surfaces);
    if (in.IsEOF() || magic != kShapeMagic || format != kShapeFormat || surfaces != u32(Surface::Count))
    {
        return {};
    }
    JPH::Shape::IDToShapeMap shapes;
    JPH::Shape::IDToMaterialMap materials;
    for (u32 i = 0; i < u32(Surface::Count); ++i)
    {
        materials.push_back(const_cast<JPH::PhysicsMaterial*>(MaterialOf(Surface(i))));
    }
    const JPH::Shape::ShapeResult result = JPH::Shape::sRestoreWithChildren(in, shapes, materials);
    if (result.HasError() || in.IsEOF())
    {
        AIR_LOG(Warning, "Physics", "LoadShape: {}", result.HasError() ? result.GetError().c_str() : "truncated");
        return {};
    }
    return ShapeAccess::Make(result.Get().GetPtr());
}

void TrianglesOf(const ShapeRef& shape, std::vector<Vec3>& vertices)
{
    const JPH::AABox bounds = JPH::AABox::sBiggest();
    TrianglesOf(shape, {}, FromJolt(bounds.mMin), FromJolt(bounds.mMax), vertices);
}

void TrianglesOf(const ShapeRef& shape, const Pose& pose, Vec3 min, Vec3 max, std::vector<Vec3>& vertices)
{
    vertices.clear();
    if (!shape)
    {
        return;
    }
    const JPH::Shape* jolt = ShapeAccess::Get(shape);
    // The library takes the world position of the centre of mass, not the shape's origin.
    JPH::Shape::GetTrianglesContext context;
    const Vec3 centre = ToWorld(pose, FromJolt(jolt->GetCenterOfMass()));
    jolt->GetTrianglesStart(context, JPH::AABox(ToJolt(min), ToJolt(max)), ToJolt(centre), ToJolt(pose.orientation),
                            JPH::Vec3::sOne());
    constexpr int kBatch = 256;
    JPH::Float3 batch[3 * kBatch];
    for (;;)
    {
        const int count = jolt->GetTrianglesNext(context, kBatch, batch);
        if (count == 0)
        {
            break;
        }
        for (int i = 0; i < 3 * count; ++i)
        {
            vertices.push_back({batch[i].x, batch[i].y, batch[i].z});
        }
    }
}

} // namespace air::physics
