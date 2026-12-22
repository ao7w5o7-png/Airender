#include "WorldImpl.h"

#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseQuery.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/ShapeCast.h>

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace air::physics
{
using detail::FromJolt;
using detail::QueryFilters;
using detail::ShapeAccess;
using detail::ToJolt;

namespace
{

JPH::RMat44 FrameTransform(const Pose& pose)
{
    return JPH::RMat44::sRotationTranslation(ToJolt(Normalize(pose.orientation)), ToJolt(pose.position));
}

// Where a shape's centre of mass is when its frame is at the pose: the library places shapes by that.
JPH::RMat44 CentreOfMassTransform(const JPH::Shape& shape, const Pose& pose)
{
    return FrameTransform(pose).PreTranslated(shape.GetCenterOfMass());
}

// One step above a fraction: a collector that stops there still hears of hits exactly as near as its best.
float JustAbove(float fraction)
{
    return fraction == 0.0f ? FLT_MIN : std::nextafter(fraction, FLT_MAX);
}

u64 OrderOf(const JPH::RayCastResult& result)
{
    return (u64(result.mBodyID.GetIndexAndSequenceNumber()) << 32) | result.mSubShapeID2.GetValue();
}
u64 OrderOf(const JPH::ShapeCastResult& result)
{
    return (u64(result.mBodyID2.GetIndexAndSequenceNumber()) << 32) | result.mSubShapeID2.GetValue();
}

// The closest hit, the same in whatever order the broad phase hands bodies over (which depends on when its
// tree was last built, not on the bodies): of two hits equally near, the lower body and part win. The
// library's own collector keeps the first it meets.
template <class CollectorType> class ClosestHit final : public CollectorType
{
public:
    using ResultType = typename CollectorType::ResultType;

    void AddHit(const ResultType& result) override
    {
        const float fraction = result.GetEarlyOutFraction();
        if (!had || fraction < hit.GetEarlyOutFraction() ||
            (fraction == hit.GetEarlyOutFraction() && OrderOf(result) < OrderOf(hit)))
        {
            hit = result;
            had = true;
            CollectorType::UpdateEarlyOutFraction(JustAbove(fraction));
        }
    }

    ResultType hit;
    bool had = false;
};

void FillCastHit(const World::Impl& impl, const JPH::ShapeCastResult& result, float maxDistance, Hit& hit)
{
    const Vec3 point = FromJolt(result.mContactPointOn2);
    impl.FillHit(result.mBodyID2, result.mSubShapeID2, point, hit);
    hit.distance = result.mFraction * maxDistance;
    // The axis points from the caster into what it hit; a cast that starts in touch may have none.
    const JPH::Vec3 axis = result.mPenetrationAxis;
    if (axis.LengthSq() > 1e-12f)
    {
        hit.normal = FromJolt(-axis.Normalized());
    }
}

bool CastClosest(const World::Impl& impl, const JPH::Shape& shape, const Pose& start, Vec3 direction, float maxDistance,
                 const QueryFilter& filter, Hit& closest)
{
    const JPH::RShapeCast cast = JPH::RShapeCast::sFromWorldTransform(&shape, JPH::Vec3::sOne(), FrameTransform(start),
                                                                      ToJolt(direction * maxDistance));
    JPH::ShapeCastSettings settings;
    settings.mReturnDeepestPoint = true; // a cast that starts in touch still names the point and the way out
    const QueryFilters filters(filter);
    ClosestHit<JPH::CastShapeCollector> collector;
    impl.system.GetNarrowPhaseQueryNoLock().CastShape(cast, settings, JPH::RVec3::sZero(), collector,
                                                      filters.broadPhase, filters.object, filters.body);
    if (!collector.had)
    {
        return false;
    }
    FillCastHit(impl, collector.hit, maxDistance, closest);
    return true;
}

void Overlap(const World::Impl& impl, const JPH::Shape& shape, const Pose& pose, const QueryFilter& filter,
             std::vector<BodyId>& bodies)
{
    bodies.clear();
    const QueryFilters filters(filter);
    JPH::AllHitCollisionCollector<JPH::CollideShapeCollector> collector;
    impl.system.GetNarrowPhaseQueryNoLock().CollideShape(&shape, JPH::Vec3::sOne(), CentreOfMassTransform(shape, pose),
                                                         JPH::CollideShapeSettings(), JPH::RVec3::sZero(), collector,
                                                         filters.broadPhase, filters.object, filters.body);
    for (const JPH::CollideShapeResult& result : collector.mHits)
    {
        bodies.push_back({result.mBodyID2.GetIndexAndSequenceNumber()});
    }
    std::sort(bodies.begin(), bodies.end(), [](BodyId a, BodyId b) { return a.value < b.value; });
    bodies.erase(std::unique(bodies.begin(), bodies.end()), bodies.end());
}

GroundHit ToGround(bool found, const Hit& hit)
{
    GroundHit ground;
    if (found)
    {
        ground.hit = true;
        ground.distance = hit.distance;
        ground.point = hit.point;
        ground.normal = hit.normal;
        ground.surface = hit.surface;
        ground.velocity = hit.velocity;
    }
    return ground;
}

} // namespace

bool World::Impl::FillHit(JPH::BodyID id, JPH::SubShapeID subShape, Vec3 point, Hit& hit) const
{
    const JPH::Body* body = system.GetBodyLockInterfaceNoLock().TryGetBody(id);
    if (body == nullptr)
    {
        return false;
    }
    hit.body = {id.GetIndexAndSequenceNumber()};
    hit.point = point;
    hit.normal = FromJolt(body->GetWorldSpaceSurfaceNormal(subShape, ToJolt(point)));
    hit.surface = detail::SurfaceOf(body->GetShape()->GetMaterial(subShape));
    hit.velocity = body->IsStatic() ? Vec3{} : FromJolt(body->GetPointVelocity(ToJolt(point)));
    hit.userData = body->GetUserData();
    return true;
}

bool World::CastRay(Vec3 origin, Vec3 direction, float maxDistance, const QueryFilter& filter, Hit& closest) const
{
    const Impl& impl = *mImpl;
    const JPH::RRayCast ray(ToJolt(origin), ToJolt(direction * maxDistance));
    const QueryFilters filters(filter);
    // Triangles are met from their solid side only, as bodies meet them; a ray that starts inside a convex
    // shape hits it at once.
    ClosestHit<JPH::CastRayCollector> collector;
    impl.system.GetNarrowPhaseQueryNoLock().CastRay(ray, JPH::RayCastSettings(), collector, filters.broadPhase,
                                                    filters.object, filters.body);
    if (!collector.had)
    {
        return false;
    }
    closest.distance = collector.hit.mFraction * maxDistance;
    return impl.FillHit(collector.hit.mBodyID, collector.hit.mSubShapeID2, origin + direction * closest.distance,
                        closest);
}

void World::CastRayAll(Vec3 origin, Vec3 direction, float maxDistance, const QueryFilter& filter,
                       std::vector<Hit>& hits) const
{
    const Impl& impl = *mImpl;
    hits.clear();
    const JPH::RRayCast ray(ToJolt(origin), ToJolt(direction * maxDistance));
    const QueryFilters filters(filter);
    JPH::ClosestHitPerBodyCollisionCollector<JPH::CastRayCollector> collector;
    impl.system.GetNarrowPhaseQueryNoLock().CastRay(ray, JPH::RayCastSettings(), collector, filters.broadPhase,
                                                    filters.object, filters.body);
    std::sort(collector.mHits.begin(), collector.mHits.end(),
              [](const JPH::RayCastResult& a, const JPH::RayCastResult& b)
              { return a.mFraction != b.mFraction ? a.mFraction < b.mFraction : OrderOf(a) < OrderOf(b); });
    for (const JPH::RayCastResult& result : collector.mHits)
    {
        Hit hit;
        hit.distance = result.mFraction * maxDistance;
        if (impl.FillHit(result.mBodyID, result.mSubShapeID2, origin + direction * hit.distance, hit))
        {
            hits.push_back(hit);
        }
    }
}

bool World::CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance, const QueryFilter& filter,
                       Hit& closest) const
{
    JPH::SphereShape sphere(radius);
    sphere.SetEmbedded();
    return CastClosest(*mImpl, sphere, {origin, {}}, direction, maxDistance, filter, closest);
}

bool World::CastBox(const Pose& start, Vec3 halfExtents, Vec3 direction, float maxDistance, const QueryFilter& filter,
                    Hit& closest) const
{
    JPH::BoxShape box(ToJolt(halfExtents), 0.0f);
    box.SetEmbedded();
    return CastClosest(*mImpl, box, start, direction, maxDistance, filter, closest);
}

bool World::CastCapsule(const Pose& start, float halfHeight, float radius, Vec3 direction, float maxDistance,
                        const QueryFilter& filter, Hit& closest) const
{
    JPH::CapsuleShape capsule(halfHeight, radius);
    capsule.SetEmbedded();
    return CastClosest(*mImpl, capsule, start, direction, maxDistance, filter, closest);
}

bool World::CastShape(const ShapeRef& shape, const Pose& start, Vec3 direction, float maxDistance,
                      const QueryFilter& filter, Hit& closest) const
{
    return shape && CastClosest(*mImpl, *ShapeAccess::Get(shape), start, direction, maxDistance, filter, closest);
}

void World::CastShapeAll(const ShapeRef& shape, const Pose& start, Vec3 direction, float maxDistance,
                         const QueryFilter& filter, std::vector<Hit>& hits) const
{
    const Impl& impl = *mImpl;
    hits.clear();
    if (!shape)
    {
        return;
    }
    const JPH::Shape& jolt = *ShapeAccess::Get(shape);
    const JPH::RShapeCast cast = JPH::RShapeCast::sFromWorldTransform(&jolt, JPH::Vec3::sOne(), FrameTransform(start),
                                                                      ToJolt(direction * maxDistance));
    JPH::ShapeCastSettings settings;
    settings.mReturnDeepestPoint = true;
    const QueryFilters filters(filter);
    JPH::ClosestHitPerBodyCollisionCollector<JPH::CastShapeCollector> collector;
    impl.system.GetNarrowPhaseQueryNoLock().CastShape(cast, settings, JPH::RVec3::sZero(), collector,
                                                      filters.broadPhase, filters.object, filters.body);
    std::sort(collector.mHits.begin(), collector.mHits.end(),
              [](const JPH::ShapeCastResult& a, const JPH::ShapeCastResult& b)
              {
                  const float fa = a.GetEarlyOutFraction(), fb = b.GetEarlyOutFraction();
                  return fa != fb ? fa < fb : OrderOf(a) < OrderOf(b);
              });
    for (const JPH::ShapeCastResult& result : collector.mHits)
    {
        Hit hit;
        FillCastHit(impl, result, maxDistance, hit);
        hits.push_back(hit);
    }
}

void World::OverlapSphere(Vec3 centre, float radius, const QueryFilter& filter, std::vector<BodyId>& bodies) const
{
    JPH::SphereShape sphere(radius);
    sphere.SetEmbedded();
    Overlap(*mImpl, sphere, {centre, {}}, filter, bodies);
}

void World::OverlapBox(const Pose& pose, Vec3 halfExtents, const QueryFilter& filter, std::vector<BodyId>& bodies) const
{
    JPH::BoxShape box(ToJolt(halfExtents), 0.0f);
    box.SetEmbedded();
    Overlap(*mImpl, box, pose, filter, bodies);
}

void World::OverlapCapsule(const Pose& pose, float halfHeight, float radius, const QueryFilter& filter,
                           std::vector<BodyId>& bodies) const
{
    JPH::CapsuleShape capsule(halfHeight, radius);
    capsule.SetEmbedded();
    Overlap(*mImpl, capsule, pose, filter, bodies);
}

void World::OverlapShape(const ShapeRef& shape, const Pose& pose, const QueryFilter& filter,
                         std::vector<BodyId>& bodies) const
{
    bodies.clear();
    if (shape)
    {
        Overlap(*mImpl, *ShapeAccess::Get(shape), pose, filter, bodies);
    }
}

void World::BodiesInBounds(Vec3 min, Vec3 max, const QueryFilter& filter, std::vector<BodyId>& bodies) const
{
    bodies.clear();
    const QueryFilters filters(filter);
    JPH::AllHitCollisionCollector<JPH::CollideShapeBodyCollector> collector;
    mImpl->system.GetBroadPhaseQuery().CollideAABox(JPH::AABox(ToJolt(min), ToJolt(max)), collector, filters.broadPhase,
                                                    filters.object);
    // The broad phase's boxes are widened between its tidy-ups, by how much depends on when: only the bodies'
    // own bounds give the same answer every time.
    const JPH::AABox box(ToJolt(min), ToJolt(max));
    for (const JPH::BodyID id : collector.mHits)
    {
        const JPH::Body* body = mImpl->system.GetBodyLockInterfaceNoLock().TryGetBody(id);
        if (body != nullptr && id.GetIndexAndSequenceNumber() != filter.ignore.value &&
            body->GetWorldSpaceBounds().Overlaps(box))
        {
            bodies.push_back({id.GetIndexAndSequenceNumber()});
        }
    }
    std::sort(bodies.begin(), bodies.end(), [](BodyId a, BodyId b) { return a.value < b.value; });
}

GroundHit WorldGround::CastRay(Vec3 origin, Vec3 direction, float maxDistance) const
{
    Hit hit;
    return ToGround(mWorld->CastRay(origin, direction, maxDistance, {mLayers, mIgnore}, hit), hit);
}

GroundHit WorldGround::CastSphere(Vec3 origin, float radius, Vec3 direction, float maxDistance) const
{
    Hit hit;
    return ToGround(mWorld->CastSphere(origin, radius, direction, maxDistance, {mLayers, mIgnore}, hit), hit);
}

} // namespace air::physics
