// The animation runtime (Animation.h). Sampling, blending, solvers and vertex deformation use caller-owned spans.
// FigurePose reserves its storage at setup. Validation and snapshot baking are load-time operations.

#include "air/renderer/Animation.h"

#include "air/core/Assert.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/detail/PortableMath.h"
#include "air/renderer/shader/Skinning.hlsli"

#include <algorithm>
#include <cmath>
#include <format>

namespace air::renderer
{

namespace
{

using hlsl::cross;
using hlsl::dot;
using hlsl::float4;

float Dot(Quaternion a, Quaternion b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

float3 SafeNormalize(float3 v, float3 fallback)
{
    const float squared = dot(v, v);
    return squared > 1e-30f ? v * (1.0f / std::sqrt(squared)) : fallback;
}

float3 Linear(const gpu::JointMatrix& m, float3 v)
{
    return {m.row0.x * v.x + m.row0.y * v.y + m.row0.z * v.z, m.row1.x * v.x + m.row1.y * v.y + m.row1.z * v.z,
            m.row2.x * v.x + m.row2.y * v.y + m.row2.z * v.z};
}

float3 Column(const gpu::JointMatrix& m, u32 c)
{
    return c == 0   ? float3(m.row0.x, m.row1.x, m.row2.x)
           : c == 1 ? float3(m.row0.y, m.row1.y, m.row2.y)
                    : float3(m.row0.z, m.row1.z, m.row2.z);
}

// A rotation matrix's quaternion, from its columns (the largest of the four squares first).
Quaternion FromRotation(float3 c0, float3 c1, float3 c2)
{
    const float m00 = c0.x, m10 = c0.y, m20 = c0.z;
    const float m01 = c1.x, m11 = c1.y, m21 = c1.z;
    const float m02 = c2.x, m12 = c2.y, m22 = c2.z;
    const float trace = m00 + m11 + m22;
    Quaternion q;
    if (trace > 0.0f)
    {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q = {(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s};
    }
    else if (m00 > m11 && m00 > m22)
    {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q = {0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s};
    }
    else if (m11 > m22)
    {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q = {(m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s};
    }
    else
    {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q = {(m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s};
    }
    return Normalize(q);
}

// Where `seconds` lies among a time array's keys: in the interval after `key` at `s` (0 .. 1) of its length
// `interval`; before the first key and from the last on, that key itself (s = 0).
struct KeyPlace
{
    u32 key = 0;
    float s = 0.0f;
    float interval = 0.0f;
};

KeyPlace FindKeys(const Clip& clip, const Clip::TimeArray& array, float seconds)
{
    const float* times = clip.times.data() + array.first;
    if (array.count <= 1 || seconds <= times[0])
    {
        return {};
    }
    if (seconds >= times[array.count - 1])
    {
        return {array.count - 1, 0.0f, 0.0f};
    }
    u32 low = 0; // times[low] <= seconds < times[high]
    u32 high = array.count - 1;
    while (high - low > 1)
    {
        const u32 middle = (low + high) / 2;
        if (times[middle] <= seconds)
        {
            low = middle;
        }
        else
        {
            high = middle;
        }
    }
    const float interval = times[high] - times[low];
    return {low, interval > 0.0f ? (seconds - times[low]) / interval : 0.0f, interval};
}

// A track's value at a place among its keys: 3 floats, a rotation's 4 (normalized).
float4 TrackValue(const Clip& clip, const ClipTrack& track, const KeyPlace& place)
{
    const u32 width = track.property == ClipProperty::Rotation ? 4u : 3u;
    const bool cubic = track.interpolation == ClipInterpolation::Cubic;
    const u32 stride = cubic ? width * 3u : width;
    const float* keys = clip.values.data() + track.firstValue;
    const float* v0 = keys + size_t(place.key) * stride + (cubic ? width : 0u);
    const auto load = [width](const float* p) { return float4(p[0], p[1], p[2], width == 4u ? p[3] : 0.0f); };
    if (place.s <= 0.0f || track.interpolation == ClipInterpolation::Step)
    {
        return load(v0);
    }
    const float* v1 = v0 + stride;
    const float s = place.s;
    if (!cubic)
    {
        if (track.property == ClipProperty::Rotation)
        {
            const Quaternion q = Slerp({v0[0], v0[1], v0[2], v0[3]}, {v1[0], v1[1], v1[2], v1[3]}, s);
            return {q.x, q.y, q.z, q.w};
        }
        return load(v0) + (load(v1) - load(v0)) * s;
    }
    // glTF's cubic spline: Hermite between the keys' values with this key's out-tangent and the next one's
    // in-tangent, both per second.
    const float s2 = s * s;
    const float s3 = s2 * s;
    const float4 value = load(v0) * (2.0f * s3 - 3.0f * s2 + 1.0f) +
                         load(v0 + width) * (place.interval * (s3 - 2.0f * s2 + s)) +
                         load(v1) * (3.0f * s2 - 2.0f * s3) + load(v1 - width) * (place.interval * (s3 - s2));
    if (track.property == ClipProperty::Rotation)
    {
        const Quaternion q = Normalize({value.x, value.y, value.z, value.w});
        return {q.x, q.y, q.z, q.w};
    }
    return value;
}

// model[j] from the pose for every joint from `first` on (their parents are before them).
void UpdateModel(const Skeleton& skeleton, std::span<const JointPose> pose, std::span<gpu::JointMatrix> model,
                 u32 first)
{
    for (u32 j = first; j < skeleton.JointCount(); ++j)
    {
        const u32 parent = skeleton.parents[j];
        model[j] = parent == kNoJoint ? ToMatrix(pose[j]) : Mul(model[parent], ToMatrix(pose[j]));
    }
}

// The rotation of a transform without shear (its scale divided out).
Quaternion RotationOf(const gpu::JointMatrix& m)
{
    float3 c0 = Column(m, 0);
    const float3 c1 = Column(m, 1);
    const float3 c2 = Column(m, 2);
    if (dot(cross(c0, c1), c2) < 0.0f)
    {
        c0 = float3(0.0f) - c0;
    }
    return FromRotation(SafeNormalize(c0, {1.0f, 0.0f, 0.0f}), SafeNormalize(c1, {0.0f, 1.0f, 0.0f}),
                        SafeNormalize(c2, {0.0f, 0.0f, 1.0f}));
}

bool IsBelow(const Skeleton& skeleton, u32 joint, u32 ancestor)
{
    for (u32 j = skeleton.parents[joint]; j != kNoJoint; j = skeleton.parents[j])
    {
        if (j == ancestor)
        {
            return true;
        }
    }
    return false;
}

// The hips' transform in the figure's space, from a pose: the product down its chain of parents.
gpu::JointMatrix HipsModel(const Skeleton& skeleton, std::span<const JointPose> pose)
{
    gpu::JointMatrix model = IdentityMatrix();
    for (u32 j = skeleton.hips; j != kNoJoint; j = skeleton.parents[j])
    {
        model = Mul(ToMatrix(pose[j]), model);
    }
    return model;
}

// f applied n times.
GroundFrame Power(GroundFrame f, u64 n)
{
    GroundFrame result;
    while (n > 0)
    {
        if ((n & 1u) != 0u)
        {
            result = Mul(result, f);
        }
        f = Mul(f, f);
        n >>= 1;
    }
    return result;
}

} // namespace

Quaternion Normalize(Quaternion q)
{
    const float squared = Dot(q, q);
    if (!(squared > 1e-30f))
    {
        return {};
    }
    const float scale = 1.0f / std::sqrt(squared);
    return {q.x * scale, q.y * scale, q.z * scale, q.w * scale};
}

Quaternion Conjugate(Quaternion q)
{
    return {-q.x, -q.y, -q.z, q.w};
}

Quaternion Mul(Quaternion a, Quaternion b)
{
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}

float3 Rotate(Quaternion q, float3 v)
{
    const float3 axis(q.x, q.y, q.z);
    const float3 t = cross(axis, v) * 2.0f;
    return v + t * q.w + cross(axis, t);
}

Quaternion RotationBetween(float3 from, float3 to)
{
    const float3 a = SafeNormalize(from, {0.0f, 0.0f, 0.0f});
    const float3 b = SafeNormalize(to, {0.0f, 0.0f, 0.0f});
    if (dot(a, a) == 0.0f || dot(b, b) == 0.0f)
    {
        return {};
    }
    const float d = dot(a, b);
    if (d < -0.999999f)
    {
        // Opposite: half a turn about any axis across them.
        const float3 across = SafeNormalize(
            cross(a, std::abs(a.x) < 0.9f ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f)), {0.0f, 0.0f, 1.0f});
        return {across.x, across.y, across.z, 0.0f};
    }
    const float3 axis = cross(a, b);
    return Normalize({axis.x, axis.y, axis.z, 1.0f + d});
}

Quaternion AxisAngle(float3 axis, float radians)
{
    const float3 n = SafeNormalize(axis, {0.0f, 1.0f, 0.0f});
    double sine = 0.0;
    double cosine = 1.0;
    detail::PortableSinCos(double(radians) * 0.5, sine, cosine);
    return {n.x * float(sine), n.y * float(sine), n.z * float(sine), float(cosine)};
}

Quaternion Slerp(Quaternion a, Quaternion b, float t)
{
    float d = Dot(a, b);
    if (d < 0.0f)
    {
        b = {-b.x, -b.y, -b.z, -b.w};
        d = -d;
    }
    // The normalized sum of two unit quaternions is the exact middle of their arc: halve it until a normalized
    // lerp along the rest is close enough (the cosine of 5.625 degrees).
    constexpr float kClose = 0.99518473f;
    for (u32 i = 0; i < 4 && d < kClose; ++i)
    {
        const Quaternion middle = Normalize({a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w});
        if (t < 0.5f)
        {
            b = middle;
            t *= 2.0f;
        }
        else
        {
            a = middle;
            t = t * 2.0f - 1.0f;
        }
        d = Dot(a, b);
    }
    return Normalize({a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t});
}

gpu::JointMatrix IdentityMatrix()
{
    return {{1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f, 0.0f}};
}

gpu::JointMatrix ToMatrix(const JointPose& pose)
{
    const Quaternion q = pose.rotation;
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    const float3 s = pose.scale;
    return {{(1.0f - 2.0f * (yy + zz)) * s.x, 2.0f * (xy - wz) * s.y, 2.0f * (xz + wy) * s.z, pose.translation.x},
            {2.0f * (xy + wz) * s.x, (1.0f - 2.0f * (xx + zz)) * s.y, 2.0f * (yz - wx) * s.z, pose.translation.y},
            {2.0f * (xz - wy) * s.x, 2.0f * (yz + wx) * s.y, (1.0f - 2.0f * (xx + yy)) * s.z, pose.translation.z}};
}

gpu::JointMatrix ToMatrix(const float (&transform)[3][4])
{
    return {{transform[0][0], transform[0][1], transform[0][2], transform[0][3]},
            {transform[1][0], transform[1][1], transform[1][2], transform[1][3]},
            {transform[2][0], transform[2][1], transform[2][2], transform[2][3]}};
}

void FromMatrix(const gpu::JointMatrix& m, float (&transform)[3][4])
{
    const float4 rows[3] = {m.row0, m.row1, m.row2};
    for (u32 r = 0; r < 3; ++r)
    {
        transform[r][0] = rows[r].x;
        transform[r][1] = rows[r].y;
        transform[r][2] = rows[r].z;
        transform[r][3] = rows[r].w;
    }
}

gpu::JointMatrix Mul(const gpu::JointMatrix& a, const gpu::JointMatrix& b)
{
    const auto row = [&b](float4 r)
    {
        return float4(
            r.x * b.row0.x + r.y * b.row1.x + r.z * b.row2.x, r.x * b.row0.y + r.y * b.row1.y + r.z * b.row2.y,
            r.x * b.row0.z + r.y * b.row1.z + r.z * b.row2.z, r.x * b.row0.w + r.y * b.row1.w + r.z * b.row2.w + r.w);
    };
    return {row(a.row0), row(a.row1), row(a.row2)};
}

gpu::JointMatrix Inverse(const gpu::JointMatrix& m)
{
    const float3 r0(m.row0.x, m.row0.y, m.row0.z);
    const float3 r1(m.row1.x, m.row1.y, m.row1.z);
    const float3 r2(m.row2.x, m.row2.y, m.row2.z);
    // The inverse's columns are the cofactor rows over the determinant.
    const float3 c0 = cross(r1, r2);
    const float3 c1 = cross(r2, r0);
    const float3 c2 = cross(r0, r1);
    const float determinant = dot(r0, c0);
    const float scale = determinant != 0.0f ? 1.0f / determinant : 0.0f;
    gpu::JointMatrix inverse;
    inverse.row0 = {c0.x * scale, c1.x * scale, c2.x * scale, 0.0f};
    inverse.row1 = {c0.y * scale, c1.y * scale, c2.y * scale, 0.0f};
    inverse.row2 = {c0.z * scale, c1.z * scale, c2.z * scale, 0.0f};
    const float3 back = Linear(inverse, float3(m.row0.w, m.row1.w, m.row2.w));
    inverse.row0.w = -back.x;
    inverse.row1.w = -back.y;
    inverse.row2.w = -back.z;
    return inverse;
}

float3 TransformPoint(const gpu::JointMatrix& m, float3 p)
{
    return gpu::SkinPoint(m, p);
}

float3 Translation(const gpu::JointMatrix& m)
{
    return {m.row0.w, m.row1.w, m.row2.w};
}

JointPose ToPose(const gpu::JointMatrix& m)
{
    float3 c0 = Column(m, 0);
    const float3 c1 = Column(m, 1);
    const float3 c2 = Column(m, 2);
    JointPose pose;
    pose.translation = Translation(m);
    pose.scale = {hlsl::length(c0), hlsl::length(c1), hlsl::length(c2)};
    if (dot(cross(c0, c1), c2) < 0.0f)
    {
        pose.scale.x = -pose.scale.x;
        c0 = float3(0.0f) - c0;
    }
    pose.rotation = FromRotation(SafeNormalize(c0, {1.0f, 0.0f, 0.0f}), SafeNormalize(c1, {0.0f, 1.0f, 0.0f}),
                                 SafeNormalize(c2, {0.0f, 0.0f, 1.0f}));
    return pose;
}

bool HasShear(const gpu::JointMatrix& m)
{
    const JointPose pose = ToPose(m);
    const float3 axes[3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
    for (int i = 0; i < 3; ++i)
    {
        // The axes alone: beside a place far away, those of a small scale are lost in the rounding.
        const float3 axis = Column(m, i);
        if (hlsl::length(axis - Rotate(pose.rotation, axes[i] * pose.scale)) > 1e-3f * hlsl::length(axis))
        {
            return true;
        }
    }
    return false;
}

u32 Skeleton::FindJoint(std::string_view jointName) const
{
    for (u32 j = 0; j < u32(jointNames.size()); ++j)
    {
        if (jointNames[j] == jointName)
        {
            return j;
        }
    }
    return kNoJoint;
}

SkeletonBinding BindSkeleton(const Skeleton& source, const Skeleton& target)
{
    SkeletonBinding binding;
    binding.joints.assign(source.JointCount(), kNoJoint);
    for (u32 j = 0; j < source.JointCount(); ++j)
    {
        binding.joints[j] = target.FindJoint(source.jointNames[j]);
        binding.matched += binding.joints[j] != kNoJoint ? 1u : 0u;
    }
    const u32 hips = source.hips;
    const u32 targetHips = hips != kNoJoint ? binding.joints[hips] : kNoJoint;
    if (targetHips == kNoJoint)
    {
        return binding; // (no hips, or the target has none of that name: every translation is the target's own)
    }
    binding.hips = hips;
    binding.sourceHipsRest = source.rest[hips].translation;
    // The hips' heights over the ground at rest, and the scale of the space their translations are in (their
    // parent's: an armature in centimetres, say): the clip's way from the rest place is in its own skeleton's and
    // becomes the target's.
    const auto measure = [](const Skeleton& skeleton, u32 joint, float& height, float& parentScale)
    {
        std::vector<gpu::JointMatrix> model(skeleton.JointCount());
        ModelTransforms(skeleton, skeleton.rest, model);
        height = model[joint].row1.w;
        const u32 parent = skeleton.parents[joint];
        const float3 scale = parent != kNoJoint ? ToPose(model[parent]).scale : float3(1.0f);
        parentScale = (std::abs(scale.x) + std::abs(scale.y) + std::abs(scale.z)) / 3.0f;
    };
    float sourceHeight = 0.0f;
    float sourceScale = 1.0f;
    float targetHeight = 0.0f;
    float targetScale = 1.0f;
    measure(source, hips, sourceHeight, sourceScale);
    measure(target, targetHips, targetHeight, targetScale);
    if (sourceHeight > 1e-6f && targetHeight > 1e-6f && sourceScale > 0.0f && targetScale > 0.0f)
    {
        binding.hipScale = targetHeight / sourceHeight;
        binding.hipsLocalScale = binding.hipScale * sourceScale / targetScale;
    }
    return binding;
}

void SampleClip(const Clip& clip, const Skeleton& skeleton, float seconds, std::span<JointPose> pose,
                const SkeletonBinding* binding)
{
    const u32 joints = skeleton.JointCount();
    AIR_CHECK(pose.size() >= joints, "SampleClip '{}': a pose of {} joints for a skeleton of {}", clip.name,
              pose.size(), joints);
    std::copy_n(skeleton.rest.begin(), joints, pose.begin());
    seconds = std::clamp(seconds, 0.0f, clip.duration);
    // Tracks keyed at the same times share their search: the last few arrays looked up.
    constexpr u32 kMemo = 4;
    u32 memoArray[kMemo] = {~0u, ~0u, ~0u, ~0u};
    KeyPlace memoPlace[kMemo];
    u32 next = 0;
    for (const ClipTrack& track : clip.tracks)
    {
        u32 joint = track.joint;
        if (binding)
        {
            joint = binding->joints[track.joint];
            if (joint == kNoJoint || (track.property == ClipProperty::Translation && track.joint != binding->hips))
            {
                continue;
            }
        }
        KeyPlace place;
        u32 slot = 0;
        while (slot < kMemo && memoArray[slot] != track.timeArray)
        {
            ++slot;
        }
        if (slot < kMemo)
        {
            place = memoPlace[slot];
        }
        else
        {
            place = FindKeys(clip, clip.timeArrays[track.timeArray], seconds);
            memoArray[next] = track.timeArray;
            memoPlace[next] = place;
            next = (next + 1) % kMemo;
        }
        const float4 value = TrackValue(clip, track, place);
        switch (track.property)
        {
        case ClipProperty::Translation:
            pose[joint].translation = float3(value.x, value.y, value.z);
            if (binding)
            {
                pose[joint].translation = skeleton.rest[joint].translation +
                                          (pose[joint].translation - binding->sourceHipsRest) * binding->hipsLocalScale;
            }
            break;
        case ClipProperty::Rotation: pose[joint].rotation = Normalize({value.x, value.y, value.z, value.w}); break;
        case ClipProperty::Scale: pose[joint].scale = float3(value.x, value.y, value.z); break;
        }
    }
}

void BlendPoses(std::span<JointPose> out, std::span<const JointPose> a, std::span<const JointPose> b, float weight,
                std::span<const float> mask)
{
    const size_t joints = std::min({out.size(), a.size(), b.size()});
    for (size_t j = 0; j < joints; ++j)
    {
        const float w = std::clamp(weight * (mask.empty() ? 1.0f : j < mask.size() ? mask[j] : 0.0f), 0.0f, 1.0f);
        JointPose blended;
        blended.translation = a[j].translation + (b[j].translation - a[j].translation) * w;
        blended.rotation = Slerp(a[j].rotation, b[j].rotation, w);
        blended.scale = a[j].scale + (b[j].scale - a[j].scale) * w;
        out[j] = w <= 0.0f ? a[j] : w >= 1.0f ? b[j] : blended;
    }
}

void AddPose(std::span<JointPose> out, std::span<const JointPose> base, std::span<const JointPose> additive,
             std::span<const JointPose> reference, float weight, std::span<const float> mask)
{
    const size_t joints = std::min({out.size(), base.size(), additive.size(), reference.size()});
    for (size_t j = 0; j < joints; ++j)
    {
        const float w = std::clamp(weight * (mask.empty() ? 1.0f : j < mask.size() ? mask[j] : 0.0f), 0.0f, 1.0f);
        if (w <= 0.0f)
        {
            out[j] = base[j];
            continue;
        }
        // The turn from the reference to the additive pose, in the joint's own frame, as far as the weight says.
        const Quaternion turn = Mul(Conjugate(reference[j].rotation), additive[j].rotation);
        const auto ratio = [](float to, float from) { return std::abs(from) > 1e-12f ? to / from : 1.0f; };
        const float3 stretch(ratio(additive[j].scale.x, reference[j].scale.x),
                             ratio(additive[j].scale.y, reference[j].scale.y),
                             ratio(additive[j].scale.z, reference[j].scale.z));
        JointPose sum;
        sum.translation = base[j].translation + (additive[j].translation - reference[j].translation) * w;
        sum.rotation = Normalize(Mul(base[j].rotation, Slerp({}, turn, w)));
        sum.scale = base[j].scale * (float3(1.0f) + (stretch - float3(1.0f)) * w);
        out[j] = sum;
    }
}

std::vector<float> MakeJointMask(const Skeleton& skeleton, u32 joint, float inside, float outside)
{
    std::vector<float> mask(skeleton.JointCount(), outside);
    for (u32 j = 0; j < skeleton.JointCount(); ++j)
    {
        if (j == joint || IsBelow(skeleton, j, joint))
        {
            mask[j] = inside;
        }
    }
    return mask;
}

void ModelTransforms(const Skeleton& skeleton, std::span<const JointPose> pose, std::span<gpu::JointMatrix> model)
{
    AIR_CHECK(pose.size() >= skeleton.JointCount() && model.size() >= skeleton.JointCount(),
              "ModelTransforms: skeleton '{}' has {} joints", skeleton.name, skeleton.JointCount());
    UpdateModel(skeleton, pose, model, 0);
}

void SkinningMatrices(const Skin& skin, std::span<const gpu::JointMatrix> model, std::span<gpu::JointMatrix> palette)
{
    AIR_CHECK(palette.size() >= skin.joints.size(), "SkinningMatrices: a palette of {} entries for a skin of {}",
              palette.size(), skin.joints.size());
    for (size_t k = 0; k < skin.joints.size(); ++k)
    {
        palette[k] = Mul(model[skin.joints[k]], skin.inverseBind[k]);
    }
}

void SkinVertices(std::span<const gpu::Vertex> rest, std::span<const gpu::SkinVertex> influences,
                  std::span<const gpu::JointMatrix> palette, std::span<gpu::Vertex> out)
{
    AIR_CHECK(influences.size() == rest.size() && out.size() == rest.size(),
              "SkinVertices: {} vertices, {} influences, {} outputs", rest.size(), influences.size(), out.size());
    for (size_t i = 0; i < rest.size(); ++i)
    {
        const gpu::SkinVertex& skin = influences[i];
        const gpu::JointMatrix m =
            gpu::SkinBlend(palette[gpu::SkinJoint(skin, 0)], palette[gpu::SkinJoint(skin, 1)],
                           palette[gpu::SkinJoint(skin, 2)], palette[gpu::SkinJoint(skin, 3)], gpu::SkinWeights(skin));
        out[i] = rest[i];
        out[i].position = gpu::SkinPoint(m, rest[i].position);
        out[i].normal = gpu::SkinNormal(m, rest[i].normal);
    }
}

GroundFrame Mul(const GroundFrame& a, const GroundFrame& b)
{
    return {a.translation + Rotate(a.rotation, b.translation), Normalize(Mul(a.rotation, b.rotation))};
}

GroundFrame Inverse(const GroundFrame& f)
{
    const Quaternion back = Conjugate(f.rotation);
    return {float3(0.0f) - Rotate(back, f.translation), back};
}

gpu::JointMatrix ToMatrix(const GroundFrame& f)
{
    return ToMatrix(JointPose{f.translation, f.rotation, {1.0f, 1.0f, 1.0f}});
}

GroundFrame ExtractRootMotion(const Skeleton& skeleton, std::span<JointPose> pose)
{
    if (skeleton.hips == kNoJoint)
    {
        return {};
    }
    const gpu::JointMatrix now = HipsModel(skeleton, pose);
    const gpu::JointMatrix rest = HipsModel(skeleton, skeleton.rest);
    GroundFrame frame;
    frame.translation = {now.row0.w, 0.0f, now.row2.w};
    // The hips' turn from their rest, and of that the part about +y (its twist: the heading).
    const Quaternion turn = Mul(RotationOf(now), Conjugate(RotationOf(rest)));
    const float sign = turn.w < 0.0f ? -1.0f : 1.0f;
    frame.rotation = Normalize({0.0f, turn.y * sign, 0.0f, turn.w * sign});
    const Quaternion back = Conjugate(frame.rotation);
    for (u32 j = 0; j < skeleton.JointCount(); ++j)
    {
        if (skeleton.parents[j] == kNoJoint)
        {
            pose[j].translation = Rotate(back, pose[j].translation - frame.translation);
            pose[j].rotation = Normalize(Mul(back, pose[j].rotation));
        }
    }
    return frame;
}

GroundFrame RootMotion(const Clip& clip, const Skeleton& skeleton, double from, double to, bool loop,
                       std::span<JointPose> scratch, const SkeletonBinding* binding)
{
    const auto frameAt = [&](double seconds)
    {
        SampleClip(clip, skeleton, float(seconds), scratch, binding);
        return ExtractRootMotion(skeleton, scratch);
    };
    const double duration = double(clip.duration);
    if (skeleton.hips == kNoJoint || !(to > from))
    {
        return {};
    }
    if (!loop || !(duration > 0.0))
    {
        return Mul(Inverse(frameAt(std::clamp(from, 0.0, duration))), frameAt(std::clamp(to, 0.0, duration)));
    }
    const double firstCycle = std::floor(from / duration);
    const double lastCycle = std::floor(to / duration);
    const GroundFrame start = frameAt(from - firstCycle * duration);
    const GroundFrame end = frameAt(to - lastCycle * duration);
    if (firstCycle == lastCycle)
    {
        return Mul(Inverse(start), end);
    }
    // To the end of the cycle it starts in, the whole cycles between, and into the cycle it ends in.
    const GroundFrame clipStart = frameAt(0.0);
    const GroundFrame clipEnd = frameAt(duration);
    const GroundFrame cycle = Mul(Inverse(clipStart), clipEnd);
    GroundFrame motion = Mul(Inverse(start), clipEnd);
    motion = Mul(motion, Power(cycle, u64(lastCycle - firstCycle - 1.0)));
    return Mul(motion, Mul(Inverse(clipStart), end));
}

void RotateJoint(const Skeleton& skeleton, std::span<JointPose> pose, std::span<gpu::JointMatrix> model, u32 joint,
                 Quaternion rotation)
{
    if (joint >= skeleton.JointCount())
    {
        return;
    }
    // model = parent x local: the turn in the figure's space, seen from the parent's.
    const u32 parent = skeleton.parents[joint];
    const Quaternion frame = parent != kNoJoint ? RotationOf(model[parent]) : Quaternion{};
    pose[joint].rotation = Normalize(Mul(Conjugate(frame), Mul(rotation, Mul(frame, pose[joint].rotation))));
    UpdateModel(skeleton, pose, model, joint);
}

bool SolveTwoBoneIk(const Skeleton& skeleton, std::span<JointPose> pose, std::span<gpu::JointMatrix> model,
                    const TwoBoneIk& ik)
{
    const u32 joints = skeleton.JointCount();
    if (ik.upper >= joints || ik.middle >= joints || ik.end >= joints || !IsBelow(skeleton, ik.middle, ik.upper) ||
        !IsBelow(skeleton, ik.end, ik.middle))
    {
        return false;
    }
    const float weight = std::clamp(ik.weight, 0.0f, 1.0f);
    if (weight <= 0.0f)
    {
        return true;
    }
    const float3 a = Translation(model[ik.upper]);
    const float3 b = Translation(model[ik.middle]);
    const float3 c = Translation(model[ik.end]);
    const float upperLength = hlsl::length(b - a);
    const float lowerLength = hlsl::length(c - b);
    if (upperLength < 1e-6f || lowerLength < 1e-6f)
    {
        return false;
    }
    const Quaternion endRotation = RotationOf(model[ik.end]);
    const float3 target = c + (ik.target - c) * weight;
    const float3 reachVector = target - a;
    const float reach = hlsl::length(reachVector);
    if (reach < 1e-6f)
    {
        return true; // (at the upper joint itself: no direction to bend along)
    }
    const float3 direction = reachVector * (1.0f / reach);
    // Never quite straight nor quite folded: the bend's plane stays defined from frame to frame.
    const float margin = std::min(1e-4f * (upperLength + lowerLength), 0.5f * std::min(upperLength, lowerLength));
    const float distance =
        std::clamp(reach, std::abs(upperLength - lowerLength) + margin, upperLength + lowerLength - margin);
    // Across the limb, the way the middle joint leans: towards the pole, else as it leans now.
    const auto across = [&](float3 towards)
    {
        const float3 lean = towards - direction * dot(towards, direction);
        return dot(lean, lean) > 1e-10f * upperLength * upperLength ? hlsl::normalize(lean) : float3(0.0f);
    };
    float3 bend = ik.usePole ? across(ik.pole - a) : float3(0.0f);
    if (dot(bend, bend) == 0.0f)
    {
        bend = across(b - a);
    }
    for (u32 axis = 0; axis < 3 && dot(bend, bend) == 0.0f; ++axis)
    {
        bend = across(Column(model[ik.middle], axis) * upperLength); // (a straight limb: a side its middle joint has)
    }
    if (dot(bend, bend) == 0.0f)
    {
        return false;
    }
    const float cosine = std::clamp((upperLength * upperLength + distance * distance - lowerLength * lowerLength) /
                                        (2.0f * upperLength * distance),
                                    -1.0f, 1.0f);
    const float sine = std::sqrt(std::max(0.0f, 1.0f - cosine * cosine));
    const float3 middle = a + (direction * cosine + bend * sine) * upperLength;
    const float3 end = a + direction * distance;
    RotateJoint(skeleton, pose, model, ik.upper, RotationBetween(b - a, middle - a));
    const float3 middleNow = Translation(model[ik.middle]);
    RotateJoint(skeleton, pose, model, ik.middle,
                RotationBetween(Translation(model[ik.end]) - middleNow, end - middleNow));
    // The end joint as it was turned before (a foot stays flat while its leg bends).
    RotateJoint(skeleton, pose, model, ik.end, Mul(endRotation, Conjugate(RotationOf(model[ik.end]))));
    return true;
}

void SolveLookAt(const Skeleton& skeleton, std::span<JointPose> pose, std::span<gpu::JointMatrix> model,
                 const LookAtTarget& lookAt)
{
    const u32 count = std::min(lookAt.jointCount, LookAtTarget::kMaxJoints);
    const float weight = std::clamp(lookAt.weight, 0.0f, 1.0f);
    if (count == 0 || weight <= 0.0f)
    {
        return;
    }
    for (u32 i = 0; i < count; ++i)
    {
        if (lookAt.joints[i] >= skeleton.JointCount())
        {
            return;
        }
    }
    const u32 head = lookAt.joints[count - 1];
    const auto gaze = [&] { return SafeNormalize(Linear(model[head], lookAt.forward), {0.0f, 0.0f, 1.0f}); };
    const float3 first = gaze(); // where the pose looked
    double sine = 0.0;
    double cosine = 1.0;
    detail::PortableSinCos(double(std::clamp(lookAt.maxRadians, 0.0f, 3.1415927f)) * 0.5, sine, cosine);
    for (u32 i = 0; i < count; ++i)
    {
        const float3 towards = lookAt.target - Translation(model[head]);
        if (dot(towards, towards) < 1e-12f)
        {
            return;
        }
        // The whole turn from where the pose looked, no further than the limit, as far as the weight says.
        Quaternion whole = RotationBetween(first, towards);
        if (whole.w < float(cosine))
        {
            const float3 axis = SafeNormalize(float3(whole.x, whole.y, whole.z), {0.0f, 1.0f, 0.0f});
            whole = {axis.x * float(sine), axis.y * float(sine), axis.z * float(sine), float(cosine)};
        }
        const float3 goal = Rotate(Slerp({}, whole, weight), first);
        const float share = i + 1 == count ? 1.0f : std::clamp(lookAt.shares[i], 0.0f, 1.0f);
        RotateJoint(skeleton, pose, model, lookAt.joints[i], Slerp({}, RotationBetween(gaze(), goal), share));
    }
}

std::vector<float> JointReach(std::span<const gpu::Vertex> vertices, std::span<const gpu::SkinVertex> influences,
                              const Skin& skin)
{
    std::vector<float> reach(skin.joints.size(), 0.0f);
    for (size_t i = 0; i < vertices.size() && i < influences.size(); ++i)
    {
        const float4 weights = gpu::SkinWeights(influences[i]);
        const float w[4] = {weights.x, weights.y, weights.z, weights.w};
        for (u32 k = 0; k < 4; ++k)
        {
            const u32 entry = gpu::SkinJoint(influences[i], k);
            if (w[k] > 0.0f && entry < reach.size())
            {
                // Zero means unused. A vertex exactly on a joint must still contribute that joint's centre.
                reach[entry] = std::max(
                    {reach[entry], 1e-7f, hlsl::length(TransformPoint(skin.inverseBind[entry], vertices[i].position))});
            }
        }
    }
    return reach;
}

float4 PosedBounds(const Skin& skin, std::span<const float> reach, std::span<const gpu::JointMatrix> model)
{
    // A vertex is a blend of the points its joints carry, each within the joint's reach of the joint (times the
    // most the joint's transform stretches: Gershgorin's bound of its largest singular value, exact without
    // shear): the sphere around those balls holds them all.
    const auto ball = [&](size_t k, float3& centre, float& radius)
    {
        const gpu::JointMatrix& m = model[skin.joints[k]];
        const float3 c0 = Column(m, 0);
        const float3 c1 = Column(m, 1);
        const float3 c2 = Column(m, 2);
        const float d01 = std::abs(dot(c0, c1));
        const float d02 = std::abs(dot(c0, c2));
        const float d12 = std::abs(dot(c1, c2));
        const float stretch =
            std::sqrt(std::max({dot(c0, c0) + d01 + d02, dot(c1, c1) + d01 + d12, dot(c2, c2) + d02 + d12}));
        centre = Translation(m);
        radius = reach[k] * stretch;
    };
    const size_t entries = std::min(skin.joints.size(), reach.size());
    float3 low(1e30f);
    float3 high(-1e30f);
    bool any = false;
    for (size_t k = 0; k < entries; ++k)
    {
        if (reach[k] > 0.0f)
        {
            float3 centre;
            float radius = 0.0f;
            ball(k, centre, radius);
            low = hlsl::min(low, centre - radius);
            high = hlsl::max(high, centre + radius);
            any = true;
        }
    }
    if (!any)
    {
        return {};
    }
    const float3 middle = (low + high) * 0.5f;
    float bound = 0.0f;
    for (size_t k = 0; k < entries; ++k)
    {
        if (reach[k] > 0.0f)
        {
            float3 centre;
            float radius = 0.0f;
            ball(k, centre, radius);
            bound = std::max(bound, hlsl::length(centre - middle) + radius);
        }
    }
    return {middle.x, middle.y, middle.z, bound};
}

u32 Figure::InstanceCount() const
{
    u32 count = 0;
    for (const FigureLevel& level : levels)
    {
        count += level.instanceCount;
    }
    return count;
}

std::string ValidateAnimation(const SceneDesc& scene)
{
    const auto finite = [](float3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); };
    for (const Skeleton& sk : scene.skeletons)
    {
        const u32 count = sk.JointCount();
        if (!count || sk.rest.size() != count || sk.jointNames.size() != count ||
            (sk.hips != kNoJoint && sk.hips >= count))
        {
            return std::format("skeleton '{}': invalid joint arrays or hips", sk.name);
        }
        for (u32 j = 0; j < count; ++j)
        {
            const JointPose& rest = sk.rest[j];
            if ((sk.parents[j] != kNoJoint && sk.parents[j] >= j) || !finite(rest.translation) || !finite(rest.scale) ||
                !(std::abs(Dot(rest.rotation, rest.rotation) - 1.0f) < 0.001f))
            {
                return std::format("skeleton '{}': invalid parent or rest pose at joint {}", sk.name, j);
            }
        }
    }
    for (const Skin& skin : scene.skins)
    {
        if (skin.skeleton >= scene.skeletons.size() || skin.joints.empty() ||
            skin.joints.size() > gpu::kMaxSkinJoints || skin.joints.size() != skin.inverseBind.size())
        {
            return "skin needs a skeleton and a matching palette of inverse bind matrices";
        }
        for (size_t j = 0; j < skin.joints.size(); ++j)
        {
            const auto& m = skin.inverseBind[j];
            if (skin.joints[j] >= scene.skeletons[skin.skeleton].JointCount() || !finite(Translation(m)) ||
                !finite(Column(m, 0)) || !finite(Column(m, 1)) || !finite(Column(m, 2)))
            {
                return "skin has an invalid joint or inverse bind matrix";
            }
        }
    }
    for (const Mesh& mesh : scene.meshes)
    {
        if (mesh.skin == kNoSkin && mesh.influences.empty())
        {
            continue;
        }
        if (mesh.skin >= scene.skins.size() || mesh.influences.size() != mesh.vertices.size())
        {
            return std::format("mesh '{}': missing skin or vertex influences", mesh.name);
        }
        for (const auto& v : mesh.influences)
        {
            if ((v.weights01 & 65535u) + (v.weights01 >> 16) + (v.weights23 & 65535u) + (v.weights23 >> 16) !=
                gpu::kSkinWeightOne)
            {
                return std::format("mesh '{}': weights must sum to 65535", mesh.name);
            }
            for (u32 k = 0; k < 4; ++k)
            {
                if (gpu::SkinJoint(v, k) >= scene.skins[mesh.skin].joints.size())
                {
                    return std::format("mesh '{}': joint outside skin palette", mesh.name);
                }
            }
        }
    }
    for (const Clip& clip : scene.clips)
    {
        if (clip.skeleton >= scene.skeletons.size() || !std::isfinite(clip.duration) || clip.duration < 0 ||
            !std::ranges::all_of(clip.values, [](float v) { return std::isfinite(v); }))
        {
            return std::format("clip '{}': invalid skeleton, duration or values", clip.name);
        }
        for (const Clip::TimeArray& keys : clip.timeArrays)
        {
            if (!keys.count || u64(keys.first) + keys.count > clip.times.size())
            {
                return std::format("clip '{}': missing timestamps", clip.name);
            }
            float previous = -1;
            for (u32 k = 0; k < keys.count; ++k)
            {
                const float t = clip.times[keys.first + k];
                if (!(t >= 0 && t > previous && t <= clip.duration))
                {
                    return std::format("clip '{}': timestamps must increase within duration", clip.name);
                }
                previous = t;
            }
        }
        for (const ClipTrack& track : clip.tracks)
        {
            const u64 width = track.property == ClipProperty::Rotation ? 4 : 3;
            const u64 stride = track.interpolation == ClipInterpolation::Cubic ? 3 * width : width;
            if (track.joint >= scene.skeletons[clip.skeleton].JointCount() ||
                track.timeArray >= clip.timeArrays.size() ||
                track.firstValue + stride * clip.timeArrays[track.timeArray].count > clip.values.size())
            {
                return std::format("clip '{}': invalid track", clip.name);
            }
        }
    }
    if (scene.figures.empty() && scene.skins.empty())
    {
        return {};
    }
    std::vector<bool> assigned(scene.instances.size());
    for (const Figure& f : scene.figures)
    {
        if (f.skeleton >= scene.skeletons.size() || (f.clip != kNoClip && f.clip >= scene.clips.size()) ||
            f.levels.empty() || f.levels.back().coverage != 0 || !std::isfinite(f.time) || !std::isfinite(f.speed))
        {
            return std::format("figure '{}': invalid skeleton, playback or levels", f.name);
        }
        u32 next = f.FirstInstance();
        float previous = 1e30f;
        for (const FigureLevel& level : f.levels)
        {
            if (!level.instanceCount || level.firstInstance != next ||
                u64(next) + level.instanceCount > scene.instances.size() ||
                !(level.coverage >= 0 && level.coverage < previous))
            {
                return std::format("figure '{}': invalid level range or coverage", f.name);
            }
            previous = level.coverage;
            for (u32 i = 0; i < level.instanceCount; ++i, ++next)
            {
                const u32 skin = scene.meshes[scene.instances[next].mesh].skin;
                if (!scene.IsMover(next) || assigned[next] || skin == kNoSkin ||
                    scene.skins[skin].skeleton != f.skeleton)
                {
                    return std::format("figure '{}': parts must be unique movers bound to its skeleton", f.name);
                }
                assigned[next] = true;
            }
        }
        for (const FigureAttachment& a : f.attachments)
        {
            if (a.joint >= scene.skeletons[f.skeleton].JointCount() || !scene.IsMover(a.instance) ||
                assigned[a.instance] || scene.meshes[scene.instances[a.instance].mesh].skin != kNoSkin)
            {
                return std::format("figure '{}': invalid socket joint or rigid mover", f.name);
            }
            assigned[a.instance] = true;
        }
    }
    for (size_t i = 0; i < scene.instances.size(); ++i)
    {
        if (scene.meshes[scene.instances[i].mesh].skin != kNoSkin && !assigned[i])
        {
            return "skinned instance without a figure";
        }
    }
    return {};
}

u32 FindClip(const SceneDesc& scene, std::string_view name, u32 skeleton)
{
    for (u32 i = 0; i < scene.clips.size(); ++i)
    {
        if (scene.clips[i].name == name && (skeleton == kNoJoint || scene.clips[i].skeleton == skeleton))
        {
            return i;
        }
    }
    return kNoClip;
}

FigurePose::FigurePose(const SceneDesc& scene, u32 skeleton)
    : mSkeleton(skeleton), mLocal(scene.skeletons[skeleton].rest), mSample(mLocal.size()), mReference(mLocal.size()),
      mModel(mLocal.size()), mBindings(scene.skeletons.size())
{
    for (const Skin& skin : scene.skins)
    {
        if (skin.skeleton == skeleton && skin.joints.size() > mPalette.size())
        {
            mPalette.resize(skin.joints.size());
        }
    }
    for (const Clip& clip : scene.clips)
    {
        if (clip.skeleton != skeleton && mBindings[clip.skeleton].joints.empty())
        {
            mBindings[clip.skeleton] = BindSkeleton(scene.skeletons[clip.skeleton], scene.skeletons[skeleton]);
        }
    }
    ModelTransforms(scene.skeletons[skeleton], mLocal, mModel);
}

void FigurePose::Evaluate(const SceneDesc& scene, const Figure& f, std::span<const FigureLayer> layers,
                          std::span<const TwoBoneIk> ik, const LookAtTarget* lookAt)
{
    AIR_CHECK(f.skeleton == mSkeleton && layers.size() <= kMaxFigureLayers && ik.size() <= kMaxFigureIk,
              "figure '{}': wrong skeleton or too many layers or solvers", f.name);
    const Skeleton& sk = scene.skeletons[mSkeleton];
    mTransform = ToMatrix(scene.instances[f.FirstInstance()].transform);
    const auto binding = [&](const Clip& clip)
    { return clip.skeleton == mSkeleton ? nullptr : &mBindings[clip.skeleton]; };
    const auto sample = [&](u32 index, float time, std::span<JointPose> out)
    {
        if (index == kNoClip)
        {
            std::copy(sk.rest.begin(), sk.rest.end(), out.begin());
            return;
        }
        AIR_CHECK(index < scene.clips.size(), "figure '{}': missing clip {}", f.name, index);
        const Clip& clip = scene.clips[index];
        SampleClip(clip, sk, time, out, binding(clip));
    };
    if (layers.empty())
    {
        float time = f.time;
        if (f.clip != kNoClip)
        {
            const Clip& clip = scene.clips[f.clip];
            if (f.loop && clip.duration > 0)
            {
                time = std::fmod(time, clip.duration);
                time += time < 0 ? clip.duration : 0;
            }
            if (f.rootMotion)
            {
                const GroundFrame delta = RootMotion(clip, sk, std::min(f.time, 0.0f), std::max(f.time, 0.0f), f.loop,
                                                     mSample, binding(clip));
                // Delta is expressed in the hips' initial frame. Restore that frame, including its yaw,
                // so extracting a turning walk leaves its world-space trajectory unchanged.
                sample(f.clip, 0, mSample);
                const GroundFrame initial = ExtractRootMotion(sk, mSample);
                mTransform = Mul(mTransform, ToMatrix(Mul(initial, f.time < 0 ? Inverse(delta) : delta)));
            }
        }
        sample(f.clip, time, mLocal);
    }
    else
    {
        sample(layers.front().clip, layers.front().time, mLocal);
        for (const FigureLayer& layer : layers.subspan(1))
        {
            sample(layer.clip, layer.time, mSample);
            if (layer.additive)
            {
                sample(layer.clip, 0, mReference);
                AddPose(mLocal, mLocal, mSample, mReference, layer.weight, layer.mask);
            }
            else
            {
                BlendPoses(mLocal, mLocal, mSample, layer.weight, layer.mask);
            }
        }
    }
    if (f.rootMotion && (f.clip != kNoClip || !layers.empty()))
    {
        ExtractRootMotion(sk, mLocal);
    }
    ModelTransforms(sk, mLocal, mModel);
    for (const auto& solver : ik)
    {
        SolveTwoBoneIk(sk, mLocal, mModel, solver);
    }
    if (lookAt)
    {
        SolveLookAt(sk, mLocal, mModel, *lookAt);
    }
}

void FigurePose::SkinPart(const SceneDesc& scene, const Mesh& mesh, std::span<gpu::Vertex> vertices)
{
    AIR_CHECK(mesh.skin < scene.skins.size() && scene.skins[mesh.skin].skeleton == mSkeleton,
              "mesh '{}': incompatible skin", mesh.name);
    SkinningMatrices(scene.skins[mesh.skin], mModel, mPalette);
    SkinVertices(mesh.vertices, mesh.influences, mPalette, vertices);
}

void PoseFigures(SceneDesc& scene)
{
    if (scene.figures.empty())
    {
        return;
    }
    std::vector<bool> remove(scene.instances.size());
    std::vector<Mesh> posed(scene.meshes.size());
    for (const Figure& f : scene.figures)
    {
        FigurePose pose(scene, f.skeleton);
        pose.Evaluate(scene, f);
        const u32 first = f.FirstInstance();
        for (u32 j = 0; j < f.InstanceCount(); ++j)
        {
            if (j >= f.levels.front().instanceCount)
            {
                remove[first + j] = true;
                continue;
            }
            Instance& instance = scene.instances[first + j];
            FromMatrix(pose.Transform(), instance.transform);
            const Mesh& rest = scene.meshes[instance.mesh];
            Mesh part;
            part.name = rest.name;
            part.indices = rest.indices;
            part.vertices.resize(rest.vertices.size());
            pose.SkinPart(scene, rest, part.vertices);
            if (!posed[instance.mesh].vertices.empty())
            {
                instance.mesh = u32(scene.meshes.size());
                scene.meshes.push_back(std::move(part));
            }
            else
            {
                posed[instance.mesh] = std::move(part);
            }
        }
        for (const auto& a : f.attachments)
        {
            FromMatrix(Mul(pose.JointTransform(a.joint), ToMatrix(a.transform)), scene.instances[a.instance].transform);
        }
    }
    for (size_t i = 0; i < posed.size(); ++i)
    {
        if (!posed[i].vertices.empty())
        {
            scene.meshes[i] = std::move(posed[i]);
        }
        scene.meshes[i].skin = kNoSkin;
        scene.meshes[i].influences.clear();
    }
    const auto removedBefore = [&](u32 index) { return u32(std::count(remove.begin(), remove.begin() + index, true)); };
    scene.dynamics.firstBall -= removedBefore(scene.dynamics.firstBall);
    scene.firstBody -= removedBefore(scene.firstBody);
    for (ParticleEmitter& e : scene.particles.emitters)
    {
        e.firstInstance -= removedBefore(e.firstInstance);
    }
    scene.moverCount -= removedBefore(u32(remove.size()));
    size_t out = 0;
    for (size_t i = 0; i < remove.size(); ++i)
    {
        if (!remove[i])
        {
            if (out != i)
            {
                scene.instances[out] = std::move(scene.instances[i]);
            }
            ++out;
        }
    }
    scene.instances.resize(out);
    scene.figures.clear();
    scene.skeletons.clear();
    scene.skins.clear();
    scene.clips.clear();
}

} // namespace air::renderer
