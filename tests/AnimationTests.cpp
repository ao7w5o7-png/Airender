// The animation runtime (Animation.h, docs/architecture.md §8.40) on the CPU: keys, blends, skinning, root motion,
// one clip on skeletons of other proportions, the solvers. The frame graph runs on the Null device.

#include "TestHelpers.h"

#include "air/renderer/Animation.h"
#include "air/renderer/SceneFiles.h"
#include "air/renderer/shader/Skinning.hlsli"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>

namespace
{
using namespace air;
using renderer::float3;
using renderer::JointPose;
using renderer::kNoJoint;
using renderer::Quaternion;

constexpr float kPi = 3.14159265f;

float Length(float3 v)
{
    return hlsl::length(v);
}

// The angle between two rotations, radians.
float AngleBetween(Quaternion a, Quaternion b)
{
    const Quaternion d = renderer::Mul(renderer::Conjugate(a), b);
    return 2.0f * std::atan2(std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z), std::abs(d.w));
}

// A track of `count` keys of one property.
void AddTrack(renderer::Clip& clip, u32 joint, renderer::ClipProperty property, renderer::ClipInterpolation mode,
              std::initializer_list<float> times, std::initializer_list<float> values)
{
    renderer::ClipTrack track;
    track.joint = joint;
    track.property = property;
    track.interpolation = mode;
    track.timeArray = u32(clip.timeArrays.size());
    track.firstValue = u32(clip.values.size());
    clip.timeArrays.push_back({u32(clip.times.size()), u32(times.size())});
    clip.times.insert(clip.times.end(), times);
    clip.values.insert(clip.values.end(), values);
    clip.duration = std::max(clip.duration, *(times.end() - 1));
    clip.tracks.push_back(track);
}

// A leg on a pelvis: root -> hips -> thigh -> shin -> foot, bones along -y, the knee able to bend forwards (+z).
struct Leg
{
    renderer::Skeleton skeleton;
    u32 hips = 1, thigh = 2, shin = 3, foot = 4;
};

Leg MakeLeg(float hipHeight, float thighLength, float shinLength)
{
    Leg leg;
    leg.skeleton.name = "leg";
    leg.skeleton.jointNames = {"Root", "Hips", "Thigh", "Shin", "Foot"};
    leg.skeleton.parents = {kNoJoint, 0, 1, 2, 3};
    leg.skeleton.rest.resize(5);
    leg.skeleton.rest[1].translation = {0.0f, hipHeight, 0.0f};
    leg.skeleton.rest[2].translation = {0.1f, 0.0f, 0.0f};
    leg.skeleton.rest[3].translation = {0.0f, -thighLength, 0.0f};
    leg.skeleton.rest[4].translation = {0.0f, -shinLength, 0.0f};
    leg.skeleton.hips = 1;
    return leg;
}

// A walk of the leg, authored with the solver: the foot planted on the ground while the hips pass over it, then
// swung forwards; the hips travel `stride` metres a cycle at a constant height. Keys every 1/60 s.
renderer::Clip MakeWalk(const Leg& leg, float stride, float seconds)
{
    const renderer::Skeleton& skeleton = leg.skeleton;
    renderer::Clip clip;
    clip.name = "walk";
    const u32 keys = u32(seconds * 60.0f) + 1;
    clip.timeArrays.push_back({0, keys});
    std::vector<float> hips, thigh, shin;
    std::vector<JointPose> pose(skeleton.JointCount());
    std::vector<gpu::JointMatrix> model(skeleton.JointCount());
    const float height = skeleton.rest[1].translation.y * 0.94f; // (knees a little bent)
    for (u32 k = 0; k < keys; ++k)
    {
        const float phase = float(k) / float(keys - 1);
        clip.times.push_back(phase * seconds);
        const float forward = stride * phase;
        pose = skeleton.rest;
        pose[1].translation = {0.0f, height, forward};
        renderer::ModelTransforms(skeleton, pose, model);
        // Planted for the first half (where it was put down: a quarter stride ahead of the hips' start), then
        // carried to where it will be put down next, lifted on the way.
        float3 target(0.1f, 0.0f, 0.25f * stride);
        if (phase > 0.5f)
        {
            const float swing = (phase - 0.5f) * 2.0f;
            target.z += stride * swing;
            target.y = 0.08f * 4.0f * swing * (1.0f - swing);
        }
        const renderer::TwoBoneIk ik{.upper = leg.thigh,
                                     .middle = leg.shin,
                                     .end = leg.foot,
                                     .target = target,
                                     .pole = {0.1f, height * 0.5f, forward + 1.0f},
                                     .usePole = true};
        EXPECT(renderer::SolveTwoBoneIk(skeleton, pose, model, ik));
        hips.insert(hips.end(), {pose[1].translation.x, pose[1].translation.y, pose[1].translation.z});
        thigh.insert(thigh.end(), {pose[2].rotation.x, pose[2].rotation.y, pose[2].rotation.z, pose[2].rotation.w});
        shin.insert(shin.end(), {pose[3].rotation.x, pose[3].rotation.y, pose[3].rotation.z, pose[3].rotation.w});
    }
    clip.duration = seconds;
    const auto track = [&](u32 joint, renderer::ClipProperty property, const std::vector<float>& values)
    {
        clip.tracks.push_back({.joint = joint,
                               .property = property,
                               .interpolation = renderer::ClipInterpolation::Linear,
                               .timeArray = 0,
                               .firstValue = u32(clip.values.size())});
        clip.values.insert(clip.values.end(), values.begin(), values.end());
    };
    track(leg.hips, renderer::ClipProperty::Translation, hips);
    track(leg.thigh, renderer::ClipProperty::Rotation, thigh);
    track(leg.shin, renderer::ClipProperty::Rotation, shin);
    return clip;
}

// How far the planted foot moves over the ground during its stance (the first half of each cycle), over
// `cycles` cycles of the clip on a skeleton: the largest distance from where it was put down in that stance.
float FootSlide(const renderer::Clip& clip, const Leg& leg, const renderer::SkeletonBinding* binding, u32 cycles)
{
    const renderer::Skeleton& skeleton = leg.skeleton;
    std::vector<JointPose> pose(skeleton.JointCount());
    std::vector<JointPose> scratch(skeleton.JointCount());
    std::vector<gpu::JointMatrix> model(skeleton.JointCount());
    float slide = 0.0f;
    for (u32 cycle = 0; cycle < cycles; ++cycle)
    {
        float3 planted;
        for (u32 step = 0; step <= 30; ++step)
        {
            const double time = (double(cycle) + double(step) / 60.0) * double(clip.duration);
            // Where the figure is (root motion since the clip started) and its pose there.
            const renderer::GroundFrame figure =
                renderer::RootMotion(clip, skeleton, 0.0, time, true, scratch, binding);
            renderer::SampleClip(clip, skeleton, float(time - double(cycle) * double(clip.duration)), pose, binding);
            const renderer::GroundFrame start = [&]
            {
                std::vector<JointPose> first(skeleton.JointCount());
                renderer::SampleClip(clip, skeleton, 0.0f, first, binding);
                return renderer::ExtractRootMotion(skeleton, first);
            }();
            renderer::ExtractRootMotion(skeleton, pose);
            renderer::ModelTransforms(skeleton, pose, model);
            const float3 foot = renderer::TransformPoint(renderer::ToMatrix(renderer::Mul(start, figure)),
                                                         renderer::Translation(model[leg.foot]));
            if (step == 0)
            {
                planted = foot;
            }
            slide = std::max(slide, Length(foot - planted));
        }
    }
    return slide;
}

} // namespace

TEST(Animation_SlerpFollowsTheArcWithoutTrigonometry)
{
    // Against the textbook formula, over arcs up to half a turn: within a hundredth of a degree.
    float worst = 0.0f;
    for (u32 i = 1; i <= 36; ++i)
    {
        // At exactly pi the two arcs are equally short. Test the tie separately, without choosing a sign.
        const float angle = (kPi - 1e-4f) * float(i) / 36.0f;
        const Quaternion a = renderer::AxisAngle({0.3f, 1.0f, -0.2f}, 0.4f);
        const Quaternion b = renderer::Mul(a, renderer::AxisAngle({1.0f, 0.2f, 0.5f}, angle));
        for (u32 s = 0; s <= 20; ++s)
        {
            const float t = float(s) / 20.0f;
            const Quaternion exact = renderer::Mul(a, renderer::AxisAngle({1.0f, 0.2f, 0.5f}, angle * t));
            worst = std::max(worst, AngleBetween(renderer::Slerp(a, b, t), exact));
        }
    }
    EXPECT(worst < 0.01f * kPi / 180.0f);
    const Quaternion half = renderer::Slerp({}, {1, 0, 0, 0}, 0.5f);
    EXPECT(std::abs(AngleBetween({}, half) - kPi * 0.5f) < 1e-5f);
    // The ends are the keys themselves, and the shorter way round is taken.
    const Quaternion a = renderer::AxisAngle({0.0f, 1.0f, 0.0f}, 0.2f);
    const Quaternion b = renderer::AxisAngle({0.0f, 1.0f, 0.0f}, 0.6f);
    EXPECT(AngleBetween(renderer::Slerp(a, b, 0.0f), a) < 1e-3f &&
           AngleBetween(renderer::Slerp(a, b, 1.0f), b) < 1e-3f);
    const Quaternion flipped{-b.x, -b.y, -b.z, -b.w};
    EXPECT(AngleBetween(renderer::Slerp(a, flipped, 0.5f), renderer::AxisAngle({0.0f, 1.0f, 0.0f}, 0.4f)) < 1e-3f);
    // AxisAngle and RotationBetween turn as they say.
    const float3 turned = renderer::Rotate(renderer::AxisAngle({0.0f, 1.0f, 0.0f}, kPi * 0.5f), {0.0f, 0.0f, 1.0f});
    EXPECT(Length(turned - float3(1.0f, 0.0f, 0.0f)) < 1e-6f);
    const float3 from(0.2f, -1.0f, 0.4f);
    const float3 to(-0.7f, 0.1f, 0.3f);
    EXPECT(Length(renderer::Rotate(renderer::RotationBetween(from, to), hlsl::normalize(from)) - hlsl::normalize(to)) <
           1e-6f);
    EXPECT(Length(renderer::Rotate(renderer::RotationBetween(from, float3(0.0f) - from), from) + from) < 1e-5f);
}

TEST(Animation_MatricesAndPosesAgree)
{
    const JointPose pose{{0.3f, -1.2f, 2.0f}, renderer::AxisAngle({0.4f, -0.3f, 1.0f}, 2.1f), {1.5f, 0.7f, 2.0f}};
    const gpu::JointMatrix m = renderer::ToMatrix(pose);
    const JointPose back = renderer::ToPose(m);
    EXPECT(Length(back.translation - pose.translation) < 1e-6f && Length(back.scale - pose.scale) < 1e-5f);
    EXPECT(AngleBetween(back.rotation, pose.rotation) < 1e-3f);
    const float3 p(0.4f, 0.9f, -0.6f);
    const float3 moved = renderer::TransformPoint(m, p);
    EXPECT(Length(moved - (renderer::Rotate(pose.rotation, p * pose.scale) + pose.translation)) < 1e-5f);
    EXPECT(Length(renderer::TransformPoint(renderer::Inverse(m), moved) - p) < 1e-5f);
    const gpu::JointMatrix other =
        renderer::ToMatrix(JointPose{{1.0f, 0.0f, -3.0f}, renderer::AxisAngle({1.0f, 0.0f, 0.0f}, 0.7f), {1.0f}});
    EXPECT(Length(renderer::TransformPoint(renderer::Mul(m, other), p) -
                  renderer::TransformPoint(m, renderer::TransformPoint(other, p))) < 1e-5f);
    // A mirrored transform comes back with a negative x scale and the same matrix.
    JointPose mirrored = pose;
    mirrored.scale.x = -1.5f;
    const JointPose again = renderer::ToPose(renderer::ToMatrix(mirrored));
    EXPECT(again.scale.x < 0.0f && Length(renderer::TransformPoint(renderer::ToMatrix(again), p) -
                                          renderer::TransformPoint(renderer::ToMatrix(mirrored), p)) < 1e-5f);
}

TEST(Animation_TellsAMatrixThatIsNoPose)
{
    JointPose pose{{35.3f, -1.2f, 2.0f}, renderer::AxisAngle({0.4f, -0.3f, 1.0f}, 2.1f), {-1.5f, 0.7f, 2.0f}};
    EXPECT(!renderer::HasShear(renderer::ToMatrix(pose)));
    // However small. Beside their place, all of such axes is lost in the rounding.
    for (const float3 scale : {float3(1.0f / 3000.0f), float3(1e-6f), float3(1e-7f, 3.0f, 1e-7f)})
    {
        pose.scale = scale;
        EXPECT(!renderer::HasShear(renderer::ToMatrix(pose)));
    }
    gpu::JointMatrix sheared = renderer::ToMatrix(JointPose{.translation = pose.translation, .scale = float3(1e-6f)});
    EXPECT(!renderer::HasShear(sheared));
    sheared.row1.x = 1e-8f; // the x axis leans by a hundredth of itself
    EXPECT(renderer::HasShear(sheared));
}

TEST(Animation_SamplesStepLinearAndCubicKeys)
{
    renderer::Skeleton skeleton;
    skeleton.jointNames = {"A", "B", "C", "D"};
    skeleton.parents = {kNoJoint, 0, 1, 2};
    skeleton.rest.resize(4);
    skeleton.rest[3].translation = {7.0f, 8.0f, 9.0f}; // no track: stays
    renderer::Clip clip;
    AddTrack(clip, 0, renderer::ClipProperty::Translation, renderer::ClipInterpolation::Step, {0.0f, 1.0f, 2.0f},
             {0, 0, 0, 1, 2, 3, 4, 5, 6});
    const Quaternion q0 = renderer::AxisAngle({0.0f, 0.0f, 1.0f}, 0.0f);
    const Quaternion q1 = renderer::AxisAngle({0.0f, 0.0f, 1.0f}, 1.0f);
    AddTrack(clip, 1, renderer::ClipProperty::Rotation, renderer::ClipInterpolation::Linear, {0.5f, 1.5f},
             {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w});
    // Cubic: in-tangent, value, out-tangent per key. Zero tangents: a smooth step between the values.
    AddTrack(clip, 2, renderer::ClipProperty::Scale, renderer::ClipInterpolation::Cubic, {0.0f, 2.0f},
             {0, 0, 0, 1, 1, 1, 0, 0, 0, /**/ 0, 0, 0, 3, 3, 3, 0, 0, 0});
    EXPECT(clip.duration == 2.0f);
    std::vector<JointPose> pose(4);
    renderer::SampleClip(clip, skeleton, 0.99f, pose);
    EXPECT(pose[0].translation == float3(0.0f, 0.0f, 0.0f)); // a step holds its key
    EXPECT(AngleBetween(pose[1].rotation, renderer::AxisAngle({0.0f, 0.0f, 1.0f}, 0.49f)) < 1e-3f);
    EXPECT(pose[3].translation == float3(7.0f, 8.0f, 9.0f));
    renderer::SampleClip(clip, skeleton, 1.0f, pose);
    EXPECT(pose[0].translation == float3(1.0f, 2.0f, 3.0f));
    EXPECT(std::abs(pose[2].scale.x - 2.0f) < 1e-6f); // half way up a smooth step from 1 to 3
    renderer::SampleClip(clip, skeleton, 0.5f, pose);
    EXPECT(std::abs(pose[2].scale.y - (1.0f + 2.0f * (3.0f * 0.0625f - 2.0f * 0.015625f))) < 1e-6f);
    // Before the first key and after the last: those keys; times outside the clip are clamped to it.
    renderer::SampleClip(clip, skeleton, 0.25f, pose);
    EXPECT(AngleBetween(pose[1].rotation, q0) < 1e-4f);
    renderer::SampleClip(clip, skeleton, 99.0f, pose);
    EXPECT(pose[0].translation == float3(4.0f, 5.0f, 6.0f) && AngleBetween(pose[1].rotation, q1) < 1e-4f);
    EXPECT(std::abs(pose[2].scale.z - 3.0f) < 1e-6f);
    renderer::SampleClip(clip, skeleton, -5.0f, pose);
    EXPECT(pose[0].translation == float3(0.0f, 0.0f, 0.0f) && std::abs(pose[2].scale.x - 1.0f) < 1e-6f);
    // A cubic key's tangents are per second: a straight line when they are the slope.
    renderer::Clip line;
    AddTrack(line, 0, renderer::ClipProperty::Translation, renderer::ClipInterpolation::Cubic, {1.0f, 3.0f},
             {2, 0, 0, 0, 0, 0, 2, 0, 0, /**/ 2, 0, 0, 4, 0, 0, 2, 0, 0});
    renderer::SampleClip(line, skeleton, 1.5f, pose);
    EXPECT(std::abs(pose[0].translation.x - 1.0f) < 1e-6f);
}

TEST(Animation_BlendsAddsAndMasks)
{
    renderer::Skeleton skeleton;
    skeleton.jointNames = {"Hips", "Spine", "Arm", "Leg"};
    skeleton.parents = {kNoJoint, 0, 1, 0};
    skeleton.rest.resize(4);
    std::vector<JointPose> a(4), b(4), out(4);
    for (u32 j = 0; j < 4; ++j)
    {
        a[j].translation = {float(j), 0.0f, 0.0f};
        b[j].translation = {float(j), 2.0f, 0.0f};
        b[j].rotation = renderer::AxisAngle({1.0f, 0.0f, 0.0f}, 0.8f);
        b[j].scale = {2.0f, 2.0f, 2.0f};
    }
    renderer::BlendPoses(out, a, b, 0.25f);
    EXPECT(std::abs(out[2].translation.y - 0.5f) < 1e-6f && std::abs(out[2].scale.x - 1.25f) < 1e-6f);
    EXPECT(AngleBetween(out[2].rotation, renderer::AxisAngle({1.0f, 0.0f, 0.0f}, 0.2f)) < 2e-3f);
    renderer::BlendPoses(out, a, b, 0.0f);
    EXPECT(out[1] == a[1]);
    renderer::BlendPoses(out, a, b, 1.0f);
    EXPECT(out[1] == b[1]);
    // An upper body's mask: the spine and what is below it take the blend, the hips and the leg do not.
    const std::vector<float> upper = renderer::MakeJointMask(skeleton, 1);
    EXPECT(upper == std::vector<float>({0.0f, 1.0f, 1.0f, 0.0f}));
    renderer::BlendPoses(out, a, b, 1.0f, upper);
    EXPECT(out[0] == a[0] && out[1] == b[1] && out[2] == b[2] && out[3] == a[3]);
    // An additive layer: the reference's difference laid over another pose; none where the additive pose is its
    // reference, twice the turn at weight 1 on a pose that has it already.
    std::vector<JointPose> base = b;
    renderer::AddPose(out, base, a, a, 1.0f);
    EXPECT(AngleBetween(out[2].rotation, b[2].rotation) < 1e-4f &&
           Length(out[2].translation - b[2].translation) < 1e-6f);
    renderer::AddPose(out, base, b, a, 1.0f);
    EXPECT(AngleBetween(out[2].rotation, renderer::AxisAngle({1.0f, 0.0f, 0.0f}, 1.6f)) < 1e-3f);
    EXPECT(std::abs(out[2].translation.y - 4.0f) < 1e-6f && std::abs(out[2].scale.x - 4.0f) < 1e-5f);
    renderer::AddPose(out, base, b, a, 0.5f, upper);
    EXPECT(AngleBetween(out[2].rotation, renderer::AxisAngle({1.0f, 0.0f, 0.0f}, 1.2f)) < 1e-3f && out[3] == base[3]);
}

TEST(Animation_SkinsVerticesByTheirJoints)
{
    // An arm of two bones along +x, bound in its rest pose; the elbow at x = 1 bends by a quarter turn about +z.
    renderer::Skeleton skeleton;
    skeleton.jointNames = {"Upper", "Fore"};
    skeleton.parents = {kNoJoint, 0};
    skeleton.rest.resize(2);
    skeleton.rest[1].translation = {1.0f, 0.0f, 0.0f};
    std::vector<gpu::JointMatrix> model(2);
    renderer::ModelTransforms(skeleton, skeleton.rest, model);
    renderer::Skin skin;
    skin.joints = {0, 1};
    skin.inverseBind = {renderer::Inverse(model[0]), renderer::Inverse(model[1])};
    const auto bound = [](u32 a, u32 b, u32 weightA)
    { return gpu::SkinVertex{a | b << 16, 0u, weightA | (gpu::kSkinWeightOne - weightA) << 16, 0u}; };
    const std::vector<gpu::Vertex> rest = {{{0.5f, 0.1f, 0.0f}, 0.25f, {0.0f, 1.0f, 0.0f}, 0.75f},
                                           {{1.8f, 0.1f, 0.0f}, 0.0f, {0.0f, 1.0f, 0.0f}, 0.0f},
                                           {{1.0f, 0.1f, 0.0f}, 0.0f, {0.0f, 1.0f, 0.0f}, 0.0f}};
    const std::vector<gpu::SkinVertex> influences = {bound(0, 0, gpu::kSkinWeightOne), bound(1, 0, gpu::kSkinWeightOne),
                                                     bound(0, 1, 32768u)};
    std::vector<gpu::JointMatrix> palette(2);
    std::vector<gpu::Vertex> out(3);
    renderer::SkinningMatrices(skin, model, palette);
    renderer::SkinVertices(rest, influences, palette, out);
    for (u32 i = 0; i < 3; ++i) // the bind pose leaves the mesh as it is
    {
        EXPECT(Length(out[i].position - rest[i].position) < 1e-6f && Length(out[i].normal - rest[i].normal) < 1e-6f);
    }
    std::vector<JointPose> pose = skeleton.rest;
    pose[1].rotation = renderer::AxisAngle({0.0f, 0.0f, 1.0f}, kPi * 0.5f);
    renderer::ModelTransforms(skeleton, pose, model);
    renderer::SkinningMatrices(skin, model, palette);
    renderer::SkinVertices(rest, influences, palette, out);
    EXPECT(Length(out[0].position - rest[0].position) < 1e-6f);         // the upper arm stays
    EXPECT(out[0].u == 0.25f && out[0].v == 0.75f);                     // texture coordinates pass through
    EXPECT(Length(out[1].position - float3(0.9f, 0.8f, 0.0f)) < 1e-5f); // the forearm turns about the elbow
    EXPECT(Length(out[1].normal - float3(-1.0f, 0.0f, 0.0f)) < 1e-5f);
    // Half and half at the elbow: the middle of where each bone alone would carry it, its normal between theirs.
    const float half = 32768.0f / 65535.0f;
    const float3 between = float3(1.0f, 0.1f, 0.0f) * half + float3(0.9f, 0.0f, 0.0f) * (1.0f - half);
    EXPECT(Length(out[2].position - between) < 1e-5f);
    EXPECT(std::abs(Length(out[2].normal) - 1.0f) < 1e-5f && out[2].normal.x < -0.5f && out[2].normal.y > 0.5f);

    // Normals stay perpendicular to the surface under a joint that stretches unevenly, and under a mirror.
    for (const float3 scale : {float3(3.0f, 0.5f, 1.0f), float3(-1.0f, 1.0f, 2.0f)})
    {
        pose[1].scale = scale;
        renderer::ModelTransforms(skeleton, pose, model);
        renderer::SkinningMatrices(skin, model, palette);
        // A slanted facet bound to the forearm: its two edges and its normal.
        const float3 corner(1.5f, 0.2f, 0.1f);
        const float3 edge0(0.3f, 0.1f, 0.0f);
        const float3 edge1(0.0f, 0.2f, 0.4f);
        const float3 normal = hlsl::normalize(hlsl::cross(edge0, edge1));
        const std::vector<gpu::Vertex> facet = {
            {corner, 0.0f, normal, 0.0f}, {corner + edge0, 0.0f, normal, 0.0f}, {corner + edge1, 0.0f, normal, 0.0f}};
        const std::vector<gpu::SkinVertex> forearm(3, bound(1, 0, gpu::kSkinWeightOne));
        renderer::SkinVertices(facet, forearm, palette, out);
        const float3 e0 = out[1].position - out[0].position;
        const float3 e1 = out[2].position - out[0].position;
        EXPECT(std::abs(hlsl::dot(out[0].normal, hlsl::normalize(e0))) < 1e-5f);
        EXPECT(std::abs(hlsl::dot(out[0].normal, hlsl::normalize(e1))) < 1e-5f);
        // On the side the winding faces: a mirror flips the winding, and the normal with it.
        const float side = hlsl::dot(out[0].normal, hlsl::cross(e0, e1));
        EXPECT(scale.x > 0.0f ? side > 0.0f : side < 0.0f);
    }
}

TEST(Animation_PosedBoundsHoldEveryVertex)
{
    // A chain of four bones with a ring of vertices around each, blended between neighbours; poses that bend,
    // stretch and shear it. Every skinned vertex lies in the sphere, and the sphere is not far larger than them.
    renderer::Skeleton skeleton;
    skeleton.parents = {kNoJoint, 0, 1, 2};
    skeleton.jointNames = {"0", "1", "2", "3"};
    skeleton.rest.resize(4);
    for (u32 j = 1; j < 4; ++j)
    {
        skeleton.rest[j].translation = {0.0f, 0.5f, 0.0f};
    }
    std::vector<gpu::JointMatrix> model(4);
    renderer::ModelTransforms(skeleton, skeleton.rest, model);
    renderer::Skin skin;
    std::vector<gpu::Vertex> rest;
    std::vector<gpu::SkinVertex> influences;
    for (u32 j = 0; j < 4; ++j)
    {
        skin.joints.push_back(j);
        skin.inverseBind.push_back(renderer::Inverse(model[j]));
        for (u32 i = 0; i < 16; ++i)
        {
            const float angle = float(i) * kPi / 8.0f;
            const float y = 0.5f * float(j) + 0.03f * float(i);
            rest.push_back({{0.15f * std::cos(angle), y, 0.15f * std::sin(angle)}, 0.0f, {0.0f, 1.0f, 0.0f}, 0.0f});
            const u32 other = j < 3 ? j + 1 : j;
            const u32 weight = other == j ? gpu::kSkinWeightOne : gpu::kSkinWeightOne - i * 4000u;
            influences.push_back({j | other << 16, 0u, weight | (gpu::kSkinWeightOne - weight) << 16, 0u});
        }
    }
    const std::vector<float> reach = renderer::JointReach(rest, influences, skin);
    EXPECT(reach.size() == 4 && reach[0] > 0.15f && reach[0] < 0.7f);
    std::vector<gpu::JointMatrix> palette(4);
    std::vector<gpu::Vertex> out(rest.size());
    u32 seed = 12345u;
    const auto random = [&seed]
    {
        seed = seed * 1664525u + 1013904223u;
        return float(seed >> 8) / 16777216.0f * 2.0f - 1.0f;
    };
    for (u32 trial = 0; trial < 200; ++trial)
    {
        std::vector<JointPose> pose = skeleton.rest;
        for (u32 j = 0; j < 4; ++j)
        {
            pose[j].rotation = renderer::AxisAngle({random(), random(), random()}, random() * 2.5f);
            pose[j].scale = {1.0f + 0.8f * random(), 1.0f + 0.8f * random(), 1.0f + 0.8f * random()};
        }
        pose[0].translation = {random() * 5.0f, random() * 5.0f, random() * 5.0f};
        renderer::ModelTransforms(skeleton, pose, model);
        renderer::SkinningMatrices(skin, model, palette);
        renderer::SkinVertices(rest, influences, palette, out);
        const hlsl::float4 sphere = renderer::PosedBounds(skin, reach, model);
        const float3 centre(sphere.x, sphere.y, sphere.z);
        float farthest = 0.0f;
        float3 low(1e30f), high(-1e30f);
        for (const gpu::Vertex& v : out)
        {
            farthest = std::max(farthest, Length(v.position - centre));
            low = hlsl::min(low, v.position);
            high = hlsl::max(high, v.position);
        }
        EXPECT(farthest <= sphere.w * 1.00001f);
        EXPECT(sphere.w < 6.0f * (0.5f * Length(high - low) + 0.3f)); // (loose: reaches are spheres, scales bounds)
    }
}

TEST(Animation_RootMotionCarriesTheFigure)
{
    // The hips walk 1.5 m forwards a cycle and turn a tenth of a turn about +y while they do.
    renderer::Skeleton skeleton;
    skeleton.jointNames = {"Armature", "Hips", "Head"};
    skeleton.parents = {kNoJoint, 0, 1};
    skeleton.rest.resize(3);
    skeleton.rest[0].rotation = renderer::AxisAngle({0.0f, 1.0f, 0.0f}, 0.3f); // (an armature turned in its file)
    skeleton.rest[1].translation = {0.0f, 1.0f, 0.0f};
    skeleton.rest[1].rotation = renderer::AxisAngle({1.0f, 0.0f, 0.0f}, 0.2f); // (hips that lean at rest)
    skeleton.rest[2].translation = {0.0f, 0.6f, 0.0f};
    skeleton.hips = 1;
    renderer::Clip clip;
    const float turn = 0.2f * kPi;
    std::vector<float> times, translations, rotations;
    for (u32 k = 0; k <= 40; ++k)
    {
        const float phase = float(k) / 40.0f;
        times.push_back(phase * 2.0f);
        translations.insert(translations.end(),
                            {0.1f * std::sin(phase * 2.0f * kPi), 1.0f + 0.05f * phase, 1.5f * phase});
        const Quaternion q =
            renderer::Mul(renderer::AxisAngle({0.0f, 1.0f, 0.0f}, turn * phase), skeleton.rest[1].rotation);
        rotations.insert(rotations.end(), {q.x, q.y, q.z, q.w});
    }
    clip.timeArrays.push_back({0, 41});
    clip.times = times;
    clip.duration = 2.0f;
    clip.tracks.push_back(
        {.joint = 1, .property = renderer::ClipProperty::Translation, .timeArray = 0, .firstValue = 0});
    clip.values = translations;
    clip.tracks.push_back({.joint = 1,
                           .property = renderer::ClipProperty::Rotation,
                           .timeArray = 0,
                           .firstValue = u32(clip.values.size())});
    clip.values.insert(clip.values.end(), rotations.begin(), rotations.end());

    std::vector<JointPose> pose(3), scratch(3);
    std::vector<gpu::JointMatrix> model(3), whole(3);
    // The pose without its root motion, moved by the frame taken out of it, is the pose as the clip has it.
    renderer::SampleClip(clip, skeleton, 1.3f, pose);
    renderer::ModelTransforms(skeleton, pose, whole);
    const renderer::GroundFrame frame = renderer::ExtractRootMotion(skeleton, pose);
    renderer::ModelTransforms(skeleton, pose, model);
    EXPECT(frame.translation.y == 0.0f && frame.rotation.x == 0.0f && frame.rotation.z == 0.0f);
    for (u32 j = 0; j < 3; ++j)
    {
        EXPECT(Length(renderer::TransformPoint(renderer::ToMatrix(frame), renderer::Translation(model[j])) -
                      renderer::Translation(whole[j])) < 1e-5f);
    }
    // Relative to it the hips stand over the origin, at their height.
    EXPECT(std::abs(model[1].row0.w) < 1e-5f && std::abs(model[1].row2.w) < 1e-5f && model[1].row1.w > 1.0f);
    // The heading is the turn about +y alone, whatever the armature and the hips' rest lean are: after a whole
    // cycle, the clip's tenth of a turn.
    const renderer::GroundFrame cycle = renderer::RootMotion(clip, skeleton, 0.0, 2.0 - 1e-9, true, scratch);
    EXPECT(AngleBetween(cycle.rotation, renderer::AxisAngle({0.0f, 1.0f, 0.0f}, turn)) < 2e-3f);
    // The armature turns the hips' way: 1.5 m along its own forward.
    const float3 forward = renderer::Rotate(skeleton.rest[0].rotation, {0.0f, 0.0f, 1.5f});
    EXPECT(Length(cycle.translation - float3(forward.x, 0.0f, forward.z)) < 1e-3f);
    // Two and a half cycles: the cycle's motion twice, then half of the next, each from where the last ended; the
    // same whether asked at once or in frames.
    const renderer::GroundFrame half = renderer::RootMotion(clip, skeleton, 0.0, 1.0, true, scratch);
    const renderer::GroundFrame expected = renderer::Mul(renderer::Mul(cycle, cycle), half);
    const renderer::GroundFrame atOnce = renderer::RootMotion(clip, skeleton, 0.0, 5.0, true, scratch);
    EXPECT(Length(atOnce.translation - expected.translation) < 2e-3f);
    EXPECT(AngleBetween(atOnce.rotation, expected.rotation) < 2e-3f);
    renderer::GroundFrame stepped;
    for (u32 f = 0; f < 300; ++f)
    {
        stepped = renderer::Mul(
            stepped, renderer::RootMotion(clip, skeleton, double(f) / 60.0, double(f + 1) / 60.0, true, scratch));
    }
    EXPECT(Length(stepped.translation - atOnce.translation) < 2e-3f);
    EXPECT(AngleBetween(stepped.rotation, atOnce.rotation) < 2e-3f);
    // Between two times of one cycle, and a clip that does not loop stops at its end.
    const renderer::GroundFrame part = renderer::RootMotion(clip, skeleton, 0.5, 1.5, true, scratch);
    EXPECT(Length(part.translation) > 0.6f && Length(part.translation) < 0.9f);
    const renderer::GroundFrame once = renderer::RootMotion(clip, skeleton, 0.0, 9.0, false, scratch);
    EXPECT(Length(once.translation - cycle.translation) < 2e-3f);
    // A skeleton without hips keeps its motion in the pose.
    renderer::Skeleton still = skeleton;
    still.hips = kNoJoint;
    EXPECT(Length(renderer::RootMotion(clip, still, 0.0, 5.0, true, scratch).translation) == 0.0f);
}

TEST(Animation_TwoBoneIkReachesItsTarget)
{
    const Leg leg = MakeLeg(1.0f, 0.5f, 0.45f);
    const renderer::Skeleton& skeleton = leg.skeleton;
    std::vector<JointPose> pose = skeleton.rest;
    pose[4].rotation = renderer::AxisAngle({1.0f, 0.0f, 0.0f}, 0.3f); // the foot's own tilt
    std::vector<gpu::JointMatrix> model(5), check(5);
    renderer::ModelTransforms(skeleton, pose, model);
    const gpu::JointMatrix footBefore = model[leg.foot];
    const float3 hip = renderer::Translation(model[leg.thigh]);
    // Targets within reach: on a step, behind, to the side.
    for (const float3 target : {float3(0.1f, 0.25f, 0.3f), float3(0.1f, 0.18f, -0.4f), float3(0.5f, 0.3f, 0.1f)})
    {
        pose = skeleton.rest;
        pose[4].rotation = renderer::AxisAngle({1.0f, 0.0f, 0.0f}, 0.3f);
        renderer::ModelTransforms(skeleton, pose, model);
        const renderer::TwoBoneIk ik{.upper = leg.thigh,
                                     .middle = leg.shin,
                                     .end = leg.foot,
                                     .target = target,
                                     .pole = hip + float3(0.0f, -0.3f, 1.0f),
                                     .usePole = true};
        EXPECT(renderer::SolveTwoBoneIk(skeleton, pose, model, ik));
        EXPECT(Length(renderer::Translation(model[leg.foot]) - target) < 1e-4f);
        // The bones keep their lengths, the knee leans to the pole's side, the foot keeps its own orientation.
        const float3 knee = renderer::Translation(model[leg.shin]);
        EXPECT(std::abs(Length(knee - hip) - 0.5f) < 1e-5f);
        EXPECT(std::abs(Length(renderer::Translation(model[leg.foot]) - knee) - 0.45f) < 1e-5f);
        const float3 along = hlsl::normalize(target - hip);
        const float3 lean = (knee - hip) - along * hlsl::dot(knee - hip, along);
        const float3 poleSide = (ik.pole - hip) - along * hlsl::dot(ik.pole - hip, along);
        EXPECT(hlsl::dot(lean, poleSide) > 0.0f);
        EXPECT(Length(renderer::TransformPoint(model[leg.foot], {0.0f, 0.0f, 0.2f}) -
                      renderer::Translation(model[leg.foot]) -
                      (renderer::TransformPoint(footBefore, {0.0f, 0.0f, 0.2f}) - renderer::Translation(footBefore))) <
               1e-5f);
        // The pose and its model transforms stayed one thing.
        renderer::ModelTransforms(skeleton, pose, check);
        for (u32 j = 0; j < 5; ++j)
        {
            EXPECT(Length(renderer::Translation(check[j]) - renderer::Translation(model[j])) < 1e-5f);
        }
        // What is above the limb did not move.
        EXPECT(pose[0] == skeleton.rest[0] && pose[1] == skeleton.rest[1]);
    }
    // Out of reach: stretched towards it, as far as it goes.
    const float3 behind(0.1f, 0.1f, -0.4f); // 0.985 m from the hip exceeds the 0.95 m leg.
    EXPECT(renderer::SolveTwoBoneIk(skeleton, pose, model, {.upper = 2, .middle = 3, .end = 4, .target = behind}));
    EXPECT(Length(renderer::Translation(model[leg.foot]) - hip - hlsl::normalize(behind - hip) * 0.95f) < 1e-3f);
    pose = skeleton.rest;
    renderer::ModelTransforms(skeleton, pose, model);
    const float3 far = hip + float3(0.0f, -3.0f, 4.0f);
    EXPECT(renderer::SolveTwoBoneIk(skeleton, pose, model, {.upper = 2, .middle = 3, .end = 4, .target = far}));
    const float3 foot = renderer::Translation(model[leg.foot]);
    EXPECT(std::abs(Length(foot - hip) - 0.95f) < 1e-3f &&
           Length(hlsl::normalize(foot - hip) - hlsl::normalize(far - hip)) < 1e-3f);
    // Half a weight: half the way; none: nothing changes; joints that are no chain: refused.
    pose = skeleton.rest;
    renderer::ModelTransforms(skeleton, pose, model);
    const float3 rest = renderer::Translation(model[leg.foot]);
    const float3 target(0.1f, 0.3f, 0.2f);
    EXPECT(renderer::SolveTwoBoneIk(skeleton, pose, model,
                                    {.upper = 2, .middle = 3, .end = 4, .target = target, .weight = 0.5f}));
    EXPECT(Length(renderer::Translation(model[leg.foot]) - (rest + target) * 0.5f) < 1e-4f);
    pose = skeleton.rest;
    renderer::ModelTransforms(skeleton, pose, model);
    EXPECT(renderer::SolveTwoBoneIk(skeleton, pose, model,
                                    {.upper = 2, .middle = 3, .end = 4, .target = target, .weight = 0.0f}));
    EXPECT(pose[2] == skeleton.rest[2] && pose[3] == skeleton.rest[3]);
    EXPECT(!renderer::SolveTwoBoneIk(skeleton, pose, model, {.upper = 3, .middle = 2, .end = 4, .target = target}));
    EXPECT(!renderer::SolveTwoBoneIk(skeleton, pose, model, {.upper = 2, .middle = 3, .end = 99, .target = target}));
}

TEST(Animation_LookAtTurnsTheHeadWithinItsLimit)
{
    // Hips, a spine joint, the neck and the head, straight up; the head looks along +z.
    renderer::Skeleton skeleton;
    skeleton.jointNames = {"Hips", "Spine", "Neck", "Head"};
    skeleton.parents = {kNoJoint, 0, 1, 2};
    skeleton.rest.resize(4);
    skeleton.rest[0].translation = {0.0f, 1.0f, 0.0f};
    skeleton.rest[1].translation = {0.0f, 0.3f, 0.0f};
    skeleton.rest[2].translation = {0.0f, 0.25f, 0.0f};
    skeleton.rest[3].translation = {0.0f, 0.1f, 0.0f};
    std::vector<JointPose> pose = skeleton.rest;
    std::vector<gpu::JointMatrix> model(4);
    renderer::ModelTransforms(skeleton, pose, model);
    const auto gaze = [&] {
        return hlsl::normalize(renderer::TransformPoint(model[3], {0.0f, 0.0f, 1.0f}) -
                               renderer::Translation(model[3]));
    };
    renderer::LookAtTarget look;
    look.joints[0] = 1;
    look.joints[1] = 2;
    look.joints[2] = 3;
    look.shares[0] = 0.2f;
    look.shares[1] = 0.4f;
    look.jointCount = 3;
    look.target = {2.0f, 1.9f, 2.0f};
    renderer::SolveLookAt(skeleton, pose, model, look);
    // The head looks at the target; the spine and the neck took their parts, the hips none.
    const float3 towards = hlsl::normalize(look.target - renderer::Translation(model[3]));
    EXPECT(Length(gaze() - towards) < 1e-3f);
    EXPECT(pose[0] == skeleton.rest[0]);
    const float spine = AngleBetween(pose[1].rotation, {});
    const float neck = AngleBetween(pose[2].rotation, {});
    const float head = AngleBetween(pose[3].rotation, {});
    EXPECT(spine > 0.1f && neck > spine && head > 0.1f && spine < 0.3f);
    // Behind the figure: no further than the limit from where the pose looked.
    pose = skeleton.rest;
    renderer::ModelTransforms(skeleton, pose, model);
    look.target = {0.5f, 1.6f, -3.0f};
    look.maxRadians = 1.0f;
    renderer::SolveLookAt(skeleton, pose, model, look);
    EXPECT(std::abs(std::acos(hlsl::dot(gaze(), float3(0.0f, 0.0f, 1.0f))) - 1.0f) < 2e-3f);
    // Half the weight: half the turn.
    pose = skeleton.rest;
    renderer::ModelTransforms(skeleton, pose, model);
    look.target = {3.0f, 1.65f, 3.0f};
    look.maxRadians = 2.0f;
    look.weight = 0.5f;
    renderer::SolveLookAt(skeleton, pose, model, look);
    const float full =
        std::acos(hlsl::dot(hlsl::normalize(look.target - renderer::Translation(model[3])), float3(0.0f, 0.0f, 1.0f)));
    EXPECT(std::abs(std::acos(hlsl::dot(gaze(), float3(0.0f, 0.0f, 1.0f))) - 0.5f * full) < 0.03f);
}

TEST(Animation_OneClipMovesEverySkeleton)
{
    // A walk authored on one skeleton, its foot planted by the solver: 1.3 m a cycle.
    const Leg source = MakeLeg(0.95f, 0.5f, 0.45f);
    const renderer::Clip walk = MakeWalk(source, 1.3f, 1.0f);
    EXPECT(FootSlide(walk, source, nullptr, 3) < 0.005f);
    std::vector<JointPose> scratch(5);
    const renderer::GroundFrame stride = renderer::RootMotion(walk, source.skeleton, 0.0, 1.0 - 1e-9, true, scratch);
    EXPECT(std::abs(stride.translation.z - 1.3f) < 1e-3f);

    // A taller figure with the same joints: legs a fifth longer, its skeleton in centimetres under an armature
    // that scales it down, and a joint the clip does not know.
    Leg tall = MakeLeg(0.95f * 1.2f * 100.0f, 0.5f * 1.2f * 100.0f, 0.45f * 1.2f * 100.0f);
    tall.skeleton.rest[0].scale = {0.01f, 0.01f, 0.01f};
    tall.skeleton.rest[2].translation = {12.0f, 0.0f, 0.0f};
    tall.skeleton.jointNames.push_back("Toe");
    tall.skeleton.parents.push_back(4);
    tall.skeleton.rest.push_back({{0.0f, 0.0f, 15.0f}, {}, {1.0f, 1.0f, 1.0f}});
    const renderer::SkeletonBinding binding = renderer::BindSkeleton(source.skeleton, tall.skeleton);
    EXPECT(binding.matched == 5 && binding.hips == 1);
    EXPECT(std::abs(binding.hipScale - 1.2f) < 1e-5f && std::abs(binding.hipsLocalScale - 120.0f) < 1e-2f);

    // Rotations are the clip's, translations the figure's own, the hips' way scaled.
    std::vector<JointPose> pose(6), original(5);
    renderer::SampleClip(walk, tall.skeleton, 0.3f, pose, &binding);
    renderer::SampleClip(walk, source.skeleton, 0.3f, original);
    EXPECT(pose[2].rotation == original[2].rotation && pose[3].rotation == original[3].rotation);
    EXPECT(pose[2].translation == tall.skeleton.rest[2].translation &&
           pose[3].translation == tall.skeleton.rest[3].translation);
    EXPECT(pose[5] == tall.skeleton.rest[5]);
    const float3 way = original[1].translation - source.skeleton.rest[1].translation;
    EXPECT(Length(pose[1].translation - (tall.skeleton.rest[1].translation + way * 120.0f)) < 1e-3f);
    // So its stride is a fifth longer, and its foot stays where it is put down: under 2 cm a stride.
    scratch.resize(6);
    const renderer::GroundFrame tallStride =
        renderer::RootMotion(walk, tall.skeleton, 0.0, 1.0 - 1e-9, true, scratch, &binding);
    EXPECT(std::abs(tallStride.translation.z - 1.3f * 1.2f) < 2e-3f);
    const float slide = FootSlide(walk, tall, &binding, 3);
    EXPECT(slide < 0.02f);

    // A shorter one whose legs are not in proportion (long shins): it still walks, with some slide.
    const Leg odd = MakeLeg(0.8f, 0.36f, 0.44f);
    const renderer::SkeletonBinding oddBinding = renderer::BindSkeleton(source.skeleton, odd.skeleton);
    EXPECT(std::abs(oddBinding.hipScale - 0.8f / 0.95f) < 1e-5f);
    EXPECT(FootSlide(walk, odd, &oddBinding, 2) < 0.08f);
    // A skeleton with other names takes nothing from the clip.
    renderer::Skeleton stranger = source.skeleton;
    for (std::string& name : stranger.jointNames)
    {
        name += "_x";
    }
    const renderer::SkeletonBinding none = renderer::BindSkeleton(source.skeleton, stranger);
    renderer::SampleClip(walk, stranger, 0.3f, original, &none);
    EXPECT(none.matched == 0 && none.hips == kNoJoint && original[2] == stranger.rest[2]);
}

TEST(Animation_SamplingIsTheSameOnEveryThread)
{
    const Leg leg = MakeLeg(0.95f, 0.5f, 0.45f);
    const renderer::Clip walk = MakeWalk(leg, 1.3f, 1.0f);
    constexpr u32 kFigures = 256;
    const u32 joints = leg.skeleton.JointCount();
    const auto evaluate = [&](u32 f, JointPose* pose, gpu::JointMatrix* model)
    {
        renderer::SampleClip(walk, leg.skeleton, float(f) * 0.0037f, {pose, joints});
        renderer::ExtractRootMotion(leg.skeleton, {pose, joints});
        renderer::ModelTransforms(leg.skeleton, {pose, joints}, {model, joints});
    };
    std::vector<JointPose> serialPoses(kFigures * joints), parallelPoses(kFigures * joints);
    std::vector<gpu::JointMatrix> serial(kFigures * joints), parallel(kFigures * joints);
    for (u32 f = 0; f < kFigures; ++f)
    {
        evaluate(f, &serialPoses[f * joints], &serial[f * joints]);
    }
    TaskSystem tasks(4);
    tasks.ParallelFor(kFigures, [&](u32 f) { evaluate(f, &parallelPoses[f * joints], &parallel[f * joints]); });
    EXPECT(std::memcmp(serial.data(), parallel.data(), serial.size() * sizeof(gpu::JointMatrix)) == 0);
}

TEST(Animation_ImportsSkinsAndBakesANullScene)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    // Five influences across two attribute sets. The fifth is the heaviest. The mesh's node transform
    // is ignored, the skeleton's non-joint parent and the placement of the imported model both apply.
    const auto dir = std::filesystem::temp_directory_path() / "airender-tests" / "animated-triangle";
    std::filesystem::create_directories(dir);
    const auto file = dir / "triangle.gltf";
    std::ofstream(file) << R"({
      "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0,6]}],
      "nodes":[{"name":"Rig","translation":[0,2,0],"children":[1]},
        {"name":"Hips","children":[2,3,4,5]},{},{},{},{},{"mesh":0,"skin":0,"translation":[8,0,0]}],
      "skins":[{"joints":[1,2,3,4,5]}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2,"JOINTS_1":3,"WEIGHTS_1":4}}]}],
      "animations":[{"name":"Step","samplers":[{"input":5,"output":6}],
         "channels":[{"sampler":0,"target":{"node":1,"path":"translation"}}]}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
        {"bufferView":1,"componentType":5121,"count":3,"type":"VEC4"},
        {"bufferView":2,"componentType":5121,"count":3,"type":"VEC4","normalized":true},
        {"bufferView":3,"componentType":5121,"count":3,"type":"VEC4"},
        {"bufferView":4,"componentType":5121,"count":3,"type":"VEC4","normalized":true},
        {"bufferView":5,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]},
        {"bufferView":6,"componentType":5126,"count":2,"type":"VEC3"}],
      "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":12},
         {"buffer":0,"byteOffset":48,"byteLength":12},{"buffer":0,"byteOffset":60,"byteLength":12},
         {"buffer":0,"byteOffset":72,"byteLength":12},{"buffer":0,"byteOffset":84,"byteLength":8},
         {"buffer":0,"byteOffset":92,"byteLength":24}],
      "buffers":[{"byteLength":116,"uri":"triangle.bin"}]})";
    const auto writeBuffer = [&](u8 last)
    {
        std::ofstream bin(dir / "triangle.bin", std::ios::binary);
        const float positions[] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
        bin.write(reinterpret_cast<const char*>(positions), sizeof(positions));
        for (const auto& row : {std::array<u8, 4>{0, 1, 2, 3}, {17, 34, 51, 68}, {last, 0, 0, 0}, {85, 0, 0, 0}})
        {
            for (u32 i = 0; i < 3; ++i)
            {
                bin.write(reinterpret_cast<const char*>(row.data()), 4);
            }
        }
        const float animation[] = {0, 1, 0, 0, 0, 0, 0, 2};
        bin.write(reinterpret_cast<const char*>(animation), sizeof(animation));
    };
    renderer::SceneDesc scene;
    renderer::ImportOptions options;
    options.transform[0][3] = 3;
    std::string error;
    writeBuffer(5);
    EXPECT(!renderer::ImportModel(scene, file, options, &error));
    EXPECT(scene.meshes.empty() && scene.skins.empty() && scene.instances.empty());
    writeBuffer(4);
    const auto imported = renderer::ImportModel(scene, file, options, &error);
    EXPECT(imported && scene.figures.size() == 1 && scene.clips.size() == 1);
    if (!imported || scene.figures.empty() || scene.clips.empty())
    {
        return;
    }
    EXPECT(renderer::Validate(scene).empty());
    EXPECT(scene.skeletons[0].hips == 1 && scene.skeletons[0].JointCount() == 6);
    EXPECT(renderer::FindClip(scene, "Step", 0) == 0 && renderer::FindClip(scene, "Step", 1) == renderer::kNoClip);
    const auto& weights = scene.meshes[0].influences[0];
    EXPECT(gpu::SkinJoint(weights, 0) == 4 && gpu::SkinJoint(weights, 3) == 1);
    EXPECT(std::abs(gpu::SkinWeights(weights).x - 5.0f / 14.0f) < 2e-5f);
    scene.figures[0].time = 0.25f;
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        renderer::Scene uploaded(*device, std::move(scene));
        uploaded.Update();
        auto baked = uploaded.Desc();
        EXPECT(baked.figures.size() == 1 && renderer::Validate(baked).empty());
        renderer::PoseFigures(baked);
        EXPECT(baked.figures.empty() && renderer::Validate(baked).empty());
        EXPECT(uploaded.Desc().figures.size() == 1);
        const auto& part = baked.instances[0];
        const auto p = renderer::TransformPoint(part.transform, baked.meshes[part.mesh].vertices[0].position);
        EXPECT(Length(p - float3(3, 2, 0.5f)) < 1e-5f);
    }
    device->WaitIdle();
    EXPECT(!airtest::ContainsLine(device->TakeCapturedCommands(), "VALIDATION:"));
}

namespace
{
// Two figures share this rest mesh and clip. Their instances, playback times and output buffers are independent.
renderer::SceneDesc FigureSceneDesc(const Leg& leg)
{
    renderer::SceneDesc scene;
    scene.skeletons.push_back(leg.skeleton);
    scene.skins.push_back({0, {leg.hips}, {renderer::IdentityMatrix()}});
    renderer::Mesh mesh;
    mesh.vertices.resize(3);
    mesh.vertices[1].position.x = 1;
    mesh.vertices[2].position.y = 1;
    mesh.indices = {0, 1, 2};
    scene.meshes.push_back(mesh);
    mesh.skin = 0;
    mesh.influences.assign(3, {0, 0, 65535, 0});
    scene.meshes.push_back(mesh);
    scene.materials.emplace_back();
    renderer::Clip clip;
    AddTrack(clip, leg.hips, renderer::ClipProperty::Translation, renderer::ClipInterpolation::Linear, {0, 1},
             {0, 1, 0, 0, 1, 2});
    const auto q = renderer::AxisAngle({0, 1, 0}, 0.25f);
    AddTrack(clip, leg.hips, renderer::ClipProperty::Rotation, renderer::ClipInterpolation::Step, {0},
             {q.x, q.y, q.z, q.w});
    scene.clips.push_back(clip);
    return scene;
}
} // namespace

TEST(Animation_FiguresSkinAndRefitOnNull)
{
    const Leg leg = MakeLeg(1, 0.5f, 0.5f);
    renderer::SceneDesc desc = FigureSceneDesc(leg);
    desc.instances = {{.mesh = 1}, {.mesh = 1}};
    desc.instances[1].transform[2][3] = 1.0f; // priority by distance reverses the scratch allocation order
    desc.moverCount = 2;
    desc.figures = {{.levels = {{0, 1, 0}}, .clip = 0, .time = 0.10f},
                    {.levels = {{1, 1, 0}}, .clip = 0, .time = 0.20f}};
    EXPECT(renderer::Validate(desc).empty());
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    {
        renderer::Scene scene(*device, std::move(desc));
        EXPECT(scene.Desc().figures.size() == 2 && scene.Desc().instances[0].mesh == scene.Desc().instances[1].mesh);
        EXPECT(scene.GetFigureStats().sharedBytes == 3 * sizeof(gpu::SkinVertex));
        EXPECT(scene.GetFigureStats().vertexBytes == 6 * (sizeof(gpu::Vertex) + sizeof(float3)));
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::FrameRunner runner(*device, tasks,
                                     {.width = 64, .height = 32, .shaderRoot = "no-shaders", .captureCommands = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        const u64 version = scene.Get().version;
        const u64 geometry = scene.Get().geometryVersion;
        u32 poses = scene.Get().posedInstances[0].pose + scene.Get().posedInstances[1].pose;
        u64 casters = scene.Get().castersVersion;
        const auto frame = [&](u32 posed)
        {
            const u64 motion = scene.Get().motionVersion;
            scene.Update();
            const renderer::FrameResult result = runner.RenderFrame(scene.Get(), scene.Desc().camera);
            EXPECT(result.validationErrors.empty());
            const auto& stats = scene.GetFigureStats();
            EXPECT(stats.figures == 2 && stats.posed == posed && stats.skinnedVertices == posed * 3);
            EXPECT(stats.refits + stats.rebuilds == posed);
            EXPECT(stats.refitTriangles + stats.rebuildTriangles == posed);
            EXPECT(scene.Get().version == version && scene.Get().geometryVersion == geometry);
            // Shadow maps learn how far each part reaches as it is posed, and which were posed.
            const auto& bounds = scene.Get().posedInstances;
            EXPECT(bounds.size() == 2 && bounds[0].instance == 0 && bounds[1].instance == 1);
            EXPECT(bounds[0].pose + bounds[1].pose == poses + posed);
            poses = bounds[0].pose + bounds[1].pose;
            EXPECT((scene.Get().castersVersion > casters) == (posed > 0));
            casters = scene.Get().castersVersion;
            const auto find = [&](std::string_view name)
            {
                return std::ranges::find_if(result.commands, [&](const std::string& line)
                                            { return line.find(name) != std::string::npos; });
            };
            const auto skin = find("Figures.Skin");
            const auto blas = find("Figures.Blas");
            if (posed)
            {
                EXPECT(scene.Get().motionVersion > motion);
                const auto batch = find(std::format("BuildBlasBatch count {} refits {}", posed, stats.refits));
                const auto tlas = find("Dynamics.BuildTlas");
                EXPECT(skin < blas && blas < batch && batch < tlas && tlas != result.commands.end());
                EXPECT(airtest::CountLines(result.commands, "BuildBlasBatch count") == 1);
            }
            else
            {
                EXPECT(scene.Get().motionVersion == motion);
                EXPECT(skin == result.commands.end() && blas == result.commands.end());
                EXPECT(!airtest::ContainsLine(result.commands, "BuildBlasBatch count"));
            }
        };
        frame(2);
        EXPECT(scene.GetFigureStats().refits == 2);
        frame(0);
        scene.SetFigureTime(0, 0.11f);
        frame(1);
        EXPECT(scene.GetFigureStats().refits == 1);
        scene.SetFigureTime(0, 0.11f);
        frame(0);
        // Game-driven model matrices replace clip sampling until playback resumes.
        std::vector<gpu::JointMatrix> model(leg.skeleton.JointCount());
        renderer::ModelTransforms(leg.skeleton, leg.skeleton.rest, model);
        EXPECT(!scene.SetFigurePose(2, model));
        EXPECT(!scene.SetFigurePose(1, {model.data(), model.size() - 1}));
        auto invalid = model;
        invalid.back().row0.w = std::numeric_limits<float>::quiet_NaN();
        EXPECT(!scene.SetFigurePose(1, invalid));
        frame(0);
        EXPECT(scene.SetFigurePose(1, model));
        frame(1);
        const hlsl::float4 before = scene.Get().posedInstances[1].sphere;
        std::vector<JointPose> away = leg.skeleton.rest;
        away[0].translation.x += 4.0f; // the joints carry it, its instance's transform stays
        auto carried = model;
        renderer::ModelTransforms(leg.skeleton, away, carried);
        EXPECT(scene.SetFigurePose(1, carried));
        frame(1);
        const hlsl::float4 after = scene.Get().posedInstances[1].sphere;
        EXPECT(before.w > 0.0f && std::abs(after.x - before.x - 4.0f) < 1e-4f && std::abs(after.w - before.w) < 1e-4f);
        EXPECT(scene.SetFigurePose(1, model));
        frame(1);
        EXPECT(scene.SetFigurePose(1, model));
        frame(0);
        scene.SetFigureTime(1, 0.24f);
        scene.SetFigureTime(0, 0.85f); // well beyond the rebuild threshold
        frame(2);
        EXPECT(scene.GetFigureStats().rebuilds >= 1);
        scene.SetFigureTime(1, 0.25f);
        frame(1);
    }
    device->WaitIdle();
    EXPECT(!airtest::ContainsLine(device->TakeCapturedCommands(), "VALIDATION:"));
}

TEST(Animation_FiguresPreserveHeadingSocketsAndSharedRestMeshes)
{
    const Leg leg = MakeLeg(1, 0.5f, 0.5f);
    renderer::SceneDesc scene = FigureSceneDesc(leg);
    scene.instances = {{.mesh = 1}, {.mesh = 1}, {.mesh = 1}, {.mesh = 0}};
    scene.moverCount = 4;
    renderer::Figure first;
    first.levels = {{0, 1, 0.2f}, {1, 1, 0}};
    first.clip = 0;
    first.time = 1.25f;
    first.rootMotion = true;
    first.attachments.push_back({.instance = 3, .joint = leg.hips});
    renderer::Figure second;
    second.levels = {{2, 1, 0}};
    second.clip = 0;
    second.time = 0.75f;
    scene.figures = {first, second};
    EXPECT(renderer::Validate(scene).empty());
    renderer::FigurePose pose(scene, 0);
    pose.Evaluate(scene, first);
    EXPECT(Length(renderer::Translation(pose.JointTransform(leg.hips)) - float3(0, 1, 2.5f)) < 1e-5f);
    const renderer::FigureLayer layers[] = {{.clip = 0, .time = 0.1f},
                                            {.clip = 0, .time = 0.3f, .weight = 0.5f},
                                            {.clip = 0, .time = 0.4f, .weight = 0.25f, .additive = true}};
    pose.Evaluate(scene, second, layers);
    EXPECT(std::abs(pose.Local()[leg.hips].translation.z - 0.6f) < 1e-5f);
    scene.skeletons[0].parents[1] = 1;
    EXPECT(!renderer::Validate(scene).empty());
    scene.skeletons[0].parents[1] = 0;
    scene.meshes[1].influences[0].weights01 = 12;
    EXPECT(!renderer::Validate(scene).empty());
    scene.meshes[1].influences[0].weights01 = 65535;
    scene.clips[0].times[1] = 0;
    EXPECT(!renderer::Validate(scene).empty());
    scene.clips[0].times[1] = 1;
    scene.figures[0].attachments[0].instance = 2;
    EXPECT(!renderer::Validate(scene).empty());
    scene.figures[0].attachments[0].instance = 3;
    renderer::PoseFigures(scene);
    EXPECT(scene.instances.size() == 3 && scene.moverCount == 3 && renderer::Validate(scene).empty());
    EXPECT(scene.instances[0].mesh != scene.instances[1].mesh);
    const auto position = [&](u32 index)
    {
        const auto& instance = scene.instances[index];
        return renderer::TransformPoint(instance.transform, scene.meshes[instance.mesh].vertices[0].position);
    };
    EXPECT(Length(position(0) - float3(0, 1, 2.5f)) < 1e-5f);
    EXPECT(Length(position(1) - float3(0, 1, 1.5f)) < 1e-5f);
    EXPECT(Length(position(2) - position(0)) < 1e-5f);
}
