#pragma once

// Skeletal animation. ImportModel reads glTF skins and clips. FigurePose evaluates a character
// into reusable CPU storage. PoseFigures makes a fixed-time mesh snapshot for rendering.
//
// Units and conventions: metres, seconds, +y up; rotations are unit quaternions (x, y, z, w); transforms are
// row-major 3 x 4 like Instance::transform. A figure's space is its model's: the ground under it is y = 0.
//
// The data (SceneDesc::skeletons, skins, clips, figures; ImportModel fills them from a glTF file's skins and
// animations):
//   Skeleton  joints with names, parents and a rest pose
//   Skin      the joints a mesh is bound to (Mesh::skin, Mesh::influences: four joints a vertex)
//   Clip      key frames of joints' translations, rotations and scales
//   Figure    one animated character: levels of detail, each a run of instances (its parts: a mesh with a skin
//             and a material each), all of them movers (SceneDesc::firstMover)
//
// Describing a scene:
//   ImportModel(scene, "person.glb", options, &error);        // its figures come last and become movers
//   scene.figures[f].clip = FindClip(scene, "Walk");          // what it plays by itself, or kNoClip
//
// In a frame loop, keep a FigurePose per figure and call Evaluate each frame before SkinPart.
// For explicit poses, edit the local joint poses and use ModelTransforms / SkinningMatrices / SkinVertices.
// One set of clips serves every skeleton whose joints have its names (BindSkeleton): rotations come from the clip,
// bone lengths from the skeleton that plays it, the hips' way scaled by its hip height.

#include "air/core/Types.h"
#include "air/renderer/shader/HlslCompat.h"
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/SkinningShared.h"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace air::renderer
{

using float3 = hlsl::float3;

inline constexpr u32 kNoJoint = ~0u;
inline constexpr u32 kNoClip = ~0u;
inline constexpr u32 kNoSkin = ~0u;

// A rotation: v turns to q v q^-1. Unit length wherever one is a rotation.
struct Quaternion
{
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;
    bool operator==(const Quaternion&) const = default;
};
Quaternion Normalize(Quaternion q);         // the identity for a zero quaternion
Quaternion Conjugate(Quaternion q);         // a rotation's inverse
Quaternion Mul(Quaternion a, Quaternion b); // b first, then a
float3 Rotate(Quaternion q, float3 v);
// The shortest turn that takes direction `from` to direction `to` (neither needs unit length).
Quaternion RotationBetween(float3 from, float3 to);
// A turn of `radians` about `axis`, counterclockwise seen from its tip.
Quaternion AxisAngle(float3 axis, float radians);
// From a to b along the great arc at constant speed (t in 0 .. 1), the shorter way round. Made of halvings of the
// arc and a normalized lerp along what is left (within 0.01 degrees of the exact arc): no trigonometric function.
Quaternion Slerp(Quaternion a, Quaternion b, float t);

// A joint's transform relative to its parent (a root's: to the figure): scale, then rotation, then translation.
struct JointPose
{
    float3 translation;
    Quaternion rotation;
    float3 scale = {1.0f, 1.0f, 1.0f};
    bool operator==(const JointPose&) const = default;
};

// 3 x 4 transforms as gpu::JointMatrix (rows of four floats: what the palette holds).
gpu::JointMatrix IdentityMatrix();
gpu::JointMatrix ToMatrix(const JointPose& pose);
gpu::JointMatrix ToMatrix(const float (&transform)[3][4]);
void FromMatrix(const gpu::JointMatrix& m, float (&transform)[3][4]);
gpu::JointMatrix Mul(const gpu::JointMatrix& a, const gpu::JointMatrix& b); // b first, then a
gpu::JointMatrix Inverse(const gpu::JointMatrix& m);                        // (of an invertible one)
float3 TransformPoint(const gpu::JointMatrix& m, float3 p);
float3 Translation(const gpu::JointMatrix& m);
// The pose a matrix without shear is (a mirroring one gets a negative x scale).
JointPose ToPose(const gpu::JointMatrix& m);
bool HasShear(const gpu::JointMatrix& m); // by more than a thousandth of an axis: it is no pose

struct Skeleton
{
    std::string name;
    std::vector<std::string> jointNames;
    std::vector<u32> parents;    // kNoJoint: a root. A parent comes before its children.
    std::vector<JointPose> rest; // the pose without animation
    // The joint that carries the figure over the ground (its pelvis): what root motion follows and what scales a
    // clip to another skeleton's size. kNoJoint: none (the figure's motion over the ground stays in its pose).
    u32 hips = kNoJoint;

    u32 JointCount() const { return u32(parents.size()); }
    u32 FindJoint(std::string_view jointName) const; // kNoJoint: none of that name
};

// What binds a mesh to a skeleton: the joints its vertices follow, and per joint the transform from the mesh's
// space, as it was bound, into the joint's. Meshes bound alike share one.
struct Skin
{
    u32 skeleton = 0;                          // SceneDesc::skeletons
    std::vector<u32> joints;                   // palette entry -> joint of the skeleton
    std::vector<gpu::JointMatrix> inverseBind; // per palette entry
};

enum class ClipProperty : u8
{
    Translation,
    Rotation,
    Scale,
};
enum class ClipInterpolation : u8
{
    Step,   // a key's value holds until the next
    Linear, // (rotations: along the great arc)
    Cubic,  // glTF's cubic spline: each key has an in-tangent, a value and an out-tangent
};

// The keys of one property of one joint.
struct ClipTrack
{
    u32 joint = 0;
    ClipProperty property = ClipProperty::Translation;
    ClipInterpolation interpolation = ClipInterpolation::Linear;
    u32 timeArray = 0;  // Clip::timeArrays: its keys' times
    u32 firstValue = 0; // Clip::values: 3 floats a key, a rotation's 4 (x, y, z, w); three times as many if Cubic
};

// An animation of one skeleton's joints. A joint's property without a track stays at its rest pose.
struct Clip
{
    struct TimeArray
    {
        u32 first = 0; // in Clip::times
        u32 count = 0;
    };
    std::string name;
    u32 skeleton = 0;                  // SceneDesc::skeletons: the joints its tracks name
    float duration = 0.0f;             // seconds: its last key's time
    std::vector<TimeArray> timeArrays; // ascending key times; tracks keyed at the same times share one
    std::vector<float> times;          // seconds
    std::vector<float> values;
    std::vector<ClipTrack> tracks;
};

// How clips made for one skeleton play on another whose joints have the same names: people of different
// proportions, one set of clips. Rotations and scales are the clip's; translations are the target's own rest pose
// (its bone lengths), but for the hips, whose way from their rest place is scaled by the hip heights' ratio, so a
// longer-legged figure takes longer strides at the same cadence (and its root motion is longer by as much). The
// skeletons must be rigged alike: a joint's rotation means the same turn in both.
struct SkeletonBinding
{
    std::vector<u32> joints; // per joint of the clip's skeleton: the target's joint of that name, kNoJoint: none
    u32 hips = kNoJoint;     // of the clip's skeleton
    float hipScale = 1.0f;   // the target's hip height over the clip's skeleton's: how much longer its strides are
    // What the hips' translation from its rest is multiplied by: hipScale, in the units of the hips' parents (an
    // armature in centimetres under one skeleton, in metres under the other).
    float hipsLocalScale = 1.0f;
    float3 sourceHipsRest; // the hips' rest translation in the clip's skeleton
    u32 matched = 0;       // joints of the target that the clip's skeleton names too
};
SkeletonBinding BindSkeleton(const Skeleton& source, const Skeleton& target);

// The pose `clip` gives `skeleton` at `seconds` (clamped to 0 .. duration): every joint, those without tracks at
// rest. `pose` has skeleton.JointCount() entries. With a binding (BindSkeleton(the clip's skeleton, skeleton)) the
// clip is one made for another skeleton.
void SampleClip(const Clip& clip, const Skeleton& skeleton, float seconds, std::span<JointPose> pose,
                const SkeletonBinding* binding = nullptr);

// out = a where weight (times the joint's mask, if any) is 0, b where it is 1: a cross-fade. `out` may be `a` or
// `b`. A mask has a weight per joint (MakeJointMask).
void BlendPoses(std::span<JointPose> out, std::span<const JointPose> a, std::span<const JointPose> b, float weight,
                std::span<const float> mask = {});
// out = base with `weight` of what turns `reference` into `additive` laid over it (an additive clip against its
// reference pose: a lean, a breath, a recoil). `out` may be `base`.
void AddPose(std::span<JointPose> out, std::span<const JointPose> base, std::span<const JointPose> additive,
             std::span<const JointPose> reference, float weight, std::span<const float> mask = {});
// `inside` for `joint` and every joint below it, `outside` for the others (an upper body's mask from its first
// spine joint).
std::vector<float> MakeJointMask(const Skeleton& skeleton, u32 joint, float inside = 1.0f, float outside = 0.0f);

// Every joint's transform in the figure's space, from its pose.
void ModelTransforms(const Skeleton& skeleton, std::span<const JointPose> pose, std::span<gpu::JointMatrix> model);
// The palette a skin's vertices move by: model[joint] x inverseBind, per palette entry. Linear blend skinning with
// four influences. Matrix blending carries nonuniform scale and matches the source glTF.
void SkinningMatrices(const Skin& skin, std::span<const gpu::JointMatrix> model, std::span<gpu::JointMatrix> palette);
// The mesh posed on the CPU by the code the GPU runs (shader/Skinning.hlsli): the reference renderer's figures, the
// tests. `out` may not be `rest`.
void SkinVertices(std::span<const gpu::Vertex> rest, std::span<const gpu::SkinVertex> influences,
                  std::span<const gpu::JointMatrix> palette, std::span<gpu::Vertex> out);

// Root motion. A figure's frame on the ground: under its hips, turned about +y as they are turned from their rest.
struct GroundFrame
{
    float3 translation;  // y = 0
    Quaternion rotation; // about +y
};
GroundFrame Mul(const GroundFrame& a, const GroundFrame& b); // b first, then a
GroundFrame Inverse(const GroundFrame& f);
gpu::JointMatrix ToMatrix(const GroundFrame& f);
// Takes the hips' way over the ground out of a pose: returns the pose's ground frame and makes the pose relative
// to it (the hips over the figure's origin, their heading the rest pose's). The identity without Skeleton::hips.
GroundFrame ExtractRootMotion(const Skeleton& skeleton, std::span<JointPose> pose);
// How far a clip carries the figure between two times of its playback (seconds since it started, to >= from;
// looping: it starts again every `duration`), as a frame relative to the figure's at `from`: what to multiply the
// figure's transform by on the right. `scratch` has skeleton.JointCount() entries.
GroundFrame RootMotion(const Clip& clip, const Skeleton& skeleton, double from, double to, bool loop,
                       std::span<JointPose> scratch, const SkeletonBinding* binding = nullptr);

// Solvers: they change a pose and its model transforms together (the joint's rotation and everything below it), to
// be run after sampling and blending, before SkinningMatrices.

// Turns `joint` by `rotation` (in the figure's space, about the joint's own origin).
void RotateJoint(const Skeleton& skeleton, std::span<JointPose> pose, std::span<gpu::JointMatrix> model, u32 joint,
                 Quaternion rotation);

// Two bones (upper -> middle -> end: thigh, shin, foot; upper arm, forearm, hand) bent so that `end` reaches
// `target` (figure space): a foot on a step, a hand on a wheel. The middle joint bends in the plane it bends in
// already, or towards `pole` (a point in figure space the knee or elbow leans to) when one is given; a target out
// of reach leaves the limb stretched towards it. `end` keeps its orientation in the figure's space.
struct TwoBoneIk
{
    u32 upper = kNoJoint;
    u32 middle = kNoJoint;
    u32 end = kNoJoint;
    float3 target;
    float3 pole;
    bool usePole = false;
    float weight = 1.0f; // 0: the pose as it was
};
// False (and no change) unless middle is below upper and end below middle.
bool SolveTwoBoneIk(const Skeleton& skeleton, std::span<JointPose> pose, std::span<gpu::JointMatrix> model,
                    const TwoBoneIk& ik);

// A gaze: the last joint's `forward` axis (in that joint's own space) turned towards `target` (figure space), the
// turn shared out along a chain (a spine joint, the neck, the head): each joint takes its share of what is still
// missing, the last one all of it. Never more than maxRadians away from where the pose looked.
struct LookAtTarget
{
    static constexpr u32 kMaxJoints = 4;
    u32 joints[kMaxJoints] = {kNoJoint, kNoJoint, kNoJoint, kNoJoint}; // from the spine up; the last is the head
    float shares[kMaxJoints] = {1.0f, 1.0f, 1.0f, 1.0f};
    u32 jointCount = 0;
    float3 target;
    float3 forward = {0.0f, 0.0f, 1.0f};
    float maxRadians = 1.2f;
    float weight = 1.0f;
};
void SolveLookAt(const Skeleton& skeleton, std::span<JointPose> pose, std::span<gpu::JointMatrix> model,
                 const LookAtTarget& lookAt);

// Bounds. How far the vertices bound to each palette entry reach from its joint, in the joint's space at bind
// time (0: none bound to it): what PosedBounds needs of a mesh.
std::vector<float> JointReach(std::span<const gpu::Vertex> vertices, std::span<const gpu::SkinVertex> influences,
                              const Skin& skin);
// A sphere (xyz centre, w radius; the figure's space) that holds every vertex of the mesh in this pose: each
// vertex is a blend of points within its joints' reaches.
hlsl::float4 PosedBounds(const Skin& skin, std::span<const float> reach, std::span<const gpu::JointMatrix> model);

// A level of detail of a figure: a run of consecutive instances, its parts at that detail.
struct FigureLevel
{
    u32 firstInstance = 0;
    u32 instanceCount = 0;
    // Shown while the figure covers at least this share of the view's height (its bounding sphere's diameter over
    // the view's height at its distance), and no finer level is shown. The last level's is 0: to the horizon.
    float coverage = 0.0f;
};

// A mover carried by a joint (a socket): `transform` places it in the joint's space.
struct FigureAttachment
{
    u32 instance = 0; // a mover outside the figure's levels
    u32 joint = 0;
    float transform[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
};

// One animated character. Its instances (all levels', in order, one run) are movers and stand where the figure
// does. The first part supplies the object-to-world transform for the entire figure.
struct Figure
{
    std::string name;
    u32 skeleton = 0;                // SceneDesc::skeletons
    std::vector<FigureLevel> levels; // finest first
    // Sample this clip (kNoClip for rest) at time in seconds. The caller advances time by speed * dt.
    u32 clip = kNoClip;
    float time = 0.0f;
    float speed = 1.0f;
    bool loop = true;
    // The hips' way over the ground (Skeleton::hips) is taken out of every pose the scene samples; a figure that
    // plays its own clip walks it (the scene moves the figure), one the game drives is moved by the game
    // (RootMotion says how far).
    bool rootMotion = false;
    std::vector<FigureAttachment> attachments;

    u32 FirstInstance() const { return levels.empty() ? 0u : levels.front().firstInstance; }
    u32 InstanceCount() const; // of all levels
};

// A clip at a time with a weight: what FigurePose::Evaluate blends, in order. The first layer is the base (its
// weight counts as 1); each later one is cross-faded over the result by its weight, or added to it.
struct FigureLayer
{
    u32 clip = kNoClip; // SceneDesc::clips: of the figure's skeleton, or of one bound to it by name
    float time = 0.0f;  // seconds into the clip (clamped; the game wraps a loop)
    float weight = 1.0f;
    bool additive = false;       // laid over as the clip's difference from its first frame
    std::span<const float> mask; // per joint of the figure's skeleton, or empty; must outlive the figure's use
};
inline constexpr u32 kMaxFigureLayers = 8;
inline constexpr u32 kMaxFigureIk = 4;

// The GPU update path currently uses the rebuild budget and build flag. Coverage settings are reserved.
struct FigureSettings
{
    // Levels of detail by the figure's coverage (FigureLevel::coverage), switched with this hysteresis (a level
    // is left only once the coverage is this share beyond its threshold). forceLevel: every figure at that level
    // (clamped to its levels), kNoLevel: by coverage.
    static constexpr u32 kNoLevel = ~0u;
    float levelHysteresis = 0.15f;
    u32 forceLevel = kNoLevel;
    // How often a figure is posed on the GPU: every frame while it covers at least rateCoverage[0] of the view's
    // height, every 2nd frame down to rateCoverage[1], every 4th below (its transform still moves every frame).
    // forceRate 1, 2 or 4: every figure at that rate; 0: by coverage.
    float rateCoverage[2] = {0.12f, 0.04f};
    u32 forceRate = 0;
    // A part's BLAS is refit to each pose, and built again once a joint has moved further than this share of the
    // figure's size from where it was when the BLAS was built (0: every pose builds it again; a huge value: refits
    // only), at most this many triangles' worth of builds a frame (the nearest figures first; the others refit
    // until their turn).
    float rebuildDistance = 0.25f;
    u32 rebuildTriangles = 60000;
    bool fastTrace = false; // the BLAS's build flag: prefer fast trace over fast build
};

// Last submitted frame. Memory counts exclude scratch and the shared mesh buffers.
struct FigureStats
{
    u32 figures = 0;
    u32 visible = 0;
    u32 joints = 0;          // of the visible figures
    u32 posed = 0;           // figures skinned this frame
    u32 skinnedVertices = 0; // vertices Figures.Skin wrote
    u32 refits = 0;          // BLAS refit
    u32 rebuilds = 0;        // BLAS built again
    u32 refitTriangles = 0;
    u32 rebuildTriangles = 0;
    u32 levelSwitches = 0;
    u32 levels[4] = {};  // visible figures per level of detail (the last entry: level 3 and beyond)
    u32 rates[3] = {};   // visible figures posed every frame, every 2nd, every 4th
    double cpuMs = 0.0;  // Pose sampling, scheduling and palette uploads on the frame thread (wall time)
    u64 vertexBytes = 0; // skinned vertices and previous positions, all levels
    u64 blasBytes = 0;   // their BLAS
    u64 sharedBytes = 0; // the skins' influences (the rest vertices and indices are the meshes')
};

struct SceneDesc;
struct Mesh;
// Call after the generic instance and mover checks in Validate.
std::string ValidateAnimation(const SceneDesc& scene);

// Construct after the scene is complete. Each character owns its workspace. Do not change the scene's
// skeletons or skins during playback. Evaluate and SkinPart allocate nothing. Layers override the default
// clip. For custom layers with rootMotion enabled the caller places the figure using RootMotion.
class FigurePose
{
public:
    FigurePose(const SceneDesc& scene, u32 skeleton);
    void Evaluate(const SceneDesc& scene, const Figure& figure, std::span<const FigureLayer> layers = {},
                  std::span<const TwoBoneIk> ik = {}, const LookAtTarget* lookAt = nullptr);
    void SkinPart(const SceneDesc& scene, const Mesh& mesh, std::span<gpu::Vertex> vertices);
    const gpu::JointMatrix& Transform() const { return mTransform; }
    gpu::JointMatrix JointTransform(u32 joint) const { return Mul(mTransform, mModel[joint]); }
    std::span<const JointPose> Local() const { return mLocal; }
    std::span<const gpu::JointMatrix> Model() const { return mModel; }

private:
    u32 mSkeleton;
    std::vector<JointPose> mLocal;
    std::vector<JointPose> mSample;
    std::vector<JointPose> mReference;
    std::vector<gpu::JointMatrix> mModel;
    std::vector<gpu::JointMatrix> mPalette;
    std::vector<SkeletonBinding> mBindings;
    gpu::JointMatrix mTransform = IdentityMatrix();
};

// The first clip of that name on the requested skeleton (kNoJoint for any), or kNoClip.
u32 FindClip(const SceneDesc& scene, std::string_view name, u32 skeleton = ~0u);
// Makes every figure's meshes what its pose makes of them: each part instance gets a mesh of its own, skinned on
// the CPU at the figure's clip and time (Figure::clip, time; root motion moved into its instances' transforms),
// its coarser levels' instances are removed and the scene has no figures any more. What the reference renderer
// draws. Requires a validated description.
void PoseFigures(SceneDesc& scene);

} // namespace air::renderer
