#include "air/physics/vehicles/Tyre.h"

#include "air/physics/vehicles/RoadSurface.h"

#include <algorithm>
#include <cmath>

namespace air::physics::road
{
namespace
{
constexpr float kPi = 3.14159265358979f;
// Below this rolling speed the slip that bounds the carcass's memory is taken against it instead: a locked
// wheel that still slides fast is deep in its curve, one that has almost stopped holds at the peak.
constexpr float kStickSpeed = 1.0f; // m/s
// The standstill damping fades out over this speed: a rolling tyre damps itself through its relaxation.
constexpr float kDampingSpeed = 2.5f; // m/s
// Rolling resistance grows with speed: f = f0 (1 + v / 44.7 m/s), Gillespie's (4-14) with v in mph over 100.
constexpr float kRollingResistanceSpeed = 44.7f; // m/s
constexpr float kMinLoad = 1.0f;                 // N: below it the tyre is off the ground

// The Magic Formula's curve over the slip in units of the slip at its peak: 0 at 0, 1 at 1, the sliding
// share at infinity.
float MagicCurve(float shape, float curvature, float peakArgument, float slip)
{
    const float x = slip * peakArgument;
    return std::sin(shape * std::atan(x - curvature * (x - std::atan(x))));
}

// Where x - E (x - atan x) reaches tan(pi / 2C): the argument at which the curve peaks.
float PeakArgument(float shape, float curvature)
{
    const float target = std::tan(kPi / (2.0f * shape));
    float low = 0.0f, high = std::max(4.0f * target, 1.0f);
    for (int i = 0; i < 48; ++i)
    {
        const float mid = 0.5f * (low + high);
        (mid - curvature * (mid - std::atan(mid)) < target ? low : high) = mid;
    }
    return 0.5f * (low + high);
}

float Smoothstep(float a, float b, float x)
{
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
} // namespace

Tyre::Tyre(const TyreSetup& setup) : mSetup(setup)
{
    for (size_t i = 0; i < size_t(Surface::Count); ++i)
    {
        const SurfaceProperties& surface = PropertiesOf(Surface(i));
        // sin(C pi / 2) is the share of the peak a sliding tyre keeps. A share of one has no peak to slide
        // past; 0.98 keeps one, far out.
        const auto shape = [&](float sliding)
        { return 2.0f - (2.0f / kPi) * std::asin(std::clamp(sliding * surface.slidingGrip, 0.3f, 0.98f)); };
        mLong[i].shape = shape(setup.slidingFrictionLong);
        mLong[i].curvature = setup.curvatureLong;
        mLong[i].peakArgument = PeakArgument(mLong[i].shape, mLong[i].curvature);
        mLat[i].shape = shape(setup.slidingFrictionLat);
        mLat[i].curvature = setup.curvatureLat;
        mLat[i].peakArgument = PeakArgument(mLat[i].shape, mLat[i].curvature);
    }
}

float Tyre::Load(float deflection, float deflectionRate) const
{
    if (deflection <= 0.0f)
    {
        return 0.0f;
    }
    return std::max(0.0f, mSetup.verticalStiffness * deflection + mSetup.verticalDamping * deflectionRate);
}

float Tyre::RollingResistance(float load, float speed, Surface surface) const
{
    const float coefficient = PropertiesOf(surface).rollingResistance * mSetup.rollingResistanceFactor *
                              (1.0f + std::abs(speed) / kRollingResistanceSpeed);
    return coefficient * load * mSetup.rollingRadius;
}

Tyre::Evaluation Tyre::Evaluate(float load, Surface surface, float slipLong, float slipLat) const
{
    const SurfaceProperties& ground = PropertiesOf(surface);
    const Curve& curveLong = mLong[size_t(surface)];
    const Curve& curveLat = mLat[size_t(surface)];
    const float relative = load / mSetup.nominalLoad;
    Evaluation e{};
    e.peakLong = load * ground.grip * mSetup.peakFrictionLong *
                 std::max(0.3f, 1.0f - mSetup.loadSensitivityLong * (relative - 1.0f));
    e.peakLat = load * ground.grip * mSetup.peakFrictionLat *
                std::max(0.3f, 1.0f - mSetup.loadSensitivityLat * (relative - 1.0f));
    e.stiffnessLong = mSetup.slipStiffness * load * ground.stiffness;
    e.stiffnessLat = mSetup.corneringStiffness * mSetup.nominalLoad *
                     std::sin(2.0f * std::atan(relative / mSetup.corneringStiffnessLoad)) * ground.stiffness;
    // The curve's stiffness at zero slip is C x_m D / s_m: that places the peak.
    e.peakSlipLong = curveLong.peakArgument * curveLong.shape * e.peakLong / e.stiffnessLong;
    e.peakSlipLat = curveLat.peakArgument * curveLat.shape * e.peakLat / e.stiffnessLat;

    const float normalLong = slipLong / e.peakSlipLong;
    const float normalLat = slipLat / e.peakSlipLat;
    const float slip = std::sqrt(normalLong * normalLong + normalLat * normalLat);
    e.sliding = slip;
    if (slip < 1e-5f)
    {
        e.forceLong = e.stiffnessLong * slipLong;
        e.forceLat = e.stiffnessLat * slipLat;
        return e;
    }
    // Each direction's curve read at the combined slip gives an ellipse of forces; the force points where
    // the patch's stiffness sends it while it grips and against the slip velocity once it slides.
    const float alongLong = e.peakLong * MagicCurve(curveLong.shape, curveLong.curvature, curveLong.peakArgument, slip);
    const float alongLat = e.peakLat * MagicCurve(curveLat.shape, curveLat.curvature, curveLat.peakArgument, slip);
    const float secantLong = alongLong / e.peakSlipLong;
    const float secantLat = alongLat / e.peakSlipLat;
    const float slides = Smoothstep(0.5f, 3.0f, slip);
    const float secantMean = 0.5f * (secantLong + secantLat);
    const float directionLong = slipLong * (secantLong + (secantMean - secantLong) * slides);
    const float directionLat = slipLat * (secantLat + (secantMean - secantLat) * slides);
    const float a = directionLong / alongLong;
    const float b = directionLat / alongLat;
    const float scale = 1.0f / std::sqrt(a * a + b * b);
    e.forceLong = directionLong * scale;
    e.forceLat = directionLat * scale;
    return e;
}

float Tyre::Trail(float load, float sliding) const
{
    // The lateral force's arm shrinks as the patch's rear lets go and has gone past the peak (Pacejka's
    // cosine form of the pneumatic trail, with its usual shape of 1.2 and a zero near twice the peak slip).
    const float trail = mSetup.pneumaticTrail * std::sqrt(std::max(load, 0.0f) / mSetup.nominalLoad);
    return trail * std::max(0.0f, std::cos(1.2f * std::atan(1.9f * sliding)));
}

float Tyre::PeakSlipLong(float load, Surface surface) const
{
    return Evaluate(load, surface, 0.0f, 0.0f).peakSlipLong;
}

float Tyre::PeakSlipLat(float load, Surface surface) const
{
    return Evaluate(load, surface, 0.0f, 0.0f).peakSlipLat;
}

float Tyre::RelaxationLong(float load) const
{
    return std::max(0.02f, mSetup.slipStiffness * load / mSetup.longitudinalStiffness);
}

float Tyre::RelaxationLat(float load) const
{
    const float stiffness = mSetup.corneringStiffness * mSetup.nominalLoad *
                            std::sin(2.0f * std::atan(load / (mSetup.nominalLoad * mSetup.corneringStiffnessLoad)));
    return std::max(0.02f, stiffness / mSetup.lateralStiffness);
}

TyreForces Tyre::Step(TyreState& state, const TyreMotion& motion, float dt) const
{
    TyreForces forces;
    const float slipSpeedLong = motion.forwardSpeed - motion.rollingSpeed;
    const float slipSpeedLat = motion.lateralSpeed;
    const float travel = std::max(std::abs(motion.forwardSpeed), 0.1f);
    forces.slipRatio = (motion.rollingSpeed - motion.forwardSpeed) / travel;
    forces.slipAngle = std::atan2(motion.lateralSpeed, travel);
    if (motion.load < kMinLoad)
    {
        state = {};
        return forces;
    }

    // The carcass follows the slip velocity and forgets over a relaxation length of rolling: an implicit
    // step, stable at any speed. A wheel that does not roll only integrates: the patch sticks.
    const float rolling = std::abs(motion.rollingSpeed);
    const float relaxationLong = RelaxationLong(motion.load);
    const float relaxationLat = RelaxationLat(motion.load);
    // Camber pulls a rolling tyre sideways as a slip angle of camber stiffness over cornering stiffness
    // would: it needs rolling to build up, like any lateral force.
    const float corneringStiffness = relaxationLat * mSetup.lateralStiffness;
    const float camberSlip = mSetup.camberStiffness * motion.load / corneringStiffness * motion.camber;
    state.slipLong = (state.slipLong - dt * slipSpeedLong / relaxationLong) / (1.0f + dt * rolling / relaxationLong);
    state.slipLat = (state.slipLat + dt * (rolling * camberSlip - slipSpeedLat) / relaxationLat) /
                    (1.0f + dt * rolling / relaxationLat);

    Evaluation e = Evaluate(motion.load, motion.surface, state.slipLong, state.slipLat);
    // The patch cannot remember more slip than it has: past the peak the memory is bounded by the slip of
    // the motion itself, so a wheel that locked does not stay wound up when the car has stopped.
    const float against = std::max(rolling, kStickSpeed);
    const float motionLong = slipSpeedLong / (against * e.peakSlipLong);
    const float motionLat = (slipSpeedLat - rolling * camberSlip) / (against * e.peakSlipLat);
    const float bound = std::max(1.0f, std::sqrt(motionLong * motionLong + motionLat * motionLat));
    if (e.sliding > bound)
    {
        const float scale = bound / e.sliding;
        state.slipLong *= scale;
        state.slipLat *= scale;
        e = Evaluate(motion.load, motion.surface, state.slipLong, state.slipLat);
    }

    // At a standstill the carcass is a spring under the load it carries: damp it as one. A patch that
    // travels, rolling or sliding, has left that state.
    const float speed = std::max(std::hypot(motion.forwardSpeed, motion.lateralSpeed), rolling);
    const float fade = speed < kDampingSpeed ? 0.5f * (1.0f + std::cos(kPi * speed / kDampingSpeed)) : 0.0f;
    const float carried = motion.load / Length(kGravity);
    const float dampingLong = 2.0f * mSetup.standstillDamping * std::sqrt(mSetup.longitudinalStiffness * carried);
    const float dampingLat = 2.0f * mSetup.standstillDamping * std::sqrt(mSetup.lateralStiffness * carried);

    forces.longitudinal = e.forceLong;
    forces.lateral = e.forceLat - fade * dampingLat * slipSpeedLat;
    forces.longitudinalDamping = fade * dampingLong;
    forces.peakLong = e.peakLong;
    forces.peakLat = e.peakLat;
    forces.trail = Trail(motion.load, e.sliding);
    forces.sliding = e.sliding;
    return forces;
}

void Tyre::Finish(TyreForces& forces, float forwardSpeed, float rollingSpeed)
{
    forces.longitudinal += forces.longitudinalDamping * (rollingSpeed - forwardSpeed);
    forces.longitudinalDamping = 0.0f;
    if (forces.peakLong <= 0.0f || forces.peakLat <= 0.0f)
    {
        forces.longitudinal = forces.lateral = 0.0f;
        return;
    }
    const float a = forces.longitudinal / forces.peakLong;
    const float b = forces.lateral / forces.peakLat;
    const float used = a * a + b * b;
    if (used > 1.0f)
    {
        const float scale = 1.0f / std::sqrt(used);
        forces.longitudinal *= scale;
        forces.lateral *= scale;
    }
}

TyreForces Tyre::Steady(float load, float slipRatio, float slipAngle, float camber, Surface surface) const
{
    TyreForces forces;
    forces.slipRatio = slipRatio;
    forces.slipAngle = slipAngle;
    if (load < kMinLoad)
    {
        return forces;
    }
    // Slip velocity over rolling speed: the rolling speed is (1 + slip ratio) of the forward speed.
    const float rolling = std::max(1.0f + slipRatio, 1e-4f);
    const float camberSlip = mSetup.camberStiffness * load / (RelaxationLat(load) * mSetup.lateralStiffness) * camber;
    const Evaluation e = Evaluate(load, surface, slipRatio / rolling, camberSlip - std::tan(slipAngle) / rolling);
    forces.longitudinal = e.forceLong;
    forces.lateral = e.forceLat;
    forces.peakLong = e.peakLong;
    forces.peakLat = e.peakLat;
    forces.trail = Trail(load, e.sliding);
    forces.sliding = e.sliding;
    return forces;
}

} // namespace air::physics::road
