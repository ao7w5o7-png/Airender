#pragma once

// A tyre: the forces between a rolling wheel and the ground from how the contact patch slips.
//
// The steady force is the Magic Formula's curve (H. B. Pacejka, Tire and Vehicle Dynamics, 3rd ed.,
// section 4.3) over the theoretical slip, slip velocity over rolling speed, in both directions at once:
// the two slips are scaled by where each direction peaks, their length reads both curves (the similarity
// method of section 4.2.2; E. Bakker, L. Nyborg and H. B. Pacejka, SAE 870421), and the force turns from
// the stiffness-weighted direction of a gripping patch to straight against the slip velocity as the
// patch slides. Its parameters are things one can measure: friction at a load and how it falls with
// load, slip and cornering stiffness, the sliding share of the peak, the carcass's stiffness.
//
// The carcass follows the slip over a relaxation length (section 7.2: stiffness of the slip curve over
// the carcass's), integrated against the rolling speed. A wheel that does not roll therefore holds like
// a spring: a parked car stands on a slope without creeping, and nothing divides by a speed.

#include "air/physics/Dynamics.h"

namespace air::physics::road
{

struct TyreSetup
{
    // Shape.
    float radius = 0.316f;        // unloaded, m
    float rollingRadius = 0.307f; // distance travelled per radian of rotation, m
    float crownRadius = 0.0f;     // of the tread's cross-section, m (a motorcycle tyre rolls over it as it leans)

    // Carcass.
    float verticalStiffness = 210000.0f;     // N/m
    float verticalDamping = 500.0f;          // N s/m
    float longitudinalStiffness = 350000.0f; // of the contact patch against the rim, N/m
    float lateralStiffness = 130000.0f;      // N/m
    float standstillDamping = 0.35f;         // damping ratio of the load on those springs while not rolling

    // Friction on dry tarmac. The coefficients hold at the nominal load and fall with it.
    float nominalLoad = 4000.0f;          // N
    float peakFrictionLong = 1.15f;       // longitudinal force over load at its peak
    float peakFrictionLat = 1.05f;        // lateral
    float loadSensitivityLong = 0.08f;    // share of the peak lost per nominal load added
    float loadSensitivityLat = 0.14f;     //
    float slidingFrictionLong = 0.80f;    // a sliding tyre's share of the peak (a locked wheel)
    float slidingFrictionLat = 0.90f;     //
    float curvatureLong = -0.5f;          // the Magic Formula's E: below zero a sharper peak
    float curvatureLat = -0.8f;           //
    float slipStiffness = 22.0f;          // longitudinal force per unit slip, over load
    float corneringStiffness = 22.0f;     // the most lateral force per radian of slip angle, over nominal load
    float corneringStiffnessLoad = 2.0f;  // the load where it is reached, over nominal load
    float camberStiffness = 1.0f;         // lateral force per radian of camber, over load
    float pneumaticTrail = 0.035f;        // how far behind the contact's centre the lateral force acts, m
    float rollingResistanceFactor = 1.0f; // on the surface's coefficient (a car tyre's)
};

// The carcass's memory of the slip it has followed.
struct TyreState
{
    float slipLong = 0.0f; // -
    float slipLat = 0.0f;  // -
};

// How a wheel's contact patch moves, in the frame of the wheel's heading on the ground.
struct TyreMotion
{
    float load = 0.0f;         // N
    float forwardSpeed = 0.0f; // of the wheel's centre along its heading, m/s
    float lateralSpeed = 0.0f; // of the contact point across it, to the wheel's left (+x), m/s
    float rollingSpeed = 0.0f; // spin times rolling radius, m/s
    float camber = 0.0f;       // rad, positive when the wheel's top leans to its left
    Surface surface = Surface::Tarmac;
};

struct TyreForces
{
    // On the wheel at the contact point, N. The longitudinal force is
    // longitudinal + longitudinalDamping * (rolling speed - forward speed) with the rolling speed the wheel
    // has after the forces of this step, within the friction limit: Finish gives it.
    float longitudinal = 0.0f;
    float lateral = 0.0f;             // to the wheel's left
    float longitudinalDamping = 0.0f; // N s/m
    float peakLong = 0.0f;            // the most the patch can hold in each direction, N
    float peakLat = 0.0f;
    float trail = 0.0f;     // the lateral force acts this far behind the contact's centre, m
    float slipRatio = 0.0f; // (rolling speed - forward speed) / |forward speed|, as instruments read it
    float slipAngle = 0.0f; // rad, positive when the patch moves to the wheel's left
    float sliding = 0.0f;   // 0 gripping, 1 at the peak, above it sliding
};

class Tyre
{
public:
    Tyre() : Tyre(TyreSetup{}) {}
    explicit Tyre(const TyreSetup& setup);

    const TyreSetup& Setup() const { return mSetup; }

    // The load from how far the ground has pressed the tread in (m) and how fast (m/s), N.
    float Load(float deflection, float deflectionRate) const;
    // The moment that resists rolling under a load at a speed, N m.
    float RollingResistance(float load, float speed, Surface surface) const;

    // Lets the carcass follow the motion for dt seconds and gives the forces at its end.
    TyreForces Step(TyreState& state, const TyreMotion& motion, float dt) const;
    // The longitudinal force once the wheel's new rolling speed is known, and the lateral force with it
    // kept inside the friction limit.
    static void Finish(TyreForces& forces, float forwardSpeed, float rollingSpeed);

    // The steady forces at a slip ratio and a slip angle (rad): what Step settles at while rolling.
    TyreForces Steady(float load, float slipRatio, float slipAngle, float camber = 0.0f,
                      Surface surface = Surface::Tarmac) const;
    // The slip where each direction peaks at a load.
    float PeakSlipLong(float load, Surface surface = Surface::Tarmac) const;
    float PeakSlipLat(float load, Surface surface = Surface::Tarmac) const;
    // The relaxation lengths at a load, m.
    float RelaxationLong(float load) const;
    float RelaxationLat(float load) const;

private:
    // One direction's curve on one surface: the Magic Formula's C and where its peak lies.
    struct Curve
    {
        float shape = 1.5f;
        float curvature = 0.0f;
        float peakArgument = 1.0f;
    };
    struct Evaluation
    {
        float forceLong, forceLat, peakLong, peakLat, peakSlipLong, peakSlipLat, stiffnessLong, stiffnessLat, sliding;
    };
    Evaluation Evaluate(float load, Surface surface, float slipLong, float slipLat) const;
    float Trail(float load, float sliding) const;

    TyreSetup mSetup;
    Curve mLong[size_t(Surface::Count)];
    Curve mLat[size_t(Surface::Count)];
};

} // namespace air::physics::road
