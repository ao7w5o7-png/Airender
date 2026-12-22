#pragma once

// One axle's suspension: what holds a wheel under the body. A wheel has a mass of its own on the tyre's
// spring below and the suspension's above (a quarter car), so kerbs, washboard and landings load the tyre
// and the body as they do in a car, and the links carry part of the tyre's horizontal force straight into
// the body (roll centre, anti-dive, anti-squat: W. F. Milliken and D. L. Milliken, Race Car Vehicle
// Dynamics, chapter 17).

namespace air::physics::road
{

struct SuspensionSetup
{
    float springRate = 26000.0f;    // at the wheel, N/m
    float bumpDamping = 1800.0f;    // at the wheel while it rises slowly, N s/m
    float reboundDamping = 3600.0f; // while it falls slowly, N s/m
    float damperKnee = 0.15f;       // m/s at which the damper's valves blow off
    float damperBlowOff = 0.4f;     // share of the damping rate left above the knee
    float bumpTravel = 0.085f;      // from the design position up to metal, m
    float droopTravel = 0.095f;     // from the design position down to full droop, m
    float bumpStopLength = 0.045f;  // the last part of the bump travel compresses a rubber stop, m
    float bumpStopRate = 40000.0f;  // its rate at first touch, N/m; ten times the force of that rate at metal
    float antiRollRate = 18000.0f;  // the anti-roll bar: N m per radian of roll between the two wheels
    float unsprungMass = 40.0f;     // wheel, tyre, hub, brake and half the links, kg per wheel
    float rollCentreHeight = 0.06f; // above the ground, m
    float antiPitchBraking = 0.2f;  // share of the axle's load transfer under braking that the links carry
    float antiPitchDriving = 0.0f;  // the same under drive
    float camber = -0.012f;         // rad at the design position; negative: the tops lean in
    float camberGain = -0.2f;       // rad per metre of bump travel
    float toe = 0.0f;               // rad per wheel; positive: the fronts of the wheels point in
};

// The force of spring, damper and bump stop that pushes body and wheel apart, N. `travel`: m from the
// design position, positive in bump; `rate`: m/s; `preload`: the spring's force at the design position.
float SuspensionForce(const SuspensionSetup& setup, float preload, float travel, float rate);
// The damper's part of it.
float DamperForce(const SuspensionSetup& setup, float rate);

} // namespace air::physics::road
