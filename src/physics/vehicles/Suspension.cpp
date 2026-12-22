#include "air/physics/vehicles/Suspension.h"

#include <algorithm>

namespace air::physics::road
{

float DamperForce(const SuspensionSetup& setup, float rate)
{
    const float slow = rate > 0.0f ? setup.bumpDamping : setup.reboundDamping;
    const float speed = rate > 0.0f ? rate : -rate;
    const float force = speed <= setup.damperKnee
                            ? slow * speed
                            : slow * (setup.damperKnee + setup.damperBlowOff * (speed - setup.damperKnee));
    return rate > 0.0f ? force : -force;
}

float SuspensionForce(const SuspensionSetup& setup, float preload, float travel, float rate)
{
    float force = preload + setup.springRate * travel + DamperForce(setup, rate);
    const float into = travel - (setup.bumpTravel - setup.bumpStopLength);
    if (into > 0.0f)
    {
        // A hollow rubber spring: soft at first touch, ten times the force of its first rate at metal.
        const float squeeze = std::min(into / setup.bumpStopLength, 1.0f);
        force += setup.bumpStopRate * into / (1.0f - 0.9f * squeeze);
    }
    return force;
}

} // namespace air::physics::road
