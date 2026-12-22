#pragma once

// The road vehicles' set-ups: every number a vehicle is made of, with where it comes from.

#include "air/physics/World.h"
#include "air/physics/vehicles/Car.h"

namespace air::physics::road
{

// A compact European estate car of the 2010s: front-driven, 1354 kg, 103 kW.
CarSetup Estate();
// The reference chassis collision body, placed by its ground point at wheelbase centre.
BodyDesc EstateBody(Pose pose);

// The same body and tyres with the engine at the rear wheels, and at all four: what the drivetrain's other
// layouts do to the same reference car.
CarSetup EstateRearDriven();
CarSetup EstateAllWheelDriven();

} // namespace air::physics::road
