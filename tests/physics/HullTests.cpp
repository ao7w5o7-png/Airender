#include "TestFramework.h"

#include "air/physics/vehicles/Hull.h"
#include "air/physics/vehicles/WaterWaves.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace air;
using namespace air::physics;

namespace
{
constexpr float kPi = 3.14159265f;
constexpr float kG = 9.80665f;
constexpr float kDegree = kPi / 180.0f;

bool Near(float a, float b, float tolerance)
{
    return std::abs(a - b) <= tolerance;
}

// A hull on a free body: what a vehicle does with a hull's loads, and nothing else.
struct HullRig
{
    Hull hull;
    Hull::State state;
    FreeBody body;
    HullLoads loads;
    double time = 0.0;

    // `centre`: the centre of mass in the hull's frame.
    HullRig(const HullShape& shape, const HullParameters& parameters, float mass, Vec3 inertia, Vec3 centre)
        : hull(shape, parameters, Pose{-centre, {}}, mass), state(hull.MakeState()),
          body(BodyState{.mass = mass, .inertia = inertia})
    {
    }
    // The centre of mass so that the hull floats at a draught, level.
    void Float(float draught, float centreHeight) { body.State().position = {0.0f, centreHeight - draught, 0.0f}; }
    void Step(const WaterSurface& water, float dt, Vec3 force = {}, Vec3 torque = {})
    {
        loads.Clear();
        hull.Evaluate(body.State(), water, time, dt, state, loads);
        const Vec3 allForce = loads.force + force;
        const Vec3 allTorque = loads.torque + torque;
        const AddedMassReaction reaction = SolveAddedMass(body.State(), loads.addedMass, allForce, allTorque);
        body.AddForce(allForce + reaction.force);
        body.AddTorque(allTorque + reaction.torque);
        body.Integrate(dt);
        time += dt;
    }
    // Starboard down positive, bow up positive, rad.
    float Heel() const
    {
        const Vec3 left = Rotate(body.State().orientation, kLeft);
        const Vec3 up = Rotate(body.State().orientation, kUp);
        return std::atan2(left.y, up.y);
    }
    float Trim() const { return std::asin(Rotate(body.State().orientation, kForward).y); }
};

// A prism: the same V section from end to end, wall sides.
HullShape MakePrism(float length, float beam, float deadrise, float depth, u32 stations)
{
    HullShape shape;
    shape.stations = stations;
    shape.points = 3;
    shape.chine = 1;
    shape.hardChine = true;
    shape.z.resize(stations);
    shape.x.assign(size_t(stations) * 3, 0.0f);
    shape.y.assign(size_t(stations) * 3, 0.0f);
    shape.separation.assign(stations, 0);
    shape.separation[0] = 1;
    for (u32 i = 0; i < stations; ++i)
    {
        shape.z[i] = length * float(i) / float(stations - 1);
        shape.x[size_t(i) * 3 + 1] = 0.5f * beam;
        shape.y[size_t(i) * 3 + 1] = 0.5f * beam * std::tan(deadrise);
        shape.x[size_t(i) * 3 + 2] = 0.5f * beam;
        shape.y[size_t(i) * 3 + 2] = depth;
    }
    return shape;
}

// Wigley's parabolic hull, wall-sided above its waterline.
HullShape MakeWigley(float length, float beam, float draught, u32 stations, u32 points)
{
    HullShape shape;
    shape.stations = stations;
    shape.points = points;
    shape.chine = points - 2;
    shape.hardChine = false;
    shape.z.resize(stations);
    shape.x.assign(size_t(stations) * points, 0.0f);
    shape.y.assign(size_t(stations) * points, 0.0f);
    shape.separation.assign(stations, 0);
    for (u32 i = 0; i < stations; ++i)
    {
        const float s = 2.0f * float(i) / float(stations - 1) - 1.0f;
        shape.z[i] = 0.5f * length * (s + 1.0f);
        for (u32 p = 0; p < points; ++p)
        {
            // The last point is the deck's edge, half a draught above the waterline.
            const float height = p + 1 < points ? draught * float(p) / float(points - 2) : 1.5f * draught;
            const float below = std::max(0.0f, 1.0f - height / draught);
            shape.x[size_t(i) * points + p] = p == 0 ? 0.0f : 0.5f * beam * (1.0f - s * s) * (1.0f - below * below);
            shape.y[size_t(i) * points + p] = height;
        }
    }
    return shape;
}
// A 10 m launch's moments of inertia: radii of gyration of a quarter of its length in pitch and yaw and of
// 1.2 m in roll (0.38 of its beam).
Vec3 LaunchInertia(float mass)
{
    return {mass * 2.6f * 2.6f, mass * 2.6f * 2.6f, mass * 1.2f * 1.2f};
}

// The period and the decay of a free oscillation recorded at a fixed step: from its upward zero crossings and
// the peaks between them.
struct Oscillation
{
    float period = 0.0f;    // s, the mean between upward crossings
    float decrement = 0.0f; // the mean natural logarithm of successive peaks' ratio
    int cycles = 0;
};
Oscillation Measure(std::vector<float>& record, float dt)
{
    // The integrated panel pressure settles slightly off the independent sections' equilibrium.
    // Measure the decay around the observed rest point so the offset cannot hide the later cycles.
    const float rest = record.back();
    for (float& displacement : record)
    {
        displacement -= rest;
    }
    Oscillation result;
    std::vector<float> crossings;
    std::vector<float> peaks;
    float peak = 0.0f;
    for (size_t i = 1; i < record.size(); ++i)
    {
        peak = std::max(peak, record[i]);
        if (record[i - 1] < 0.0f && record[i] >= 0.0f)
        {
            crossings.push_back((float(i - 1) + record[i - 1] / (record[i - 1] - record[i])) * dt);
            if (crossings.size() > 1)
            {
                if (peak < std::abs(record.front()) * 1e-5f)
                {
                    crossings.pop_back();
                    break;
                }
                peaks.push_back(peak);
            }
            peak = 0.0f;
        }
    }
    if (crossings.size() >= 2)
    {
        result.cycles = int(crossings.size()) - 1;
        result.period = (crossings.back() - crossings.front()) / float(result.cycles);
    }
    if (peaks.size() >= 2 && peaks.back() > 0.0f)
    {
        result.decrement = std::log(peaks.front() / peaks.back()) / float(peaks.size() - 1);
    }
    return result;
}
} // namespace

TEST(Hull_PanelsCloseTheirVolume)
{
    const HullShape shapes[] = {MakePlaningHull({}), MakeDisplacementHull({}), MakeFloatHull({}),
                                MakePrism(8.0f, 2.0f, 20.0f * kDegree, 1.2f, 9),
                                MakeWigley(10.0f, 1.0f, 0.625f, 33, 10)};
    for (const HullShape& shape : shapes)
    {
        EXPECT(shape.Validate()[0] == 0);
        HullParameters parameters;
        parameters.waveMaking = false;
        const Hull hull(shape, parameters, Pose{}, 1000.0f);
        const float scale = shape.Length() * shape.MaxHalfBreadth();
        EXPECT(Length(hull.AreaVectorSum()) < 1e-4f * scale);
        // The sections' areas against the panels' volume: the whole hull under water.
        const float whole = ComputeHydrostatics(shape, 100.0f).volume;
        EXPECT(Near(hull.EnclosedVolume(), whole, 0.015f * whole));
    }
    // The parabolic hull's volume is 4/9 of its block.
    const HullShape wigley = MakeWigley(10.0f, 1.0f, 0.625f, 65, 18);
    const Hydrostatics parabolic = ComputeHydrostatics(wigley, 0.625f);
    std::printf("  parabolic hull: volume %.4f m^3 (4/9 L B T = %.4f), waterplane %.4f m^2 (2/3 L B = %.4f)\n",
                parabolic.volume, 4.0f / 9.0f * 10.0f * 0.625f, parabolic.waterplaneArea, 2.0f / 3.0f * 10.0f);
    EXPECT(Near(parabolic.volume, 4.0f / 9.0f * 10.0f * 0.625f, 0.02f));
    EXPECT(Near(parabolic.waterplaneArea, 2.0f / 3.0f * 10.0f, 0.02f));
}

TEST(Hull_FloatsAtTheWaterlineOfItsSections)
{
    // A 7 t launch: the centre of mass over the centre of buoyancy floats it level at the draught its sections'
    // areas give.
    const HullShape shape = MakePlaningHull({});
    HullParameters parameters;
    const float mass = 7000.0f;
    const float draught = DraughtForVolume(shape, mass / parameters.waterDensity);
    const Hydrostatics level = ComputeHydrostatics(shape, draught);
    const Vec3 inertia = LaunchInertia(mass);
    HullRig rig(shape, parameters, mass, inertia, {0.0f, 1.0f, level.lcb});
    rig.Float(draught + 0.15f, 1.0f);
    const StillWater still;
    for (int i = 0; i < 240 * 30; ++i)
    {
        rig.Step(still, 1.0f / 240.0f);
    }
    const float settled = 1.0f - rig.body.State().position.y;
    std::printf(
        "  launch: design draught %.3f m, settled %.3f m, trim %.2f deg, heel %.2f deg, lcb %.2f m, GMt %.2f m\n",
        draught, settled, rig.Trim() / kDegree, rig.Heel() / kDegree, level.lcb, level.vcb + level.bmTransverse - 1.0f);
    EXPECT(Near(settled, draught, 0.01f));
    EXPECT(std::abs(rig.Trim()) < 0.3f * kDegree && std::abs(rig.Heel()) < 0.01f * kDegree);
    EXPECT(Length(rig.body.State().velocity) < 0.01f);
    EXPECT(Near(rig.loads.buoyancy, mass * kG, 0.002f * mass * kG));
    EXPECT(Near(rig.hull.DesignDraught(), draught, 1e-4f));

    // Weight moved 0.3 m forward trims it by the bow, as its longitudinal metacentre says.
    HullRig trimmed(shape, parameters, mass, inertia, {0.0f, 1.0f, level.lcb + 0.3f});
    trimmed.Float(draught, 1.0f);
    for (int i = 0; i < 240 * 40; ++i)
    {
        trimmed.Step(still, 1.0f / 240.0f);
    }
    const float metacentre = level.vcb + level.bmLongitudinal - 1.0f;
    std::printf("  0.3 m forward: trim %.2f deg, hydrostatics %.2f deg\n", trimmed.Trim() / kDegree,
                -std::atan(0.3f / metacentre) / kDegree);
    EXPECT(Near(trimmed.Trim(), -std::atan(0.3f / metacentre), 0.25f * std::atan(0.3f / metacentre)));
}

TEST(Hull_RollsPitchesAndHeavesWithThePeriodsOfItsSize)
{
    const HullShape shape = MakePlaningHull({});
    HullParameters parameters;
    const float mass = 7000.0f;
    const float height = 1.0f; // of the centre of mass over the keel
    const float draught = DraughtForVolume(shape, mass / parameters.waterDensity);
    const Hydrostatics level = ComputeHydrostatics(shape, draught);
    const Vec3 inertia = LaunchInertia(mass);
    const StillWater still;
    const float dt = 1.0f / 240.0f;
    const float weight = mass * kG;

    // Roll: heeled 10 degrees to starboard and let go.
    HullRig roll(shape, parameters, mass, inertia, {0.0f, height, level.lcb});
    roll.Float(draught, height);
    roll.body.State().orientation = FromAxisAngle(kForward, 10.0f * kDegree);
    EXPECT(Near(roll.Heel(), 10.0f * kDegree, 1e-4f));
    std::vector<float> record;
    for (int i = 0; i < 240 * 30; ++i)
    {
        roll.Step(still, dt);
        record.push_back(roll.Heel());
    }
    const Oscillation rolling = Measure(record, dt);
    const Matrix6& added = roll.hull.DesignAddedMass();
    const float rollStiffness = weight * (level.vcb + level.bmTransverse - height);
    const float rollPeriod = 2.0f * kPi * std::sqrt((inertia.z + float(added[5][5])) / rollStiffness);
    std::printf(
        "  roll: period %.2f s (stiffness and inertia: %.2f s), decrement %.2f over %d cycles, heel left %.2f deg\n",
        rolling.period, rollPeriod, rolling.decrement, rolling.cycles, roll.Heel() / kDegree);
    EXPECT(Near(rolling.period, rollPeriod, 0.12f * rollPeriod));
    // 2 to 4 s is what 9 to 12 m launches roll at; it dies away, but not in one swing.
    EXPECT(rolling.period > 1.8f && rolling.period < 4.0f);
    EXPECT(rolling.decrement > 0.1f && rolling.decrement < 2.5f);
    EXPECT(std::abs(roll.Heel()) < 0.3f * kDegree);

    // Heave: pressed 15 cm down.
    HullRig heave(shape, parameters, mass, inertia, {0.0f, height, level.lcb});
    heave.Float(draught + 0.15f, height);
    record.clear();
    const float rest = height - draught;
    for (int i = 0; i < 240 * 20; ++i)
    {
        heave.Step(still, dt);
        record.push_back(heave.body.State().position.y - rest);
    }
    const Oscillation heaving = Measure(record, dt);
    const float heaveStiffness = parameters.waterDensity * kG * level.waterplaneArea;
    const float heavePeriod = 2.0f * kPi * std::sqrt((mass + float(added[1][1])) / heaveStiffness);
    std::printf(
        "  heave: period %.2f s (stiffness and inertia: %.2f s), decrement %.2f over %d cycles, added mass %.0f kg\n",
        heaving.period, heavePeriod, heaving.decrement, heaving.cycles, added[1][1]);
    EXPECT(Near(heaving.period, heavePeriod, 0.2f * heavePeriod));
    EXPECT(heaving.decrement > 0.3f);

    // Pitch: the bow 4 degrees up.
    HullRig pitch(shape, parameters, mass, inertia, {0.0f, height, level.lcb});
    pitch.Float(draught, height);
    pitch.body.State().orientation = FromAxisAngle(kLeft, -4.0f * kDegree);
    EXPECT(Near(pitch.Trim(), 4.0f * kDegree, 1e-4f));
    record.clear();
    for (int i = 0; i < 240 * 20; ++i)
    {
        pitch.Step(still, dt);
        record.push_back(pitch.Trim());
    }
    const Oscillation pitching = Measure(record, dt);
    const float pitchStiffness = weight * (level.vcb + level.bmLongitudinal - height);
    const float pitchPeriod = 2.0f * kPi * std::sqrt((inertia.x + float(added[3][3])) / pitchStiffness);
    std::printf("  pitch: period %.2f s (stiffness and inertia: %.2f s), decrement %.2f over %d cycles\n",
                pitching.period, pitchPeriod, pitching.decrement, pitching.cycles);
    EXPECT(Near(pitching.period, pitchPeriod, 0.25f * pitchPeriod));
    EXPECT(pitching.decrement > 0.3f);
}
