#pragma once

// A hull in the water: the forces on a boat's hull or a seaplane's float from its own shape.
//
// The shape is a lines plan: stations along the hull, each a half-section from the keel to the sheer. From it:
//
// - Hydrostatics: the pressure rho g (depth) integrated over the hull's panels, each clipped at the water's
//   surface where it stands (waves included: the pressure under a wave is taken as hydrostatic under its own
//   surface, the Froude-Krylov force without the decay of the wave's pressure with depth). Buoyancy, trim,
//   righting moments and the waves' heave, pitch and roll forcing all come from this integral.
// - The water's momentum, by sections (strip theory in the time domain, after Zarnick 1978 and Keuning 1994):
//   every half-section is a plate of the wetted chord's width that drives the water with the velocity normal
//   to it; the water it moves has the momentum (pi / 4) rho w^2 V a side. The rate of change of that momentum
//   is the force: where sections enter the water (slamming), where the wetted width grows along a hull that
//   runs through the water (planing lift, and the side force of a hull that slips sideways), and where the
//   hull accelerates (added mass). The last is handed back as a matrix: a force that depends on the body's
//   own acceleration cannot be added explicitly without going unstable, so the vehicle solves
//   (M + A) a = F and adds -A a (see SolveAddedMass).
// - Viscous forces: skin friction on the wetted panels (ITTC 1957), cross-flow drag of the sections against
//   vertical and sideways motion, and a linear damping for the waves a heaving and rolling section radiates.
// - Behind a transom or a float's step the water's level falls with the speed until the face runs dry, and
//   the hollow closes again some beams behind: an afterbody rides in it.
// - Wave-making resistance of the displaced volume by Michell's thin-ship integral over the hull's own
//   offsets, tabulated once, plus the pressure that is missing on a transom that runs dry.
//
// Axes: hull coordinates are a body's (Math.h): x to port, y up, z forward; a Pose mounts the hull on its body.

#include "air/physics/Dynamics.h"

#include <array>
#include <vector>

namespace air::physics
{

inline constexpr float kSeaWaterDensity = 1025.0f;    // kg/m^3: sea water of 35 g/kg at 15 C (ITTC 7.5-02-01-03)
inline constexpr float kSeaWaterViscosity = 1.19e-6f; // m^2/s, kinematic, the same water
inline constexpr float kSeaLevelAirDensity = 1.225f;  // kg/m^3, ISA

// A lines plan. Stations run from the stern forward; each half-section has the same number of points, from
// the keel (first) to the sheer (last), on the port side (x >= 0): the starboard side is its mirror image.
struct HullShape
{
    u32 stations = 0;
    u32 points = 0;
    // The point where the bottom ends: the chine of a planing hull, the turn of the bilge of a round one.
    u32 chine = 1;
    // Whether water leaves the hull at the chine when it planes (a sharp chine) or follows the side up.
    bool hardChine = true;
    std::vector<float> z; // [stations] m, not decreasing
    std::vector<float> x; // [stations * points] half-breadths, m, >= 0
    std::vector<float> y; // [stations * points] heights, m
    // [stations] 1 where the water leaves the bottom behind this station: a transom, a float's step. A step is
    // two stations at the same z, the forward one marked.
    std::vector<u8> separation;

    float X(u32 station, u32 point) const { return x[size_t(station) * points + point]; }
    float Y(u32 station, u32 point) const { return y[size_t(station) * points + point]; }
    float Length() const { return stations > 0 ? z[stations - 1] - z[0] : 0.0f; }
    float MaxHalfBreadth() const;
    // What is wrong with the plan (empty: nothing).
    const char* Validate() const;
};

// A hard-chine planing hull with a deep V: straight sections from the keel to the chine and from the chine to
// the sheer. Lengths in metres, angles in radians; the origin is on the keel's baseline under the transom.
struct PlaningHullDesc
{
    float length = 10.0f;          // transom to stem
    float chineBeam = 2.8f;        // across the chines, aft of the bow
    float sheerBeam = 3.2f;        // across the deck edge
    float transomDeadrise = 0.31f; // rad
    float midDeadrise = 0.38f;     // rad, at the middle of the length
    float depth = 1.6f;            // keel to sheer at the transom
    float bowDepth = 2.0f;         // keel baseline to sheer at the stem
    float forefootStart = 0.55f;   // the share of the length from the transom where the keel starts to rise
    float stemHeight = 1.0f;       // of the keel at the stem above the baseline
    float bowStart = 0.45f;        // the share of the length from where the chines draw in
    float chineRise = 0.55f;       // how much higher the chine is at the stem than at the middle
    float transomTaper = 0.95f;    // the chine beam at the transom over the full chine beam
    u32 stations = 25;
};
HullShape MakePlaningHull(const PlaningHullDesc& desc);

// A round-bilge displacement hull: sections of a superellipse between the keel and the deck, the keel rising
// to the waterline at the stern (a cruiser stern over the propeller) and at the stem.
struct DisplacementHullDesc
{
    float length = 22.0f;    // overall
    float beam = 6.0f;       // at the deck amidships
    float depth = 3.0f;      // keel to deck amidships
    float draught = 1.35f;   // of the design waterline over the keel amidships
    float bilge = 2.6f;      // the sections' exponent: 2 an ellipse, larger a squarer bilge
    float entrance = 0.42f;  // the share of the length the bow takes to fair in
    float run = 0.38f;       // the share of the length the stern takes
    float sternRise = 1.15f; // of the keel at the stern, as a share of the draught (over 1: clear of the water)
    float sternBeam = 0.72f; // the beam at the stern over the beam amidships
    float sheer = 0.5f;      // m the deck rises towards the bow
    u32 stations = 29;
    u32 points = 8;
};
HullShape MakeDisplacementHull(const DisplacementHullDesc& desc);

// A seaplane float: a V forebody that planes, a step, an afterbody whose keel rises to the stern, a flat deck.
struct FloatHullDesc
{
    float length = 6.4f;
    float beam = 0.88f;         // across the chines at the step
    float depth = 0.74f;        // keel to deck at the step
    float stepPosition = 0.46f; // the share of the length from the stern where the step is
    float stepHeight = 0.045f;  // m
    float deadrise = 0.44f;     // rad, of the forebody at the step
    float bowDeadrise = 0.87f;  // rad, at the bow
    float afterbodyDeadrise = 0.38f;
    float afterbodyKeelAngle = 0.13f; // rad: the afterbody's keel rises aft at this angle from the forebody's
    float bowRise = 0.42f;            // m the keel rises at the bow
    float sternBeam = 0.25f;          // the beam at the stern over the beam at the step
    u32 stations = 23;
};
HullShape MakeFloatHull(const FloatHullDesc& desc);

// Points of a hull's surface in its own frame, both sides, at most `maxPoints`: what a collision shape (a
// convex hull) is made from.
std::vector<Vec3> HullOutline(const HullShape& shape, u32 maxPoints = 96);

// The hydrodynamic coefficients, each as published.
struct HullParameters
{
    float waterDensity = kSeaWaterDensity;
    float viscosity = kSeaWaterViscosity;
    // The water piles up ahead of a section entering it: the wetted chord over the chord below the undisturbed
    // surface (Wagner 1932: pi / 2). It applies at planing speeds; a hull at rest floats at its own waterline.
    float pileUp = 1.5707963f;
    // The speed coefficients v / sqrt(g B) between which the pile-up and the chine's separation set in.
    float planingStart = 0.5f;
    float planingFull = 1.5f;
    // The sections' cross-flow drag coefficients: against motion along the hull's y (Zarnick 1978: 1.0 times
    // the cosine of the deadrise, Shuford's value for V sections) and along its x (a section broadside on:
    // 0.8 to 1.2 for ship sections, Hoerner 1965).
    float verticalDrag = 1.0f;
    float lateralDrag = 1.0f;
    // The waves a heaving and rolling hull radiates, as a damping: a section's is rho g^2 a^2 / w^3, a the
    // amplitude of the waves it sends out per unit of its motion (Newman 1977, section 6.18). a is taken as a
    // pulsating strip's of the section's waterline breadth 2 b at its mean draught T: 2 sin(k b) exp(-k T)
    // heaving, (2 / k) (sin(k b) - k b cos(k b)) exp(-k T) rolling, k = w^2 / g. A time-domain model has no
    // frequency: w is the hull's natural frequency of each motion (where damping matters), so the memory of
    // the radiated waves (Cummins 1962) is left out. This scales it (0: none).
    float radiationDamping = 1.0f;
    // Roughness allowance on the ITTC 1957 friction line, and the hull's form factor on it.
    float roughness = 0.0004f;
    float formFactor = 0.0f;
    // The pressure falls to the air's at a dry transom: the sections' loads ahead of it are reduced by
    // tanh(2.5 x / (a B Cv)), a = 0.34 (Garme 2005).
    float transomReduction = 0.34f;
    // The transom-draught Froude number at which the transom runs dry (Doctors 2003; Maki et al. 2006: 2.5).
    float transomDryFroude = 2.5f;
    // Where a half-section's load acts along its wetted chord from the keel (0.5: the middle).
    float loadCentre = 0.5f;
    // Surge added mass over the displaced mass (a slender hull: 0.05).
    float surgeAddedMass = 0.05f;
    // Michell's integral for the wave-making resistance (off: none).
    bool waveMaking = true;
    // How the water is sampled under the hull: rows along it and columns across (1 to 3).
    u32 waterRows = 9;
    u32 waterColumns = 3;
};

// A level hull's hydrostatics at a waterline, by its sections' areas (the naval architect's way: an
// independent check of the pressure integral the dynamics use).
struct Hydrostatics
{
    float volume = 0.0f;         // m^3
    float lcb = 0.0f;            // the centre of buoyancy: z, m
    float vcb = 0.0f;            // y, m
    float waterplaneArea = 0.0f; // m^2
    float lcf = 0.0f;            // the waterplane's centroid: z, m
    float waterlineLength = 0.0f;
    float waterlineBeam = 0.0f;
    float bmTransverse = 0.0f; // the metacentric radii I / volume, m
    float bmLongitudinal = 0.0f;
    float wettedArea = 0.0f;  // m^2
    float midshipArea = 0.0f; // the largest section's, m^2
    float transomArea = 0.0f; // immersed, m^2
};
// `draught`: the waterline's height in hull coordinates at z = `about`; `trim`: rad, bow up, about that z.
Hydrostatics ComputeHydrostatics(const HullShape& shape, float draught, float trim = 0.0f, float about = 0.0f);
// The level draught at which the hull displaces a volume.
float DraughtForVolume(const HullShape& shape, float volume);

// A 6 x 6 matrix in a body's frame about its centre of mass: forces (x, y, z) then moments.
using Matrix6 = std::array<std::array<double, 6>, 6>;

// What a hull's water does to its body in one step.
struct HullLoads
{
    Vec3 force;  // world, N: everything except the added mass's inertia
    Vec3 torque; // world, about the body's centre of mass, N m
    Matrix6 addedMass{};

    // For telemetry and structural limits.
    float buoyancy = 0.0f;       // N, the hydrostatic pressure's vertical part
    float dynamicLift = 0.0f;    // N, vertical, from the sections' momentum and cross-flow
    float friction = 0.0f;       // N, along the hull
    float waveMaking = 0.0f;     // N
    float slam = 0.0f;           // N, the entering sections' force
    float slamPressure = 0.0f;   // Pa, the largest mean pressure of an entering half-section
    float bowForce = 0.0f;       // N, normal to the keel, on the forward third
    Vec3 sectionForce;           // hull frame, N: the sections' pressure forces (what the bottom structure takes)
    float wettedLength = 0.0f;   // m, of the keel
    float wettedArea = 0.0f;     // m^2
    float volume = 0.0f;         // m^3 under the surface
    float transomDraught = 0.0f; // m
    float ventilation = 0.0f;    // of the transom, 0 wet to 1 dry
    float sprayPower = 0.0f;     // W: the rate at which entering sections throw water aside

    void Clear() { *this = {}; }
};

class Hull
{
public:
    Hull() = default;
    // `mount`: the hull's frame in its body's (the body's origin is its centre of mass). `displacement`: the
    // mass this hull carries at rest, kg: its design waterline, for the wave-making table.
    Hull(const HullShape& shape, const HullParameters& parameters, const Pose& mount, float displacement);

    // What persists between steps: the sections' added masses of the last step (slamming is their growth).
    struct State
    {
        std::vector<float> addedMass;    // kg/m, by half-section plate
        std::vector<Vec3> waterVelocity; // m/s, the water's at each plate
        std::vector<float> depth;        // scratch: the vertices' depths
        std::vector<Vec3> position;      // scratch: the vertices relative to the centre of mass, world axes
        std::vector<Vec3> lattice;       // scratch: the water's sample points
        std::vector<WaterSample> water;
        bool primed = false;
    };
    State MakeState() const;

    // Adds the water's loads on the body to `loads`.
    void Evaluate(const BodyState& body, const WaterSurface& water, double time, float dt, State& state,
                  HullLoads& loads) const;

    // The water's height over a point of the hull's frame and its velocity there, from the last Evaluate's
    // samples (for propellers, rudders and fins on the same hull).
    WaterSample WaterAt(const State& state, Vec3 hullPoint) const;

    const HullShape& Shape() const { return mShape; }
    const HullParameters& Parameters() const { return mParameters; }
    const Pose& Mount() const { return mMount; }
    float DesignDraught() const { return mDesignDraught; }
    const Hydrostatics& DesignHydrostatics() const { return mDesign; }
    // The wave-making resistance at a speed through the water at the design waterline, N.
    float WaveResistance(float speed) const;
    // The hull on another place of its body (a seaplane's second float): the same shape and tables.
    void Remount(const Pose& mount);
    // The frequencies at which the radiated waves' damping is taken, rad/s: the hull's own heave frequency
    // from its waterplane and displacement until the vehicle, which knows its inertia, sets them.
    void SetRadiationFrequencies(float heave, float roll);
    float HeaveFrequency() const { return mHeaveFrequency; }
    float RollFrequency() const { return mRollFrequency; }
    // The added mass of the hull at its design waterline at rest, in its body's frame (for natural periods).
    const Matrix6& DesignAddedMass() const { return mDesignAddedMass; }
    // The volume its panels enclose, m^3, and the sum of their area vectors (zero for a closed surface).
    float EnclosedVolume() const;
    Vec3 AreaVectorSum() const;
    u32 WaterSamples() const { return mParameters.waterRows * mParameters.waterColumns; }

private:
    enum class Panel : u8
    {
        Bottom,
        Side,
        Transom, // an aft-facing face behind which the water separates: the transom, a step's face
        Deck
    };
    struct Triangle
    {
        u32 a, b, c;
        Panel panel;
        u32 separation; // the station of the separation behind it (kNone: none); a transom's own station
        float ahead;    // m: its centroid ahead of that separation
    };
    struct Element // a half-section's bottom or side as one plate
    {
        Vec3 lower; // body frame, relative to the centre of mass: the chord's end nearer the keel
        Vec3 upper;
        Vec3 normal;                        // body frame, unit, out of the hull
        float lowerX = 0.0f, lowerZ = 0.0f; // hull frame: where the ends are, for the water's lattice
        float upperX = 0.0f, upperZ = 0.0f;
        float spanX = 0.0f; // hull frame: the chord's extent across and up
        float spanY = 0.0f;
        float length = 0.0f; // m; 0: no plate (a section drawn to a point)
        float cosDeadrise = 1.0f;
        u32 lowerVertex = 0;
        u32 upperVertex = 0;
    };
    struct Station
    {
        float z = 0.0f;            // hull frame
        float strip = 0.0f;        // m of hull it stands for
        float centre = 0.0f;       // z of its strip's middle
        u32 separation = 0;        // the station of the separation behind it (kNone: none)
        bool separates = false;    // the water leaves behind this station
        bool closedAhead = false;  // no hull joins ahead of it (the bow, or a step ahead)
        bool closedBehind = false; // no hull joins behind it
        float halfBeam = 0.0f;     // at the chine
        u32 keelVertex = 0;
    };
    static constexpr u32 kNone = ~0u;
    static constexpr u32 kElementsPerStation = 4; // port bottom, port side, starboard bottom, starboard side

    void BuildMesh();
    void BuildStations();
    void BuildWaveTable();
    void MeasureAtRest();
    void SampleWater(const BodyState& body, const WaterSurface& water, double time, State& state) const;
    void Interpolate(const State& state, float x, float z, float& height, Vec3& velocity) const;
    float HeightAt(const State& state, float x, float z) const;

    HullShape mShape;
    HullParameters mParameters;
    Pose mMount;
    float mDesignDraught = 0.0f;
    Hydrostatics mDesign;
    float mDisplacedVolume = 0.0f;
    float mReferenceBeam = 1.0f;  // across the chines, the widest
    float mHeaveFrequency = 4.0f; // rad/s
    float mRollFrequency = 4.0f;
    Matrix6 mDesignAddedMass{};
    std::vector<Vec3> mVertices; // body frame
    std::vector<float> mVertexX; // hull frame
    std::vector<float> mVertexZ;
    std::vector<Triangle> mTriangles;
    std::vector<Station> mStations;
    std::vector<Element> mElements;
    // The water's lattice: rows along the hull, columns across it, in the body's frame.
    std::vector<Vec3> mLattice;
    float mLatticeStart = 0.0f; // hull frame z of the first row
    float mLatticeStep = 1.0f;
    float mLatticeHalfWidth = 1.0f;
    Vec3 mWaveCentre; // body frame: where the wave-making resistance acts (the centre of buoyancy)
    // Michell's resistance over the displaced weight against the Froude number of the waterline's length.
    std::vector<float> mWaveFroude;
    std::vector<float> mWaveCoefficient;
};

// The accelerations of a body that carries added mass: solves (M + A) a = F for the body's linear and angular
// acceleration under `force` and `torque` (world, everything but gravity and the added mass's own inertia),
// and returns the force and torque -A a to add to the body so that it accelerates so. `gravity` is the
// world's (the body's weight counts in F).
struct AddedMassReaction
{
    Vec3 force;  // world, N
    Vec3 torque; // world, N m
};
AddedMassReaction SolveAddedMass(const BodyState& body, const Matrix6& addedMass, Vec3 force, Vec3 torque,
                                 Vec3 gravity = kGravity);

} // namespace air::physics
