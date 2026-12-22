#include "air/physics/vehicles/Hull.h"

#include "air/core/Assert.h"

#include <algorithm>
#include <cmath>

namespace air::physics
{
namespace
{
constexpr float kPi = 3.14159265f;
constexpr float kHalfPi = 1.5707963f;
constexpr float kG = 9.80665f;
constexpr float kFar = 1e9f;
constexpr u32 kMaxStations = 64;

float Smooth(float a, float b, float x)
{
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// A section's half-breadth at a height.
float HalfBreadthAt(const HullShape& shape, u32 station, float height)
{
    if (height < shape.Y(station, 0))
    {
        return 0.0f;
    }
    if (height > shape.Y(station, shape.points - 1))
    {
        return shape.X(station, shape.points - 1);
    }
    float widest = 0.0f;
    for (u32 p = 0; p + 1 < shape.points; ++p)
    {
        const float ya = shape.Y(station, p);
        const float yb = shape.Y(station, p + 1);
        if (height >= std::min(ya, yb) && height <= std::max(ya, yb))
        {
            const float t = yb != ya ? (height - ya) / (yb - ya) : 1.0f;
            widest = std::max(widest, shape.X(station, p) + t * (shape.X(station, p + 1) - shape.X(station, p)));
        }
    }
    return widest;
}

// The hydrostatic force on the part of a triangle under the surface: its corners relative to the centre of
// mass, their depths (positive under water), `scale` the pressure per metre of depth. The depth is linear over
// the triangle, so the integral and its centre are exact.
void AddSubmerged(const Vec3& r0, const Vec3& r1, const Vec3& r2, float d0, float d1, float d2, float scale,
                  Vec3& force, Vec3& torque)
{
    const auto whole = [&](const Vec3& a, const Vec3& b, const Vec3& c, float da, float db, float dc)
    {
        const float sum = da + db + dc;
        if (sum <= 0.0f)
        {
            return;
        }
        const Vec3 area = Cross(b - a, c - a) * 0.5f;
        const Vec3 push = area * (-scale * sum / 3.0f);
        const Vec3 centre = (a * (da + sum) + b * (db + sum) + c * (dc + sum)) / (4.0f * sum);
        force += push;
        torque += Cross(centre, push);
    };
    const int wet = (d0 > 0.0f ? 1 : 0) + (d1 > 0.0f ? 1 : 0) + (d2 > 0.0f ? 1 : 0);
    if (wet == 0)
    {
        return;
    }
    if (wet == 3)
    {
        whole(r0, r1, r2, d0, d1, d2);
        return;
    }
    // Turn the triangle so that its odd corner comes first: the only wet one, or the only dry one.
    const Vec3* r[3] = {&r0, &r1, &r2};
    const float d[3] = {d0, d1, d2};
    int first = 0;
    for (int i = 0; i < 3; ++i)
    {
        if ((d[i] > 0.0f) == (wet == 1))
        {
            first = i;
        }
    }
    const Vec3& a = *r[first];
    const Vec3& b = *r[(first + 1) % 3];
    const Vec3& c = *r[(first + 2) % 3];
    const float da = d[first];
    const float db = d[(first + 1) % 3];
    const float dc = d[(first + 2) % 3];
    if (wet == 1)
    {
        const Vec3 ab = a + (b - a) * (da / (da - db));
        const Vec3 ac = a + (c - a) * (da / (da - dc));
        whole(a, ab, ac, da, 0.0f, 0.0f);
    }
    else
    {
        const Vec3 ba = b + (a - b) * (db / (db - da));
        const Vec3 ca = c + (a - c) * (dc / (dc - da));
        whole(b, c, ca, db, dc, 0.0f);
        whole(b, ca, ba, db, 0.0f, 0.0f);
    }
}

void AddOuter(Matrix6& matrix, const Vec3& direction, const Vec3& arm, double scale)
{
    const Vec3 moment = Cross(arm, direction);
    const double row[6] = {direction.x, direction.y, direction.z, moment.x, moment.y, moment.z};
    for (int i = 0; i < 6; ++i)
    {
        for (int j = 0; j < 6; ++j)
        {
            matrix[i][j] += scale * row[i] * row[j];
        }
    }
}
} // namespace

Hull::Hull(const HullShape& shape, const HullParameters& parameters, const Pose& mount, float displacement)
    : mShape(shape), mParameters(parameters), mMount(mount)
{
    const char* problem = shape.Validate();
    AIR_CHECK(problem[0] == 0, "Hull: {}", problem);
    AIR_CHECK(shape.stations <= kMaxStations, "Hull: {} stations (at most {})", shape.stations, kMaxStations);
    AIR_CHECK(parameters.waterRows >= 2 && parameters.waterColumns >= 1 && parameters.waterColumns <= 3,
              "Hull: the water's lattice needs 2 or more rows and 1 to 3 columns");
    mDisplacedVolume = displacement / parameters.waterDensity;
    mDesignDraught = DraughtForVolume(shape, mDisplacedVolume);
    mDesign = ComputeHydrostatics(shape, mDesignDraught);
    mReferenceBeam = 0.05f;
    for (u32 i = 0; i < shape.stations; ++i)
    {
        mReferenceBeam = std::max(mReferenceBeam, 2.0f * shape.X(i, shape.chine));
    }
    BuildMesh();
    BuildStations();
    if (parameters.waveMaking)
    {
        BuildWaveTable();
    }
    MeasureAtRest();
    // The heave frequency of this hull alone under its displacement: its waterplane's stiffness against its
    // mass and the water's along the hull's up.
    const Vec3 up = Rotate(mMount.orientation, kUp);
    const double axis[3] = {up.x, up.y, up.z};
    double heaving = 0.0;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            heaving += axis[i] * mDesignAddedMass[i][j] * axis[j];
        }
    }
    const float stiffness = parameters.waterDensity * kG * mDesign.waterplaneArea;
    const float frequency = std::sqrt(stiffness / std::max(displacement + float(heaving), 1.0f));
    SetRadiationFrequencies(frequency, frequency);
}

void Hull::Remount(const Pose& mount)
{
    mMount = mount;
    BuildMesh();
    BuildStations();
    MeasureAtRest();
}

void Hull::SetRadiationFrequencies(float heave, float roll)
{
    mHeaveFrequency = std::max(heave, 0.1f);
    mRollFrequency = std::max(roll, 0.1f);
}

void Hull::MeasureAtRest()
{
    // The hull level at its design waterline in still water: its body turned so that the mount's turn is undone.
    BodyState body;
    body.orientation = Conjugate(mMount.orientation);
    body.position = {0.0f, -(Rotate(body.orientation, mMount.position).y + mDesignDraught), 0.0f};
    const StillWater still(0.0f);
    State state = MakeState();
    HullLoads loads;
    Evaluate(body, still, 0.0, 1.0f / 240.0f, state, loads);
    mDesignAddedMass = loads.addedMass;
}

void Hull::BuildMesh()
{
    const u32 n = mShape.stations;
    const u32 k = mShape.points;
    const auto vertex = [&](u32 side, u32 station, u32 point) { return (side * n + station) * k + point; };
    std::vector<Vec3> hull(size_t(2) * n * k);
    mVertices.resize(hull.size());
    mVertexX.resize(hull.size());
    mVertexZ.resize(hull.size());
    for (u32 side = 0; side < 2; ++side)
    {
        for (u32 i = 0; i < n; ++i)
        {
            for (u32 p = 0; p < k; ++p)
            {
                const u32 v = vertex(side, i, p);
                hull[v] = {side == 0 ? mShape.X(i, p) : -mShape.X(i, p), mShape.Y(i, p), mShape.z[i]};
                mVertices[v] = ToWorld(mMount, hull[v]);
                mVertexX[v] = hull[v].x;
                mVertexZ[v] = hull[v].z;
            }
        }
    }
    const auto behind = [&](u32 station)
    {
        for (u32 j = station + 1; j-- > 0;)
        {
            if (mShape.separation[j])
            {
                return j;
            }
        }
        return kNone;
    };
    mTriangles.clear();
    const auto add = [&](u32 a, u32 b, u32 c, Panel panel, Vec3 outward, u32 station)
    {
        const Vec3 normal = Cross(hull[b] - hull[a], hull[c] - hull[a]);
        if (Length(normal) < 1e-9f)
        {
            return;
        }
        if (Dot(normal, outward) < 0.0f)
        {
            std::swap(b, c);
        }
        const u32 separation = panel == Panel::Transom ? station : behind(station);
        const float centre = (hull[a].z + hull[b].z + hull[c].z) / 3.0f;
        mTriangles.push_back({a, b, c, panel, separation, separation == kNone ? kFar : centre - mShape.z[separation]});
    };
    for (u32 side = 0; side < 2; ++side)
    {
        for (u32 i = 0; i + 1 < n; ++i)
        {
            const bool face = mShape.z[i + 1] - mShape.z[i] < 1e-6f;
            for (u32 p = 0; p + 1 < k; ++p)
            {
                // The outward side of the port quad is its section's tangent crossed with its forward one
                // (also for a step's face, where the forward one is the drop of the keel); the starboard
                // quad's is its mirror image.
                const Vec3& pa = hull[vertex(0, i, p)];
                const Vec3& pb = hull[vertex(0, i + 1, p)];
                const Vec3& pc = hull[vertex(0, i + 1, p + 1)];
                const Vec3& pd = hull[vertex(0, i, p + 1)];
                Vec3 outward = Cross(pd - pa, pc - pa) + Cross(pc - pa, pb - pa);
                if (side == 1)
                {
                    outward.x = -outward.x;
                }
                Panel panel = p < mShape.chine ? Panel::Bottom : Panel::Side;
                u32 station = i;
                if (face && mShape.separation[i + 1])
                {
                    panel = Panel::Transom;
                    station = i + 1;
                }
                const u32 a = vertex(side, i, p);
                const u32 b = vertex(side, i + 1, p);
                const u32 c = vertex(side, i + 1, p + 1);
                const u32 d = vertex(side, i, p + 1);
                add(a, d, c, panel, outward, station);
                add(a, c, b, panel, outward, station);
            }
        }
    }
    // The ends, and the deck that closes the volume.
    for (u32 end = 0; end < 2; ++end)
    {
        const u32 i = end == 0 ? 0 : n - 1;
        const Panel panel = end == 0 && mShape.separation[0] ? Panel::Transom : Panel::Side;
        const Vec3 outward{0.0f, 0.0f, end == 0 ? -1.0f : 1.0f};
        for (u32 p = 0; p + 1 < k; ++p)
        {
            add(vertex(0, i, p), vertex(0, i, p + 1), vertex(1, i, p + 1), panel, outward, i);
            add(vertex(0, i, p), vertex(1, i, p + 1), vertex(1, i, p), panel, outward, i);
        }
    }
    for (u32 i = 0; i + 1 < n; ++i)
    {
        add(vertex(0, i, k - 1), vertex(0, i + 1, k - 1), vertex(1, i + 1, k - 1), Panel::Deck, kUp, i);
        add(vertex(0, i, k - 1), vertex(1, i + 1, k - 1), vertex(1, i, k - 1), Panel::Deck, kUp, i);
    }

    // The water's lattice at the design waterline.
    const u32 rows = mParameters.waterRows;
    const u32 columns = mParameters.waterColumns;
    mLatticeStart = mShape.z[0];
    mLatticeStep = mShape.Length() / float(rows - 1);
    mLatticeHalfWidth = std::max(mShape.MaxHalfBreadth(), 0.05f);
    mLattice.resize(size_t(rows) * columns);
    for (u32 r = 0; r < rows; ++r)
    {
        for (u32 c = 0; c < columns; ++c)
        {
            const float x = columns == 1 ? 0.0f : mLatticeHalfWidth * (2.0f * float(c) / float(columns - 1) - 1.0f);
            mLattice[size_t(r) * columns + c] =
                ToWorld(mMount, {x, mDesignDraught, mLatticeStart + mLatticeStep * float(r)});
        }
    }
    mWaveCentre = ToWorld(mMount, {0.0f, mDesign.vcb, mDesign.lcb});
}

void Hull::BuildStations()
{
    const u32 n = mShape.stations;
    const u32 k = mShape.points;
    const u32 chine = mShape.chine;
    mStations.assign(n, {});
    mElements.assign(size_t(n) * kElementsPerStation, {});
    const auto joinedBehind = [&](u32 i)
    { return i > 0 && !mShape.separation[i] && mShape.z[i] - mShape.z[i - 1] > 1e-6f; };
    const auto joinedAhead = [&](u32 i)
    { return i + 1 < n && !mShape.separation[i + 1] && mShape.z[i + 1] - mShape.z[i] > 1e-6f; };
    u32 separation = kNone;
    for (u32 i = 0; i < n; ++i)
    {
        if (mShape.separation[i])
        {
            separation = i;
        }
        Station& station = mStations[i];
        station.z = mShape.z[i];
        const float aft = joinedBehind(i) ? 0.5f * (mShape.z[i] - mShape.z[i - 1]) : 0.0f;
        const float fore = joinedAhead(i) ? 0.5f * (mShape.z[i + 1] - mShape.z[i]) : 0.0f;
        station.strip = aft + fore;
        station.centre = mShape.z[i] + 0.5f * (fore - aft);
        station.separation = separation;
        station.separates = mShape.separation[i] != 0;
        station.closedAhead = !joinedAhead(i);
        station.closedBehind = !joinedBehind(i);
        station.halfBeam = mShape.X(i, chine);
        station.keelVertex = i * k;
    }
    const auto point = [&](u32 station, u32 p)
    { return Vec3{mShape.X(station, p), mShape.Y(station, p), mShape.z[station]}; };
    for (u32 i = 0; i < n; ++i)
    {
        const u32 prev = joinedBehind(i) ? i - 1 : i;
        const u32 next = joinedAhead(i) ? i + 1 : i;
        for (u32 part = 0; part < 2; ++part)
        {
            const u32 lo = part == 0 ? 0 : chine;
            const u32 hi = part == 0 ? chine : k - 1;
            const Vec3 lower = point(i, lo);
            const Vec3 upper = point(i, hi);
            const Vec3 chord = upper - lower;
            const float length = Length(chord);
            Vec3 along = kForward;
            if (prev != next)
            {
                along =
                    Normalize((point(next, lo) + point(next, hi)) * 0.5f - (point(prev, lo) + point(prev, hi)) * 0.5f);
            }
            // The section's tangent crossed with the hull's forward tangent points out of the port side.
            const Vec3 normal = Normalize(Cross(chord, along));
            for (u32 side = 0; side < 2; ++side)
            {
                Element& element = mElements[size_t(i) * kElementsPerStation + side * 2 + part];
                const float mirror = side == 0 ? 1.0f : -1.0f;
                const Vec3 lowerHull{mirror * lower.x, lower.y, lower.z};
                const Vec3 upperHull{mirror * upper.x, upper.y, upper.z};
                const Vec3 normalHull{mirror * normal.x, normal.y, normal.z};
                element.lower = ToWorld(mMount, lowerHull);
                element.upper = ToWorld(mMount, upperHull);
                element.normal = Rotate(mMount.orientation, normalHull);
                element.lowerX = lowerHull.x;
                element.lowerZ = lowerHull.z;
                element.upperX = upperHull.x;
                element.upperZ = upperHull.z;
                element.spanX = std::abs(chord.x);
                element.spanY = std::abs(chord.y);
                element.length = length > 1e-4f && Length(normal) > 0.5f ? length : 0.0f;
                element.cosDeadrise = std::abs(normalHull.y);
                element.lowerVertex = (side * n + i) * k + lo;
                element.upperVertex = (side * n + i) * k + hi;
            }
        }
    }
}

Hull::State Hull::MakeState() const
{
    State state;
    state.addedMass.assign(mElements.size(), 0.0f);
    state.waterVelocity.assign(mElements.size(), {});
    state.depth.assign(mVertices.size(), 0.0f);
    state.position.assign(mVertices.size(), {});
    state.lattice.assign(mLattice.size(), {});
    state.water.assign(mLattice.size(), {});
    return state;
}

void Hull::SampleWater(const BodyState& body, const WaterSurface& water, double time, State& state) const
{
    for (size_t i = 0; i < mLattice.size(); ++i)
    {
        state.lattice[i] = body.position + Rotate(body.orientation, mLattice[i]);
    }
    water.Sample(state.lattice.data(), state.lattice.size(), time, state.water.data());
}

void Hull::Interpolate(const State& state, float x, float z, float& height, Vec3& velocity) const
{
    const u32 rows = mParameters.waterRows;
    const u32 columns = mParameters.waterColumns;
    const float along = std::clamp((z - mLatticeStart) / mLatticeStep, 0.0f, float(rows - 1));
    const u32 row = std::min(u32(along), rows - 2);
    const float tz = along - float(row);
    u32 column = 0;
    float tx = 0.0f;
    if (columns > 1)
    {
        const float across = std::clamp(0.5f * (x / mLatticeHalfWidth + 1.0f), 0.0f, 1.0f) * float(columns - 1);
        column = std::min(u32(across), columns - 2);
        tx = across - float(column);
    }
    const u32 next = columns > 1 ? 1 : 0;
    const WaterSample& a = state.water[size_t(row) * columns + column];
    const WaterSample& b = state.water[size_t(row) * columns + column + next];
    const WaterSample& c = state.water[size_t(row + 1) * columns + column];
    const WaterSample& d = state.water[size_t(row + 1) * columns + column + next];
    const float wa = (1.0f - tz) * (1.0f - tx);
    const float wb = (1.0f - tz) * tx;
    const float wc = tz * (1.0f - tx);
    const float wd = tz * tx;
    height = wa * a.height + wb * b.height + wc * c.height + wd * d.height;
    velocity = a.velocity * wa + b.velocity * wb + c.velocity * wc + d.velocity * wd;
}

float Hull::HeightAt(const State& state, float x, float z) const
{
    float height;
    Vec3 velocity;
    Interpolate(state, x, z, height, velocity);
    return height;
}

WaterSample Hull::WaterAt(const State& state, Vec3 hullPoint) const
{
    WaterSample sample;
    Interpolate(state, hullPoint.x, hullPoint.z, sample.height, sample.velocity);
    return sample;
}

void Hull::Evaluate(const BodyState& body, const WaterSurface& water, double time, float dt, State& state,
                    HullLoads& loads) const
{
    const float rho = mParameters.waterDensity;
    const u32 n = mShape.stations;
    const u32 k = mShape.points;
    SampleWater(body, water, time, state);

    const Quat q = body.orientation;
    const Vec3 spin = body.angularVelocity;
    bool anyWet = false;
    for (size_t v = 0; v < mVertices.size(); ++v)
    {
        const Vec3 r = Rotate(q, mVertices[v]);
        state.position[v] = r;
        state.depth[v] = HeightAt(state, mVertexX[v], mVertexZ[v]) - (body.position.y + r.y);
        anyWet = anyWet || state.depth[v] > 0.0f;
    }
    if (!anyWet)
    {
        std::fill(state.addedMass.begin(), state.addedMass.end(), 0.0f);
        state.primed = true;
        return;
    }

    // The hull's axes in the world, and how fast it goes through the water at its middle.
    const Quat hullToWorld = q * mMount.orientation;
    const Vec3 forward = Rotate(hullToWorld, kForward);
    const Vec3 up = Rotate(hullToWorld, kUp);
    const Vec3 left = Rotate(hullToWorld, kLeft);
    const float middle = mShape.z[0] + 0.5f * mShape.Length();
    float middleHeight;
    Vec3 middleWater;
    Interpolate(state, 0.0f, middle, middleHeight, middleWater);
    const Vec3 middleArm = Rotate(q, ToWorld(mMount, {0.0f, mDesignDraught, middle}));
    const Vec3 through = body.velocity + Cross(spin, middleArm) - middleWater;
    const float surge = Dot(through, forward);
    const float speedCoefficient = Length(through) / std::sqrt(kG * mReferenceBeam);
    const float planing = Smooth(mParameters.planingStart, mParameters.planingFull, speedCoefficient);
    const float pileUp = 1.0f + (mParameters.pileUp - 1.0f) * planing;
    const float sideWet = mShape.hardChine ? 1.0f - planing : 1.0f;

    // Behind a separation the water's level falls as the speed grows, until the face is dry (Doctors 2003),
    // and the hollow closes again over some beams (after the wake profiles behind planing steps of Savitsky
    // and Morabito 2010: their crest lies 3 B (Cv / 2)^(2/3) behind). Ahead of it the pressure rises from the
    // air's over a length that grows with the speed (Garme 2005). From the bow aft: a step's hollow lowers
    // the water at the transom behind it.
    float draught[kMaxStations] = {};
    float drop[kMaxStations] = {};
    float relief[kMaxStations] = {};
    for (u32 j = n; j-- > 0;)
    {
        const Station& station = mStations[j];
        if (!station.separates)
        {
            continue;
        }
        draught[j] = std::max(state.depth[station.keelVertex], 0.0f);
        if (surge <= 0.0f || draught[j] <= 0.0f)
        {
            continue;
        }
        const float froude = surge / std::sqrt(kG * draught[j]);
        const float dry = std::min(1.0f, std::pow(froude / mParameters.transomDryFroude, 1.83f));
        const float beam = std::max(2.0f * station.halfBeam, 0.05f);
        const float coefficient = surge / std::sqrt(kG * beam);
        drop[j] = dry * draught[j];
        relief[j] = mParameters.transomReduction * beam * coefficient * dry;
        loads.ventilation = std::max(loads.ventilation, dry);
        const float reach = 3.0f * beam * std::pow(0.5f * coefficient, 2.0f / 3.0f);
        for (u32 i = 0; i < j; ++i)
        {
            const float behind = station.z - mStations[i].z;
            if (behind >= reach)
            {
                continue;
            }
            const float fall = drop[j] * (1.0f - std::sin(kHalfPi * std::pow(behind / reach, 1.5f)));
            for (u32 side = 0; side < 2; ++side)
            {
                for (u32 p = 0; p < k; ++p)
                {
                    state.depth[(side * n + i) * k + p] -= fall;
                }
            }
        }
    }
    const auto reliefAt = [&](u32 separation, float ahead)
    {
        if (separation == kNone || relief[separation] < 1e-4f)
        {
            return 1.0f;
        }
        return std::tanh(2.5f * std::max(ahead, 0.0f) / relief[separation]);
    };

    // Hydrostatics.
    Vec3 staticForce;
    Vec3 staticTorque;
    for (const Triangle& triangle : mTriangles)
    {
        float d0 = state.depth[triangle.a];
        float d1 = state.depth[triangle.b];
        float d2 = state.depth[triangle.c];
        float scale = rho * kG;
        if (triangle.panel == Panel::Transom)
        {
            // The face's own corners see the fallen level; those of the hull behind a step already do.
            const float fall = drop[triangle.separation];
            d0 -= (triangle.a / k) % n >= triangle.separation ? fall : 0.0f;
            d1 -= (triangle.b / k) % n >= triangle.separation ? fall : 0.0f;
            d2 -= (triangle.c / k) % n >= triangle.separation ? fall : 0.0f;
        }
        else if (triangle.panel == Panel::Bottom)
        {
            scale *= reliefAt(triangle.separation, triangle.ahead);
        }
        else if (triangle.panel == Panel::Side)
        {
            // The water leaves a sharp chine as the hull planes: the side above it runs dry.
            scale *= reliefAt(triangle.separation, triangle.ahead) * sideWet;
        }
        AddSubmerged(state.position[triangle.a], state.position[triangle.b], state.position[triangle.c], d0, d1, d2,
                     scale, staticForce, staticTorque);
    }

    // The half-sections as plates.
    struct Plate
    {
        float mass = 0.0f;     // kg/m: (pi / 4) rho w^2
        float momentum = 0.0f; // kg/s: mass times the normal velocity
        float normalVelocity = 0.0f;
        float surge = 0.0f;
        float chord = 0.0f; // m, wetted, with the pile-up
        float from = 0.0f;  // the wetted share of the chord, undisturbed
        float to = 0.0f;
        float lowerDepth = 0.0f;
        float upperDepth = 0.0f;
        Vec3 normal;   // world
        Vec3 arm;      // world, from the centre of mass
        Vec3 armBody;  // the same in the body's frame
        Vec3 relative; // m/s: the plate against the water
        Vec3 water;    // m/s: the water there
        bool wet = false;
    };
    Plate plates[kMaxStations * kElementsPerStation];
    float wettedKeel = 0.0f;
    for (u32 i = 0; i < n; ++i)
    {
        bool keelWet = false;
        for (u32 slot = 0; slot < kElementsPerStation; ++slot)
        {
            const size_t index = size_t(i) * kElementsPerStation + slot;
            const Element& element = mElements[index];
            Plate& plate = plates[index];
            if (element.length <= 0.0f)
            {
                continue;
            }
            const float lower = state.depth[element.lowerVertex];
            const float upper = state.depth[element.upperVertex];
            if (lower <= 0.0f && upper <= 0.0f)
            {
                continue;
            }
            const float crossing = lower != upper ? lower / (lower - upper) : 1.0f;
            plate.from = lower > 0.0f ? 0.0f : crossing;
            plate.to = upper > 0.0f ? 1.0f : crossing;
            plate.lowerDepth = std::max(lower, 0.0f);
            plate.upperDepth = std::max(upper, 0.0f);
            const bool bottom = slot % 2 == 0;
            const float geometric = (plate.to - plate.from) * element.length;
            plate.chord = geometric;
            if (bottom && plate.to < 1.0f)
            {
                plate.chord = std::min(pileUp * geometric, (1.0f - plate.from) * element.length);
            }
            if (plate.chord <= 0.0f)
            {
                continue;
            }
            plate.wet = true;
            keelWet = keelWet || bottom;
            const float centre = plate.from + mParameters.loadCentre * plate.chord / element.length;
            plate.armBody = element.lower + (element.upper - element.lower) * centre;
            plate.arm = Rotate(q, plate.armBody);
            float height;
            Interpolate(state, element.lowerX + (element.upperX - element.lowerX) * centre,
                        element.lowerZ + (element.upperZ - element.lowerZ) * centre, height, plate.water);
            plate.relative = body.velocity + Cross(spin, plate.arm) - plate.water;
            plate.normal = Rotate(q, element.normal);
            plate.normalVelocity = Dot(plate.relative, plate.normal);
            plate.surge = Dot(plate.relative, forward);
            float coefficient = sideWet;
            if (bottom)
            {
                // A wedge's added mass falls short of a flat plate's by (1 - deadrise / 2 pi)^2 (Payne 1994),
                // the deadrise taken against the water.
                const float deadrise = std::acos(std::clamp(-plate.normal.y, 0.0f, 1.0f));
                coefficient = (1.0f - deadrise / (2.0f * kPi)) * (1.0f - deadrise / (2.0f * kPi));
            }
            plate.mass = 0.25f * kPi * rho * coefficient * plate.chord * plate.chord;
            plate.momentum = plate.mass * plate.normalVelocity;
        }
        if (keelWet)
        {
            wettedKeel += mStations[i].strip;
        }
    }

    // Skin friction: the ITTC 1957 line at the wetted keel's Reynolds number.
    const float reynolds =
        std::max(std::abs(surge) * std::max(wettedKeel, 0.1f * mShape.Length()) / mParameters.viscosity, 1e4f);
    const float line = std::log10(reynolds) - 2.0f;
    const float frictionCoefficient = 0.075f / (line * line) * (1.0f + mParameters.formFactor) + mParameters.roughness;

    // The radiated waves' damping per unit of a section's motion, without the section's own amplitude.
    const float heaveNumber = mHeaveFrequency * mHeaveFrequency / kG;
    const float rollNumber = mRollFrequency * mRollFrequency / kG;
    const float heaveScale =
        mParameters.radiationDamping * rho * kG * kG / (mHeaveFrequency * mHeaveFrequency * mHeaveFrequency);
    const float rollScale =
        mParameters.radiationDamping * rho * kG * kG / (mRollFrequency * mRollFrequency * mRollFrequency);

    Vec3 sectionForce; // the sections' pressure forces, world
    Vec3 dynamicForce;
    Vec3 dynamicTorque;
    float frictionAlong = 0.0f;
    const float bowFrom = mShape.z[0] + mShape.Length() * (2.0f / 3.0f);
    for (u32 i = 0; i < n; ++i)
    {
        const Station& station = mStations[i];
        const float eased = reliefAt(
            station.separation, station.centre - (station.separation == kNone ? 0.0f : mShape.z[station.separation]));
        for (u32 slot = 0; slot < kElementsPerStation; ++slot)
        {
            const size_t index = size_t(i) * kElementsPerStation + slot;
            const Plate& plate = plates[index];
            const float before = state.addedMass[index];
            const Vec3 waterBefore = state.waterVelocity[index];
            state.addedMass[index] = plate.mass;
            state.waterVelocity[index] = plate.water;
            if (!plate.wet || station.strip <= 0.0f)
            {
                continue;
            }
            // The momentum the water carries through the strip's ends (it leaves with the water behind a
            // separation, and nothing comes in over a closed end), less what it gains inside.
            const Vec3 own = plate.normal * (plate.surge * plate.momentum);
            Vec3 ahead;
            Vec3 behind;
            if (station.closedAhead)
            {
                ahead = plate.surge < 0.0f ? own : Vec3{};
            }
            else
            {
                const Plate& next = plates[index + kElementsPerStation];
                ahead = (own + next.normal * (next.surge * next.momentum)) * 0.5f;
            }
            if (station.closedBehind)
            {
                behind = station.separates && plate.surge > 0.0f ? own : Vec3{};
            }
            else
            {
                const Plate& last = plates[index - kElementsPerStation];
                behind = (own + last.normal * (last.surge * last.momentum)) * 0.5f;
            }
            Vec3 push = (ahead - behind) * eased;
            // Sections entering the water: the growth of the added mass (those leaving it shed theirs).
            const float growth = state.primed ? (plate.mass - before) / dt : 0.0f;
            if (growth > 0.0f && plate.normalVelocity > 0.0f)
            {
                const float entering = growth * plate.normalVelocity * station.strip * eased;
                push -= plate.normal * entering;
                loads.slam += entering;
                loads.slamPressure = std::max(loads.slamPressure, growth * plate.normalVelocity / plate.chord);
            }
            loads.sprayPower += std::max(0.0f, -Dot(push, plate.normal) * plate.normalVelocity);
            // The part of the momentum's rate that needs no acceleration of the body: the plate's normal
            // turns with the hull, its point is carried round the centre of mass, and the water under it
            // has an acceleration of its own (taken along the plate's path, from the last step's).
            const Vec3 turning = Cross(spin, plate.normal);
            float rate = Dot(plate.relative, turning) + Dot(Cross(spin, Cross(spin, plate.arm)), plate.normal);
            if (state.primed && before > 0.0f)
            {
                rate -= Dot(plate.water - waterBefore, plate.normal) / dt;
            }
            push -= (plate.normal * rate + turning * plate.normalVelocity) * (plate.mass * station.strip);
            // Friction along the plate.
            const Element& element = mElements[index];
            const Vec3 sliding = plate.relative - plate.normal * plate.normalVelocity;
            const float area = plate.chord * station.strip;
            const Vec3 drag = sliding * (-0.5f * rho * frictionCoefficient * area * Length(sliding));
            frictionAlong -= Dot(drag, forward);
            loads.wettedArea += (plate.to - plate.from) * element.length * station.strip;

            sectionForce += push;
            dynamicForce += push + drag;
            dynamicTorque += Cross(plate.arm, push + drag);
            if (station.z >= bowFrom)
            {
                loads.bowForce += Dot(push, up);
            }
            AddOuter(loads.addedMass, element.normal, plate.armBody, double(plate.mass) * station.strip);
        }
        if (station.strip <= 0.0f)
        {
            continue;
        }
        // Cross-flow on each side of the section: against its motion along the hull's up and across.
        float breadth = 0.0f;
        float immersed = 0.0f;
        for (u32 side = 0; side < 2; ++side)
        {
            const size_t index = size_t(i) * kElementsPerStation + side * 2;
            const Plate& bottom = plates[index];
            const Plate& above = plates[index + 1];
            if (!bottom.wet && !above.wet)
            {
                continue;
            }
            const Element& bottomElement = mElements[index];
            const Element& aboveElement = mElements[index + 1];
            float width = 0.0f;
            float height = 0.0f;
            if (bottom.wet)
            {
                const float share = bottom.to - bottom.from;
                width += bottom.chord / bottomElement.length * bottomElement.spanX;
                height += share * bottomElement.spanY;
                breadth += share * bottomElement.spanX;
                immersed += 0.5f * (bottom.lowerDepth + bottom.upperDepth) * share * bottomElement.spanX;
            }
            if (above.wet)
            {
                const float share = above.to - above.from;
                width += share * aboveElement.spanX;
                height += share * aboveElement.spanY;
                breadth += share * aboveElement.spanX;
                immersed += 0.5f * (above.lowerDepth + above.upperDepth) * share * aboveElement.spanX;
            }
            const Plate& at = bottom.wet ? bottom : above;
            const float rising = Dot(at.relative, up);
            const float slipping = Dot(at.relative, left);
            // A planing bottom that rises leaves the water behind: no suction holds it.
            const float held = rising > 0.0f ? 1.0f - planing : 1.0f;
            const float lift = -0.5f * rho * mParameters.verticalDrag * bottomElement.cosDeadrise * width * rising *
                               std::abs(rising) * station.strip * eased * held;
            const float sideways =
                -0.25f * rho * mParameters.lateralDrag * height * slipping * std::abs(slipping) * station.strip;
            const Vec3 push = up * lift + left * sideways;
            sectionForce += push;
            dynamicForce += push;
            dynamicTorque += Cross(at.arm, push);
            if (station.z >= bowFrom)
            {
                loads.bowForce += lift;
            }
        }
        // The waves the section radiates as it heaves and rolls.
        if (breadth > 1e-3f && mParameters.radiationDamping > 0.0f)
        {
            const float half = 0.5f * breadth;
            const float mean = immersed / breadth;
            const Vec3 arm = state.position[station.keelVertex];
            float height;
            Vec3 waterVelocity;
            Interpolate(state, 0.0f, station.z, height, waterVelocity);
            const float heaving = Dot(body.velocity + Cross(spin, arm) - waterVelocity, up);
            const float heaveWave =
                2.0f * std::sin(std::min(heaveNumber * half, kHalfPi)) * std::exp(-heaveNumber * mean);
            const float angle = std::min(rollNumber * half, kPi);
            const float rollWave =
                2.0f / rollNumber * (std::sin(angle) - angle * std::cos(angle)) * std::exp(-rollNumber * mean);
            const Vec3 push = up * (-heaveScale * heaveWave * heaveWave * heaving * station.strip);
            const Vec3 twist = forward * (-rollScale * rollWave * rollWave * Dot(spin, forward) * station.strip);
            sectionForce += push;
            dynamicForce += push;
            dynamicTorque += Cross(arm, push) + twist;
        }
    }
    state.primed = true;

    // Wave-making of what the hull still displaces, and the water it drags along its length.
    const float volume = std::max(staticForce.y / (rho * kG), 0.0f);
    Vec3 waveForce;
    if (!mWaveCoefficient.empty() && mDisplacedVolume > 0.0f)
    {
        const float share = volume / mDisplacedVolume;
        const float resistance = WaveResistance(std::abs(surge)) * share * share;
        waveForce = forward * (surge > 0.0f ? -resistance : resistance);
        loads.waveMaking += resistance;
    }
    AddOuter(loads.addedMass, Rotate(mMount.orientation, kForward), mWaveCentre,
             double(mParameters.surgeAddedMass) * rho * volume);

    loads.force += staticForce + dynamicForce + waveForce;
    loads.torque += staticTorque + dynamicTorque + Cross(Rotate(q, mWaveCentre), waveForce);
    loads.buoyancy += staticForce.y;
    loads.dynamicLift += dynamicForce.y;
    loads.friction += frictionAlong;
    loads.sectionForce += InverseRotate(hullToWorld, sectionForce + staticForce);
    loads.wettedLength = std::max(loads.wettedLength, wettedKeel);
    loads.volume += volume;
    loads.transomDraught = std::max(loads.transomDraught, draught[0]);
}

float Hull::WaveResistance(float speed) const
{
    if (mWaveCoefficient.empty() || speed <= 0.0f || mDesign.waterlineLength <= 0.0f)
    {
        return 0.0f;
    }
    const float froude = speed / std::sqrt(kG * mDesign.waterlineLength);
    const float weight = mParameters.waterDensity * kG * mDisplacedVolume;
    const size_t count = mWaveFroude.size();
    if (froude <= mWaveFroude[0])
    {
        // Below the table the resistance falls away steeply (the sixth power of the speed).
        return weight * mWaveCoefficient[0] * std::pow(froude / mWaveFroude[0], 6.0f);
    }
    if (froude >= mWaveFroude[count - 1])
    {
        const float ratio = mWaveFroude[count - 1] / froude;
        return weight * mWaveCoefficient[count - 1] * ratio * ratio;
    }
    const size_t upper = size_t(std::upper_bound(mWaveFroude.begin(), mWaveFroude.end(), froude) - mWaveFroude.begin());
    const float t = (froude - mWaveFroude[upper - 1]) / (mWaveFroude[upper] - mWaveFroude[upper - 1]);
    return weight * (mWaveCoefficient[upper - 1] + t * (mWaveCoefficient[upper] - mWaveCoefficient[upper - 1]));
}

void Hull::BuildWaveTable()
{
    // Michell (1898): R = 4 rho g^2 / (pi U^2) * integral over lambda from 1 of |A|^2 lambda^2 / sqrt(lambda^2 - 1),
    // A = double integral of dY/dx exp(k lambda^2 z + i k lambda x), k = g / U^2, Y the half-breadth at the
    // design waterline. With lambda = cosh u the weight becomes cosh^2 u. Y is taken bilinear on a grid of
    // stations and waterlines, so that both inner integrals are exact however fast the phase turns. An immersed
    // transom is left open: the hull's sources end there, as behind a dry transom.
    mWaveFroude.clear();
    mWaveCoefficient.clear();
    const u32 n = mShape.stations;
    const float waterline = mDesignDraught;
    float aft = 0.0f, fore = 0.0f, deepest = waterline;
    bool any = false;
    for (u32 i = 0; i < n; ++i)
    {
        deepest = std::min(deepest, mShape.Y(i, 0));
        if (mShape.Y(i, 0) < waterline)
        {
            aft = any ? std::min(aft, mShape.z[i]) : mShape.z[i];
            fore = any ? std::max(fore, mShape.z[i]) : mShape.z[i];
            any = true;
        }
    }
    const double length = double(fore) - double(aft);
    const double draught = double(waterline) - double(deepest);
    if (!any || length <= 0.0 || draught <= 0.0 || mDesign.volume <= 0.0f)
    {
        return;
    }
    constexpr u32 kAlong = 41;
    constexpr u32 kDeep = 11;
    std::vector<double> offsets(size_t(kAlong) * kDeep);
    for (u32 s = 0; s < kAlong; ++s)
    {
        const float z = aft + float(length) * float(s) / float(kAlong - 1);
        u32 upper = 1;
        while (upper + 1 < n && mShape.z[upper] < z)
        {
            ++upper;
        }
        const u32 lower = upper - 1;
        const float span = mShape.z[upper] - mShape.z[lower];
        const float t = span > 1e-6f ? std::clamp((z - mShape.z[lower]) / span, 0.0f, 1.0f) : 1.0f;
        for (u32 w = 0; w < kDeep; ++w)
        {
            const float height = waterline - float(draught) * (1.0f - float(w) / float(kDeep - 1));
            offsets[size_t(s) * kDeep + w] =
                (1.0f - t) * HalfBreadthAt(mShape, lower, height) + t * HalfBreadthAt(mShape, upper, height);
        }
    }
    const double ds = length / (kAlong - 1);
    const double dw = draught / (kDeep - 1);
    constexpr u32 kSpeeds = 32;
    std::vector<double> column(kAlong);
    for (u32 f = 0; f < kSpeeds; ++f)
    {
        const double froude = 0.12 * std::pow(3.2 / 0.12, double(f) / (kSpeeds - 1));
        const double speed = froude * std::sqrt(double(kG) * length);
        const double wave = double(kG) / (speed * speed);
        // Waves shorter than the stations' spacing find nothing in a hull of flat cells: up to where their
        // phase turns by 6 rad a cell.
        const double reach = std::acosh(std::clamp(6.0 / (wave * ds), 3.0, 40.0));
        double sum = 0.0;
        double u = 0.0;
        while (u < reach)
        {
            const double step = std::min(0.04, 0.3 / (wave * length * std::sinh(u) + 1e-9));
            const double lambda = std::cosh(u + 0.5 * step);
            const double decay = wave * lambda * lambda;
            const double turn = wave * lambda;
            // Each station's integral over the depth of Y exp(decay z), Y linear between waterlines.
            for (u32 s = 0; s < kAlong; ++s)
            {
                double total = 0.0;
                for (u32 w = 0; w + 1 < kDeep; ++w)
                {
                    const double za = -draught + dw * w;
                    const double zb = za + dw;
                    const double ya = offsets[size_t(s) * kDeep + w];
                    const double yb = offsets[size_t(s) * kDeep + w + 1];
                    if (decay * dw < 1e-3)
                    {
                        total += 0.5 * (ya + yb) * dw * std::exp(decay * 0.5 * (za + zb));
                    }
                    else
                    {
                        const double slope = (yb - ya) / dw;
                        total += std::exp(decay * zb) * (yb / decay - slope / (decay * decay)) -
                                 std::exp(decay * za) * (ya / decay - slope / (decay * decay));
                    }
                }
                column[s] = total;
            }
            // dY/dx is constant between stations: the integral of exp(i turn x) over a cell is its length
            // times sinc(turn ds / 2) at the middle's phase.
            const double half = 0.5 * turn * ds;
            const double sinc = half > 1e-6 ? std::sin(half) / half : 1.0;
            double real = 0.0, imaginary = 0.0;
            for (u32 s = 0; s + 1 < kAlong; ++s)
            {
                const double weight = (column[s + 1] - column[s]) * sinc;
                const double phase = turn * ds * (s + 0.5);
                real += weight * std::cos(phase);
                imaginary += weight * std::sin(phase);
            }
            sum += (real * real + imaginary * imaginary) * lambda * lambda * step;
            u += step;
        }
        const double resistance = 4.0 * double(kG) * double(kG) / (double(kPi) * speed * speed) * sum; // over rho
        mWaveFroude.push_back(float(froude));
        mWaveCoefficient.push_back(float(resistance / (double(kG) * mDesign.volume)));
    }
}

float Hull::EnclosedVolume() const
{
    double volume = 0.0;
    for (const Triangle& triangle : mTriangles)
    {
        volume += double(Dot(mVertices[triangle.a], Cross(mVertices[triangle.b], mVertices[triangle.c]))) / 6.0;
    }
    return float(volume);
}

Vec3 Hull::AreaVectorSum() const
{
    Vec3 sum;
    for (const Triangle& triangle : mTriangles)
    {
        sum +=
            Cross(mVertices[triangle.b] - mVertices[triangle.a], mVertices[triangle.c] - mVertices[triangle.a]) * 0.5f;
    }
    return sum;
}

AddedMassReaction SolveAddedMass(const BodyState& body, const Matrix6& addedMass, Vec3 force, Vec3 torque, Vec3 gravity)
{
    // In the body's frame: (M + A) a = F, M the body's own mass and principal inertia.
    const Vec3 spin = InverseRotate(body.orientation, body.angularVelocity);
    const Vec3 push = InverseRotate(body.orientation, force + gravity * body.mass);
    const Vec3 turn = InverseRotate(body.orientation, torque) - Cross(spin, Scale(body.inertia, spin));
    double a[6][7];
    const double own[6] = {body.mass, body.mass, body.mass, body.inertia.x, body.inertia.y, body.inertia.z};
    const double right[6] = {push.x, push.y, push.z, turn.x, turn.y, turn.z};
    for (int i = 0; i < 6; ++i)
    {
        for (int j = 0; j < 6; ++j)
        {
            a[i][j] = addedMass[i][j] + (i == j ? own[i] : 0.0);
        }
        a[i][6] = right[i];
    }
    // Gaussian elimination with partial pivoting: the matrix is symmetric and positive definite, but a pivot
    // costs nothing here.
    for (int column = 0; column < 6; ++column)
    {
        int pivot = column;
        for (int row = column + 1; row < 6; ++row)
        {
            if (std::abs(a[row][column]) > std::abs(a[pivot][column]))
            {
                pivot = row;
            }
        }
        for (int j = 0; j < 7; ++j)
        {
            std::swap(a[column][j], a[pivot][j]);
        }
        for (int row = column + 1; row < 6; ++row)
        {
            const double factor = a[row][column] / a[column][column];
            for (int j = column; j < 7; ++j)
            {
                a[row][j] -= factor * a[column][j];
            }
        }
    }
    double acceleration[6];
    for (int row = 5; row >= 0; --row)
    {
        double value = a[row][6];
        for (int j = row + 1; j < 6; ++j)
        {
            value -= a[row][j] * acceleration[j];
        }
        acceleration[row] = value / a[row][row];
    }
    double reaction[6];
    for (int i = 0; i < 6; ++i)
    {
        reaction[i] = 0.0;
        for (int j = 0; j < 6; ++j)
        {
            reaction[i] -= addedMass[i][j] * acceleration[j];
        }
    }
    return {Rotate(body.orientation, {float(reaction[0]), float(reaction[1]), float(reaction[2])}),
            Rotate(body.orientation, {float(reaction[3]), float(reaction[4]), float(reaction[5])})};
}

} // namespace air::physics
