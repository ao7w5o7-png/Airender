#pragma once

// Plain scalar layout shared by the scene, CPU surface queries and GPU shaders.
// Value-initialize to disable the model. Positions are absolute world metres;
// waveOrigin moves the analytic wave phases along with a translated scene.
#ifdef __cplusplus
namespace air::coast
{
#endif
struct CoastParameters
{
    float enabled;
    float seaLevel;
    float shoreX, shoreZ;
    float shoreRadius; // zero: no analytic shore
    float radiusCos2, phaseCos2;
    float radiusSin3, phaseSin3;
    float radiusCos5, phaseCos5;
    float radiusSin8, phaseSin8;
    float radiusCos12, phaseCos12;
    float waveOriginX, waveOriginZ;
    float offshoreStart, offshoreWidth;
    float shelterAlongStart, shelterAlongWidth;
    float shelterCentreZ, shelterHalfWidth, shelterSideWidth;
    float exposureStartX, exposureStartZ, exposureSlope, exposureWidth;
    float crossingStart, crossingWidth;
    float rippleWindReference;     // zero: use dynamics.wind directly; otherwise weather wind at the spectrum's speed
    float meterRadius, meterWidth; // zero radius: no local metering bias
    float meterY;                  // absolute world Y of the metering centre
    float strikeX, strikeZ, strikeSpanX, strikeSpanZ; // zero spans: no lightning region
    float spoutX, spoutZ, spoutRadius;                // zero radius: no waterspout
    float spoutWanderX, spoutWanderZ, spoutFrequencyX, spoutFrequencyZ;
};
#ifdef __cplusplus
static_assert(sizeof(CoastParameters) == 45 * sizeof(float));

// Rebase parameters before narrowing a double-precision world point to float.
// Query the returned model with coordinates relative to the same origin.
inline CoastParameters CoastParametersRelativeTo(CoastParameters model, double x, double y, double z)
{
    model.seaLevel = float(double(model.seaLevel) - y);
    model.shoreX = float(double(model.shoreX) - x);
    model.shoreZ = float(double(model.shoreZ) - z);
    model.waveOriginX = float(double(model.waveOriginX) - x);
    model.waveOriginZ = float(double(model.waveOriginZ) - z);
    model.offshoreStart = float(double(model.offshoreStart) - x);
    model.shelterAlongStart = float(double(model.shelterAlongStart) - x);
    model.shelterCentreZ = float(double(model.shelterCentreZ) - z);
    model.exposureStartX = float(double(model.exposureStartX) - x);
    model.exposureStartZ = float(double(model.exposureStartZ) - z);
    model.crossingStart = float(double(model.crossingStart) - x);
    model.meterY = float(double(model.meterY) - y);
    model.strikeX = float(double(model.strikeX) - x);
    model.strikeZ = float(double(model.strikeZ) - z);
    model.spoutX = float(double(model.spoutX) - x);
    model.spoutZ = float(double(model.spoutZ) - z);
    return model;
}
} // namespace air::coast
#else
CoastParameters CoastLoadParameters(uint buffer, uint offset)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[buffer];
    return data.Load<CoastParameters>(offset);
}
#endif
