// Exposes the output in place with the adapted exposure instead of the camera's, and moves each pixel's region
// towards middle grey (local exposure): the bilateral grid, sampled at the pixel's place and its own log
// luminance, gives its region's smoothed log luminance (the base); the base's distance from middle grey is
// scaled by highlightContrast above it up to highlightKnee stops, by kneeContrast beyond, and by
// shadowContrast below it, the pixel's distance from the base by detailStrength. The result stays
// scene-linear: the tone mapper follows.

#include "Exposure.hlsli"

SamplerState gLinearClamp : register(s0);

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.width || id.y >= g.height)
    {
        return;
    }
    RWTexture2D<float4> image = ResourceDescriptorHeap[g.image];
    StructuredBuffer<ExposureState> states = ResourceDescriptorHeap[g.state];
    const float exposure = ExposureScale(states[0].ev100);
    const float4 value = image[id.xy];
    float3 color = value.rgb * (exposure / g.cameraExposure);
    float logLuminance;
    if ((g.flags & kFlagLocal) != 0u && LogLuminance(value.rgb, logLuminance))
    {
        Texture3D<float2> grid = ResourceDescriptorHeap[g.gridInput];
        // Cell i's centre lies at pixel (i + 0.5) * cellSize, slice j's at the middle of its half stop.
        const float2 cell = (float2(id.xy) + 0.5f) / (float(g.cellSize) * float2(g.gridWidth, g.gridHeight));
        const float2 smoothed = grid.SampleLevel(gLinearClamp, float3(cell, LogPosition(logLuminance)), 0.0f);
        const float base = smoothed.y > 1e-6f ? smoothed.x / smoothed.y : logLuminance;
        // The region's distance from middle grey at the adapted exposure, in stops.
        const float distance = base - log2(kMiddleGrey / exposure);
        const float scaled = distance > 0.0f ? g.highlightContrast * min(distance, g.highlightKnee) +
                                                   g.kneeContrast * max(distance - g.highlightKnee, 0.0f)
                                             : g.shadowContrast * distance;
        const float stops =
            clamp(scaled - distance + (g.detailStrength - 1.0f) * (logLuminance - base), -12.0f, 12.0f);
        if (g.view == kViewBase)
        {
            color = exp2(base) * exposure;
        }
        else if (g.view == kViewGain)
        {
            // Display colours (the feature marks the output as display-referred): the image in grey, tinted
            // blue where the local exposure darkens it and red where it brightens it, fully at 4 stops.
            const float y = Luminance(color);
            const float shade = 0.1f + 0.6f * y / (1.0f + y);
            const float3 tint = stops < 0.0f ? float3(0.05f, 0.25f, 1.0f) : float3(1.0f, 0.2f, 0.05f);
            color = lerp(float3(shade, shade, shade), tint, saturate(abs(stops) / 4.0f));
        }
        else
        {
            color *= exp2(stops);
        }
    }
    image[id.xy] = float4(color, value.a);
}
