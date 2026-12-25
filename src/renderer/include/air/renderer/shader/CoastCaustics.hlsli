// First-order focusing of sunlight at a refracted bed hit. Trace the mean
// sun ray back to the sea, then evaluate the curvature of the same waves
// that tilt the camera ray. Only the sun's contribution changes.
float CoastFocus(IntegratorParams params, float2 receiver, float3 normal, float depth, float eta, float amplitude, float pixel)
{
    float3 sun = params.sky.sunDirection;
    float visible = smoothstep(.06f, .32f, sun.y) * smoothstep(.025f, .19f, depth) *
                    (1.f - smoothstep(1.8f, 4.6f, depth)) * (1.f - smoothstep(.018f, .066f, pixel));
    if (visible <= 0.f || amplitude <= 0.f)
        return 0.f;

    float invCos = rsqrt(max(.01f, 1.f - eta * eta * dot(sun.xz, sun.xz)));
    float2 u = eta * invCos * sun.xz;
    visible *= saturate(normal.y + dot(normal.xz, u));
    float2 entry = receiver + depth * u;
    float patch = RipplePatch(entry, params.rippleHeading, params.rippleDrift, params.rippleGusts);
    float scale = amplitude * RippleStrength(params.rippleWind, patch) * sqrt(2.f / float(kRippleWaves));
    // Differentiate the refracted horizontal displacement with respect to
    // slope. For oblique sunlight the footprint stretches along the sun.
    float travel = depth * (1.f - eta * sun.y * invCos);
    float2 at = entry / kRippleTile;
    // Integrate over the projected pixel and solar disc. Broaden with
    // depth for unresolved roughness before taking the area ratio.
    float variance = .44f * pixel * pixel + depth * depth *
                     (.000088f + .5f * saturate(1.f - params.sky.sunCosRadius));
    float3 h = 0.f; // xx, xz, zz of the height Hessian
    float spread = 0.f;
    [loop]
    for (uint i = 0u; i < kRippleWaves; ++i)
    {
        float k = kRippleTable[6u * i];
        float filter = exp(-.5f * k * k * variance);
        if (filter < .001f)
            break;
        float2 d = RippleTurn(params.rippleHeading, kRippleTable[6u * i + 2u], kRippleTable[6u * i + 3u]);
        float2 n = RippleCycles(k, d);
        float cycles = frac(n.x * at.x) + frac(n.y * at.y) + kRippleTable[6u * i + 4u] -
                       frac(kRippleTable[6u * i + 1u] * params.rippleTime);
        float a = travel * scale * k * filter * kRippleTable[6u * i + 5u];
        h -= a * cos(kRippleTwoPi * cycles) * float3(d.x * d.x, d.x * d.y, d.y * d.y);
        float b = a * (1.f + dot(u, d) * dot(u, d));
        spread += .5f * b * b;
    }

    // det(I + (I + u u^T) h). A finite core bounds folds where several
    // rays converge. Remove the leading positive bias of the reciprocal
    // at the mean intercept so a moving patch does not light the whole bed.
    float trace = h.x + h.z + dot(u, float2(dot(h.xy, u), dot(h.yz, u)));
    float area = 1.f + trace + (1.f + dot(u, u)) * (h.x * h.z - h.y * h.y);
    float gain = sqrt(1.12f) * rsqrt(area * area + .12f);
    // Fit to the mean gain of random phases of the coastal spectrum.
    float bias = .81f * spread / (1.f + .74f * spread * spread);
    return visible * clamp(gain - 1.f - bias, -.76f, 1.9f);
}
