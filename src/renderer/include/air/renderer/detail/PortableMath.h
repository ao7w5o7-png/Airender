#pragma once

// Elementary functions made of + - * /, sqrt and exact scaling by powers of two alone, which IEEE 754 rounds the same
// everywhere, where the C library's pow, exp, log, sin and cos may differ by an ulp between compilers and platforms:
// for what a built-in scene computes on the CPU, which must be the same on every platform (Scene.h; the procedural
// terrain, TerrainGenerate.cpp). In double, accurate to a few ulps of it: far more than the float results need.
// Shared with
// the built-in scenes (src/scenes); not for games.

#include <cmath>

namespace air::renderer::detail
{

// log2(x) for finite x > 0.
inline double PortableLog2(double x)
{
    int exponent = 0;
    double m = std::frexp(x, &exponent); // [0.5, 1): exact
    if (m < 0.70710678118654752)
    {
        m *= 2.0;
        --exponent;
    }
    // ln(m) = 2 atanh(s) = 2 (s + s^3 / 3 + s^5 / 5 + ...) with |s| < 0.1716: the terms after s^21 / 21 are below
    // 1e-18 of it.
    const double s = (m - 1.0) / (m + 1.0);
    const double s2 = s * s;
    double sum = 1.0 / 21.0;
    for (int k = 19; k >= 1; k -= 2)
    {
        sum = sum * s2 + 1.0 / double(k);
    }
    return double(exponent) + 2.0 * s * sum * 1.4426950408889634; // / ln 2
}

// 2^x for |x| < 1000.
inline double PortableExp2(double x)
{
    const double n = std::floor(x + 0.5);
    const double f = (x - n) * 0.69314718055994531; // |f| <= ln(2) / 2
    // e^f = 1 + f (1 + f / 2 (1 + f / 3 (...))): the terms after f^15 / 15! are below 1e-19.
    double sum = 1.0;
    for (int k = 15; k >= 1; --k)
    {
        sum = 1.0 + sum * f / double(k);
    }
    return std::ldexp(sum, int(n)); // exact
}

inline double PortableLog(double x)
{
    return PortableLog2(x) * 0.69314718055994531;
}

// x^y for x >= 0 (0 for x = 0 and y > 0).
inline double PortablePow(double x, double y)
{
    return x > 0.0 ? PortableExp2(y * PortableLog2(x)) : 0.0;
}

// sin(x) and cos(x) for |x| < 1e5 or so (the reduction by pi / 2 in double).
inline void PortableSinCos(double x, double& sine, double& cosine)
{
    // x = q pi / 2 + r, |r| <= pi / 4; pi / 2 in two parts so that q pi / 2 is exact enough.
    const double q = std::floor(x * 0.63661977236758134 + 0.5);
    const double r = (x - q * 1.5707963267341256) - q * 6.0771005065061922e-11;
    const double r2 = r * r;
    // Taylor series to r^17 and r^18: |r| <= 0.786 leaves below 1e-17.
    double s = 1.0;
    double c = 1.0;
    for (int k = 16; k >= 2; k -= 2)
    {
        s = 1.0 - s * r2 / (double(k) * double(k + 1));
        c = 1.0 - c * r2 / (double(k) * double(k - 1));
    }
    s *= r;
    const long long quadrant = static_cast<long long>(q) & 3;
    sine = quadrant == 0 ? s : quadrant == 1 ? c : quadrant == 2 ? -s : -c;
    cosine = quadrant == 0 ? c : quadrant == 1 ? -s : quadrant == 2 ? -c : s;
}

inline double PortableSin(double x)
{
    double s = 0.0;
    double c = 0.0;
    PortableSinCos(x, s, c);
    return s;
}

inline double PortableCos(double x)
{
    double s = 0.0;
    double c = 0.0;
    PortableSinCos(x, s, c);
    return c;
}

} // namespace air::renderer::detail
