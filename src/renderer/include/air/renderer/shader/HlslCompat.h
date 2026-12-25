// HLSL <-> C++ compatibility layer for code shared between shaders and the CPU (shared structs,
// BSDFs, samplers, the reference integrator used by tests).
//
// Shared code is written in the common subset of HLSL 2021 and C++20:
//   * vector types float2/float3/float4 and uint, component access through .x/.y/.z/.w (no swizzles)
//   * free functions dot, cross, normalize, length, lerp, saturate, clamp, min, max, abs, sqrt, ...
//   * AIR_INOUT(T) / AIR_OUT(T) for reference parameters, AIR_CONST for file-scope constants
//   * no pointers, references, templates, recursion or matrices
// In HLSL this header only defines the macros; in C++ it provides the types and functions in
// namespace air::hlsl.
#ifndef AIR_SHADER_HLSL_COMPAT_H
#define AIR_SHADER_HLSL_COMPAT_H

#ifdef __cplusplus

#include "air/core/Types.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#define AIR_INOUT(T) T&
#define AIR_OUT(T) T&
#define AIR_CONST static constexpr
#define AIR_INLINE inline // functions defined in shared headers, outside a class
#define AIR_UNROLL        // HLSL [unroll]: loops over register arrays must not index them dynamically
// The vectors' arithmetic, inlined wherever the compiler optimizes at all. What it calls instead, a program holds once
// for all of its sources: in a Debug build, which optimizes only some of them (cmake/AirCompileOptions.cmake), that is
// as likely as not the copy of one that is not.
#if defined(_MSC_VER) && !defined(__clang__)
#define AIR_HLSL_OP __forceinline
#else
#define AIR_HLSL_OP inline
#endif

// HLSL spells its intrinsics in lower case; the C++ mirror keeps the same names.
// NOLINTBEGIN(readability-identifier-naming)
namespace air::hlsl
{

using uint = u32;

struct float2
{
    float x = 0, y = 0;
    constexpr float2() = default;
    AIR_HLSL_OP constexpr float2(float s) : x(s), y(s) {} // NOLINT(google-explicit-constructor): HLSL scalar promotion
    AIR_HLSL_OP constexpr float2(float x_, float y_) : x(x_), y(y_) {}
    bool operator==(const float2&) const = default; // C++ only: whole-vector equality
};

struct float3
{
    float x = 0, y = 0, z = 0;
    constexpr float3() = default;
    AIR_HLSL_OP constexpr float3(float s)
        : x(s), y(s), z(s) {} // NOLINT(google-explicit-constructor): HLSL scalar promotion
    AIR_HLSL_OP constexpr float3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    bool operator==(const float3&) const = default;
};

struct float4
{
    float x = 0, y = 0, z = 0, w = 0;
    constexpr float4() = default;
    AIR_HLSL_OP constexpr float4(float s) : x(s), y(s), z(s), w(s) {} // NOLINT(google-explicit-constructor)
    AIR_HLSL_OP constexpr float4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    AIR_HLSL_OP constexpr float4(float3 v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
    bool operator==(const float4&) const = default;
};

static_assert(sizeof(float2) == 8 && sizeof(float3) == 12 && sizeof(float4) == 16);

// Component-wise arithmetic.
#define AIR_HLSL_VEC_OPS(T, APPLY)                                                                                     \
    AIR_HLSL_OP constexpr T operator+(T a, T b)                                                                        \
    {                                                                                                                  \
        return APPLY(a, b, +);                                                                                         \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T operator-(T a, T b)                                                                        \
    {                                                                                                                  \
        return APPLY(a, b, -);                                                                                         \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T operator*(T a, T b)                                                                        \
    {                                                                                                                  \
        return APPLY(a, b, *);                                                                                         \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T operator/(T a, T b)                                                                        \
    {                                                                                                                  \
        return APPLY(a, b, /);                                                                                         \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T operator*(T a, float s)                                                                    \
    {                                                                                                                  \
        return a * T(s);                                                                                               \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T operator*(float s, T a)                                                                    \
    {                                                                                                                  \
        return T(s) * a;                                                                                               \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T operator/(T a, float s)                                                                    \
    {                                                                                                                  \
        return a / T(s);                                                                                               \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T operator+(T a, float s)                                                                    \
    {                                                                                                                  \
        return a + T(s);                                                                                               \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T operator-(T a, float s)                                                                    \
    {                                                                                                                  \
        return a - T(s);                                                                                               \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T operator-(float s, T a)                                                                    \
    {                                                                                                                  \
        return T(s) - a;                                                                                               \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T operator-(T a)                                                                             \
    {                                                                                                                  \
        return T(0.0f) - a;                                                                                            \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T& operator+=(T& a, T b)                                                                     \
    {                                                                                                                  \
        return a = a + b;                                                                                              \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T& operator-=(T& a, T b)                                                                     \
    {                                                                                                                  \
        return a = a - b;                                                                                              \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T& operator*=(T& a, T b)                                                                     \
    {                                                                                                                  \
        return a = a * b;                                                                                              \
    }                                                                                                                  \
    AIR_HLSL_OP constexpr T& operator/=(T& a, T b)                                                                     \
    {                                                                                                                  \
        return a = a / b;                                                                                              \
    }

#define AIR_HLSL_APPLY2(a, b, op) float2(a.x op b.x, a.y op b.y)
#define AIR_HLSL_APPLY3(a, b, op) float3(a.x op b.x, a.y op b.y, a.z op b.z)
#define AIR_HLSL_APPLY4(a, b, op) float4(a.x op b.x, a.y op b.y, a.z op b.z, a.w op b.w)
AIR_HLSL_VEC_OPS(float2, AIR_HLSL_APPLY2)
AIR_HLSL_VEC_OPS(float3, AIR_HLSL_APPLY3)
AIR_HLSL_VEC_OPS(float4, AIR_HLSL_APPLY4)
#undef AIR_HLSL_VEC_OPS
#undef AIR_HLSL_APPLY2
#undef AIR_HLSL_APPLY3
#undef AIR_HLSL_APPLY4

// Scalar intrinsics.
AIR_HLSL_OP float saturate(float v)
{
    return std::clamp(v, 0.0f, 1.0f);
}
AIR_HLSL_OP float clamp(float v, float lo, float hi)
{
    return std::clamp(v, lo, hi);
}
AIR_HLSL_OP float lerp(float a, float b, float t)
{
    return a + (b - a) * t;
}
AIR_HLSL_OP float rsqrt(float v)
{
    return 1.0f / std::sqrt(v);
}
AIR_HLSL_OP float rcp(float v)
{
    return 1.0f / v;
}
AIR_HLSL_OP float frac(float v)
{
    return v - std::floor(v);
}
using std::abs;
using std::acos;
using std::asin;
using std::atan2;
using std::ceil;
using std::cos;
using std::exp;
using std::floor;
using std::isfinite;
using std::log;
using std::log2;
using std::max;
using std::min;
using std::pow;
using std::sin;
using std::sqrt;
using std::tan;
AIR_HLSL_OP uint asuint(float v)
{
    uint u;
    std::memcpy(&u, &v, 4);
    return u;
}
AIR_HLSL_OP float asfloat(uint u)
{
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}
// The half float in the low 16 bits of h.
inline float f16tof32(uint h)
{
    const uint sign = (h & 0x8000u) << 16;
    const uint exponent = (h >> 10) & 0x1Fu;
    const uint mantissa = h & 0x3FFu;
    if (exponent == 0)
    {
        const float subnormal = float(mantissa) * 5.9604644775390625e-8f; // 2^-24
        return sign != 0 ? -subnormal : subnormal;
    }
    const uint bits =
        exponent == 31 ? sign | 0x7F800000u | (mantissa << 13) : sign | ((exponent + 112u) << 23) | (mantissa << 13);
    return asfloat(bits);
}

// Vector intrinsics.
AIR_HLSL_OP constexpr float dot(float2 a, float2 b)
{
    return a.x * b.x + a.y * b.y;
}
AIR_HLSL_OP constexpr float dot(float3 a, float3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
AIR_HLSL_OP constexpr float dot(float4 a, float4 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
AIR_HLSL_OP constexpr float3 cross(float3 a, float3 b)
{
    return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
AIR_HLSL_OP float length(float3 v)
{
    return std::sqrt(dot(v, v));
}
AIR_HLSL_OP float length(float2 v)
{
    return std::sqrt(dot(v, v));
}
AIR_HLSL_OP float3 normalize(float3 v)
{
    return v * (1.0f / length(v));
}
AIR_HLSL_OP float3 lerp(float3 a, float3 b, float t)
{
    return a + (b - a) * t;
}
AIR_HLSL_OP float3 lerp(float3 a, float3 b, float3 t)
{
    return a + (b - a) * t;
}
AIR_HLSL_OP float3 saturate(float3 v)
{
    return float3(saturate(v.x), saturate(v.y), saturate(v.z));
}
AIR_HLSL_OP float3 min(float3 a, float3 b)
{
    return float3(std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z));
}
AIR_HLSL_OP float3 max(float3 a, float3 b)
{
    return float3(std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z));
}
AIR_HLSL_OP float3 abs(float3 v)
{
    return float3(std::abs(v.x), std::abs(v.y), std::abs(v.z));
}
AIR_HLSL_OP float3 sqrt(float3 v)
{
    return float3(std::sqrt(v.x), std::sqrt(v.y), std::sqrt(v.z));
}
AIR_HLSL_OP float3 exp(float3 v)
{
    return float3(std::exp(v.x), std::exp(v.y), std::exp(v.z));
}
AIR_HLSL_OP float3 pow(float3 v, float e)
{
    return float3(std::pow(v.x, e), std::pow(v.y, e), std::pow(v.z, e));
}
AIR_HLSL_OP float3 reflect(float3 i, float3 n)
{
    return i - 2.0f * dot(n, i) * n;
}
AIR_HLSL_OP bool any(float3 v)
{
    return v.x != 0.0f || v.y != 0.0f || v.z != 0.0f;
}

} // namespace air::hlsl
// NOLINTEND(readability-identifier-naming)
#undef AIR_HLSL_OP

#else // HLSL

#define AIR_INOUT(T) inout T
#define AIR_OUT(T) out T
#define AIR_CONST static const
#define AIR_INLINE
#define AIR_UNROLL [unroll]

#endif

#endif // AIR_SHADER_HLSL_COMPAT_H
