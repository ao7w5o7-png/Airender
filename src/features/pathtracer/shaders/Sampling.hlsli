// Random numbers, orthonormal frames and hemisphere / triangle sampling.
// Shared by HLSL and C++ (see air/renderer/shader/HlslCompat.h for the rules).
#ifndef AIR_PT_SAMPLING_HLSLI
#define AIR_PT_SAMPLING_HLSLI

AIR_CONST float kPi = 3.14159265358979f;
AIR_CONST float kTwoPi = 6.28318530717959f;
AIR_CONST float kInvPi = 0.318309886183791f;

// PCG hash (Jarzynski & Olano 2020).
uint Pcg(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Uniform float in [0, 1), the next of the sequence `seed` holds (PCG32, O'Neill 2014): the state steps by Pcg's LCG,
// whose one cycle holds every 32-bit state, and the number is Pcg's output of that step. A state that was the previous
// number's hash instead followed the cycles of a random permutation, and some are short: a seed of `ocean`'s white
// furnace came back after 21 numbers (Sampling_RandomNumbersFollowOneCycle).
float Rand(AIR_INOUT(uint) seed)
{
    uint value = Pcg(seed);
    seed = seed * 747796405u + 2891336453u;
    return float(value >> 8) * (1.0f / 16777216.0f);
}

// Two and three uniforms, drawn in order. float2(Rand(seed), Rand(seed)) is not: C++ leaves the
// order of a constructor's arguments open (MSVC and GCC draw the last one first, clang and DXC the
// first), so the CPU reference would follow other random streams on other compilers.
float2 Rand2(AIR_INOUT(uint) seed)
{
    float x = Rand(seed);
    float y = Rand(seed);
    return float2(x, y);
}

float3 Rand3(AIR_INOUT(uint) seed)
{
    float x = Rand(seed);
    float y = Rand(seed);
    float z = Rand(seed);
    return float3(x, y, z);
}

float Luminance(float3 c)
{
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

float MaxComponent(float3 c)
{
    return max(c.x, max(c.y, c.z));
}

// Orthonormal basis around n (Duff et al. 2017). Local space: z = normal.
struct Frame
{
    float3 t;
    float3 b;
    float3 n;
};

Frame MakeFrame(float3 n)
{
    float s = n.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float b = n.x * n.y * a;
    Frame f;
    f.t = float3(1.0f + s * n.x * n.x * a, s * b, -s * n.x);
    f.b = float3(b, s + n.y * n.y * a, -n.y);
    f.n = n;
    return f;
}

float3 ToLocal(Frame f, float3 v)
{
    return float3(dot(v, f.t), dot(v, f.b), dot(v, f.n));
}

float3 ToWorld(Frame f, float3 v)
{
    return f.t * v.x + f.b * v.y + f.n * v.z;
}

// Cosine weighted hemisphere around +z. pdf = z / pi.
float3 SampleCosineHemisphere(float2 u)
{
    float r = sqrt(u.x);
    float phi = kTwoPi * u.y;
    return float3(r * cos(phi), r * sin(phi), sqrt(max(0.0f, 1.0f - u.x)));
}

// Uniform point on a triangle, returned as barycentrics (b1, b2) of vertices 1 and 2.
float2 SampleTriangle(float2 u)
{
    float su = sqrt(u.x);
    return float2(1.0f - su, u.y * su);
}

// Power heuristic (beta = 2) for multiple importance sampling.
float PowerHeuristic(float pdfA, float pdfB)
{
    float a = pdfA * pdfA;
    float b = pdfB * pdfB;
    return a + b > 0.0f ? a / (a + b) : 0.0f;
}

#endif
