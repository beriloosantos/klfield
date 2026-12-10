// Shared covariance-kernel definitions for the CPU (C++/OpenMP) and GPU
// (CuPy/NVRTC runtime compilation, or nvcc) backends.
//
// Coordinates are pre-scaled in Python by the (possibly anisotropic) correlation
// lengths, so every kernel here is written for a unit length scale. Only the
// isotropic correlation rho(r) is evaluated; the variance sigma^2 is applied as a
// multiplier.
#pragma once
#if !defined(__CUDACC_RTC__)
#include <cmath>
#endif

#if defined(__CUDACC__)
#define KLF_HD __host__ __device__ __forceinline__
#else
#define KLF_HD inline
#endif

namespace klfields {

enum KernelKind : int {
    SQUARED_EXPONENTIAL = 0,  // exp(-r^2 / 2)                       (default)
    EXPONENTIAL = 1,          // exp(-r)
    MATERN32 = 2,             // (1 + sqrt3 r) exp(-sqrt3 r)
    MATERN52 = 3,             // (1 + sqrt5 r + 5 r^2 / 3) exp(-sqrt5 r)
    RATIONAL_QUADRATIC = 4,   // (1 + r^2 / (2 alpha))^-alpha,  param = alpha
    TABULATED = 5,            // user rho(r): linear interpolation of a table on [0, rmax]
};

// Extra data some kernels need. `table` holds rho at r = k * dr, k = 0..ntab-1;
// beyond the table rho takes the last value (use a table that has decayed).
struct KernelParams {
    double param;
    const double* table;
    int ntab;
    double inv_dr;
};

KLF_HD double correlation_from_r2(int kind, double r2, const KernelParams& kp) {
    switch (kind) {
        case SQUARED_EXPONENTIAL:
            return exp(-0.5 * r2);
        case EXPONENTIAL:
            return exp(-sqrt(r2));
        case MATERN32: {
            const double a = 1.7320508075688772 * sqrt(r2);
            return (1.0 + a) * exp(-a);
        }
        case MATERN52: {
            const double r = sqrt(r2);
            const double a = 2.23606797749979 * r;
            return (1.0 + a + 5.0 * r2 / 3.0) * exp(-a);
        }
        case RATIONAL_QUADRATIC:
            return pow(1.0 + r2 / (2.0 * kp.param), -kp.param);
        case TABULATED: {
            const double t = sqrt(r2) * kp.inv_dr;
            const int k = (int)t;
            if (k >= kp.ntab - 1) return kp.table[kp.ntab - 1];
            const double w = t - k;
            return (1.0 - w) * kp.table[k] + w * kp.table[k + 1];
        }
        default:
            return 0.0;
    }
}

}  // namespace klfields
