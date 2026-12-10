// CPU backend: OpenMP-parallel covariance assembly and matrix-free products.
//
// Builds on the C/OpenMP/MPI experiments in legacy/cad_parallel/, generalised to
// any spatial dimension and several covariance kernels.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "kernels.hpp"

namespace py = pybind11;
using klfields::correlation_from_r2;
using klfields::KernelParams;

using CArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

struct Points {
    const double* data;
    int64_t n;
    int64_t d;
};

Points as_points(const CArray& coords) {
    if (coords.ndim() != 2) throw std::invalid_argument("coords must be a 2D array (n, dim)");
    return {coords.data(), coords.shape(0), coords.shape(1)};
}

KernelParams make_params(double param, const CArray& table, double rmax) {
    KernelParams kp{param, nullptr, 0, 0.0};
    if (table.size() > 0) {
        if (table.size() < 2 || rmax <= 0) throw std::invalid_argument("table needs >= 2 entries and rmax > 0");
        kp.table = table.data();
        kp.ntab = (int)table.size();
        kp.inv_dr = (kp.ntab - 1) / rmax;
    }
    return kp;
}

inline double sqdist(const double* a, const double* b, int64_t d) {
    double s = 0.0;
    for (int64_t k = 0; k < d; ++k) {
        const double t = a[k] - b[k];
        s += t * t;
    }
    return s;
}

// Full symmetric covariance matrix (n x n). Lower triangle computed, mirrored.
py::array_t<double> dense(const CArray& coords, int kind, double sigma2, double param, const CArray& table, double rmax) {
    const Points p = as_points(coords);
    const KernelParams kp = make_params(param, table, rmax);
    py::array_t<double> out({p.n, p.n});
    double* Q = out.mutable_data();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 64)
        for (int64_t i = 0; i < p.n; ++i) {
            const double* xi = p.data + i * p.d;
            Q[i * p.n + i] = sigma2;
            for (int64_t j = 0; j < i; ++j) {
                const double v = sigma2 * correlation_from_r2(kind, sqdist(xi, p.data + j * p.d, p.d), kp);
                Q[i * p.n + j] = v;
                Q[j * p.n + i] = v;
            }
        }
    }
    return out;
}

// Packed lower triangle including the diagonal, row-major:
// index(i, j) = i * (i + 1) / 2 + j for j <= i. Half the memory of dense().
py::array_t<double> packed(const CArray& coords, int kind, double sigma2, double param, const CArray& table, double rmax) {
    const Points p = as_points(coords);
    const KernelParams kp = make_params(param, table, rmax);
    const int64_t len = p.n * (p.n + 1) / 2;
    py::array_t<double> out(len);
    double* q = out.mutable_data();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 64)
        for (int64_t i = 0; i < p.n; ++i) {
            const double* xi = p.data + i * p.d;
            const int64_t row = i * (i + 1) / 2;
            for (int64_t j = 0; j < i; ++j)
                q[row + j] = sigma2 * correlation_from_r2(kind, sqdist(xi, p.data + j * p.d, p.d), kp);
            q[row + i] = sigma2;
        }
    }
    return out;
}

// Matrix-free Y = Q X, with X of shape (n, m). Q is never stored: memory is
// O(n * (dim + m)) instead of O(n^2). Each row of Y is owned by one thread, so
// no reductions or atomics are needed (each kernel value is computed twice).
// The loop is specialised on the kernel kind and the dimension so the switch and
// the distance loop leave the inner loop; kernel values for a tile of points are
// computed first, then reused for all m columns (block eigensolvers send m ~ 12).
namespace detail {
// Register/cache blocking: a block of RB rows and a tile of TILE points give an
// RB x TILE block of kernel values; the matching TILE x m rows of X stay in L1/L2
// while they are reused by the RB rows (without it every row streams all of X,
// and threads saturate the cache bandwidth for m ~ 10-30 columns).
template <int KIND, int D>
void matmat_rows(const Points& p, const KernelParams& kp, double sigma2, const double* x, int64_t m, double* y) {
    constexpr int64_t TILE = 128, RB = 32;
    const int64_t d = D > 0 ? D : p.d;
    const int64_t nblocks = (p.n + RB - 1) / RB;
#pragma omp parallel
    {
        std::vector<double> acc(static_cast<size_t>(RB * m));
        std::vector<double> c(static_cast<size_t>(RB * TILE));
#pragma omp for schedule(dynamic, 4)
        for (int64_t blk = 0; blk < nblocks; ++blk) {
            const int64_t i0 = blk * RB, nr = std::min(RB, p.n - i0);
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int64_t j0 = 0; j0 < p.n; j0 += TILE) {
                const int64_t nt = std::min(TILE, p.n - j0);
                const double* pj = p.data + j0 * d;
                for (int64_t r = 0; r < nr; ++r) {
                    const double* xi = p.data + (i0 + r) * d;
                    double* cr = c.data() + r * TILE;
                    for (int64_t t = 0; t < nt; ++t) {
                        double r2 = 0.0;
                        for (int64_t k = 0; k < d; ++k) {
                            const double u = xi[k] - pj[t * d + k];
                            r2 += u * u;
                        }
                        cr[t] = r2;
                    }
                    for (int64_t t = 0; t < nt; ++t) cr[t] = correlation_from_r2(KIND, cr[t], kp);
                }
                const double* xj = x + j0 * m;
                if (m == 1) {
                    for (int64_t r = 0; r < nr; ++r) {
                        const double* cr = c.data() + r * TILE;
                        double s = 0.0;
                        for (int64_t t = 0; t < nt; ++t) s += cr[t] * xj[t];
                        acc[r] += s;
                    }
                } else {
                    for (int64_t r = 0; r < nr; ++r) {
                        const double* cr = c.data() + r * TILE;
                        double* ar = acc.data() + r * m;
                        for (int64_t t = 0; t < nt; ++t) {
                            const double ct = cr[t];
                            const double* row = xj + t * m;
                            for (int64_t k = 0; k < m; ++k) ar[k] += ct * row[k];
                        }
                    }
                }
            }
            for (int64_t r = 0; r < nr; ++r)
                for (int64_t k = 0; k < m; ++k) y[(i0 + r) * m + k] = sigma2 * acc[r * m + k];
        }
    }
}

template <int KIND>
void matmat_dim(const Points& p, const KernelParams& kp, double sigma2, const double* x, int64_t m, double* y) {
    switch (p.d) {
        case 1: return matmat_rows<KIND, 1>(p, kp, sigma2, x, m, y);
        case 2: return matmat_rows<KIND, 2>(p, kp, sigma2, x, m, y);
        case 3: return matmat_rows<KIND, 3>(p, kp, sigma2, x, m, y);
        default: return matmat_rows<KIND, 0>(p, kp, sigma2, x, m, y);
    }
}
}  // namespace detail

py::array_t<double> matmat(const CArray& coords, int kind, double sigma2, double param, const CArray& table, double rmax,
                           const CArray& X) {
    const Points p = as_points(coords);
    const KernelParams kp = make_params(param, table, rmax);
    if (X.ndim() != 2 || X.shape(0) != p.n)
        throw std::invalid_argument("X must have shape (n, m) matching coords");
    const int64_t m = X.shape(1);
    const double* x = X.data();
    py::array_t<double> out({p.n, m});
    double* y = out.mutable_data();
    {
        py::gil_scoped_release release;
        using namespace klfields;
        switch (kind) {
            case SQUARED_EXPONENTIAL: detail::matmat_dim<SQUARED_EXPONENTIAL>(p, kp, sigma2, x, m, y); break;
            case EXPONENTIAL: detail::matmat_dim<EXPONENTIAL>(p, kp, sigma2, x, m, y); break;
            case MATERN32: detail::matmat_dim<MATERN32>(p, kp, sigma2, x, m, y); break;
            case MATERN52: detail::matmat_dim<MATERN52>(p, kp, sigma2, x, m, y); break;
            case RATIONAL_QUADRATIC: detail::matmat_dim<RATIONAL_QUADRATIC>(p, kp, sigma2, x, m, y); break;
            case TABULATED: detail::matmat_dim<TABULATED>(p, kp, sigma2, x, m, y); break;
            default: throw std::invalid_argument("unknown kernel kind");
        }
    }
    return out;
}

// Covariance between two point sets (n1 x n2), used to evaluate modes at new
// points (Nystrom interpolation).
py::array_t<double> cross(const CArray& a, const CArray& b, int kind, double sigma2, double param, const CArray& table,
                          double rmax) {
    const Points pa = as_points(a), pb = as_points(b);
    const KernelParams kp = make_params(param, table, rmax);
    if (pa.d != pb.d) throw std::invalid_argument("point sets must have the same dimension");
    py::array_t<double> out({pa.n, pb.n});
    double* C = out.mutable_data();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < pa.n; ++i)
            for (int64_t j = 0; j < pb.n; ++j)
                C[i * pb.n + j] =
                    sigma2 * correlation_from_r2(kind, sqdist(pa.data + i * pa.d, pb.data + j * pb.d, pa.d), kp);
    }
    return out;
}

int max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void set_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#else
    (void)n;
#endif
}

}  // namespace

PYBIND11_MODULE(_cpu, m) {
    m.doc() = "klfields CPU backend (C++/OpenMP)";
    m.def("dense", &dense, py::arg("coords"), py::arg("kind"), py::arg("sigma2"), py::arg("param"), py::arg("table"), py::arg("rmax"));
    m.def("packed", &packed, py::arg("coords"), py::arg("kind"), py::arg("sigma2"), py::arg("param"), py::arg("table"), py::arg("rmax"));
    m.def("matmat", &matmat, py::arg("coords"), py::arg("kind"), py::arg("sigma2"), py::arg("param"), py::arg("table"), py::arg("rmax"),
          py::arg("X"));
    m.def("cross", &cross, py::arg("a"), py::arg("b"), py::arg("kind"), py::arg("sigma2"), py::arg("param"), py::arg("table"), py::arg("rmax"));
    m.def("max_threads", &max_threads);
    m.def("set_threads", &set_threads, py::arg("n"));
#ifdef _OPENMP
    m.attr("has_openmp") = true;
#else
    m.attr("has_openmp") = false;
#endif
}
