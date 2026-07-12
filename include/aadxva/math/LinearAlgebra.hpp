#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

using namespace std;

namespace aadxva::math {

using Matrix = vector<vector<double>>;
using Vector = vector<double>;

// Lower triangular Cholesky factor L such that A = L L^T. Used to turn a
// correlation matrix into a factor that maps independent normals into
// correlated ones for the scenario generator.
inline Matrix cholesky(const Matrix& a) {
    size_t n = a.size();
    Matrix l(n, Vector(n, 0.0));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double sum = a[i][j];
            for (size_t k = 0; k < j; ++k) sum -= l[i][k] * l[j][k];
            if (i == j) {
                if (sum <= 0.0) throw runtime_error("cholesky: matrix not positive definite");
                l[i][j] = std::sqrt(sum);
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    return l;
}

// Solve a small dense linear system A x = b by Gaussian elimination with
// partial pivoting. Used for the Longstaff Schwartz regression normal
// equations where the system is only a few unknowns wide.
inline Vector solve(Matrix a, Vector b) {
    size_t n = a.size();
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = col;
        double best = fabs(a[col][col]);
        for (size_t r = col + 1; r < n; ++r) {
            if (fabs(a[r][col]) > best) { best = fabs(a[r][col]); pivot = r; }
        }
        if (best < 1e-14) { a[col][col] += 1e-12; }
        if (pivot != col) { swap(a[col], a[pivot]); swap(b[col], b[pivot]); }
        double diag = a[col][col];
        for (size_t r = col + 1; r < n; ++r) {
            double factor = a[r][col] / diag;
            for (size_t c = col; c < n; ++c) a[r][c] -= factor * a[col][c];
            b[r] -= factor * b[col];
        }
    }
    Vector x(n, 0.0);
    for (long i = static_cast<long>(n) - 1; i >= 0; --i) {
        double sum = b[static_cast<size_t>(i)];
        for (size_t c = static_cast<size_t>(i) + 1; c < n; ++c) sum -= a[static_cast<size_t>(i)][c] * x[c];
        x[static_cast<size_t>(i)] = sum / a[static_cast<size_t>(i)][static_cast<size_t>(i)];
    }
    return x;
}

} // namespace aadxva::math
