#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

namespace aadxva::math {

using Matrix = std::vector<std::vector<double>>;
using Vector = std::vector<double>;

inline Matrix cholesky(const Matrix& a) {
    size_t n = a.size();
    for (const auto& row : a)
        if (row.size() != n) throw std::invalid_argument("cholesky: matrix is not square");
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < i; ++j)
            if (std::fabs(a[i][j] - a[j][i]) > 1e-8)
                throw std::invalid_argument("cholesky: matrix is not symmetric");
    Matrix l(n, Vector(n, 0.0));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double sum = a[i][j];
            for (size_t k = 0; k < j; ++k) sum -= l[i][k] * l[j][k];
            if (i == j) {
                // Zero pivots are allowed (perfect correlation or zero variance).
                if (sum < -1e-10 * std::fabs(a[i][i]))
                    throw std::runtime_error("cholesky: matrix not positive semi-definite");
                l[i][j] = sum > 1e-12 * std::fabs(a[i][i]) ? std::sqrt(sum) : 0.0;
            } else {
                l[i][j] = l[j][j] > 0.0 ? sum / l[j][j] : 0.0;
            }
        }
    }
    return l;
}

inline Vector solve(Matrix a, Vector b) {
    size_t n = a.size();
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = col;
        double best = std::fabs(a[col][col]);
        for (size_t r = col + 1; r < n; ++r) {
            if (std::fabs(a[r][col]) > best) { best = std::fabs(a[r][col]); pivot = r; }
        }
        if (best < 1e-14) { a[col][col] += 1e-12; }
        if (pivot != col) { std::swap(a[col], a[pivot]); std::swap(b[col], b[pivot]); }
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

}
