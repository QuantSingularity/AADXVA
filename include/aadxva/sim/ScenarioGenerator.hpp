#pragma once

#include "aadxva/market/Curves.hpp"
#include "aadxva/math/LinearAlgebra.hpp"
#include "aadxva/sim/HullWhite.hpp"
#include "aadxva/sim/TimeGrid.hpp"

#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace aadxva::sim {

struct EquityParams {
    double spot = 100.0;
    double vol = 0.2;
    double dividend = 0.0;
};

struct HullWhiteParams {
    double meanReversion = 0.1;
    double vol = 0.008;
};

struct Scenarios {
    size_t paths = 0;
    size_t nodes = 0;
    size_t underlyings = 0;
    HullWhiteModel model;
    std::vector<EquityParams> equities;
    std::vector<double> rateCorrelation;  // equity-rate correlation per underlying

    std::vector<double> spots;           // [path][node][underlying]
    std::vector<double> brownians;       // [path][node][underlying]
    std::vector<double> factors;         // [path][node], Hull-White x
    std::vector<double> integratedRates; // [path][node]

    size_t at(size_t p, size_t n) const { return p * nodes + n; }
    double spot(size_t p, size_t n, size_t u) const { return spots[at(p, n) * underlyings + u]; }
    double brownian(size_t p, size_t n, size_t u) const {
        return brownians[at(p, n) * underlyings + u];
    }
    double factor(size_t p, size_t n) const { return factors[at(p, n)]; }
    double integratedRate(size_t p, size_t n) const { return integratedRates[at(p, n)]; }
    double discount(size_t p, size_t n) const { return std::exp(-integratedRate(p, n)); }
};

// Simulates correlated equities and a Hull-White short rate without time
// discretisation error.
//
// The correlation matrix may be either
//   N x N             equity correlations only; the rate factor is independent
//   (N + 1) x (N + 1) rate factor first, then the equities in order
//
// Paths are antithetic in pairs: path 2k + 1 uses the negated draws of path 2k.
class ScenarioGenerator {
public:
    ScenarioGenerator(std::vector<EquityParams> equities, const math::Matrix& correlation,
                      const market::DiscountCurve& curve, const HullWhiteParams& hw = {})
        : equities_(std::move(equities)) {
        const size_t n = equities_.size();
        if (n == 0) throw std::invalid_argument("ScenarioGenerator: no equities");
        if (!(hw.meanReversion > 0.0) || !(hw.vol >= 0.0))
            throw std::invalid_argument("ScenarioGenerator: invalid Hull-White parameters");
        for (const auto& row : correlation)
            if (row.size() != correlation.size())
                throw std::invalid_argument("ScenarioGenerator: correlation must be square");
        model_ = {curve.rate(), hw.meanReversion, hw.vol};

        full_ = correlation;
        if (correlation.size() == n) {
            full_.assign(n + 1, std::vector<double>(n + 1, 0.0));
            full_[0][0] = 1.0;
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < n; ++j) full_[i + 1][j + 1] = correlation[i][j];
        } else if (correlation.size() != n + 1) {
            throw std::invalid_argument(
                "ScenarioGenerator: correlation must be N x N or (N + 1) x (N + 1)");
        }
        math::cholesky(full_);  // fail early on an infeasible matrix
    }

    Scenarios simulate(const TimeGrid& grid, size_t paths, unsigned long seed) const {
        if (paths == 0) throw std::invalid_argument("ScenarioGenerator: paths must be positive");
        const size_t n = equities_.size();
        const size_t nodes = grid.size();
        const size_t dim = n + 2;  // equity increments, factor noise, integral noise

        Scenarios s;
        s.paths = paths;
        s.nodes = nodes;
        s.underlyings = n;
        s.model = model_;
        s.equities = equities_;
        for (size_t u = 0; u < n; ++u) s.rateCorrelation.push_back(full_[0][u + 1]);
        s.spots.resize(paths * nodes * n);
        s.brownians.assign(paths * nodes * n, 0.0);
        s.factors.assign(paths * nodes, 0.0);
        s.integratedRates.assign(paths * nodes, 0.0);

        std::vector<math::Matrix> chol;
        for (size_t i = 0; i + 1 < nodes; ++i) chol.push_back(stepCholesky(grid.dt(i)));

        std::mt19937_64 engine(seed);
        std::normal_distribution<double> normal(0.0, 1.0);
        std::vector<double> draws((nodes - 1) * dim), noise(dim);

        for (size_t p = 0; p < paths; ++p) {
            const bool mirrored = (p % 2 == 1);
            if (!mirrored)
                for (double& d : draws) d = normal(engine);

            double x = 0.0, integralX = 0.0;
            std::vector<double> w(n, 0.0);
            for (size_t u = 0; u < n; ++u) s.spots[u + s.at(p, 0) * n] = equities_[u].spot;

            for (size_t i = 0; i + 1 < nodes; ++i) {
                const double dt = grid.dt(i), t = grid[i + 1];
                const math::Matrix& L = chol[i];
                for (size_t r = 0; r < dim; ++r) {
                    double sum = 0.0;
                    for (size_t c = 0; c <= r; ++c) sum += L[r][c] * draws[i * dim + c];
                    noise[r] = mirrored ? -sum : sum;
                }
                integralX += x * model_.B(dt) + noise[n + 1];
                x = x * std::exp(-model_.meanReversion * dt) + noise[n];

                const double integrated =
                    model_.rate * t + 0.5 * model_.integralVariance(t) + integralX;
                s.factors[s.at(p, i + 1)] = x;
                s.integratedRates[s.at(p, i + 1)] = integrated;
                for (size_t u = 0; u < n; ++u) {
                    const EquityParams& e = equities_[u];
                    w[u] += noise[u];
                    s.brownians[s.at(p, i + 1) * n + u] = w[u];
                    s.spots[s.at(p, i + 1) * n + u] =
                        e.spot * std::exp(integrated - (e.dividend + 0.5 * e.vol * e.vol) * t +
                                          e.vol * w[u]);
                }
            }
        }
        return s;
    }

private:
    // Joint covariance over one step of the equity Brownian increments, the
    // Ornstein-Uhlenbeck noise and the noise of its time integral.
    math::Matrix stepCholesky(double dt) const {
        const size_t n = equities_.size();
        const double a = model_.meanReversion, eta = model_.vol, B = model_.B(dt);
        math::Matrix c(n + 2, std::vector<double>(n + 2, 0.0));
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) c[i][j] = full_[i + 1][j + 1] * dt;
            double rho = full_[0][i + 1];
            c[i][n] = c[n][i] = rho * eta * B;
            c[i][n + 1] = c[n + 1][i] = rho * eta * (dt - B) / a;
        }
        c[n][n] = eta * eta * (1.0 - std::exp(-2.0 * a * dt)) / (2.0 * a);
        c[n + 1][n + 1] = model_.integralVariance(dt);
        c[n][n + 1] = c[n + 1][n] = 0.5 * eta * eta * B * B;
        return math::cholesky(c);
    }

    std::vector<EquityParams> equities_;
    math::Matrix full_;
    HullWhiteModel model_;
};

}
