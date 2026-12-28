#pragma once

#include "aadxva/market/Curves.hpp"
#include "aadxva/math/LinearAlgebra.hpp"
#include "aadxva/sim/TimeGrid.hpp"

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace aadxva::sim {

struct EquityParams {
    double spot;
    double vol;
    double dividend = 0.0;
};

struct HullWhiteParams {
    double meanReversion = 0.03;
    double vol = 0.008;
};

struct Scenarios {
    size_t paths = 0;
    size_t nodes = 0;
    size_t underlyings = 0;
    std::vector<std::vector<std::vector<double>>> equity;
    std::vector<std::vector<double>> shortRate;
    std::vector<std::vector<double>> pathDiscount;

    double spot(size_t p, size_t node, size_t u) const { return equity[p][node][u]; }
    double discount(size_t p, size_t node) const { return pathDiscount[p][node]; }
};

// Simulates correlated equities under a shared Hull-White short rate.
//
// The correlation matrix may be either
//   N x N             equity correlations only; the rate factor is independent
//   (N + 1) x (N + 1) rate factor first, then the equities in order
//
// Paths are antithetic in pairs: path 2k + 1 uses the negated draws of path 2k.
class ScenarioGenerator {
public:
    ScenarioGenerator(const std::vector<EquityParams>& equities,
                      const math::Matrix& correlation,
                      const market::DiscountCurve& curve,
                      const HullWhiteParams& hw = HullWhiteParams{})
        : equities_(equities), curve_(curve), hw_(hw) {
        const size_t n = equities_.size();
        if (n == 0) throw std::invalid_argument("ScenarioGenerator: no equities");
        for (const auto& row : correlation)
            if (row.size() != correlation.size())
                throw std::invalid_argument("ScenarioGenerator: correlation must be square");

        math::Matrix full = correlation;
        if (correlation.size() == n) {
            full.assign(n + 1, std::vector<double>(n + 1, 0.0));
            full[0][0] = 1.0;
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < n; ++j) full[i + 1][j + 1] = correlation[i][j];
        } else if (correlation.size() != n + 1) {
            throw std::invalid_argument(
                "ScenarioGenerator: correlation must be N x N or (N + 1) x (N + 1)");
        }
        chol_ = math::cholesky(full);
        dimension_ = full.size();
    }

    Scenarios simulate(const TimeGrid& grid, size_t paths, unsigned long seed) const {
        if (paths == 0) throw std::invalid_argument("ScenarioGenerator: paths must be positive");
        std::mt19937_64 engine(seed);
        std::normal_distribution<double> normal(0.0, 1.0);
        std::vector<std::vector<double>> draws(grid.size() - 1, std::vector<double>(dimension_, 0.0));
        size_t nEq = equities_.size();
        Scenarios s;
        s.paths = paths;
        s.nodes = grid.size();
        s.underlyings = nEq;
        s.equity.assign(paths, std::vector<std::vector<double>>(grid.size(), std::vector<double>(nEq, 0.0)));
        s.shortRate.assign(paths, std::vector<double>(grid.size(), 0.0));
        s.pathDiscount.assign(paths, std::vector<double>(grid.size(), 0.0));

        double r0 = curve_.rate();
        double a = hw_.meanReversion;
        double eta = hw_.vol;

        for (size_t p = 0; p < paths; ++p) {
            const bool mirrored = (p % 2 == 1);
            if (!mirrored) {
                for (auto& step : draws)
                    for (auto& value : step) value = normal(engine);
            }

            std::vector<double> logS(nEq);
            for (size_t u = 0; u < nEq; ++u) logS[u] = std::log(equities_[u].spot);
            double r = r0;
            double integratedR = 0.0;

            for (size_t u = 0; u < nEq; ++u) s.equity[p][0][u] = equities_[u].spot;
            s.shortRate[p][0] = r;
            s.pathDiscount[p][0] = 1.0;

            for (size_t i = 0; i + 1 < grid.size(); ++i) {
                double dt = grid.dt(i);
                double sqrtdt = std::sqrt(dt);

                std::vector<double> z(dimension_);
                for (size_t d = 0; d < dimension_; ++d)
                    z[d] = mirrored ? -draws[i][d] : draws[i][d];
                std::vector<double> corr(dimension_, 0.0);
                for (size_t d = 0; d < dimension_; ++d)
                    for (size_t k = 0; k <= d; ++k) corr[d] += chol_[d][k] * z[k];

                double dWr = corr[0] * sqrtdt;
                r += a * (r0 - r) * dt + eta * dWr;

                for (size_t u = 0; u < nEq; ++u) {
                    double sigma = equities_[u].vol;
                    double dW = corr[u + 1] * sqrtdt;
                    double drift = (r - equities_[u].dividend - 0.5 * sigma * sigma) * dt;
                    logS[u] += drift + sigma * dW;
                    s.equity[p][i + 1][u] = std::exp(logS[u]);
                }

                integratedR += r * dt;
                s.shortRate[p][i + 1] = r;
                s.pathDiscount[p][i + 1] = std::exp(-integratedR);
            }
        }
        return s;
    }

private:
    std::vector<EquityParams> equities_;
    market::DiscountCurve curve_;
    HullWhiteParams hw_;
    math::Matrix chol_;
    size_t dimension_ = 0;
};

}
