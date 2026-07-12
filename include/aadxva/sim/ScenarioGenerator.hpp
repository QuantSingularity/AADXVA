#pragma once

#include "aadxva/market/Curves.hpp"
#include "aadxva/math/LinearAlgebra.hpp"
#include "aadxva/sim/TimeGrid.hpp"

#include <cmath>
#include <vector>

using namespace std;

namespace aadxva::sim {

// Model parameters for a single equity underlying driven by geometric Brownian
// motion with a stochastic short rate.
struct EquityParams {
    double spot;
    double vol;
    double dividend = 0.0;
};

// One factor Hull White short rate. The long run level is pinned so the rate
// mean reverts to the flat curve level, which keeps discount factors centred
// on the input curve.
struct HullWhiteParams {
    double meanReversion = 0.03;
    double vol = 0.008;
};

// A full simulated market: for every path and grid node it stores each equity
// spot, the short rate, and the pathwise discount factor from time zero. The
// pricing layer reads this state to produce conditional mark to market values.
struct Scenarios {
    size_t paths = 0;
    size_t nodes = 0;
    size_t underlyings = 0;
    vector<vector<vector<double>>> equity; // [path][node][underlying]
    vector<vector<double>> shortRate;      // [path][node]
    vector<vector<double>> pathDiscount;   // [path][node]

    double spot(size_t p, size_t node, size_t u) const { return equity[p][node][u]; }
    double discount(size_t p, size_t node) const { return pathDiscount[p][node]; }
};

class ScenarioGenerator {
public:
    ScenarioGenerator(const vector<EquityParams>& equities,
                      const math::Matrix& correlation,
                      const market::DiscountCurve& curve,
                      const HullWhiteParams& hw = HullWhiteParams{})
        : equities_(equities), curve_(curve), hw_(hw) {
        chol_ = math::cholesky(correlation);
        dimension_ = correlation.size();
    }

    // Simulate all paths on the grid. The first correlation dimension drives the
    // short rate and the remaining dimensions drive the equities, so the
    // correlation matrix encodes both equity to equity and equity to rate links.
    Scenarios simulate(const TimeGrid& grid, size_t paths, unsigned long seed) const {
        NormalGenerator rng(seed);
        size_t nEq = equities_.size();
        Scenarios s;
        s.paths = paths;
        s.nodes = grid.size();
        s.underlyings = nEq;
        s.equity.assign(paths, vector<vector<double>>(grid.size(), vector<double>(nEq, 0.0)));
        s.shortRate.assign(paths, vector<double>(grid.size(), 0.0));
        s.pathDiscount.assign(paths, vector<double>(grid.size(), 0.0));

        double r0 = curve_.rate();
        double a = hw_.meanReversion;
        double eta = hw_.vol;

        for (size_t p = 0; p < paths; ++p) {
            vector<double> logS(nEq);
            for (size_t u = 0; u < nEq; ++u) logS[u] = std::log(equities_[u].spot);
            double r = r0;
            double integratedR = 0.0;

            for (size_t u = 0; u < nEq; ++u) s.equity[p][0][u] = equities_[u].spot;
            s.shortRate[p][0] = r;
            s.pathDiscount[p][0] = 1.0;

            for (size_t i = 0; i + 1 < grid.size(); ++i) {
                double dt = grid.dt(i);
                double sqrtdt = std::sqrt(dt);

                vector<double> z(dimension_);
                for (size_t d = 0; d < dimension_; ++d) z[d] = rng.next();
                vector<double> corr(dimension_, 0.0);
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
    vector<EquityParams> equities_;
    market::DiscountCurve curve_;
    HullWhiteParams hw_;
    math::Matrix chol_;
    size_t dimension_ = 0;
};

} // namespace aadxva::sim
