#pragma once

#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/sim/TimeGrid.hpp"

#include <cmath>
#include <vector>

using namespace std;

namespace aadxva::xva {

// CIR intensity parameters for a stochastic hazard rate. When correlated with
// the equity factors this produces wrong way risk: exposure and default
// probability rise together, which a constant-hazard CVA model cannot see.
//
// The sign of correlationWithEquity is portfolio-dependent, not universal. A
// netting set that is net long the underlying (long calls, long forwards) has
// exposure that rises when the equity rises, so the wrong-way direction for
// that book is positive correlation between the equity driver and the hazard.
// A book that is net short the underlying has exposure that rises when the
// equity falls, so its wrong-way direction is negative correlation instead.
// Choosing the sign requires knowing the netting set's net delta; it is not a
// property of the counterparty alone.
struct CirHazardParams {
    double kappa = 0.5;   // mean reversion speed
    double theta = 0.02;  // long run hazard level
    double sigma = 0.10;  // vol of vol on the intensity
    double h0 = 0.02;     // initial hazard rate
    double correlationWithEquity = 0.0; // rho to the first equity factor, negative for classic WWR
};

// Simulates a CIR hazard path per outer Monte Carlo path, correlated with the
// first equity driver's Brownian increment, using the same random stream shape
// as the scenario generator so it can be paired path by path with an existing
// Scenarios object. Returns per-path survival curves realised along the path,
// then compares the path-and-portfolio-weighted CVA against the independence
// assumption to quantify the wrong way risk adjustment.
class WrongWayRiskEngine {
public:
    explicit WrongWayRiskEngine(CirHazardParams params) : p_(params) {}

    // equityShock[path][node] should be the standardised Brownian increment
    // that drove the first equity factor at that step; the caller supplies it
    // so the hazard path is driven by the same randomness as the exposure,
    // which is what creates the correlation.
    vector<vector<double>> simulateHazardPaths(const sim::TimeGrid& grid,
                                                const vector<vector<double>>& equityShock,
                                                unsigned long seed) const {
        size_t P = equityShock.size();
        size_t N = grid.size();
        mt19937_64 engine(seed);
        normal_distribution<double> nd(0.0, 1.0);
        vector<vector<double>> hazard(P, vector<double>(N, p_.h0));

        double rho = p_.correlationWithEquity;
        double rhoComp = std::sqrt(max(1.0 - rho * rho, 0.0));

        for (size_t path = 0; path < P; ++path) {
            double h = p_.h0;
            for (size_t i = 0; i + 1 < N; ++i) {
                double dt = grid.dt(i);
                double indep = nd(engine);
                double dW = rho * equityShock[path][i] + rhoComp * indep;
                double vol = p_.sigma * std::sqrt(max(h, 0.0));
                h += p_.kappa * (p_.theta - h) * dt + vol * std::sqrt(dt) * dW;
                h = max(h, 1e-6);
                hazard[path][i + 1] = h;
            }
        }
        return hazard;
    }

    // Path-wise survival factor at each node, built from the simulated hazard.
    static vector<vector<double>> survivalFromHazard(const sim::TimeGrid& grid,
                                                      const vector<vector<double>>& hazard) {
        size_t P = hazard.size(), N = grid.size();
        vector<vector<double>> survival(P, vector<double>(N, 1.0));
        for (size_t path = 0; path < P; ++path) {
            double cum = 0.0;
            for (size_t i = 0; i + 1 < N; ++i) {
                cum += hazard[path][i] * grid.dt(i);
                survival[path][i + 1] = std::exp(-cum);
            }
        }
        return survival;
    }

    // CVA under path-specific stochastic, correlated hazard: the LGD-weighted
    // discounted exposure is multiplied by the path's own default density
    // rather than a deterministic curve, so paths where exposure and hazard
    // rise together are naturally overweighted relative to the independence
    // case. Returns the wrong-way-risk-adjusted CVA.
    double cvaWithWrongWayRisk(const sim::TimeGrid& grid,
                               const vector<vector<double>>& discountedExposure,
                               const vector<vector<double>>& survival,
                               double lgd) const {
        size_t P = discountedExposure.size(), N = grid.size();
        double total = 0.0;
        for (size_t path = 0; path < P; ++path) {
            for (size_t i = 0; i + 1 < N; ++i) {
                double dPd = survival[path][i] - survival[path][i + 1];
                double expAvg = 0.5 * (discountedExposure[path][i] + discountedExposure[path][i + 1]);
                total += lgd * expAvg * dPd;
            }
        }
        return total / static_cast<double>(P);
    }

private:
    CirHazardParams p_;
};

} // namespace aadxva::xva
