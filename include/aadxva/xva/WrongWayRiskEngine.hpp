#pragma once

#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/sim/TimeGrid.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace aadxva::xva {

struct CirHazardParams {
    double kappa = 0.5;
    double theta = 0.02;
    double sigma = 0.10;
    double h0 = 0.02;
    double correlationWithEquity = 0.0;
};

class WrongWayRiskEngine {
public:
    explicit WrongWayRiskEngine(CirHazardParams params) : p_(params) {}

    // Standardised Brownian increments of one underlying, taken from the scenarios.
    static std::vector<std::vector<double>> equityShocks(const sim::Scenarios& s,
                                                         const sim::TimeGrid& grid,
                                                         size_t underlying) {
        if (underlying >= s.underlyings || s.nodes != grid.size())
            throw std::invalid_argument("WrongWayRiskEngine: invalid underlying or grid");
        std::vector<std::vector<double>> shock(s.paths, std::vector<double>(grid.size() - 1, 0.0));
        for (size_t p = 0; p < s.paths; ++p)
            for (size_t i = 0; i + 1 < grid.size(); ++i)
                shock[p][i] = (s.brownian(p, i + 1, underlying) - s.brownian(p, i, underlying)) /
                              std::sqrt(grid.dt(i));
        return shock;
    }

    std::vector<std::vector<double>> simulateHazardPaths(const sim::TimeGrid& grid,
                                                const std::vector<std::vector<double>>& equityShock,
                                                unsigned long seed) const {
        size_t P = equityShock.size();
        size_t N = grid.size();
        std::mt19937_64 engine(seed);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<std::vector<double>> hazard(P, std::vector<double>(N, p_.h0));

        double rho = p_.correlationWithEquity;
        double rhoComp = std::sqrt(std::max(1.0 - rho * rho, 0.0));

        for (size_t path = 0; path < P; ++path) {
            double h = p_.h0;
            for (size_t i = 0; i + 1 < N; ++i) {
                double dt = grid.dt(i);
                double indep = nd(engine);
                double dW = rho * equityShock[path][i] + rhoComp * indep;
                double vol = p_.sigma * std::sqrt(std::max(h, 0.0));
                h += p_.kappa * (p_.theta - h) * dt + vol * std::sqrt(dt) * dW;
                h = std::max(h, 1e-6);
                hazard[path][i + 1] = h;
            }
        }
        return hazard;
    }

    static std::vector<std::vector<double>> survivalFromHazard(const sim::TimeGrid& grid,
                                                      const std::vector<std::vector<double>>& hazard) {
        size_t P = hazard.size(), N = grid.size();
        std::vector<std::vector<double>> survival(P, std::vector<double>(N, 1.0));
        for (size_t path = 0; path < P; ++path) {
            double cum = 0.0;
            for (size_t i = 0; i + 1 < N; ++i) {
                cum += hazard[path][i] * grid.dt(i);
                survival[path][i + 1] = std::exp(-cum);
            }
        }
        return survival;
    }

    double cvaWithWrongWayRisk(const sim::TimeGrid& grid,
                               const std::vector<std::vector<double>>& discountedExposure,
                               const std::vector<std::vector<double>>& survival,
                               double lgd, double ownHazard = 0.0) const {
        size_t P = discountedExposure.size(), N = grid.size();
        double total = 0.0;
        for (size_t path = 0; path < P; ++path) {
            for (size_t i = 0; i + 1 < N; ++i) {
                double dPd = survival[path][i] - survival[path][i + 1];
                double expAvg = 0.5 * (discountedExposure[path][i] + discountedExposure[path][i + 1]);
                double ownAlive = 0.5 * (std::exp(-ownHazard * grid[i]) +
                                         std::exp(-ownHazard * grid[i + 1]));
                total += lgd * expAvg * dPd * ownAlive;
            }
        }
        return total / static_cast<double>(P);
    }

private:
    CirHazardParams p_;
};

}
