#pragma once

#include "aadxva/aad/Number.hpp"
#include "aadxva/market/Curves.hpp"
#include "aadxva/xva/ExposureEngine.hpp"
#include "aadxva/xva/PathValuer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace aadxva::xva {

struct SensitivityResult {
    std::vector<double> deltaBySpot;
    std::vector<double> vegaByVol;
    double cva = 0.0;
    double adjointSeconds = 0.0;
    double bumpSeconds = 0.0;
};

struct SensitivitySettings {
    double counterpartyHazard = 0.02;
    double ownHazard = 0.0;  // zero gives unilateral CVA
    double lgd = 0.6;
    CsaParams csa;
    // Width of the call spread that smooths the autocallable barriers.
    double barrierSmoothing = 0.02;
};

// CVA delta and vega to every underlying. One tape is recorded and swept per
// path, so memory does not grow with the number of paths.
class AadXvaSensitivityEngine {
public:
    AadXvaSensitivityEngine(const sim::Scenarios& scenarios, const sim::TimeGrid& grid,
                            SensitivitySettings settings = {})
        : valuer_(scenarios, grid), cfg_(settings) {
        if (!(cfg_.barrierSmoothing > 0.0) || cfg_.csa.marginPeriodOfRiskNodes < 0)
            throw std::invalid_argument("AadXvaSensitivityEngine: invalid settings");
    }

    void addTrade(const products::Trade& trade) { valuer_.addTrade(trade); }

    SensitivityResult run() const {
        using aad::Number;
        const auto& s = valuer_.scenarios();
        const size_t U = s.underlyings;
        SensitivityResult out;
        out.deltaBySpot.assign(U, 0.0);
        out.vegaByVol.assign(U, 0.0);
        auto start = std::chrono::high_resolution_clock::now();

        std::vector<Number> spot0(U), vol(U);
        for (size_t p = 0; p < s.paths; ++p) {
            aad::tape().clear();
            for (size_t u = 0; u < U; ++u) {
                spot0[u] = Number::variable(s.equities[u].spot);
                vol[u] = Number::variable(s.equities[u].vol);
            }
            Number cva = pathCva<Number>(p, spot0, vol);
            out.cva += cva.value() / s.paths;
            auto adjoint = aad::tape().computeAdjoints(cva.node());
            for (size_t u = 0; u < U; ++u) {
                out.deltaBySpot[u] += adjoint[spot0[u].node()] / s.paths;
                out.vegaByVol[u] += adjoint[vol[u].node()] / s.paths;
            }
        }
        aad::tape().clear();
        out.adjointSeconds = elapsed(start);
        return out;
    }

    SensitivityResult runBumpAndRevalue(double relativeBump = 1e-4) const {
        const auto& s = valuer_.scenarios();
        const size_t U = s.underlyings;
        SensitivityResult out;
        out.deltaBySpot.assign(U, 0.0);
        out.vegaByVol.assign(U, 0.0);
        auto start = std::chrono::high_resolution_clock::now();

        std::vector<double> spot0(U), vol(U);
        for (size_t u = 0; u < U; ++u) {
            spot0[u] = s.equities[u].spot;
            vol[u] = s.equities[u].vol;
        }
        auto cvaOf = [&](const std::vector<double>& spots, const std::vector<double>& vols) {
            double total = 0.0;
            for (size_t p = 0; p < s.paths; ++p) total += pathCva<double>(p, spots, vols);
            return total / s.paths;
        };
        out.cva = cvaOf(spot0, vol);
        for (size_t u = 0; u < U; ++u) {
            auto up = spot0, down = spot0;
            double h = relativeBump * spot0[u];
            up[u] += h;
            down[u] -= h;
            out.deltaBySpot[u] = (cvaOf(up, vol) - cvaOf(down, vol)) / (2 * h);
            auto upVol = vol, downVol = vol;
            double hv = relativeBump * std::max(vol[u], 1e-2);
            upVol[u] += hv;
            downVol[u] -= hv;
            out.vegaByVol[u] = (cvaOf(spot0, upVol) - cvaOf(spot0, downVol)) / (2 * hv);
        }
        out.bumpSeconds = elapsed(start);
        return out;
    }

private:
    static double elapsed(std::chrono::high_resolution_clock::time_point start) {
        return std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start)
            .count();
    }

    // Call spread: 0 below the barrier, 1 above, linear across the smoothing width.
    template <typename Real>
    Real step(const Real& level, double barrier) const {
        const double w = cfg_.barrierSmoothing;
        Real ramp = (level - Real(barrier - 0.5 * w)) / Real(w);
        if (ramp > Real(1.0)) return Real(1.0);
        if (Real(0.0) > ramp) return Real(0.0);
        return ramp;
    }

    // Netting set value at every node. Autocallable survival is smoothed so that
    // moving a barrier crossing changes the value continuously.
    template <typename Real>
    std::vector<Real> pathValues(size_t p, const std::vector<Real>& spot0,
                                 const std::vector<Real>& vol) const {
        const size_t N = valuer_.grid().size();
        std::vector<Real> value(N, Real(0.0));
        for (const auto& trade : valuer_.trades()) {
            const size_t u = trade.underlying;
            if (trade.kind != products::TradeKind::Autocallable) {
                for (size_t n = 0; n < N; ++n) {
                    Real spot = valuer_.spot<Real>(p, n, u, spot0[u], vol[u]);
                    value[n] = value[n] + valuer_.optionValue<Real>(trade, p, n, spot, vol[u]);
                }
                continue;
            }
            const auto& spec = trade.autocallSpec;
            const auto& obs = spec.observationNodes;
            Real alive(1.0);
            size_t k = 0;
            for (size_t n = 0; n <= obs.back(); ++n) {
                Real spot = valuer_.spot<Real>(p, n, u, spot0[u], vol[u]);
                if (n != obs[k]) {
                    value[n] = value[n] + alive * valuer_.surfaceValue<Real>(trade, n, spot, vol[u]);
                    continue;
                }
                Real level = spot / Real(spec.initialSpot);
                Real called = step<Real>(level, spec.autocallBarrier);
                Real cash(spec.notional * (1.0 + spec.coupon * static_cast<double>(k + 1)));
                Real otherwise(0.0);
                if (k + 1 == obs.size()) {
                    Real par = step<Real>(level, spec.couponBarrier);
                    otherwise = Real(spec.notional) * (par + (Real(1.0) - par) * level);
                } else {
                    otherwise = valuer_.surfaceValue<Real>(trade, n, spot, vol[u]);
                }
                value[n] = value[n] + alive * (called * cash + (Real(1.0) - called) * otherwise);
                alive = alive * (Real(1.0) - called);
                ++k;
            }
        }
        return value;
    }

    template <typename Real>
    Real pathCva(size_t p, const std::vector<Real>& spot0, const std::vector<Real>& vol) const {
        using std::max;
        const auto& s = valuer_.scenarios();
        const auto& grid = valuer_.grid();
        const std::vector<Real> value = pathValues<Real>(p, spot0, vol);
        const market::SurvivalCurve cpty(cfg_.counterpartyHazard), own(cfg_.ownHazard);
        const size_t lag = static_cast<size_t>(cfg_.csa.marginPeriodOfRiskNodes);

        auto exposure = [&](size_t n) {
            Real v = value[n];
            if (cfg_.csa.collateralised) {
                const Real& lagged = value[n > lag ? n - lag : 0];
                const Real threshold(cfg_.csa.threshold);
                Real held(cfg_.csa.independentAmount);
                if (lagged > threshold) held = held + (lagged - threshold);
                else if (Real(-cfg_.csa.threshold) > lagged) held = held + (lagged + threshold);
                v = v - held;
            }
            return max(v, Real(0.0)) * Real(s.discount(p, n));
        };

        Real cva(0.0);
        Real previous = exposure(0);
        for (size_t n = 0; n + 1 < grid.size(); ++n) {
            Real next = exposure(n + 1);
            double weight = cfg_.lgd * cpty.defaultDensity(grid[n], grid[n + 1]) * 0.5 *
                            (own.survival(grid[n]) + own.survival(grid[n + 1]));
            cva = cva + Real(0.5 * weight) * (previous + next);
            previous = next;
        }
        return cva;
    }

    PathValuer valuer_;
    SensitivitySettings cfg_;
};

}
