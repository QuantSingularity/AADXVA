#pragma once

#include "aadxva/aad/Number.hpp"
#include "aadxva/products/Autocallable.hpp"
#include "aadxva/products/Products.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/sim/TimeGrid.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace aadxva::xva {

// Values a netting set along one path as a differentiable function of the
// initial spots and volatilities. Shared by the adjoint engines and by their
// bump-and-revalue checks.
class PathValuer {
public:
    PathValuer(const sim::Scenarios& scenarios, const sim::TimeGrid& grid)
        : s_(scenarios), grid_(grid) {
        if (s_.paths == 0 || s_.nodes != grid_.size())
            throw std::invalid_argument("PathValuer: scenarios do not match the grid");
    }

    void addTrade(const products::Trade& trade) {
        if (trade.underlying >= s_.underlyings)
            throw std::invalid_argument("PathValuer: unknown underlying");
        if (trade.kind == products::TradeKind::Autocallable)
            products::validate(trade.autocallSpec, grid_);
        trades_.push_back(trade);
    }

    const std::vector<products::Trade>& trades() const { return trades_; }
    const sim::Scenarios& scenarios() const { return s_; }
    const sim::TimeGrid& grid() const { return grid_; }

    // Spot on the simulated path, rebuilt from the initial spot and volatility.
    template <typename Real>
    Real spot(size_t p, size_t n, size_t u, const Real& s0, const Real& sigma) const {
        using std::exp;
        const double t = grid_[n];
        Real exponent = Real(s_.integratedRate(p, n) - s_.equities[u].dividend * t) -
                        sigma * sigma * Real(0.5 * t) + sigma * Real(s_.brownian(p, n, u));
        return s0 * exp(exponent);
    }

    template <typename Real>
    Real optionValue(const products::Trade& trade, size_t p, size_t n, const Real& spot,
                     const Real& sigma) const {
        const size_t u = trade.underlying;
        return products::analyticValue<Real>(trade, spot, sigma, grid_[n], s_.factor(p, n),
                                             s_.equities[u].dividend, s_.rateCorrelation[u],
                                             s_.model);
    }

    // Value of a live autocallable and its derivatives to spot and volatility.
    template <typename Real>
    Real surfaceValue(const products::Trade& trade, size_t n, const Real& spot,
                      const Real& sigma) const {
        const double vol = valueOf(sigma);
        double delta = 0.0;
        const double v = surface(trade, vol).value(n, valueOf(spot), &delta);
        if constexpr (std::is_same_v<Real, aad::Number>) {
            constexpr double h = 1e-3;
            double vega = (surface(trade, vol + h).value(n, spot.value()) -
                           surface(trade, vol - h).value(n, spot.value())) /
                          (2 * h);
            return aad::Number::external(v, spot, delta, sigma, vega);
        } else {
            return v;
        }
    }

    static double valueOf(double x) { return x; }
    static double valueOf(const aad::Number& x) { return x.value(); }

private:
    const products::AutocallableSurface& surface(const products::Trade& trade, double vol) const {
        const auto& spec = trade.autocallSpec;
        std::vector<double> key = {spec.initialSpot, spec.autocallBarrier, spec.couponBarrier,
                                   spec.coupon,      spec.notional,        vol,
                                   static_cast<double>(spec.underlying)};
        for (size_t n : spec.observationNodes) key.push_back(static_cast<double>(n));
        auto& slot = cache_[key];
        if (!slot)
            slot = std::make_unique<products::AutocallableSurface>(
                spec, grid_, s_.model.rate, s_.equities[spec.underlying].dividend, vol);
        return *slot;
    }

    const sim::Scenarios& s_;
    const sim::TimeGrid& grid_;
    std::vector<products::Trade> trades_;
    mutable std::map<std::vector<double>, std::unique_ptr<products::AutocallableSurface>> cache_;
};

}
