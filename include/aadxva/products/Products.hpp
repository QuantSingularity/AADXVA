#pragma once

#include "aadxva/aad/Number.hpp"
#include "aadxva/sim/HullWhite.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace aadxva::products {

enum class OptionType { Call, Put };
enum class TradeKind { Option, Forward, Autocallable };

// Time tolerance in years. Grid times such as i * dt are not exact.
inline constexpr double kTimeEpsilon = 1e-9;

struct AutocallableSpec {
    size_t underlying = 0;
    double initialSpot = 100.0;
    double autocallBarrier = 1.0;
    double couponBarrier = 0.7;
    double coupon = 0.06;
    double notional = 1.0;
    std::vector<size_t> observationNodes;
};

// One trade of a netting set. Every engine reads the same description.
struct Trade {
    TradeKind kind = TradeKind::Option;
    size_t underlying = 0;
    OptionType type = OptionType::Call;
    double strike = 0.0;  // delivery price for a forward
    double maturity = 0.0;
    double notional = 1.0;
    AutocallableSpec autocallSpec;

    static Trade option(size_t u, OptionType type, double strike, double maturity,
                        double notional = 1.0) {
        return {TradeKind::Option, u, type, strike, maturity, notional, {}};
    }
    static Trade forward(size_t u, double delivery, double maturity, double notional = 1.0) {
        return {TradeKind::Forward, u, OptionType::Call, delivery, maturity, notional, {}};
    }
    static Trade autocallable(const AutocallableSpec& spec) {
        return {TradeKind::Autocallable, spec.underlying, OptionType::Call, 0.0, 0.0,
                spec.notional, spec};
    }
};

// Value of one option or forward, exact under Hull-White rates with a continuous
// dividend yield. Real is double or aad::Number.
template <typename Real>
Real analyticValue(const Trade& trade, const Real& spot, const Real& sigma, double t, double x,
                   double dividend, double rho, const sim::HullWhiteModel& model) {
    using aad::normalCdf;
    using std::exp;
    using std::log;
    using std::sqrt;

    const double tau = trade.maturity - t;
    if (tau < -kTimeEpsilon) return Real(0.0);
    const Real strike(trade.strike);
    const bool call = trade.type == OptionType::Call;
    const Real size(trade.notional);

    if (tau <= kTimeEpsilon) {
        // Built from `spot` so that the adjoint sweep keeps the payoff derivative.
        if (trade.kind == TradeKind::Forward) return size * (spot - strike);
        Real payoff = call ? spot - strike : strike - spot;
        if (payoff > Real(0.0)) return size * payoff;
        return Real(0.0);
    }

    const double bond = model.bond(t, trade.maturity, x);
    const Real carried = spot * Real(std::exp(-dividend * tau));
    if (trade.kind == TradeKind::Forward) return size * (carried - strike * Real(bond));

    const Real stdev = sqrt(model.forwardVariance(sigma, rho, tau));
    const Real d1 =
        (log(spot / strike) - Real(dividend * tau + std::log(bond))) / stdev + Real(0.5) * stdev;
    const Real d2 = d1 - stdev;
    if (call)
        return size * (carried * normalCdf(d1) - strike * Real(bond) * normalCdf(d2));
    return size * (strike * Real(bond) * normalCdf(-d2) - carried * normalCdf(-d1));
}

}
