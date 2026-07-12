#pragma once

#include "aadxva/aad/Number.hpp"

#include <cmath>
#include <memory>
#include <string>

using namespace std;

namespace aadxva::products {

// State handed to a trade to produce its conditional mark to market at a grid
// node: the current time, the spot of its underlying, the flat rate used for
// remaining discounting, and the underlying volatility.
struct PricingContext {
    double t;
    double spot;
    double rate;
    double vol;
};

enum class OptionType { Call, Put };

// Templated Black Scholes so the identical routine serves both the fast double
// engine and the AAD sensitivity module without code duplication.
template <typename Real>
Real blackScholes(OptionType type, Real spot, double strike, double rate,
                  Real vol, double tau) {
    using namespace aadxva::aad;
    if (tau <= 1e-12) {
        double intrinsic = (type == OptionType::Call)
                               ? max(spot.value() - strike, 0.0)
                               : max(strike - spot.value(), 0.0);
        return Real(intrinsic);
    }
    Real sqrtTau(std::sqrt(tau));
    Real variance = vol * vol * Real(tau);
    Real d1 = (log(spot / Real(strike)) + Real(rate * tau) + variance * Real(0.5)) / (vol * sqrtTau);
    Real d2 = d1 - vol * sqrtTau;
    Real df(std::exp(-rate * tau));
    if (type == OptionType::Call) {
        return spot * normalCdf(d1) - Real(strike) * df * normalCdf(d2);
    }
    return Real(strike) * df * normalCdf(-d2) - spot * normalCdf(-d1);
}

// Plain double specialisation used by the exposure engine hot path.
inline double blackScholesD(OptionType type, double spot, double strike,
                            double rate, double vol, double tau) {
    if (tau <= 1e-12) {
        return (type == OptionType::Call) ? max(spot - strike, 0.0)
                                          : max(strike - spot, 0.0);
    }
    double sqrtTau = std::sqrt(tau);
    double d1 = (std::log(spot / strike) + (rate + 0.5 * vol * vol) * tau) / (vol * sqrtTau);
    double d2 = d1 - vol * sqrtTau;
    double df = std::exp(-rate * tau);
    if (type == OptionType::Call) {
        return spot * aad::normalCdf(d1) - strike * df * aad::normalCdf(d2);
    }
    return strike * df * aad::normalCdf(-d2) - spot * aad::normalCdf(-d1);
}

// Common trade interface. A trade knows its underlying index, its maturity, and
// how to value itself as of an intermediate time given the market state.
class Trade {
public:
    virtual ~Trade() = default;
    virtual string name() const = 0;
    virtual size_t underlying() const = 0;
    virtual double maturity() const = 0;
    virtual double value(const PricingContext& ctx) const = 0;
};

class EuropeanOption : public Trade {
public:
    EuropeanOption(size_t underlying, OptionType type, double strike,
                   double maturity, double notional = 1.0)
        : underlying_(underlying), type_(type), strike_(strike),
          maturity_(maturity), notional_(notional) {}

    string name() const override {
        return (type_ == OptionType::Call ? "EqCall" : "EqPut");
    }
    size_t underlying() const override { return underlying_; }
    double maturity() const override { return maturity_; }

    double value(const PricingContext& ctx) const override {
        double tau = maturity_ - ctx.t;
        return notional_ * blackScholesD(type_, ctx.spot, strike_, ctx.rate, ctx.vol, tau);
    }

private:
    size_t underlying_;
    OptionType type_;
    double strike_;
    double maturity_;
    double notional_;
};

// Equity forward with a fixed delivery price. Its exposure is close to linear in
// spot, which produces the characteristic two sided profile that stresses the
// collateral and wrong way risk logic differently from an option.
class EquityForward : public Trade {
public:
    EquityForward(size_t underlying, double deliveryPrice, double maturity,
                  double notional = 1.0)
        : underlying_(underlying), delivery_(deliveryPrice),
          maturity_(maturity), notional_(notional) {}

    string name() const override { return "EqForward"; }
    size_t underlying() const override { return underlying_; }
    double maturity() const override { return maturity_; }

    double value(const PricingContext& ctx) const override {
        double tau = maturity_ - ctx.t;
        if (tau < 0.0) return 0.0;
        double df = std::exp(-ctx.rate * tau);
        double forward = ctx.spot / df;
        return notional_ * df * (forward - delivery_);
    }

private:
    size_t underlying_;
    double delivery_;
    double maturity_;
    double notional_;
};

} // namespace aadxva::products
