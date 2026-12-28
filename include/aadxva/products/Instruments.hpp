#pragma once

#include "aadxva/aad/Number.hpp"

#include <cmath>
#include <memory>
#include <string>

namespace aadxva::products {

struct PricingContext {
    double t;
    double spot;
    double rate;
    double vol;
};

enum class OptionType { Call, Put };

// Time-to-maturity tolerance in years. Grid times such as i * dt are not exact,
// so anything this close to zero is treated as the maturity date itself.
inline constexpr double kTimeEpsilon = 1e-9;

// Prices are the payoff at maturity and zero afterwards.

template <typename Real>
Real blackScholes(OptionType type, Real spot, double strike, double rate,
                  Real vol, double tau) {
    using namespace aadxva::aad;
    if (tau < -kTimeEpsilon) return Real(0.0);
    if (tau <= kTimeEpsilon) {
        // Built from `spot` so that the adjoint sweep keeps the payoff derivative.
        Real payoff = (type == OptionType::Call) ? spot - Real(strike) : Real(strike) - spot;
        if (payoff > Real(0.0)) return payoff;
        return Real(0.0);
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

inline double blackScholesD(OptionType type, double spot, double strike,
                            double rate, double vol, double tau) {
    if (tau < -kTimeEpsilon) return 0.0;
    if (tau <= kTimeEpsilon) {
        return (type == OptionType::Call) ? std::max(spot - strike, 0.0)
                                          : std::max(strike - spot, 0.0);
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

class Trade {
public:
    virtual ~Trade() = default;
    virtual std::string name() const = 0;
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

    std::string name() const override {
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

class EquityForward : public Trade {
public:
    EquityForward(size_t underlying, double deliveryPrice, double maturity,
                  double notional = 1.0)
        : underlying_(underlying), delivery_(deliveryPrice),
          maturity_(maturity), notional_(notional) {}

    std::string name() const override { return "EqForward"; }
    size_t underlying() const override { return underlying_; }
    double maturity() const override { return maturity_; }

    double value(const PricingContext& ctx) const override {
        double tau = maturity_ - ctx.t;
        if (tau < -kTimeEpsilon) return 0.0;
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

}
