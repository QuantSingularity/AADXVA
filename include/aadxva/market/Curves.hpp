#pragma once

#include <cmath>
#include <vector>

using namespace std;

namespace aadxva::market {

// Continuously compounded flat discount curve. A deliberately simple curve is
// enough for an exposure engine whose purpose is XVA methodology rather than
// curve construction. The interface leaves room to swap in a bootstrapped
// curve without touching the pricing layer.
class DiscountCurve {
public:
    explicit DiscountCurve(double rate) : rate_(rate) {}

    double rate() const { return rate_; }
    double discount(double t) const { return std::exp(-rate_ * t); }
    double forwardRate(double, double) const { return rate_; }

private:
    double rate_;
};

// Survival probability curve driven by a piecewise flat hazard rate. Q(t) is
// the risk neutral probability the counterparty is still alive at t, which the
// CVA integral weights the expected exposure by.
class SurvivalCurve {
public:
    explicit SurvivalCurve(double hazard) : hazard_(hazard) {}

    double hazard() const { return hazard_; }
    double survival(double t) const { return std::exp(-hazard_ * t); }
    double defaultDensity(double t0, double t1) const {
        return survival(t0) - survival(t1);
    }

private:
    double hazard_;
};

} // namespace aadxva::market
