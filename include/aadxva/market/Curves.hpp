#pragma once

#include <cmath>
#include <vector>

using namespace std;

namespace aadxva::market {

class DiscountCurve {
public:
    explicit DiscountCurve(double rate) : rate_(rate) {}

    double rate() const { return rate_; }
    double discount(double t) const { return std::exp(-rate_ * t); }
    double forwardRate(double, double) const { return rate_; }

private:
    double rate_;
};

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

}
