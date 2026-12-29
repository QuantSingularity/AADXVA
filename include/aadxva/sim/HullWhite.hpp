#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace aadxva::sim {

// One-factor Hull-White fitted to a flat curve: r(t) = x(t) + phi(t), where x is
// an Ornstein-Uhlenbeck process starting at zero.
struct HullWhiteModel {
    double rate = 0.0;
    double meanReversion = 0.1;
    double vol = 0.008;

    double B(double tau) const { return (1.0 - std::exp(-meanReversion * tau)) / meanReversion; }

    // Variance of the integral of x over an interval of length tau.
    double integralVariance(double tau) const {
        const double a = meanReversion;
        double v = tau + 2.0 / a * std::exp(-a * tau) - 0.5 / a * std::exp(-2.0 * a * tau) - 1.5 / a;
        return std::max(vol * vol / (a * a) * v, 0.0);
    }

    // Zero-coupon bond price P(t, T) given the factor value x(t).
    double bond(double t, double T, double x) const {
        double tau = T - t;
        return std::exp(-rate * tau +
                        0.5 * (integralVariance(tau) - integralVariance(T) + integralVariance(t)) -
                        B(tau) * x);
    }

    // Variance of the log forward price of an equity over tau, when the equity
    // and rate drivers have correlation rho.
    template <typename Real>
    Real forwardVariance(const Real& sigma, double rho, double tau) const {
        double cross = 2.0 * rho * vol * (tau - B(tau)) / meanReversion;
        return sigma * sigma * Real(tau) + Real(cross) * sigma + Real(integralVariance(tau));
    }
};

}
