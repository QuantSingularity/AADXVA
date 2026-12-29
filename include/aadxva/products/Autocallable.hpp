#pragma once

#include "aadxva/products/Products.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/sim/TimeGrid.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace aadxva::products {

inline void validate(const AutocallableSpec& spec, const sim::TimeGrid& grid) {
    const auto& obs = spec.observationNodes;
    if (obs.empty() || obs.front() == 0 || obs.back() >= grid.size() ||
        !std::is_sorted(obs.begin(), obs.end()) ||
        std::adjacent_find(obs.begin(), obs.end()) != obs.end() || !(spec.initialSpot > 0.0))
        throw std::invalid_argument("Autocallable: invalid specification");
}

// Redemption node and cash flow realised on each path.
struct Redemption {
    size_t node = 0;
    double cash = 0.0;
};

inline Redemption redemption(const AutocallableSpec& spec, const sim::Scenarios& s, size_t p) {
    const auto& obs = spec.observationNodes;
    double level = 0.0;
    for (size_t k = 0; k < obs.size(); ++k) {
        level = s.spot(p, obs[k], spec.underlying) / spec.initialSpot;
        if (level >= spec.autocallBarrier)
            return {obs[k], spec.notional * (1.0 + spec.coupon * static_cast<double>(k + 1))};
    }
    return {obs.back(), spec.notional * (level >= spec.couponBarrier ? 1.0 : level)};
}

// Conditional values on the simulated paths, by Longstaff-Schwartz style local
// regression: live paths are bucketed by moneyness and each bucket fits a plane
// in moneyness and the rate factor.
inline std::vector<double> regressionValues(const AutocallableSpec& spec, const sim::Scenarios& s,
                                            const sim::TimeGrid& grid) {
    validate(spec, grid);
    if (spec.underlying >= s.underlyings)
        throw std::invalid_argument("Autocallable: unknown underlying");
    const size_t terms = s.model.vol > 0.0 ? 3 : 2;

    std::vector<Redemption> paid(s.paths);
    for (size_t p = 0; p < s.paths; ++p) paid[p] = redemption(spec, s, p);

    struct Sample {
        double m, x, y;
        size_t path;
    };
    std::vector<double> value(s.paths * grid.size(), 0.0);
    std::vector<Sample> alive;
    for (size_t node = 0; node < grid.size(); ++node) {
        alive.clear();
        for (size_t p = 0; p < s.paths; ++p) {
            if (paid[p].node == node) value[s.at(p, node)] = paid[p].cash;
            if (paid[p].node <= node) continue;
            alive.push_back({s.spot(p, node, spec.underlying) / spec.initialSpot,
                             s.factor(p, node),
                             paid[p].cash * std::exp(s.integratedRate(p, node) -
                                                     s.integratedRate(p, paid[p].node)),
                             p});
        }
        if (alive.empty()) continue;
        std::sort(alive.begin(), alive.end(),
                  [](const Sample& a, const Sample& b) { return a.m < b.m; });

        // With no spread in spot (time zero) every path gets the overall mean.
        const bool noSpread = alive.back().m - alive.front().m < 1e-8;
        const size_t buckets =
            noSpread ? 1 : std::max<size_t>(1, std::min<size_t>(12, alive.size() / 500));
        for (size_t k = 0; k < buckets; ++k) {
            const size_t first = k * alive.size() / buckets;
            const size_t last = (k + 1) * alive.size() / buckets;
            const double count = static_cast<double>(last - first);
            double mm = 0.0, mx = 0.0, my = 0.0;
            for (size_t i = first; i < last; ++i) {
                mm += alive[i].m / count;
                mx += alive[i].x / count;
                my += alive[i].y / count;
            }
            // Centred normal equations. With no spread the fit is the mean.
            double smm = 0.0, sxx = 0.0, smx = 0.0, smy = 0.0, sxy = 0.0;
            for (size_t i = first; i < last; ++i) {
                double dm = alive[i].m - mm, dx = alive[i].x - mx, dy = alive[i].y - my;
                smm += dm * dm;
                sxx += dx * dx;
                smx += dm * dx;
                smy += dm * dy;
                sxy += dx * dy;
            }
            double bm = 0.0, bx = 0.0;
            const bool spread = last - first >= 3 * terms && smm > 1e-12 * count;
            const double det = smm * sxx - smx * smx;
            if (spread && terms == 3 && det > 1e-12 * smm * sxx) {
                bm = (smy * sxx - sxy * smx) / det;
                bx = (sxy * smm - smy * smx) / det;
            } else if (spread) {
                bm = smy / smm;
            }
            for (size_t i = first; i < last; ++i)
                value[s.at(alive[i].path, node)] =
                    my + bm * (alive[i].m - mm) + bx * (alive[i].x - mx);
        }
    }
    return value;
}

// Conditional value of a live note at every grid node, by quadrature over
// log(S / initialSpot) with a flat rate. Used by the adjoint engines.
class AutocallableSurface {
public:
    AutocallableSurface(const AutocallableSpec& spec, const sim::TimeGrid& grid, double rate,
                        double dividend, double sigma) {
        validate(spec, grid);
        initial_ = spec.initialSpot;
        const auto& obs = spec.observationNodes;
        values_.assign(grid.size(), std::vector<double>(kPoints, 0.0));

        auto cash = [&](size_t k) {
            return spec.notional * (1.0 + spec.coupon * static_cast<double>(k + 1));
        };
        const double callAt = std::log(spec.autocallBarrier);
        // Fraction of the cell around x that lies at or above a barrier.
        auto above = [](double x, double barrier) {
            return std::clamp((x + kStep / 2 - barrier) / kStep, 0.0, 1.0);
        };

        std::vector<double> post(kPoints);
        for (size_t i = 0; i < kPoints; ++i) {
            double x = coordinate(i);
            double up = above(x, callAt);
            double par = above(x, std::log(spec.couponBarrier));
            double below = par * spec.notional + (1.0 - par) * spec.notional * std::exp(x);
            post[i] = up * cash(obs.size() - 1) + (1.0 - up) * below;
        }

        for (size_t k = obs.size(); k-- > 0;) {
            size_t first = k == 0 ? 0 : obs[k - 1];
            for (size_t node = first; node < obs[k]; ++node)
                values_[node] = discountedExpectation(post, grid[obs[k]] - grid[node], rate,
                                                      dividend, sigma);
            if (k > 0) {
                for (size_t i = 0; i < kPoints; ++i) {
                    double up = above(coordinate(i), callAt);
                    post[i] = up * cash(k - 1) + (1.0 - up) * values_[obs[k - 1]][i];
                }
            }
        }
    }

    // Cubic interpolation. `delta` receives the derivative with respect to spot.
    double value(size_t node, double spot, double* delta = nullptr) const {
        double pos = (std::log(spot / initial_) + kHalfWidth) / kStep;
        pos = std::clamp(pos, 1.0, static_cast<double>(kPoints - 3));
        size_t i = static_cast<size_t>(pos);
        double f = pos - static_cast<double>(i);
        const auto& v = values_[node];
        double m1 = 0.5 * (v[i + 1] - v[i - 1]), m2 = 0.5 * (v[i + 2] - v[i]);
        double c2 = 3 * (v[i + 1] - v[i]) - 2 * m1 - m2;
        double c3 = 2 * (v[i] - v[i + 1]) + m1 + m2;
        if (delta) *delta = (m1 + f * (2 * c2 + 3 * c3 * f)) / kStep / spot;
        return v[i] + f * (m1 + f * (c2 + f * c3));
    }

private:
    static constexpr double kStep = 0.005;
    static constexpr double kHalfWidth = 3.0;
    static constexpr size_t kPoints = 1201;

    static double coordinate(size_t i) { return -kHalfWidth + kStep * static_cast<double>(i); }

    static std::vector<double> discountedExpectation(const std::vector<double>& next, double dt,
                                                     double rate, double dividend, double sigma) {
        const double mu = (rate - dividend - 0.5 * sigma * sigma) * dt;
        const double sd = sigma * std::sqrt(dt);
        const long reach = static_cast<long>((6 * sd + std::fabs(mu)) / kStep) + 1;
        std::vector<double> weight;
        for (long d = -reach; d <= reach; ++d) {
            double mid = static_cast<double>(d) * kStep - mu;
            weight.push_back(aad::normalCdf((mid + kStep / 2) / sd) -
                             aad::normalCdf((mid - kStep / 2) / sd));
        }
        std::vector<double> out(kPoints);
        const long last = static_cast<long>(kPoints) - 1;
        for (long i = 0; i <= last; ++i) {
            double sum = 0.0;
            for (long d = -reach; d <= reach; ++d)
                sum += weight[static_cast<size_t>(d + reach)] *
                       next[static_cast<size_t>(std::clamp(i + d, 0L, last))];
            out[static_cast<size_t>(i)] = std::exp(-rate * dt) * sum;
        }
        return out;
    }

    double initial_ = 100.0;
    std::vector<std::vector<double>> values_;
};

}
