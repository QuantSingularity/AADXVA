#pragma once

#include "aadxva/math/LinearAlgebra.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/sim/TimeGrid.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace aadxva::products {

struct AutocallableSpec {
    size_t underlying = 0;
    double initialSpot = 100.0;
    double autocallBarrier = 1.0;
    double couponBarrier = 0.7;
    double coupon = 0.06;
    double notional = 1.0;
    std::vector<size_t> observationNodes;
};

class AutocallablePricer {
public:
    AutocallablePricer(AutocallableSpec spec, market::DiscountCurve curve)
        : spec_(std::move(spec)), curve_(curve) {}

    std::vector<std::vector<double>> conditionalValues(const sim::Scenarios& s,
                                             const sim::TimeGrid& grid) const {
        size_t P = s.paths;
        size_t N = grid.size();
        std::vector<std::vector<double>> value(P, std::vector<double>(N, 0.0));

        std::vector<long> redeemNode(P, -1);
        std::vector<double> redeemCashAtNode(P, 0.0);

        double autocallLevel = spec_.autocallBarrier * spec_.initialSpot;
        double couponLevel = spec_.couponBarrier * spec_.initialSpot;
        size_t u = spec_.underlying;
        if (u >= s.underlyings)
            throw std::invalid_argument("AutocallablePricer: unknown underlying");
        if (spec_.observationNodes.empty() || spec_.observationNodes.back() >= N ||
            !std::is_sorted(spec_.observationNodes.begin(), spec_.observationNodes.end()))
            throw std::invalid_argument("AutocallablePricer: invalid observation nodes");

        for (size_t p = 0; p < P; ++p) {
            bool redeemed = false;
            for (size_t k = 0; k < spec_.observationNodes.size(); ++k) {
                size_t node = spec_.observationNodes[k];
                double spot = s.spot(p, node, u);
                bool isMaturity = (k + 1 == spec_.observationNodes.size());
                if (!isMaturity) {
                    if (spot >= autocallLevel) {
                        double cash = spec_.notional * (1.0 + spec_.coupon * (k + 1));
                        redeemNode[p] = static_cast<long>(node);
                        redeemCashAtNode[p] = cash;
                        redeemed = true;
                        break;
                    }
                } else {
                    double cash;
                    if (spot >= autocallLevel) {
                        cash = spec_.notional * (1.0 + spec_.coupon * (k + 1));
                    } else if (spot >= couponLevel) {
                        cash = spec_.notional;
                    } else {
                        cash = spec_.notional * (spot / spec_.initialSpot);
                    }
                    redeemNode[p] = static_cast<long>(node);
                    redeemCashAtNode[p] = cash;
                    redeemed = true;
                }
            }
            if (!redeemed) {
                redeemNode[p] = static_cast<long>(spec_.observationNodes.back());
                redeemCashAtNode[p] = spec_.notional;
            }
        }

        // Paths that redeem on this node are worth exactly their cash flow. Only
        // paths still alive afterwards enter the continuation-value regression.
        double flatRate = curve_.rate();
        for (size_t node = 0; node < N; ++node) {
            double tNode = grid[node];
            std::vector<double> xs;
            std::vector<double> ys;
            std::vector<size_t> alive;
            for (size_t p = 0; p < P; ++p) {
                size_t rn = static_cast<size_t>(redeemNode[p]);
                if (rn == node) value[p][node] = redeemCashAtNode[p];
                if (rn <= node) continue;
                double pv = redeemCashAtNode[p] * std::exp(-flatRate * (grid[rn] - tNode));
                alive.push_back(p);
                xs.push_back(s.spot(p, node, u) / spec_.initialSpot);
                ys.push_back(pv);
            }
            if (alive.empty()) continue;

            // A regression needs spread in x. At the first node every path has the
            // same spot, so the conditional value there is the plain average.
            auto range = std::minmax_element(xs.begin(), xs.end());
            if (xs.size() < 8 || *range.second - *range.first < 1e-8) {
                double mean = 0.0;
                for (double y : ys) mean += y;
                mean /= static_cast<double>(ys.size());
                for (size_t p : alive) value[p][node] = mean;
                continue;
            }
            auto beta = regress(xs, ys);
            for (size_t k = 0; k < alive.size(); ++k)
                value[alive[k]][node] = evalBasis(beta, xs[k]);
        }
        return value;
    }

private:
    static std::vector<double> regress(const std::vector<double>& xs, const std::vector<double>& ys) {
        const size_t deg = 4;
        math::Matrix a(deg, math::Vector(deg, 0.0));
        math::Vector b(deg, 0.0);
        for (size_t i = 0; i < xs.size(); ++i) {
            double basis[deg] = {1.0, xs[i], xs[i] * xs[i], xs[i] * xs[i] * xs[i]};
            for (size_t r = 0; r < deg; ++r) {
                b[r] += basis[r] * ys[i];
                for (size_t c = 0; c < deg; ++c) a[r][c] += basis[r] * basis[c];
            }
        }
        return math::solve(a, b);
    }

    static double evalBasis(const std::vector<double>& beta, double x) {
        return beta[0] + beta[1] * x + beta[2] * x * x + beta[3] * x * x * x;
    }

    AutocallableSpec spec_;
    market::DiscountCurve curve_;
};

}
