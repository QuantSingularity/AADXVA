#pragma once

#include "aadxva/math/LinearAlgebra.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/sim/TimeGrid.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace std;

namespace aadxva::products {

struct AutocallableSpec {
    size_t underlying = 0;
    double initialSpot = 100.0;
    double autocallBarrier = 1.0;
    double couponBarrier = 0.7;
    double coupon = 0.06;
    double notional = 1.0;
    vector<size_t> observationNodes;
};

class AutocallablePricer {
public:
    AutocallablePricer(AutocallableSpec spec, market::DiscountCurve curve)
        : spec_(move(spec)), curve_(curve) {}

    vector<vector<double>> conditionalValues(const sim::Scenarios& s,
                                             const sim::TimeGrid& grid) const {
        size_t P = s.paths;
        size_t N = grid.size();
        vector<vector<double>> value(P, vector<double>(N, 0.0));

        vector<long> redeemNode(P, -1);
        vector<double> redeemCashAtNode(P, 0.0);

        double autocallLevel = spec_.autocallBarrier * spec_.initialSpot;
        double couponLevel = spec_.couponBarrier * spec_.initialSpot;
        size_t u = spec_.underlying;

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

        double flatRate = curve_.rate();
        for (size_t node = 0; node < N; ++node) {
            double tNode = grid[node];
            vector<double> xs;
            vector<double> ys;
            xs.reserve(P);
            ys.reserve(P);
            for (size_t p = 0; p < P; ++p) {
                long rn = redeemNode[p];
                if (rn < 0) continue;
                if (static_cast<size_t>(rn) < node) {
                    value[p][node] = 0.0;
                    continue;
                }
                double tRedeem = grid[static_cast<size_t>(rn)];
                double pv = redeemCashAtNode[p] * std::exp(-flatRate * (tRedeem - tNode));
                double moneyness = s.spot(p, node, u) / spec_.initialSpot;
                xs.push_back(moneyness);
                ys.push_back(pv);
            }
            if (xs.size() < 8) {
                for (size_t p = 0; p < P; ++p) {
                    if (redeemNode[p] >= 0 && static_cast<size_t>(redeemNode[p]) >= node) {
                        double tRedeem = grid[static_cast<size_t>(redeemNode[p])];
                        value[p][node] = redeemCashAtNode[p] * std::exp(-flatRate * (tRedeem - tNode));
                    }
                }
                continue;
            }
            auto beta = regress(xs, ys);
            for (size_t p = 0; p < P; ++p) {
                if (redeemNode[p] < 0 || static_cast<size_t>(redeemNode[p]) < node) continue;
                double x = s.spot(p, node, u) / spec_.initialSpot;
                value[p][node] = evalBasis(beta, x);
            }
        }
        return value;
    }

private:
    static vector<double> regress(const vector<double>& xs, const vector<double>& ys) {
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

    static double evalBasis(const vector<double>& beta, double x) {
        return beta[0] + beta[1] * x + beta[2] * x * x + beta[3] * x * x * x;
    }

    AutocallableSpec spec_;
    market::DiscountCurve curve_;
};

}
