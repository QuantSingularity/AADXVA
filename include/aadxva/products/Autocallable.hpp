#pragma once

#include "aadxva/math/LinearAlgebra.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/sim/TimeGrid.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace std;

namespace aadxva::products {

// A single underlying autocallable note. On each observation date, if the spot
// is at or above the autocall barrier the note redeems early paying par plus a
// coupon. If it survives to maturity, the holder receives par unless the spot
// has breached the downside barrier, in which case they take the equity loss.
// The exposure of this product is discontinuous around the barriers, which is
// exactly why it is the hardest equity payoff to handle in a CVA engine.
struct AutocallableSpec {
    size_t underlying = 0;
    double initialSpot = 100.0;
    double autocallBarrier = 1.0; // as a fraction of initial spot
    double couponBarrier = 0.7;   // downside protection level as fraction
    double coupon = 0.06;         // per observation coupon on autocall
    double notional = 1.0;
    vector<size_t> observationNodes; // grid nodes that are observation dates
};

// Longstaff Schwartz valuation that returns the conditional mark to market of
// the note for every path and every grid node. These conditional values feed
// directly into the netting set so the autocallable can be collateralised and
// charged XVA alongside the analytic trades.
class AutocallablePricer {
public:
    AutocallablePricer(AutocallableSpec spec, market::DiscountCurve curve)
        : spec_(move(spec)), curve_(curve) {}

    // Returns conditionalValue[path][node], the time t value of the note.
    vector<vector<double>> conditionalValues(const sim::Scenarios& s,
                                             const sim::TimeGrid& grid) const {
        size_t P = s.paths;
        size_t N = grid.size();
        vector<vector<double>> value(P, vector<double>(N, 0.0));

        // Realised cash flow node and amount per path, discovered by walking the
        // observation schedule forward. This determines each path's payoff and
        // the node at which the note terminates.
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

        // Regression basis: value the note at each node as the discounted
        // realised terminal cash conditional on still being alive. Where a path
        // has already redeemed, its value is zero from the next node on. The
        // regression smooths the conditional value across the spot dimension.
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
    // Degree three polynomial regression in moneyness.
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

} // namespace aadxva::products
