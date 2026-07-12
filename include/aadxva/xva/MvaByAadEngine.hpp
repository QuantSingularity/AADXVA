#pragma once

#include "aadxva/aad/Number.hpp"
#include "aadxva/market/Curves.hpp"
#include "aadxva/products/Instruments.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/sim/TimeGrid.hpp"
#include "aadxva/xva/SimmDeltaProxy.hpp"

#include <chrono>
#include <vector>

using namespace std;

namespace aadxva::xva {

// The standard way to compute margin valuation adjustment is nested Monte
// Carlo: for every outer scenario and every future date, revalue and bump the
// portfolio to get the risk sensitivities that feed the initial margin model,
// then estimate the forward IM from those. That inner loop is the expensive
// part; it is a simulation inside a simulation.
//
// This engine removes the inner loop. At every node on every outer path, it
// treats the simulated spot of each underlying as an independent variable for
// a single reverse-mode sweep over the (already-analytic) portfolio value.
// That one backward pass returns the net cash delta to every underlying in the
// netting set simultaneously, in closed form, with no repricing under a bumped
// market. Those net deltas are exactly the sensitivity vector a SIMM-style
// margin model consumes, so the forward IM profile falls out directly from
// the same pass that would otherwise only produce a price.
struct MvaResult {
    vector<double> forwardImProfile; // expected SIMM-proxy IM at each grid node
    double mva = 0.0;
    double aadSeconds = 0.0;
};

struct MvaTradeSpec {
    size_t underlying;
    products::OptionType type;
    double strike;
    double maturity;
    double notional;
};

class MvaByAadEngine {
public:
    void addTrade(const MvaTradeSpec& trade) { trades_.push_back(trade); }

    MvaResult run(const sim::Scenarios& scenarios, const sim::TimeGrid& grid,
                 const vector<double>& vols, double rate,
                 const SimmDeltaProxy& simm,
                 market::SurvivalCurve counterpartyCurve,
                 market::SurvivalCurve ownCurve,
                 double mvaFundingSpread) const;

private:
    vector<MvaTradeSpec> trades_;
};

inline MvaResult MvaByAadEngine::run(const sim::Scenarios& scenarios, const sim::TimeGrid& grid,
                                     const vector<double>& vols, double rate,
                                     const SimmDeltaProxy& simm,
                                     market::SurvivalCurve counterpartyCurve,
                                     market::SurvivalCurve ownCurve,
                                     double mvaFundingSpread) const {
    using namespace aad;
    MvaResult result;
    size_t N = grid.size();
    size_t P = scenarios.paths;
    size_t U = scenarios.underlyings;
    result.forwardImProfile.assign(N, 0.0);

    auto t0 = chrono::steady_clock::now();

    for (size_t node = 0; node < N; ++node) {
        double tNode = grid[node];
        double imSum = 0.0;

        for (size_t p = 0; p < P; ++p) {
            tape().clear();
            vector<Number> spot(U);
            bool anyLive = false;
            for (size_t u = 0; u < U; ++u) spot[u] = Number::variable(scenarios.spot(p, node, u));

            Number portfolioValue(0.0);
            for (const auto& trade : trades_) {
                double tau = trade.maturity - tNode;
                if (tau < 0.0) continue;
                anyLive = true;
                Number price = products::blackScholes<Number>(
                    trade.type, spot[trade.underlying], trade.strike, rate, Number(vols[trade.underlying]), tau);
                portfolioValue = portfolioValue + Number(trade.notional) * price;
            }
            if (!anyLive) continue;

            auto adjoints = tape().computeAdjoints(portfolioValue.node());
            vector<double> netDeltaCash(U, 0.0);
            for (size_t u = 0; u < U; ++u) {
                double dVdS = adjoints[static_cast<size_t>(spot[u].node())];
                netDeltaCash[u] = dVdS * scenarios.spot(p, node, u);
            }
            imSum += simm.margin(netDeltaCash);
        }
        result.forwardImProfile[node] = imSum / static_cast<double>(P);
    }

    auto t1 = chrono::steady_clock::now();
    result.aadSeconds = chrono::duration<double>(t1 - t0).count();

    double mva = 0.0;
    for (size_t i = 0; i + 1 < N; ++i) {
        double t0d = grid[i], t1d = grid[i + 1];
        double survAvg = 0.5 * (counterpartyCurve.survival(t0d) * ownCurve.survival(t0d)
                                + counterpartyCurve.survival(t1d) * ownCurve.survival(t1d));
        double imAvg = 0.5 * (result.forwardImProfile[i] + result.forwardImProfile[i + 1]);
        mva += mvaFundingSpread * imAvg * survAvg * (t1d - t0d);
    }
    result.mva = mva;
    return result;
}

} // namespace aadxva::xva
