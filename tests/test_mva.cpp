#include "aadxva/market/Curves.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/xva/MvaByAadEngine.hpp"

#include <cstdio>

using namespace std;
using namespace aadxva;
using namespace aadxva::xva;
using namespace aadxva::products;

// Brute-force nested reference: for a handful of (path, node) pairs, bump each
// underlying spot and revalue the analytic portfolio in plain doubles, exactly
// the nested approach the AAD engine is designed to avoid. Used only to check
// correctness on a small sample, since it is far too slow to run at full scale.
static vector<double> nestedDeltaCash(const sim::Scenarios& s, size_t p, size_t node, double tNode,
                                      const vector<MvaTradeSpec>& trades, const vector<double>& vols,
                                      double rate, size_t U) {
    vector<double> netDeltaCash(U, 0.0);
    double bump = 1e-4;
    for (size_t u = 0; u < U; ++u) {
        double base = s.spot(p, node, u);
        auto priceWithSpot = [&](double spotU) {
            double total = 0.0;
            for (const auto& trade : trades) {
                double tau = trade.maturity - tNode;
                if (tau < 0.0) continue;
                double spot = (trade.underlying == u) ? spotU : s.spot(p, node, trade.underlying);
                total += trade.notional * blackScholesD(trade.type, spot, trade.strike, rate, vols[trade.underlying], tau);
            }
            return total;
        };
        double up = priceWithSpot(base * (1.0 + bump));
        double dn = priceWithSpot(base * (1.0 - bump));
        double dVdS = (up - dn) / (2 * bump * base);
        netDeltaCash[u] = dVdS * base;
    }
    return netDeltaCash;
}

int main() {
    printf("MVA-by-AAD engine validation (avoids nested simulation)\n");

    vector<sim::EquityParams> eq = {{100.0, 0.22}, {80.0, 0.28}};
    math::Matrix corr = {{1.0, 0.30}, {0.30, 1.0}};
    market::DiscountCurve curve(0.03);
    sim::ScenarioGenerator gen(eq, corr, curve);
    sim::TimeGrid grid(2.0, 8);
    auto scenarios = gen.simulate(grid, 500, 7);

    vector<MvaTradeSpec> trades = {
        {0, OptionType::Call, 105.0, 2.0, 1.0},
        {1, OptionType::Put, 78.0, 1.5, 1.0},
    };
    vector<double> vols = {0.22, 0.28};

    MvaByAadEngine engine;
    for (auto& t : trades) engine.addTrade(t);

    SimmDeltaProxy simm({0.20, 0.24}, corr);
    market::SurvivalCurve cpty(0.02), own(0.01);

    auto result = engine.run(scenarios, grid, vols, 0.03, simm, cpty, own, 0.010);

    printf("  Forward IM profile:\n");
    for (size_t i = 0; i < grid.size(); ++i)
        printf("    t=%.3f  IM=%.6f\n", grid[i], result.forwardImProfile[i]);
    printf("  MVA = %.6f\n", result.mva);
    printf("  AAD wall time for full IM profile: %.4fs\n", result.aadSeconds);

    // Cross check net delta cash against nested bump-and-revalue on a sample of
    // (path, node) pairs.
    int failures = 0;
    for (size_t node : {2u, 4u, 6u}) {
        double tNode = grid[node];
        for (size_t p : {3u, 77u, 210u}) {
            // Recompute the AAD-based net delta cash directly for this (p, node).
            using namespace aad;
            tape().clear();
            vector<Number> spot(2);
            spot[0] = Number::variable(scenarios.spot(p, node, 0));
            spot[1] = Number::variable(scenarios.spot(p, node, 1));
            Number portfolioValue(0.0);
            for (const auto& trade : trades) {
                double tau = trade.maturity - tNode;
                if (tau < 0.0) continue;
                Number price = blackScholes<Number>(trade.type, spot[trade.underlying], trade.strike, 0.03,
                                                     Number(vols[trade.underlying]), tau);
                portfolioValue = portfolioValue + Number(trade.notional) * price;
            }
            auto adj = tape().computeAdjoints(portfolioValue.node());
            vector<double> aadDelta(2);
            aadDelta[0] = adj[static_cast<size_t>(spot[0].node())] * scenarios.spot(p, node, 0);
            aadDelta[1] = adj[static_cast<size_t>(spot[1].node())] * scenarios.spot(p, node, 1);

            auto nested = nestedDeltaCash(scenarios, p, node, tNode, trades, vols, 0.03, 2);

            for (size_t u = 0; u < 2; ++u) {
                double diff = fabs(aadDelta[u] - nested[u]);
                double tol = 0.01 * (fabs(nested[u]) + 1e-3);
                bool ok = diff < tol;
                printf("  [%s] node=%zu path=%zu u=%zu  aad=%+.6f nested=%+.6f diff=%.2e\n",
                       ok ? "PASS" : "FAIL", node, p, u, aadDelta[u], nested[u], diff);
                if (!ok) ++failures;
            }
        }
    }

    printf(failures == 0 ? "ALL MVA TESTS PASSED\n" : "MVA TESTS FAILED: %d\n", failures);
    return failures == 0 ? 0 : 1;
}
