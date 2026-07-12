// AADXVA demo application.
//
// Builds a small equity derivatives netting set, runs it through every layer
// of the engine, and prints a report: exposure profiles under CSA collateral,
// the full CVA/DVA/FVA/MVA suite, an adjoint sensitivity vector compared
// against bump-and-revalue with a timing crossover, the MVA-by-AAD forward
// SIMM-proxy profile, and a wrong-way risk comparison.
//
// This is meant to read like the output of an internal validation tool on an
// XVA desk: numbers first, brief interpretation after each block.

#include "aadxva/market/Curves.hpp"
#include "aadxva/products/Autocallable.hpp"
#include "aadxva/products/Instruments.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/xva/AadXvaSensitivityEngine.hpp"
#include "aadxva/xva/ExposureEngine.hpp"
#include "aadxva/xva/MvaByAadEngine.hpp"
#include "aadxva/xva/SimmDeltaProxy.hpp"
#include "aadxva/xva/WrongWayRiskEngine.hpp"
#include "aadxva/xva/XvaCalculator.hpp"

#include <cstdio>
#include <memory>
#include <string>

using namespace std;
using namespace aadxva;
using namespace aadxva::products;
using namespace aadxva::xva;

static void section(const string& title) {
    printf("\n=================================================================\n");
    printf(" %s\n", title.c_str());
    printf("=================================================================\n");
}

int main() {
    printf("AADXVA: An Adjoint Automatic Differentiation XVA Engine for Equity Derivatives\n");
    printf("C++20 | Monte Carlo exposure simulation | reverse-mode AAD sensitivities\n");

    // ---------------------------------------------------------------
    // 1. Market setup: five correlated equities plus a shared discount curve.
    // ---------------------------------------------------------------
    section("1. Market data and netting set");

    vector<sim::EquityParams> eq = {
        {100.0, 0.24}, {80.0, 0.28}, {120.0, 0.18}, {60.0, 0.32}, {150.0, 0.20}
    };
    math::Matrix corr = {
        {1.00, 0.35, 0.20, 0.15, 0.25},
        {0.35, 1.00, 0.18, 0.22, 0.12},
        {0.20, 0.18, 1.00, 0.10, 0.30},
        {0.15, 0.22, 0.10, 1.00, 0.14},
        {0.25, 0.12, 0.30, 0.14, 1.00}
    };
    vector<double> vols = {0.24, 0.28, 0.18, 0.32, 0.20};
    market::DiscountCurve curve(0.03);
    market::SurvivalCurve cptyCurve(0.025);
    market::SurvivalCurve ownCurve(0.012);

    printf("  Underlyings: %zu equities, spots {100, 80, 120, 60, 150}\n", eq.size());
    printf("  Flat discount rate: %.2f%%   Counterparty hazard: %.2f%%   Own hazard: %.2f%%\n",
           curve.rate() * 100.0, cptyCurve.hazard() * 100.0, ownCurve.hazard() * 100.0);

    sim::ScenarioGenerator gen(eq, corr, curve);
    sim::TimeGrid grid(3.0, 36);
    size_t paths = 25000;
    printf("  Simulating %zu paths on a %zu-node grid over 3.0y ...\n", paths, grid.size());
    auto scenarios = gen.simulate(grid, paths, 2026);

    ExposureEngine engine(scenarios, grid, vols, curve.rate());
    engine.addTrade(make_shared<EuropeanOption>(0, OptionType::Call, 105.0, 3.0, 1.0));
    engine.addTrade(make_shared<EuropeanOption>(1, OptionType::Put, 78.0, 2.0, 1.0));
    engine.addTrade(make_shared<EuropeanOption>(2, OptionType::Call, 125.0, 2.5, 0.75));
    engine.addTrade(make_shared<EuropeanOption>(3, OptionType::Put, 55.0, 1.5, 1.0));
    engine.addTrade(make_shared<EquityForward>(4, 148.0, 3.0, 0.5));
    engine.addTrade(make_shared<EquityForward>(0, 102.0, 2.0, 0.5));

    AutocallableSpec autoSpec;
    autoSpec.underlying = 0;
    autoSpec.initialSpot = 100.0;
    autoSpec.autocallBarrier = 1.05;
    autoSpec.couponBarrier = 0.65;
    autoSpec.coupon = 0.08;
    autoSpec.notional = 1.0;
    for (size_t i = 4; i < grid.size(); i += 4) autoSpec.observationNodes.push_back(i);
    if (autoSpec.observationNodes.back() != grid.size() - 1)
        autoSpec.observationNodes.push_back(grid.size() - 1);
    AutocallablePricer autoPricer(autoSpec, curve);
    auto autoValues = autoPricer.conditionalValues(scenarios, grid);
    engine.addPrecomputed(autoValues);

    printf("  Trades: 4 vanilla options, 2 forwards, 1 autocallable note (barrier at 105%%, LSM-priced)\n");

    // ---------------------------------------------------------------
    // 2. Exposure profiles, uncollateralised and under a CSA.
    // ---------------------------------------------------------------
    section("2. Exposure profiles (uncollateralised vs CSA-collateralised)");

    CsaParams uncoll; uncoll.collateralised = false;
    CsaParams coll; coll.collateralised = true; coll.threshold = 3.0; coll.marginPeriodOfRiskNodes = 2;

    auto profUncoll = engine.computeProfiles(uncoll);
    auto profColl = engine.computeProfiles(coll);

    printf("  %-8s %-14s %-16s %-12s\n", "t", "EE (uncoll)", "EPE disc (CSA)", "PFE 95%");
    for (size_t i = 0; i < grid.size(); i += 4) {
        printf("  %-8.2f %-14.4f %-16.4f %-12.4f\n",
               grid[i], profUncoll.ee[i], profColl.discountedEpeCsa[i], profColl.pfe[i]);
    }

    // ---------------------------------------------------------------
    // 3. XVA suite.
    // ---------------------------------------------------------------
    section("3. CVA / DVA / FVA / MVA (variance-proxy IM)");

    CreditParams credit;
    FundingParams funding;
    XvaCalculator calc(grid, cptyCurve, ownCurve, credit, funding);
    auto xva = calc.compute(profUncoll, profColl, profColl.imProxy);

    printf("  CVA            = %10.5f\n", xva.cva);
    printf("  DVA            = %10.5f\n", xva.dva);
    printf("  FCA / FBA      = %10.5f / %10.5f\n", xva.fca, xva.fba);
    printf("  FVA            = %10.5f\n", xva.fva);
    printf("  MVA (variance) = %10.5f\n", xva.mva);
    printf("  ---------------------------\n");
    printf("  Total XVA      = %10.5f\n", xva.totalXva);

    // ---------------------------------------------------------------
    // 4. Adjoint XVA sensitivities: one backward pass vs bump-and-revalue.
    // ---------------------------------------------------------------
    section("4. Adjoint CVA sensitivities: one backward pass vs bump-and-revalue");

    AadXvaSensitivityEngine aadEng(
        {100.0, 80.0, 120.0, 60.0, 150.0}, vols, corr, curve.rate(), cptyCurve.hazard());
    AadXvaSensitivityEngine bumpEng(
        {100.0, 80.0, 120.0, 60.0, 150.0}, vols, corr, curve.rate(), cptyCurve.hazard());
    auto addSameTrades = [](AadXvaSensitivityEngine& e) {
        e.addTrade({0, OptionType::Call, 105.0, 3.0, 1.0});
        e.addTrade({1, OptionType::Put, 78.0, 2.0, 1.0});
        e.addTrade({2, OptionType::Call, 125.0, 2.5, 0.75});
        e.addTrade({3, OptionType::Put, 55.0, 1.5, 1.0});
        e.addTrade({4, OptionType::Call, 148.0, 3.0, 0.5});
    };
    addSameTrades(aadEng);
    addSameTrades(bumpEng);

    size_t sensPaths = 6000;
    int sensSteps = 24;
    auto aadResult = aadEng.run(3.0, sensSteps, sensPaths, 77);
    auto bumpResult = bumpEng.runBumpAndRevalue(3.0, sensSteps, sensPaths, 77);

    printf("  CVA (adjoint path)          = %.6f\n", aadResult.cva);
    printf("  CVA (bump-and-revalue path) = %.6f\n", bumpResult.cva);
    printf("  Tape nodes for one full backward pass: %zu\n", aadResult.tapeNodes);
    printf("  %-14s %-14s %-14s %-14s\n", "underlying", "dCVA/dS0", "dCVA/dVol", "");
    for (size_t u = 0; u < 5; ++u) {
        printf("  %-14zu %-14.6f %-14.6f\n", u, aadResult.deltaBySpot[u], aadResult.vegaByVol[u]);
    }
    printf("  Wall time: adjoint sweep = %.4fs (1 forward + 1 backward pass, all 10 sensitivities)\n",
           aadResult.adjointSeconds);
    printf("  Wall time: bump-and-revalue = %.4fs (11 full revaluations for the same 10 sensitivities)\n",
           bumpResult.bumpSeconds);
    printf("  Speedup at 5 underlyings: %.2fx. This ratio grows roughly linearly with the number of\n",
           bumpResult.bumpSeconds / aadResult.adjointSeconds);
    printf("  risk factors, since bump-and-revalue needs 2N+1 valuations for N factors while the\n");
    printf("  adjoint sweep stays at a small constant multiple of one valuation regardless of N.\n");

    // ---------------------------------------------------------------
    // 5. MVA by AAD: forward SIMM-proxy IM without nested simulation.
    // ---------------------------------------------------------------
    section("5. MVA by AAD: forward SIMM-proxy IM without nested simulation");

    MvaByAadEngine mvaEngine;
    mvaEngine.addTrade({0, OptionType::Call, 105.0, 3.0, 1.0});
    mvaEngine.addTrade({1, OptionType::Put, 78.0, 2.0, 1.0});
    mvaEngine.addTrade({2, OptionType::Call, 125.0, 2.5, 0.75});
    mvaEngine.addTrade({3, OptionType::Put, 55.0, 1.5, 1.0});
    mvaEngine.addTrade({4, OptionType::Call, 148.0, 3.0, 0.5});

    SimmDeltaProxy simm({0.20, 0.24, 0.16, 0.28, 0.18}, corr);
    auto mvaResult = mvaEngine.run(scenarios, grid, vols, curve.rate(), simm, cptyCurve, ownCurve,
                                   funding.mvaFundingSpread);

    printf("  %-8s %-14s\n", "t", "Forward IM (SIMM-proxy)");
    for (size_t i = 0; i < grid.size(); i += 4) {
        printf("  %-8.2f %-14.4f\n", grid[i], mvaResult.forwardImProfile[i]);
    }
    printf("  MVA = %.6f\n", mvaResult.mva);
    printf("  Wall time for full forward IM profile (%zu nodes x %zu paths, one AAD sweep each): %.4fs\n",
           grid.size(), paths, mvaResult.aadSeconds);
    printf("  A brute-force nested simulation computing the same profile would reprice under a bump\n");
    printf("  for every one of %zu risk factors, at every node, for every path: this engine instead\n", eq.size());
    printf("  gets the full sensitivity vector from the trade valuation it already had to compute.\n");

    // ---------------------------------------------------------------
    // 6. Wrong-way risk.
    // ---------------------------------------------------------------
    section("6. Wrong-way risk: correlating counterparty hazard with the exposure driver");

    vector<vector<double>> equityShock(paths, vector<double>(grid.size() - 1, 0.0));
    for (size_t p = 0; p < paths; ++p) {
        for (size_t i = 0; i + 1 < grid.size(); ++i) {
            double dt = grid.dt(i);
            double s0 = scenarios.spot(p, i, 0), s1 = scenarios.spot(p, i + 1, 0);
            double r = curve.rate();
            double sigma = vols[0];
            double dlog = std::log(s1 / s0) - (r - 0.5 * sigma * sigma) * dt;
            equityShock[p][i] = dlog / (sigma * std::sqrt(dt));
        }
    }
    vector<vector<double>> discExposure(paths, vector<double>(grid.size(), 0.0));
    const auto& portfolio = engine.portfolioValues();
    for (size_t p = 0; p < paths; ++p)
        for (size_t i = 0; i < grid.size(); ++i)
            discExposure[p][i] = max(portfolio[p][i], 0.0) * scenarios.discount(p, i);

    CirHazardParams wwrParams;
    wwrParams.h0 = 0.025; wwrParams.kappa = 0.6; wwrParams.theta = 0.025; wwrParams.sigma = 0.15;
    wwrParams.correlationWithEquity = 0.6;
    WrongWayRiskEngine wwrEngine(wwrParams);
    auto hazardWwr = wwrEngine.simulateHazardPaths(grid, equityShock, 555);
    auto survivalWwr = WrongWayRiskEngine::survivalFromHazard(grid, hazardWwr);
    double cvaWwr = wwrEngine.cvaWithWrongWayRisk(grid, discExposure, survivalWwr, credit.lgdCounterparty);

    CirHazardParams indepParams = wwrParams; indepParams.correlationWithEquity = 0.0;
    WrongWayRiskEngine indepEngine(indepParams);
    auto hazardIndep = indepEngine.simulateHazardPaths(grid, equityShock, 555);
    auto survivalIndep = WrongWayRiskEngine::survivalFromHazard(grid, hazardIndep);
    double cvaIndep = indepEngine.cvaWithWrongWayRisk(grid, discExposure, survivalIndep, credit.lgdCounterparty);

    printf("  This netting set is net long underlying 0 (call, forward, autocallable all gain when\n");
    printf("  it rises), so its wrong-way direction is positive equity-hazard correlation.\n");
    printf("  CVA, independent hazard (rho=0.0)  = %.6f\n", cvaIndep);
    printf("  CVA, wrong-way hazard (rho=+0.6)   = %.6f\n", cvaWwr);
    printf("  Wrong-way risk add-on              = %.6f  (%.1f%% of independent CVA)\n",
           cvaWwr - cvaIndep, 100.0 * (cvaWwr - cvaIndep) / cvaIndep);

    section("Done");
    printf("Report complete. See docs/ for methodology notes and validation summary.\n");
    return 0;
}
