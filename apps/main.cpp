#include "aadxva/market/Curves.hpp"
#include "aadxva/products/Autocallable.hpp"
#include "aadxva/products/Products.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/xva/AadXvaSensitivityEngine.hpp"
#include "aadxva/xva/ExposureEngine.hpp"
#include "aadxva/xva/MvaByAadEngine.hpp"
#include "aadxva/xva/SimmProxy.hpp"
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

    AutocallableSpec autoSpec;
    autoSpec.underlying = 0;
    autoSpec.initialSpot = 100.0;
    autoSpec.autocallBarrier = 1.05;
    autoSpec.couponBarrier = 0.65;
    autoSpec.coupon = 0.08;
    for (size_t i = 4; i < grid.size(); i += 4) autoSpec.observationNodes.push_back(i);

    // One netting set, used by every engine below.
    const vector<Trade> trades = {
        Trade::option(0, OptionType::Call, 105.0, 3.0),
        Trade::option(1, OptionType::Put, 78.0, 2.0),
        Trade::option(2, OptionType::Call, 125.0, 2.5, 0.75),
        Trade::option(3, OptionType::Put, 55.0, 1.5),
        Trade::forward(4, 148.0, 3.0, 0.5),
        Trade::forward(0, 102.0, 2.0, 0.5),
        Trade::autocallable(autoSpec),
    };
    ExposureEngine engine(scenarios, grid);
    for (const auto& trade : trades) engine.addTrade(trade);

    printf("  Trades: 4 vanilla options, 2 forwards, 1 autocallable note (barrier at 105%%)\n");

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

    section("3. CVA / DVA (bilateral) / FVA / MVA (regression IM)");

    CreditParams credit;
    FundingParams funding;
    XvaCalculator calc(grid, cptyCurve, ownCurve, credit, funding);
    auto xva = calc.compute(profUncoll, profColl, profColl.imProxy);

    printf("  CVA            = %10.5f\n", xva.cva);
    printf("  DVA            = %10.5f\n", xva.dva);
    printf("  FCA / FBA      = %10.5f / %10.5f\n", xva.fca, xva.fba);
    printf("  FVA            = %10.5f\n", xva.fva);
    printf("  MVA (regress.) = %10.5f\n", xva.mva);
    printf("  ---------------------------\n");
    printf("  Total XVA      = %10.5f\n", xva.totalXva);

    section("4. Adjoint CVA sensitivities: backward pass vs bump-and-revalue");

    // A smaller simulation for the sensitivities, on the same netting set and CSA.
    auto sensScenarios = gen.simulate(grid, 6000, 77);
    SensitivitySettings settings;
    settings.counterpartyHazard = cptyCurve.hazard();
    settings.ownHazard = ownCurve.hazard();
    settings.csa = coll;
    AadXvaSensitivityEngine sens(sensScenarios, grid, settings);
    for (const auto& trade : trades) sens.addTrade(trade);
    auto aadResult = sens.run();
    auto bumpResult = sens.runBumpAndRevalue();

    printf("  CVA (adjoint path)          = %.6f\n", aadResult.cva);
    printf("  CVA (bump-and-revalue path) = %.6f\n", bumpResult.cva);
    printf("  %-11s %-14s %-14s %-14s %-14s\n", "underlying", "dCVA/dS0", "bumped",
           "dCVA/dVol", "bumped");
    for (size_t u = 0; u < eq.size(); ++u) {
        printf("  %-11zu %-14.6f %-14.6f %-14.6f %-14.6f\n", u, aadResult.deltaBySpot[u],
               bumpResult.deltaBySpot[u], aadResult.vegaByVol[u], bumpResult.vegaByVol[u]);
    }
    printf("  Wall time: adjoint %.3fs, bump-and-revalue %.3fs (%.2fx)\n",
           aadResult.adjointSeconds, bumpResult.bumpSeconds,
           bumpResult.bumpSeconds / aadResult.adjointSeconds);

    section("5. MVA by AAD: forward SIMM-proxy IM without nested simulation");

    MvaByAadEngine mvaEngine(scenarios, grid);
    for (const auto& trade : trades) mvaEngine.addTrade(trade);
    SimmProxy simm({0.20, 0.24, 0.16, 0.28, 0.18}, corr, {0.05, 0.05, 0.05, 0.05, 0.05});
    auto mvaResult = mvaEngine.run(simm, cptyCurve, ownCurve, funding.mvaFundingSpread);

    printf("  %-8s %-14s\n", "t", "Discounted expected IM");
    for (size_t i = 0; i < grid.size(); i += 4) {
        printf("  %-8.2f %-14.4f\n", grid[i], mvaResult.forwardImProfile[i]);
    }
    printf("  MVA = %.6f\n", mvaResult.mva);
    printf("  Wall time (%zu nodes x %zu paths, one adjoint sweep each): %.2fs\n", grid.size(),
           paths, mvaResult.aadSeconds);

    section("6. Wrong-way risk: correlating counterparty hazard with the exposure driver");

    const auto equityShock = WrongWayRiskEngine::equityShocks(scenarios, grid, 0);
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
    double cvaWwr = wwrEngine.cvaWithWrongWayRisk(grid, discExposure, survivalWwr, credit.lgdCounterparty, ownCurve.hazard());

    CirHazardParams indepParams = wwrParams; indepParams.correlationWithEquity = 0.0;
    WrongWayRiskEngine indepEngine(indepParams);
    auto hazardIndep = indepEngine.simulateHazardPaths(grid, equityShock, 555);
    auto survivalIndep = WrongWayRiskEngine::survivalFromHazard(grid, hazardIndep);
    double cvaIndep = indepEngine.cvaWithWrongWayRisk(grid, discExposure, survivalIndep, credit.lgdCounterparty, ownCurve.hazard());

    printf("  This netting set is net long underlying 0 (call, forward, autocallable all gain when\n");
    printf("  it rises), so its wrong-way direction is positive equity-hazard correlation.\n");
    printf("  Uncollateralised CVA, rho=0.0      = %.6f\n", cvaIndep);
    printf("  Uncollateralised CVA, rho=+0.6     = %.6f\n", cvaWwr);
    printf("  Wrong-way risk add-on              = %.6f  (%.1f%% of independent CVA)\n",
           cvaWwr - cvaIndep, 100.0 * (cvaWwr - cvaIndep) / cvaIndep);

    section("Done");
    printf("Report complete. See docs/ for methodology notes and validation summary.\n");
    return 0;
}
