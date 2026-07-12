#include "aadxva/market/Curves.hpp"
#include "aadxva/products/Autocallable.hpp"
#include "aadxva/products/Instruments.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/xva/ExposureEngine.hpp"
#include "aadxva/xva/WrongWayRiskEngine.hpp"
#include "aadxva/xva/XvaCalculator.hpp"

#include <cstdio>
#include <memory>

using namespace std;
using namespace aadxva;
using namespace aadxva::products;
using namespace aadxva::xva;

int main() {
    printf("Full netting set integration test\n");

    vector<sim::EquityParams> eq = {{100.0, 0.24}, {90.0, 0.20}};
    math::Matrix corr = {{1.0, 0.25}, {0.25, 1.0}};
    market::DiscountCurve curve(0.03);
    sim::ScenarioGenerator gen(eq, corr, curve);
    sim::TimeGrid grid(3.0, 36);
    size_t paths = 20000;
    auto scenarios = gen.simulate(grid, paths, 123);

    vector<double> vols = {0.24, 0.20};
    ExposureEngine engine(scenarios, grid, vols, curve.rate());

    engine.addTrade(make_shared<EuropeanOption>(0, OptionType::Call, 105.0, 3.0, 1.0));
    engine.addTrade(make_shared<EuropeanOption>(1, OptionType::Put, 85.0, 2.0, 1.0));
    engine.addTrade(make_shared<EquityForward>(0, 102.0, 3.0, 0.5));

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

    CsaParams uncollateralised;
    uncollateralised.collateralised = false;
    CsaParams collateralised;
    collateralised.collateralised = true;
    collateralised.threshold = 2.0;
    collateralised.independentAmount = 0.0;
    collateralised.marginPeriodOfRiskNodes = 2;

    auto profUncoll = engine.computeProfiles(uncollateralised);
    auto profColl = engine.computeProfiles(collateralised);

    printf("  Sample exposure profile (uncollateralised EE, collateralised EE):\n");
    for (size_t i = 0; i < grid.size(); i += 6) {
        printf("    t=%.2f  EE_uncoll=%.4f  EE_coll(disc)=%.4f  PFE95=%.4f\n",
               grid[i], profUncoll.ee[i], profColl.discountedEpeCsa[i], profColl.pfe[i]);
    }

    market::SurvivalCurve cptyCurve(0.025);
    market::SurvivalCurve ownCurve(0.012);
    CreditParams credit;
    FundingParams funding;
    XvaCalculator calc(grid, cptyCurve, ownCurve, credit, funding);
    auto xva = calc.compute(profUncoll, profColl, profColl.imProxy);

    printf("  CVA = %.6f\n", xva.cva);
    printf("  DVA = %.6f\n", xva.dva);
    printf("  FVA (FCA - FBA) = %.6f  (FCA=%.6f, FBA=%.6f)\n", xva.fva, xva.fca, xva.fba);
    printf("  MVA (variance proxy) = %.6f\n", xva.mva);
    printf("  Total XVA = %.6f\n", xva.totalXva);

    int failures = 0;
    auto checkPositive = [&](const char* name, double v) {
        bool ok = v >= 0.0 && v < 100.0 && v == v; // finite, non-negative, sane magnitude
        printf("  [%s] %s = %.6f\n", ok ? "PASS" : "FAIL", name, v);
        if (!ok) ++failures;
    };
    checkPositive("CVA sane", xva.cva);
    checkPositive("DVA sane", xva.dva);
    checkPositive("MVA sane", xva.mva);

    bool collateralReducesCva = (profColl.discountedEpeCsa[grid.size() - 6] <= profUncoll.discountedEpe[grid.size() - 6] + 1e-9);
    printf("  [%s] Collateral reduces exposure at a sampled late node\n", collateralReducesCva ? "PASS" : "FAIL");
    if (!collateralReducesCva) ++failures;

    // Wrong way risk demonstration: correlate a CIR hazard with the first
    // equity's own Brownian shocks (approximated here from log-return
    // innovations) and show CVA rises when correlation is negative (equity
    // down, default intensity up) versus the base independent-hazard CVA.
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

    // Sign convention: wrong-way risk means exposure and default intensity rise
    // together. This netting set is net long the underlying (long call, long
    // forward, and an autocallable that redeems favourably on an up move), so
    // its exposure rises when the equity rises. The wrong-way direction for
    // THIS book is therefore positive correlation between the equity driver
    // and the hazard rate, not negative: a book that is short delta would flip
    // the sign. This dependence on portfolio directionality is itself the
    // point, and is documented in WrongWayRiskEngine.
    CirHazardParams wwrParams;
    wwrParams.h0 = 0.025;
    wwrParams.kappa = 0.6;
    wwrParams.theta = 0.025;
    wwrParams.sigma = 0.15;
    wwrParams.correlationWithEquity = 0.6; // this book's exposure rises with equity
    WrongWayRiskEngine wwrEngine(wwrParams);
    auto hazardPaths = wwrEngine.simulateHazardPaths(grid, equityShock, 999);
    auto survivalPaths = WrongWayRiskEngine::survivalFromHazard(grid, hazardPaths);
    double cvaWwr = wwrEngine.cvaWithWrongWayRisk(grid, discExposure, survivalPaths, credit.lgdCounterparty);

    CirHazardParams indepParams = wwrParams;
    indepParams.correlationWithEquity = 0.0;
    WrongWayRiskEngine indepEngine(indepParams);
    auto hazardIndep = indepEngine.simulateHazardPaths(grid, equityShock, 999);
    auto survivalIndep = WrongWayRiskEngine::survivalFromHazard(grid, hazardIndep);
    double cvaIndep = indepEngine.cvaWithWrongWayRisk(grid, discExposure, survivalIndep, credit.lgdCounterparty);

    printf("  CVA independent hazard  = %.6f\n", cvaIndep);
    printf("  CVA wrong-way (rho=+0.6, matched to this book's long delta) = %.6f\n", cvaWwr);
    bool wwrIncreasesCva = cvaWwr > cvaIndep;
    printf("  [%s] Correlating hazard with this book's dominant exposure driver increases CVA (wrong-way risk)\n",
           wwrIncreasesCva ? "PASS" : "FAIL");
    if (!wwrIncreasesCva) ++failures;

    printf(failures == 0 ? "ALL INTEGRATION TESTS PASSED\n" : "INTEGRATION TESTS FAILED: %d\n", failures);
    return failures == 0 ? 0 : 1;
}
