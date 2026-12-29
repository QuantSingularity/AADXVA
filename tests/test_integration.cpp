// Netting, CSA, XVA suite and wrong-way risk end to end.
#include "aadxva/xva/ExposureEngine.hpp"
#include "aadxva/xva/WrongWayRiskEngine.hpp"
#include "aadxva/xva/XvaCalculator.hpp"
#include "check.hpp"
#include "fixtures.hpp"

#include <cmath>
#include <cstdio>

using namespace aadxva;

int main() {
    const Book book;
    const auto scenarios = book.simulate(20000, 2026);
    xva::ExposureEngine engine(scenarios, book.grid);
    for (const auto& trade : book.trades()) engine.addTrade(trade);

    xva::CsaParams collateral;
    collateral.collateralised = true;
    collateral.threshold = 3.0;
    auto open = engine.computeProfiles(xva::CsaParams());
    auto csa = engine.computeProfiles(collateral);
    expect(csa.discountedEpeCsa[10] < open.discountedEpe[10], "collateral reduces exposure");

    const market::SurvivalCurve cpty(0.025), own(0.012);
    xva::XvaCalculator calc(book.grid, cpty, own, {}, {});
    auto r = calc.compute(open, csa, csa.imProxy);
    std::printf("CVA %.6f DVA %.6f FVA %.6f MVA %.6f total %.6f\n", r.cva, r.dva, r.fva, r.mva,
                r.totalXva);
    expect(r.cva > 0 && r.dva >= 0 && r.mva > 0 && std::isfinite(r.totalXva),
           "adjustments are finite and positive");

    auto shock = xva::WrongWayRiskEngine::equityShocks(scenarios, book.grid, 0);
    auto exposure = engine.portfolioValues();
    for (size_t p = 0; p < scenarios.paths; ++p)
        for (size_t n = 0; n < book.grid.size(); ++n)
            exposure[p][n] = std::max(exposure[p][n], 0.0) * scenarios.discount(p, n);
    auto cvaAt = [&](double rho) {
        xva::WrongWayRiskEngine wwr({0.6, 0.025, 0.15, 0.025, rho});
        auto survival = xva::WrongWayRiskEngine::survivalFromHazard(
            book.grid, wwr.simulateHazardPaths(book.grid, shock, 555));
        return wwr.cvaWithWrongWayRisk(book.grid, exposure, survival, 0.6);
    };
    double independent = cvaAt(0.0), wrongWay = cvaAt(0.6);
    std::printf("CVA rho=0 %.6f, rho=+0.6 %.6f\n", independent, wrongWay);
    expect(wrongWay > independent, "wrong-way correlation raises CVA");
    return failures == 0 ? 0 : 1;
}
