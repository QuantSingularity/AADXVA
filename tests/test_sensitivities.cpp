// Adjoint CVA delta and vega against bump-and-revalue on identical paths.
#include "aadxva/xva/AadXvaSensitivityEngine.hpp"
#include "check.hpp"
#include "fixtures.hpp"

#include <cmath>
#include <cstdio>

using namespace aadxva;

int main() {
    const Book book;
    const auto scenarios = book.simulate(4000, 7);
    for (bool collateralised : {false, true}) {
        xva::SensitivitySettings cfg;
        cfg.ownHazard = 0.01;
        cfg.csa.collateralised = collateralised;
        cfg.csa.threshold = 3.0;
        xva::AadXvaSensitivityEngine engine(scenarios, book.grid, cfg);
        for (const auto& trade : book.trades()) engine.addTrade(trade);
        auto adjoint = engine.run();
        auto bumped = engine.runBumpAndRevalue(1e-5);

        std::printf("%s: CVA %.6f, adjoint %.3fs, bump %.3fs\n",
                    collateralised ? "CSA" : "Uncollateralised", adjoint.cva,
                    adjoint.adjointSeconds, bumped.bumpSeconds);
        expect(std::fabs(adjoint.cva - bumped.cva) < 1e-10, "CVA agrees");
        // The collateral and smoothing kinks make bumping noisier than the adjoint.
        const double tol = 2e-3;
        for (size_t u = 0; u < scenarios.underlyings; ++u) {
            std::printf("  delta[%zu] %+.6f / %+.6f   vega[%zu] %+.6f / %+.6f\n", u,
                        adjoint.deltaBySpot[u], bumped.deltaBySpot[u], u, adjoint.vegaByVol[u],
                        bumped.vegaByVol[u]);
            expect(std::fabs(adjoint.deltaBySpot[u] - bumped.deltaBySpot[u]) <
                       tol * (std::fabs(bumped.deltaBySpot[u]) + 1e-2),
                   "delta agrees");
            expect(std::fabs(adjoint.vegaByVol[u] - bumped.vegaByVol[u]) <
                       tol * (std::fabs(bumped.vegaByVol[u]) + 1e-1),
                   "vega agrees");
        }
    }
    return failures == 0 ? 0 : 1;
}
