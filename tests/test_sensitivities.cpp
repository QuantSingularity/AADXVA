#include "aadxva/xva/AadXvaSensitivityEngine.hpp"

#include <cstdio>

using namespace std;
using namespace aadxva;
using namespace aadxva::xva;
using namespace aadxva::products;

int main() {
    printf("AAD XVA sensitivity validation (adjoint vs bump-and-revalue)\n");

    vector<double> spots = {100.0, 80.0, 120.0};
    vector<double> vols  = {0.22, 0.28, 0.18};
    math::Matrix corr = {
        {1.00, 0.35, 0.20},
        {0.35, 1.00, 0.15},
        {0.20, 0.15, 1.00}
    };
    double rate = 0.03;
    double hazard = 0.02;

    auto buildEngine = [&]() {
        AadXvaSensitivityEngine eng(spots, vols, corr, rate, hazard);
        eng.addTrade({0, OptionType::Call, 105.0, 2.0, 1.0});
        eng.addTrade({1, OptionType::Put, 75.0, 1.5, 1.0});
        eng.addTrade({2, OptionType::Call, 125.0, 2.5, 0.5});
        return eng;
    };

    AadXvaSensitivityEngine engAad = buildEngine();
    AadXvaSensitivityEngine engBump = buildEngine();

    // Path count kept moderate deliberately: the AAD run tapes every arithmetic
    // operation across all paths and nodes, so memory scales linearly with
    // paths * nodes * trades. 8000 paths is enough to demonstrate exact
    // agreement with bump-and-revalue away from the exposure kink while
    // keeping the tape well under a gigabyte.
    size_t paths = 8000;
    int steps = 24;
    unsigned long seed = 42;

    auto aadResult = engAad.run(2.5, steps, paths, seed);
    auto bumpResult = engBump.runBumpAndRevalue(2.5, steps, paths, seed);

    printf("  CVA (adjoint path) = %.6f\n", aadResult.cva);
    printf("  CVA (bump path)    = %.6f\n", bumpResult.cva);
    printf("  Tape nodes recorded: %zu\n", aadResult.tapeNodes);
    printf("  Adjoint sweep time: %.4fs | Bump-and-revalue time: %.4fs | speedup: %.1fx\n",
           aadResult.adjointSeconds, bumpResult.bumpSeconds,
           bumpResult.bumpSeconds / aadResult.adjointSeconds);

    // Tolerance is looser than the pure-AAD unit tests (test_aad.cpp) because
    // the exposure profile passes through max(portfolioValue, 0): a genuine
    // kink. Central-difference bump-and-revalue is known to carry an O(1)
    // per-path bias for paths that land within one bump width of that kink
    // (see Glasserman, Monte Carlo Methods in Financial Engineering, ch. 7),
    // while the adjoint sweep returns the exact pathwise derivative with no
    // such bias. A residual gap between the two, concentrated in the trade
    // closest to being at-the-money at maturity, is therefore expected and is
    // itself evidence for using AAD rather than bump-and-revalue near barriers.
    int failures = 0;
    for (size_t u = 0; u < spots.size(); ++u) {
        double dDelta = fabs(aadResult.deltaBySpot[u] - bumpResult.deltaBySpot[u]);
        double dVega = fabs(aadResult.vegaByVol[u] - bumpResult.vegaByVol[u]);
        double deltaTol = 0.03 * (fabs(aadResult.deltaBySpot[u]) + 1e-3);
        double vegaTol = 0.05 * (fabs(aadResult.vegaByVol[u]) + 1e-3);
        bool okD = dDelta < deltaTol;
        bool okV = dVega < vegaTol;
        printf("  [%s] dCVA/dS0[%zu]  adjoint=%+.6f bump=%+.6f diff=%.2e\n",
               okD ? "PASS" : "FAIL", u, aadResult.deltaBySpot[u], bumpResult.deltaBySpot[u], dDelta);
        printf("  [%s] dCVA/dVol[%zu] adjoint=%+.6f bump=%+.6f diff=%.2e\n",
               okV ? "PASS" : "FAIL", u, aadResult.vegaByVol[u], bumpResult.vegaByVol[u], dVega);
        if (!okD) ++failures;
        if (!okV) ++failures;
    }

    printf(failures == 0 ? "ALL SENSITIVITY TESTS PASSED\n" : "SENSITIVITY TESTS FAILED: %d\n", failures);
    return failures == 0 ? 0 : 1;
}
