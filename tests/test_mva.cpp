// Net delta and vega from one adjoint sweep against bumping each input.
#include "aadxva/xva/MvaByAadEngine.hpp"
#include "check.hpp"
#include "fixtures.hpp"

#include <cmath>
#include <cstdio>

using namespace aadxva;

int main() {
    const Book book;
    const auto scenarios = book.simulate(200, 7);
    xva::MvaByAadEngine engine(scenarios, book.grid);
    xva::PathValuer valuer(scenarios, book.grid);
    for (const auto& trade : book.trades()) {
        engine.addTrade(trade);
        valuer.addTrade(trade);
    }

    auto value = [&](size_t p, size_t n, const std::vector<double>& spot,
                     const std::vector<double>& vol) {
        double total = 0.0;
        for (const auto& trade : valuer.trades()) {
            const size_t u = trade.underlying;
            if (trade.kind != products::TradeKind::Autocallable)
                total += valuer.optionValue<double>(trade, p, n, spot[u], vol[u]);
            else if (products::redemption(trade.autocallSpec, scenarios, p).node > n)
                total += valuer.surfaceValue<double>(trade, n, spot[u], vol[u]);
        }
        return total;
    };

    double worstDelta = 0.0, worstVega = 0.0;
    for (size_t p : {0u, 7u, 63u, 150u}) {
        for (size_t n : {0u, 3u, 10u, 16u, 23u}) {
            auto risk = engine.netRisk(p, n);
            std::vector<double> spot(3), vol(3);
            for (size_t u = 0; u < 3; ++u) {
                spot[u] = scenarios.spot(p, n, u);
                vol[u] = scenarios.equities[u].vol;
            }
            for (size_t u = 0; u < 3; ++u) {
                auto up = spot, down = spot;
                double h = 1e-5 * spot[u];
                up[u] += h;
                down[u] -= h;
                double delta = (value(p, n, up, vol) - value(p, n, down, vol)) / (2 * h) * spot[u];
                auto upVol = vol, downVol = vol;
                upVol[u] += 1e-3;
                downVol[u] -= 1e-3;
                double vega =
                    (value(p, n, spot, upVol) - value(p, n, spot, downVol)) / 2e-3 * vol[u];
                worstDelta = std::max(worstDelta, std::fabs(delta - risk.deltaCash[u]) /
                                                      (std::fabs(delta) + 1.0));
                worstVega = std::max(worstVega, std::fabs(vega - risk.vegaCash[u]) /
                                                    (std::fabs(vega) + 1.0));
            }
        }
    }
    std::printf("worst relative error: delta %.2e, vega %.2e\n", worstDelta, worstVega);
    expect(worstDelta < 1e-5, "net delta cash matches bumping");
    expect(worstVega < 1e-3, "net vega cash matches bumping");

    xva::SimmProxy simm({0.2, 0.24, 0.16}, book.correlation, {0.05, 0.05, 0.05});
    auto result = engine.run(simm, market::SurvivalCurve(0.025), market::SurvivalCurve(0.012), 0.01);
    expect(std::isfinite(result.mva) && result.mva > 0.0, "MVA is finite and positive");
    return failures == 0 ? 0 : 1;
}
