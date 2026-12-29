#pragma once

#include "aadxva/aad/Number.hpp"
#include "aadxva/market/Curves.hpp"
#include "aadxva/xva/PathValuer.hpp"
#include "aadxva/xva/SimmProxy.hpp"

#include <chrono>
#include <vector>

namespace aadxva::xva {

struct MvaByAadResult {
    std::vector<double> forwardImProfile;  // discounted expected initial margin
    double mva = 0.0;
    double aadSeconds = 0.0;
};

struct NetRisk {
    std::vector<double> deltaCash;
    std::vector<double> vegaCash;
};

class MvaByAadEngine {
public:
    MvaByAadEngine(const sim::Scenarios& scenarios, const sim::TimeGrid& grid)
        : valuer_(scenarios, grid) {}

    void addTrade(const products::Trade& trade) { valuer_.addTrade(trade); }

    // Net delta and vega of the netting set at one state, from one adjoint sweep.
    NetRisk netRisk(size_t p, size_t node) const {
        using aad::Number;
        const auto& s = valuer_.scenarios();
        const size_t U = s.underlyings;
        aad::tape().clear();

        std::vector<Number> spot(U), vol(U);
        for (size_t u = 0; u < U; ++u) {
            spot[u] = Number::variable(s.spot(p, node, u));
            vol[u] = Number::variable(s.equities[u].vol);
        }
        Number total(0.0);
        for (const auto& trade : valuer_.trades()) {
            const size_t u = trade.underlying;
            if (trade.kind != products::TradeKind::Autocallable) {
                total = total + valuer_.optionValue<Number>(trade, p, node, spot[u], vol[u]);
                continue;
            }
            // A note redeeming at or before this node carries no further risk.
            if (products::redemption(trade.autocallSpec, s, p).node > node)
                total = total + valuer_.surfaceValue<Number>(trade, node, spot[u], vol[u]);
        }

        auto adjoint = aad::tape().computeAdjoints(total.node());
        NetRisk risk{std::vector<double>(U, 0.0), std::vector<double>(U, 0.0)};
        if (total.isConstant()) return risk;
        for (size_t u = 0; u < U; ++u) {
            risk.deltaCash[u] = adjoint[spot[u].node()] * spot[u].value();
            risk.vegaCash[u] = adjoint[vol[u].node()] * vol[u].value();
        }
        return risk;
    }

    MvaByAadResult run(const SimmProxy& simm, const market::SurvivalCurve& counterparty,
                       const market::SurvivalCurve& own, double fundingSpread) const {
        const auto& s = valuer_.scenarios();
        const auto& grid = valuer_.grid();
        MvaByAadResult out;
        out.forwardImProfile.assign(grid.size(), 0.0);
        auto start = std::chrono::high_resolution_clock::now();

        for (size_t p = 0; p < s.paths; ++p) {
            for (size_t n = 0; n < grid.size(); ++n) {
                NetRisk risk = netRisk(p, n);
                out.forwardImProfile[n] +=
                    s.discount(p, n) * simm.margin(risk.deltaCash, risk.vegaCash) / s.paths;
            }
        }
        for (size_t n = 0; n + 1 < grid.size(); ++n) {
            double survival = 0.5 * (counterparty.survival(grid[n]) * own.survival(grid[n]) +
                                     counterparty.survival(grid[n + 1]) * own.survival(grid[n + 1]));
            out.mva += fundingSpread * survival * grid.dt(n) * 0.5 *
                       (out.forwardImProfile[n] + out.forwardImProfile[n + 1]);
        }
        aad::tape().clear();
        out.aadSeconds = std::chrono::duration<double>(
                             std::chrono::high_resolution_clock::now() - start)
                             .count();
        return out;
    }

private:
    PathValuer valuer_;
};

}
