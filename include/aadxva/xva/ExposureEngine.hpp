#pragma once

#include "aadxva/products/Autocallable.hpp"
#include "aadxva/products/Products.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/sim/TimeGrid.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace aadxva::xva {

struct CsaParams {
    bool collateralised = false;
    double threshold = 0.0;
    double independentAmount = 0.0;
    int marginPeriodOfRiskNodes = 2;
};

struct ExposureProfiles {
    std::vector<double> ee;
    std::vector<double> ene;
    std::vector<double> pfe;
    std::vector<double> discountedEpe;
    std::vector<double> discountedEne;
    std::vector<double> discountedEpeCsa;
    std::vector<double> discountedEneCsa;
    std::vector<double> imProxy;  // discounted expected initial margin
};

inline double collateralHeld(const CsaParams& csa, double laggedValue) {
    double c = 0.0;
    if (laggedValue > csa.threshold) c = laggedValue - csa.threshold;
    else if (laggedValue < -csa.threshold) c = laggedValue + csa.threshold;
    return c + csa.independentAmount;
}

class ExposureEngine {
public:
    ExposureEngine(const sim::Scenarios& scenarios, const sim::TimeGrid& grid)
        : s_(scenarios), grid_(grid) {
        if (s_.paths == 0 || s_.nodes != grid_.size())
            throw std::invalid_argument("ExposureEngine: scenarios do not match the grid");
        value_.assign(s_.paths * s_.nodes, 0.0);
        move_.assign(s_.paths * s_.nodes, 0.0);
    }

    void addTrade(const products::Trade& trade) {
        const size_t u = trade.underlying;
        if (u >= s_.underlyings) throw std::invalid_argument("ExposureEngine: unknown underlying");

        std::vector<double> v(s_.paths * s_.nodes, 0.0);
        std::vector<size_t> lastNode(s_.paths, s_.nodes);
        if (trade.kind == products::TradeKind::Autocallable) {
            v = products::regressionValues(trade.autocallSpec, s_, grid_);
            for (size_t p = 0; p < s_.paths; ++p)
                lastNode[p] = products::redemption(trade.autocallSpec, s_, p).node;
        } else {
            const auto& e = s_.equities[u];
            size_t last = 0;
            while (last + 1 < s_.nodes && grid_[last + 1] <= trade.maturity + products::kTimeEpsilon)
                ++last;
            for (size_t p = 0; p < s_.paths; ++p) {
                lastNode[p] = last;
                for (size_t n = 0; n < s_.nodes; ++n)
                    v[s_.at(p, n)] = products::analyticValue<double>(
                        trade, s_.spot(p, n, u), e.vol, grid_[n], s_.factor(p, n), e.dividend,
                        s_.rateCorrelation[u], s_.model);
            }
        }

        for (size_t p = 0; p < s_.paths; ++p) {
            for (size_t n = 0; n < s_.nodes; ++n) {
                value_[s_.at(p, n)] += v[s_.at(p, n)];
                // Value moves of live trades only, so settlement is not counted as risk.
                if (n + 1 < s_.nodes && n + 1 <= lastNode[p])
                    move_[s_.at(p, n)] += v[s_.at(p, n + 1)] - v[s_.at(p, n)];
            }
        }
    }

    // imMporYears is the margin period of risk used for initial margin.
    ExposureProfiles computeProfiles(const CsaParams& csa, double pfeQuantile = 0.95,
                                     double imMporYears = 10.0 / 252.0) const {
        if (!(pfeQuantile >= 0.0 && pfeQuantile <= 1.0) || csa.marginPeriodOfRiskNodes < 0 ||
            !(imMporYears > 0.0))
            throw std::invalid_argument("ExposureEngine: invalid CSA or quantile");
        const size_t N = s_.nodes, P = s_.paths;
        ExposureProfiles prof;
        for (auto* v : {&prof.ee, &prof.ene, &prof.pfe, &prof.discountedEpe, &prof.discountedEne,
                        &prof.discountedEpeCsa, &prof.discountedEneCsa, &prof.imProxy})
            v->assign(N, 0.0);

        const size_t lag = static_cast<size_t>(csa.marginPeriodOfRiskNodes);
        std::vector<double> positive(P);
        for (size_t node = 0; node < N; ++node) {
            const size_t lagNode = node > lag ? node - lag : 0;
            for (size_t p = 0; p < P; ++p) {
                double v = value_[s_.at(p, node)];
                double disc = s_.discount(p, node);
                positive[p] = std::max(v, 0.0);
                prof.ee[node] += std::max(v, 0.0) / P;
                prof.ene[node] += std::min(v, 0.0) / P;
                prof.discountedEpe[node] += std::max(v, 0.0) * disc / P;
                prof.discountedEne[node] += std::min(v, 0.0) * disc / P;
                double held = csa.collateralised
                                  ? collateralHeld(csa, value_[s_.at(p, lagNode)])
                                  : 0.0;
                prof.discountedEpeCsa[node] += std::max(v - held, 0.0) * disc / P;
                prof.discountedEneCsa[node] += std::min(v - held, 0.0) * disc / P;
            }
            if (node + 1 < N) prof.imProxy[node] = initialMargin(node, imMporYears);

            size_t idx = static_cast<size_t>(pfeQuantile * (P - 1));
            std::nth_element(positive.begin(), positive.begin() + idx, positive.end());
            prof.pfe[node] = positive[idx];
        }
        return prof;
    }

    std::vector<std::vector<double>> portfolioValues() const {
        std::vector<std::vector<double>> out(s_.paths);
        for (size_t p = 0; p < s_.paths; ++p)
            out[p].assign(value_.begin() + s_.at(p, 0), value_.begin() + s_.at(p, 0) + s_.nodes);
        return out;
    }

private:
    // Regression initial margin: E[move^2 | V] is fitted as a quadratic in V, and
    // the 99% normal quantile is scaled to the margin period of risk.
    double initialMargin(size_t node, double mpor) const {
        math::Matrix a(3, math::Vector(3, 0.0));
        math::Vector b(3, 0.0);
        double scale = 0.0, mean = 0.0, sq = 0.0;
        for (size_t p = 0; p < s_.paths; ++p)
            scale = std::max(scale, std::fabs(value_[s_.at(p, node)]));
        scale = std::max(scale, 1.0);
        for (size_t p = 0; p < s_.paths; ++p) {
            double x = value_[s_.at(p, node)] / scale;
            double y = move_[s_.at(p, node)] * move_[s_.at(p, node)];
            const double row[3] = {1.0, x, x * x};
            for (size_t i = 0; i < 3; ++i) {
                b[i] += row[i] * y;
                for (size_t j = 0; j < 3; ++j) a[i][j] += row[i] * row[j];
            }
            mean += x / s_.paths;
            sq += x * x / s_.paths;
        }
        const bool flat = sq - mean * mean < 1e-12;  // all paths share one value
        math::Vector beta = flat ? math::Vector{b[0] / s_.paths, 0.0, 0.0} : math::solve(a, b);

        const double dt = grid_.dt(node);
        const double z99 = 2.3263478740408408;
        double total = 0.0;
        for (size_t p = 0; p < s_.paths; ++p) {
            double x = value_[s_.at(p, node)] / scale;
            double variance = std::max(beta[0] + beta[1] * x + beta[2] * x * x, 0.0);
            total += s_.discount(p, node) * z99 * std::sqrt(variance * std::min(mpor / dt, 1.0));
        }
        return total / s_.paths;
    }

    const sim::Scenarios& s_;
    const sim::TimeGrid& grid_;
    std::vector<double> value_;  // [path][node]
    std::vector<double> move_;   // value change to the next node
};

}
