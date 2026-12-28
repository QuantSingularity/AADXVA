#pragma once

#include "aadxva/products/Instruments.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/sim/TimeGrid.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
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
    std::vector<double> imProxy;
};

class ExposureEngine {
public:
    ExposureEngine(const sim::Scenarios& scenarios, const sim::TimeGrid& grid,
                   const std::vector<double>& underlyingVols, double flatRate)
        : s_(scenarios), grid_(grid), vols_(underlyingVols), rate_(flatRate) {
        if (s_.paths == 0 || s_.nodes != grid_.size())
            throw std::invalid_argument("ExposureEngine: scenarios do not match the grid");
        if (vols_.size() != s_.underlyings)
            throw std::invalid_argument("ExposureEngine: one vol per underlying is required");
        portfolio_.assign(s_.paths, std::vector<double>(grid_.size(), 0.0));
    }

    void addTrade(std::shared_ptr<products::Trade> trade) {
        size_t u = trade->underlying();
        if (u >= s_.underlyings)
            throw std::invalid_argument("ExposureEngine: unknown underlying");
        double vol = vols_[u];
        for (size_t p = 0; p < s_.paths; ++p) {
            for (size_t node = 0; node < grid_.size(); ++node) {
                products::PricingContext ctx{grid_[node], s_.spot(p, node, u), rate_, vol};
                portfolio_[p][node] += trade->value(ctx);
            }
        }
    }

    void addPrecomputed(const std::vector<std::vector<double>>& conditionalValues) {
        if (conditionalValues.size() != s_.paths)
            throw std::invalid_argument("ExposureEngine: wrong number of paths");
        for (const auto& path : conditionalValues)
            if (path.size() != grid_.size())
                throw std::invalid_argument("ExposureEngine: wrong number of nodes");
        for (size_t p = 0; p < s_.paths; ++p)
            for (size_t node = 0; node < grid_.size(); ++node)
                portfolio_[p][node] += conditionalValues[p][node];
    }

    ExposureProfiles computeProfiles(const CsaParams& csa, double pfeQuantile = 0.95) const {
        if (!(pfeQuantile >= 0.0 && pfeQuantile <= 1.0) || csa.marginPeriodOfRiskNodes < 0)
            throw std::invalid_argument("ExposureEngine: invalid CSA or quantile");
        size_t N = grid_.size();
        size_t P = s_.paths;
        ExposureProfiles prof;
        prof.ee.assign(N, 0.0);
        prof.ene.assign(N, 0.0);
        prof.pfe.assign(N, 0.0);
        prof.discountedEpe.assign(N, 0.0);
        prof.discountedEne.assign(N, 0.0);
        prof.discountedEpeCsa.assign(N, 0.0);
        prof.discountedEneCsa.assign(N, 0.0);
        prof.imProxy.assign(N, 0.0);

        std::vector<double> positive(P);
        for (size_t node = 0; node < N; ++node) {
            double sumPos = 0.0, sumNeg = 0.0, sumMean = 0.0, sumSq = 0.0;
            double sumDiscPos = 0.0, sumDiscNeg = 0.0;
            double sumDiscPosCsa = 0.0, sumDiscNegCsa = 0.0;
            int lag = csa.marginPeriodOfRiskNodes;
            size_t lagNode = (node > static_cast<size_t>(lag)) ? node - static_cast<size_t>(lag) : 0;

            for (size_t p = 0; p < P; ++p) {
                double v = portfolio_[p][node];
                double disc = s_.discount(p, node);
                double pos = std::max(v, 0.0);
                double neg = std::min(v, 0.0);
                positive[p] = pos;
                sumPos += pos;
                sumNeg += neg;
                sumMean += v;
                sumSq += v * v;
                sumDiscPos += pos * disc;
                sumDiscNeg += neg * disc;

                double collateral = 0.0;
                if (csa.collateralised) {
                    double vLag = portfolio_[p][lagNode];
                    if (vLag > csa.threshold) collateral = vLag - csa.threshold;
                    else if (vLag < -csa.threshold) collateral = vLag + csa.threshold;
                    collateral += csa.independentAmount;
                }
                double vCsa = v - collateral;
                sumDiscPosCsa += std::max(vCsa, 0.0) * disc;
                sumDiscNegCsa += std::min(vCsa, 0.0) * disc;
            }

            prof.ee[node] = sumPos / P;
            prof.ene[node] = sumNeg / P;
            prof.discountedEpe[node] = sumDiscPos / P;
            prof.discountedEne[node] = sumDiscNeg / P;
            prof.discountedEpeCsa[node] = sumDiscPosCsa / P;
            prof.discountedEneCsa[node] = sumDiscNegCsa / P;

            double mean = sumMean / P;
            double var = std::max(sumSq / P - mean * mean, 0.0);
            prof.imProxy[node] = 2.33 * std::sqrt(var) * std::sqrt(static_cast<double>(lag) / grid_.size());

            size_t idx = static_cast<size_t>(pfeQuantile * (P - 1));
            std::nth_element(positive.begin(), positive.begin() + idx, positive.end());
            prof.pfe[node] = positive[idx];
        }
        return prof;
    }

    const std::vector<std::vector<double>>& portfolioValues() const { return portfolio_; }

private:
    const sim::Scenarios& s_;
    const sim::TimeGrid& grid_;
    std::vector<double> vols_;
    double rate_;
    std::vector<std::vector<double>> portfolio_;
};

}
