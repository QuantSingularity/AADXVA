#pragma once

#include "aadxva/products/Instruments.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/sim/TimeGrid.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

using namespace std;

namespace aadxva::xva {

// Credit support annex parameters for a bilateral variation margin agreement.
// The margin period of risk introduces a lag so the collateral held always
// reflects an out of date portfolio value, which is the source of residual
// collateralised exposure.
struct CsaParams {
    bool collateralised = false;
    double threshold = 0.0;
    double independentAmount = 0.0;
    int marginPeriodOfRiskNodes = 2;
};

// Exposure profiles for one netting set, both uncollateralised and
// collateralised, expressed in time t value terms and additionally discounted
// to today for use inside the XVA integrals.
struct ExposureProfiles {
    vector<double> ee;                 // expected positive exposure, time t
    vector<double> ene;                // expected negative exposure, time t
    vector<double> pfe;                // potential future exposure quantile
    vector<double> discountedEpe;      // discounted positive exposure
    vector<double> discountedEne;      // discounted negative exposure
    vector<double> discountedEpeCsa;   // discounted collateralised positive exposure
    vector<double> discountedEneCsa;   // discounted collateralised negative exposure
    vector<double> imProxy;            // initial margin proxy per node
};

class ExposureEngine {
public:
    ExposureEngine(const sim::Scenarios& scenarios, const sim::TimeGrid& grid,
                   const vector<double>& underlyingVols, double flatRate)
        : s_(scenarios), grid_(grid), vols_(underlyingVols), rate_(flatRate) {
        portfolio_.assign(s_.paths, vector<double>(grid_.size(), 0.0));
    }

    // Add an analytic trade. Its conditional value is computed on the fly from
    // the scenario spot at each node.
    void addTrade(shared_ptr<products::Trade> trade) {
        size_t u = trade->underlying();
        double vol = vols_[u];
        for (size_t p = 0; p < s_.paths; ++p) {
            for (size_t node = 0; node < grid_.size(); ++node) {
                products::PricingContext ctx{grid_[node], s_.spot(p, node, u), rate_, vol};
                portfolio_[p][node] += trade->value(ctx);
            }
        }
    }

    // Add a product whose conditional values were precomputed elsewhere, such
    // as the Longstaff Schwartz autocallable.
    void addPrecomputed(const vector<vector<double>>& conditionalValues) {
        for (size_t p = 0; p < s_.paths; ++p)
            for (size_t node = 0; node < grid_.size(); ++node)
                portfolio_[p][node] += conditionalValues[p][node];
    }

    ExposureProfiles computeProfiles(const CsaParams& csa, double pfeQuantile = 0.95) const {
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

        vector<double> positive(P);
        for (size_t node = 0; node < N; ++node) {
            double sumPos = 0.0, sumNeg = 0.0, sumMean = 0.0, sumSq = 0.0;
            double sumDiscPos = 0.0, sumDiscNeg = 0.0;
            double sumDiscPosCsa = 0.0, sumDiscNegCsa = 0.0;
            int lag = csa.marginPeriodOfRiskNodes;
            size_t lagNode = (node > static_cast<size_t>(lag)) ? node - static_cast<size_t>(lag) : 0;

            for (size_t p = 0; p < P; ++p) {
                double v = portfolio_[p][node];
                double disc = s_.discount(p, node);
                double pos = max(v, 0.0);
                double neg = min(v, 0.0);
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
                sumDiscPosCsa += max(vCsa, 0.0) * disc;
                sumDiscNegCsa += min(vCsa, 0.0) * disc;
            }

            prof.ee[node] = sumPos / P;
            prof.ene[node] = sumNeg / P;
            prof.discountedEpe[node] = sumDiscPos / P;
            prof.discountedEne[node] = sumDiscNeg / P;
            prof.discountedEpeCsa[node] = sumDiscPosCsa / P;
            prof.discountedEneCsa[node] = sumDiscNegCsa / P;

            double mean = sumMean / P;
            double var = max(sumSq / P - mean * mean, 0.0);
            prof.imProxy[node] = 2.33 * std::sqrt(var) * std::sqrt(static_cast<double>(lag) / grid_.size());

            size_t idx = static_cast<size_t>(pfeQuantile * (P - 1));
            nth_element(positive.begin(), positive.begin() + idx, positive.end());
            prof.pfe[node] = positive[idx];
        }
        return prof;
    }

    const vector<vector<double>>& portfolioValues() const { return portfolio_; }

private:
    const sim::Scenarios& s_;
    const sim::TimeGrid& grid_;
    vector<double> vols_;
    double rate_;
    vector<vector<double>> portfolio_;
};

} // namespace aadxva::xva
