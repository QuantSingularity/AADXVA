#pragma once

#include "aadxva/market/Curves.hpp"
#include "aadxva/sim/TimeGrid.hpp"
#include "aadxva/xva/ExposureEngine.hpp"

#include <cmath>
#include <vector>

namespace aadxva::xva {

struct CreditParams {
    double lgdCounterparty = 0.6;
    double lgdOwn = 0.6;
    // Weight each default leg by the other party's survival (first to default,
    // assuming independent default times).
    bool bilateral = true;
};

struct FundingParams {
    double fundingSpread = 0.015;
    double mvaFundingSpread = 0.010;
};

struct XvaResult {
    double cva = 0.0;
    double dva = 0.0;
    double fva = 0.0;
    double fca = 0.0;
    double fba = 0.0;
    double mva = 0.0;
    double totalXva = 0.0;
};

class XvaCalculator {
public:
    XvaCalculator(const sim::TimeGrid& grid,
                  market::SurvivalCurve counterpartyCurve,
                  market::SurvivalCurve ownCurve,
                  CreditParams credit,
                  FundingParams funding)
        : grid_(grid), cptyCurve_(counterpartyCurve), ownCurve_(ownCurve),
          credit_(credit), funding_(funding) {}

    XvaResult compute(const ExposureProfiles& profUncollateralised,
                      const ExposureProfiles& profCollateralised,
                      const std::vector<double>& imProfile) const {
        XvaResult r;
        size_t N = grid_.size();

        for (size_t i = 0; i + 1 < N; ++i) {
            double t0 = grid_[i], t1 = grid_[i + 1];
            double dPd = cptyCurve_.defaultDensity(t0, t1);
            double dPo = ownCurve_.defaultDensity(t0, t1);

            double epeAvg = 0.5 * (profCollateralised.discountedEpeCsa[i] + profCollateralised.discountedEpeCsa[i + 1]);
            double eneAvg = 0.5 * (profCollateralised.discountedEneCsa[i] + profCollateralised.discountedEneCsa[i + 1]);

            double ownAlive = credit_.bilateral
                                  ? 0.5 * (ownCurve_.survival(t0) + ownCurve_.survival(t1))
                                  : 1.0;
            double cptyAlive = credit_.bilateral
                                   ? 0.5 * (cptyCurve_.survival(t0) + cptyCurve_.survival(t1))
                                   : 1.0;
            r.cva += credit_.lgdCounterparty * epeAvg * dPd * ownAlive;
            r.dva += credit_.lgdOwn * (-eneAvg) * dPo * cptyAlive;

            double epeUncollAvg = 0.5 * (profUncollateralised.discountedEpe[i] + profUncollateralised.discountedEpe[i + 1]);
            double eneUncollAvg = 0.5 * (profUncollateralised.discountedEne[i] + profUncollateralised.discountedEne[i + 1]);
            double survAvg = 0.5 * (cptyCurve_.survival(t0) * ownCurve_.survival(t0)
                                    + cptyCurve_.survival(t1) * ownCurve_.survival(t1));
            double dt = t1 - t0;

            r.fca += funding_.fundingSpread * epeUncollAvg * survAvg * dt;
            r.fba += funding_.fundingSpread * (-eneUncollAvg) * survAvg * dt;

            double imAvg = 0.5 * (imProfile[i] + imProfile[i + 1]);
            r.mva += funding_.mvaFundingSpread * imAvg * survAvg * dt;
        }

        r.fva = r.fca - r.fba;
        r.totalXva = r.cva - r.dva + r.fva + r.mva;
        return r;
    }

private:
    const sim::TimeGrid& grid_;
    market::SurvivalCurve cptyCurve_;
    market::SurvivalCurve ownCurve_;
    CreditParams credit_;
    FundingParams funding_;
};

}
