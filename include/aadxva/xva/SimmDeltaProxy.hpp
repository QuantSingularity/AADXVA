#pragma once

#include "aadxva/math/LinearAlgebra.hpp"

#include <cmath>
#include <vector>

using namespace std;

namespace aadxva::xva {

// A simplified equity delta margin calculator in the spirit of ISDA SIMM's
// delta risk charge: margin = sqrt(s^T R s) where s is the vector of net
// risk-weighted sensitivities per bucket (here, one bucket per underlying) and
// R is the intra-risk-class correlation matrix. This module does not
// reproduce the full published SIMM calibration (risk weights, concentration
// thresholds and cross-bucket correlations are regulatory calibrations
// updated periodically by ISDA); it reproduces the mathematical structure of
// the delta margin so the AAD sensitivity pipeline below has a realistic
// consumer. It is labelled a proxy throughout the project for that reason.
class SimmDeltaProxy {
public:
    SimmDeltaProxy(vector<double> riskWeights, math::Matrix correlation)
        : riskWeights_(move(riskWeights)), correlation_(move(correlation)) {}

    // netDeltaCash[i] is dV/dS_i * S_i for underlying i, netted across the
    // portfolio. Returns the delta margin implied by these sensitivities.
    double margin(const vector<double>& netDeltaCash) const {
        size_t n = netDeltaCash.size();
        vector<double> weighted(n);
        for (size_t i = 0; i < n; ++i) weighted[i] = riskWeights_[i] * netDeltaCash[i];
        double quad = 0.0;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
                quad += weighted[i] * weighted[j] * correlation_[i][j];
        return std::sqrt(max(quad, 0.0));
    }

private:
    vector<double> riskWeights_;
    math::Matrix correlation_;
};

} // namespace aadxva::xva
