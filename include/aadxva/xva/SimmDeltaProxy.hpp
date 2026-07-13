#pragma once

#include "aadxva/math/LinearAlgebra.hpp"

#include <cmath>
#include <vector>

using namespace std;

namespace aadxva::xva {

class SimmDeltaProxy {
public:
    SimmDeltaProxy(vector<double> riskWeights, math::Matrix correlation)
        : riskWeights_(move(riskWeights)), correlation_(move(correlation)) {}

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

}
