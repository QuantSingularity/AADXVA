#pragma once

#include "aadxva/math/LinearAlgebra.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace aadxva::xva {

class SimmDeltaProxy {
public:
    SimmDeltaProxy(std::vector<double> riskWeights, math::Matrix correlation)
        : riskWeights_(std::move(riskWeights)), correlation_(std::move(correlation)) {}

    double margin(const std::vector<double>& netDeltaCash) const {
        size_t n = netDeltaCash.size();
        if (riskWeights_.size() != n || correlation_.size() != n)
            throw std::invalid_argument("SimmDeltaProxy: size mismatch");
        std::vector<double> weighted(n);
        for (size_t i = 0; i < n; ++i) weighted[i] = riskWeights_[i] * netDeltaCash[i];
        double quad = 0.0;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
                quad += weighted[i] * weighted[j] * correlation_[i][j];
        return std::sqrt(std::max(quad, 0.0));
    }

private:
    std::vector<double> riskWeights_;
    math::Matrix correlation_;
};

}
