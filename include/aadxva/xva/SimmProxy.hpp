#pragma once

#include "aadxva/math/LinearAlgebra.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace aadxva::xva {

// A SIMM-style equity margin: correlated delta and vega terms. The weights are
// user inputs. This is not a calibrated or licensed ISDA SIMM implementation.
class SimmProxy {
public:
    SimmProxy(std::vector<double> deltaRiskWeights, math::Matrix correlation,
              std::vector<double> vegaRiskWeights = {})
        : delta_(std::move(deltaRiskWeights)),
          correlation_(std::move(correlation)),
          vega_(std::move(vegaRiskWeights)) {
        if (vega_.empty()) vega_.assign(delta_.size(), 0.0);
        if (correlation_.size() != delta_.size() || vega_.size() != delta_.size())
            throw std::invalid_argument("SimmProxy: size mismatch");
        for (const auto& row : correlation_)
            if (row.size() != delta_.size()) throw std::invalid_argument("SimmProxy: size mismatch");
    }

    // deltaCash is dV/dS * S. vegaCash is dV/dsigma * sigma.
    double margin(const std::vector<double>& deltaCash,
                  const std::vector<double>& vegaCash = {}) const {
        if (deltaCash.size() != delta_.size() ||
            (!vegaCash.empty() && vegaCash.size() != delta_.size()))
            throw std::invalid_argument("SimmProxy: size mismatch");
        return quadratic(delta_, deltaCash) + (vegaCash.empty() ? 0.0 : quadratic(vega_, vegaCash));
    }

private:
    double quadratic(const std::vector<double>& weight, const std::vector<double>& s) const {
        double total = 0.0;
        for (size_t i = 0; i < s.size(); ++i)
            for (size_t j = 0; j < s.size(); ++j)
                total += weight[i] * s[i] * weight[j] * s[j] * correlation_[i][j];
        return std::sqrt(std::max(total, 0.0));
    }

    std::vector<double> delta_;
    math::Matrix correlation_;
    std::vector<double> vega_;
};

}
