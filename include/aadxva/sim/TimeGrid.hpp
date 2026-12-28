#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace aadxva::sim {

class TimeGrid {
public:
    TimeGrid(double horizon, int steps) {
        if (!(horizon > 0.0) || steps <= 0)
            throw std::invalid_argument("TimeGrid: horizon and steps must be positive");
        times_.reserve(static_cast<size_t>(steps) + 1);
        double dt = horizon / steps;
        for (int i = 0; i <= steps; ++i) times_.push_back(i * dt);
    }

    size_t size() const { return times_.size(); }
    double operator[](size_t i) const { return times_[i]; }
    double dt(size_t i) const { return times_[i + 1] - times_[i]; }
    const std::vector<double>& times() const { return times_; }

private:
    std::vector<double> times_;
};

}
