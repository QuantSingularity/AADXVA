#pragma once

#include <random>
#include <vector>

using namespace std;

namespace aadxva::sim {

// Simulation time grid in year fractions, always starting at t = 0. Exposure is
// measured on each grid node beyond zero.
class TimeGrid {
public:
    TimeGrid(double horizon, int steps) {
        times_.reserve(static_cast<size_t>(steps) + 1);
        double dt = horizon / steps;
        for (int i = 0; i <= steps; ++i) times_.push_back(i * dt);
    }

    size_t size() const { return times_.size(); }
    double operator[](size_t i) const { return times_[i]; }
    double dt(size_t i) const { return times_[i + 1] - times_[i]; }
    const vector<double>& times() const { return times_; }

private:
    vector<double> times_;
};

// Normal random source with an optional antithetic mirror. Antithetic sampling
// halves the number of independent draws while cutting variance on the smooth
// part of the exposure, which matters a great deal for stable XVA figures.
class NormalGenerator {
public:
    explicit NormalGenerator(unsigned long seed) : engine_(seed) {}

    double next() {
        if (antitheticReady_) {
            antitheticReady_ = false;
            return -cached_;
        }
        cached_ = normal_(engine_);
        antitheticReady_ = true;
        return cached_;
    }

    void reset(unsigned long seed) {
        engine_.seed(seed);
        antitheticReady_ = false;
    }

private:
    mt19937_64 engine_;
    normal_distribution<double> normal_{0.0, 1.0};
    double cached_ = 0.0;
    bool antitheticReady_ = false;
};

} // namespace aadxva::sim
