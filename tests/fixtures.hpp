#pragma once

#include "aadxva/products/Products.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"

#include <vector>

// A three-underlying netting set with every trade type, shared by the tests.
struct Book {
    aadxva::sim::TimeGrid grid{3.0, 24};
    std::vector<aadxva::sim::EquityParams> equities = {
        {100.0, 0.24, 0.02}, {80.0, 0.28, 0.0}, {120.0, 0.18, 0.01}};
    aadxva::math::Matrix correlation = {{1.0, 0.4, 0.2}, {0.4, 1.0, 0.3}, {0.2, 0.3, 1.0}};
    aadxva::market::DiscountCurve curve{0.03};

    std::vector<aadxva::products::Trade> trades() const {
        using aadxva::products::OptionType;
        using aadxva::products::Trade;
        aadxva::products::AutocallableSpec note;
        note.autocallBarrier = 1.05;
        note.couponBarrier = 0.65;
        note.coupon = 0.08;
        note.notional = 10.0;
        for (size_t i = 4; i <= 24; i += 4) note.observationNodes.push_back(i);
        return {Trade::option(0, OptionType::Call, 105.0, 3.0),
                Trade::option(1, OptionType::Put, 78.0, 2.0),
                Trade::forward(2, 118.0, 2.5, 0.5), Trade::autocallable(note)};
    }

    aadxva::sim::Scenarios simulate(size_t paths, unsigned long seed) const {
        return aadxva::sim::ScenarioGenerator(equities, correlation, curve)
            .simulate(grid, paths, seed);
    }
};
