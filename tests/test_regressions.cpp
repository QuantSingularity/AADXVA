// One check per previously shipped defect, plus input validation.
#include "aadxva/aad/Number.hpp"
#include "aadxva/products/Products.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/xva/AadXvaSensitivityEngine.hpp"
#include "aadxva/xva/ExposureEngine.hpp"
#include "check.hpp"

#include <cmath>
#include <memory>
#include <vector>

using namespace std;
using namespace aadxva;
using namespace aadxva::products;

// Sample correlation of one-year log returns for two equities.
static double returnCorrelation(const sim::Scenarios& s, size_t a, size_t b) {
    double x = 0, y = 0, xx = 0, yy = 0, xy = 0;
    const double n = static_cast<double>(s.paths);
    for (size_t p = 0; p < s.paths; ++p) {
        double u = log(s.spot(p, 1, a) / s.spot(p, 0, a));
        double v = log(s.spot(p, 1, b) / s.spot(p, 0, b));
        x += u; y += v; xx += u * u; yy += v * v; xy += u * v;
    }
    return (xy / n - x / n * y / n) /
           sqrt((xx / n - x / n * x / n) * (yy / n - y / n * y / n));
}

int main() {
    printf("Regression tests\n");

    const market::DiscountCurve curve(0.03);
    const vector<sim::EquityParams> eq = {{100.0, 0.20}, {100.0, 0.25}, {100.0, 0.30}};
    const math::Matrix corr = {{1.0, 0.6, 0.0}, {0.6, 1.0, -0.3}, {0.0, -0.3, 1.0}};
    math::Matrix withRate = {{1, 0, 0, 0}, {0, 1.0, 0.6, 0.0}, {0, 0.6, 1.0, -0.3},
                             {0, 0.0, -0.3, 1.0}};
    const sim::TimeGrid oneStep(1.0, 1);

    // Correlation: both accepted shapes reproduce the requested matrix.
    for (const auto& m : {corr, withRate}) {
        auto s = sim::ScenarioGenerator(eq, m, curve).simulate(oneStep, 100000, 11);
        expect(fabs(returnCorrelation(s, 0, 1) - 0.6) < 0.01 &&
                   fabs(returnCorrelation(s, 0, 2) - 0.0) < 0.01 &&
                   fabs(returnCorrelation(s, 1, 2) + 0.3) < 0.01,
               m.size() == 3 ? "correlation recovered from N x N input"
                             : "correlation recovered from (N+1) x (N+1) input");
    }
    expectThrows([&] { sim::ScenarioGenerator(eq, {{1.0, 0.0}, {0.0, 1.0}}, curve); },
                 "wrongly sized correlation is rejected");

    // Antithetic sampling mirrors whole paths, not neighbouring risk factors.
    {
        sim::HullWhiteParams flat;
        flat.vol = 0.0;
        auto s = sim::ScenarioGenerator(eq, corr, curve, flat).simulate(oneStep, 2, 5);
        bool mirrored = true;
        for (size_t u = 0; u < eq.size(); ++u) {
            double drift = 0.03 - 0.5 * eq[u].vol * eq[u].vol;
            double first = log(s.spot(0, 1, u) / 100.0) - drift;
            double second = log(s.spot(1, 1, u) / 100.0) - drift;
            mirrored = mirrored && fabs(first + second) < 1e-12;
        }
        expect(mirrored, "paths are antithetic in pairs");
    }

    const sim::HullWhiteModel model{0.03, 0.1, 0.008};

    // Expired trades carry no value.
    {
        auto option = Trade::option(0, OptionType::Call, 100.0, 1.0);
        auto forward = Trade::forward(0, 100.0, 1.0);
        auto value = [&](const Trade& trade, double t) {
            return analyticValue<double>(trade, 130.0, 0.2, t, 0.0, 0.0, 0.0, model);
        };
        expect(value(option, 1.25) == 0.0 && value(forward, 1.25) == 0.0,
               "expired option and forward are worth zero");
        expect(fabs(value(option, 1.0 + 1e-12) - 30.0) < 1e-9 &&
                   fabs(value(forward, 1.0 + 1e-12) - 30.0) < 1e-9,
               "maturity date still pays off despite rounding");
    }

    // The adjoint sweep keeps the payoff derivative at expiry.
    for (auto type : {OptionType::Call, OptionType::Put}) {
        aad::tape().clear();
        double spot0 = (type == OptionType::Call) ? 130.0 : 70.0;
        auto spot = aad::Number::variable(spot0);
        auto price = analyticValue<aad::Number>(Trade::option(0, type, 100.0, 1.0), spot,
                                                aad::Number(0.2), 1.0, 0.0, 0.0, 0.0, model);
        auto adj = aad::tape().computeAdjoints(price.node());
        double delta = adj[static_cast<size_t>(spot.node())];
        expect(fabs(price.value() - 30.0) < 1e-12 &&
                   fabs(delta - (type == OptionType::Call ? 1.0 : -1.0)) < 1e-12,
               type == OptionType::Call ? "call delta at expiry is +1"
                                        : "put delta at expiry is -1");
    }

    // Bad inputs fail loudly instead of reading out of bounds.
    {
        auto s = sim::ScenarioGenerator(eq, corr, curve).simulate(oneStep, 10, 1);
        xva::ExposureEngine engine(s, oneStep);
        expectThrows([&] { engine.addTrade(Trade::option(7, OptionType::Call, 100.0, 1.0)); },
                     "exposure engine rejects an unknown underlying");
        xva::AadXvaSensitivityEngine sens(s, oneStep);
        expectThrows([&] { sens.addTrade(Trade::option(3, OptionType::Call, 100.0, 1.0)); },
                     "sensitivity engine rejects an unknown underlying");
        expectThrows([] { sim::TimeGrid(1.0, 0); }, "empty time grid is rejected");
        expectThrows([&] { engine.addTrade(Trade::autocallable({})); },
                     "autocallable without observation dates is rejected");
    }

    printf(failures == 0 ? "ALL REGRESSION TESTS PASSED\n" : "REGRESSION TESTS FAILED: %d\n",
           failures);
    return failures == 0 ? 0 : 1;
}
