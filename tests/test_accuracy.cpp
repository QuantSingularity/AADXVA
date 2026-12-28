// Monte Carlo accuracy: martingale property, convergence rate, and an
// independent quadrature price for the autocallable.
#include "aadxva/products/Autocallable.hpp"
#include "aadxva/products/Instruments.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "check.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace std;
using namespace aadxva;
using namespace aadxva::products;

static double cdf(double x) { return aad::normalCdf(x); }

// Backward induction by numerical integration over log(S / S0) under GBM with a
// flat rate. Shares no code with the Monte Carlo pricer.
static double quadratureAutocallable(const AutocallableSpec& spec, const sim::TimeGrid& grid,
                                     double rate, double vol) {
    const double h = 0.002;
    const int half = 1500;  // covers log(S / S0) in [-3, 3]
    const size_t dates = spec.observationNodes.size();

    auto call = [&](size_t k) { return spec.notional * (1.0 + spec.coupon * (k + 1)); };
    auto terminal = [&](double x) {
        double level = exp(x);
        if (level >= spec.autocallBarrier) return call(dates - 1);
        if (level >= spec.couponBarrier) return spec.notional;
        return spec.notional * level;
    };
    // Average the discontinuous payoff over each cell to keep the error small.
    auto cellAverage = [&](auto&& f, double x) {
        double total = 0.0;
        for (int i = 0; i < 20; ++i) total += f(x - h / 2 + h * (i + 0.5) / 20);
        return total / 20;
    };

    vector<double> value(2 * half + 1);
    for (int i = -half; i <= half; ++i) value[i + half] = cellAverage(terminal, i * h);

    for (size_t k = dates; k-- > 0;) {
        double t1 = grid[spec.observationNodes[k]];
        double t0 = k == 0 ? 0.0 : grid[spec.observationNodes[k - 1]];
        double dt = t1 - t0;
        double mu = (rate - 0.5 * vol * vol) * dt;
        double sd = vol * sqrt(dt);
        int reach = static_cast<int>((6 * sd + fabs(mu)) / h) + 1;

        vector<double> weight(2 * reach + 1);
        for (int d = -reach; d <= reach; ++d)
            weight[d + reach] = cdf((d * h + h / 2 - mu) / sd) - cdf((d * h - h / 2 - mu) / sd);

        vector<double> prior(value.size());
        for (int i = 0; i <= 2 * half; ++i) {
            double sum = 0.0;
            for (int d = -reach; d <= reach; ++d)
                sum += weight[d + reach] * value[clamp(i + d, 0, 2 * half)];
            prior[i] = exp(-rate * dt) * sum;
        }
        if (k > 0) {
            // Apply the autocall condition of the previous observation date.
            for (int i = -half; i <= half; ++i) {
                double x = i * h;
                double b = log(spec.autocallBarrier);
                double above = clamp((x + h / 2 - b) / h, 0.0, 1.0);
                prior[i + half] = above * call(k - 1) + (1.0 - above) * prior[i + half];
            }
        }
        value.swap(prior);
    }
    return value[half];
}

int main() {
    printf("Monte Carlo accuracy tests\n");
    const market::DiscountCurve curve(0.03);
    const math::Matrix one = {{1.0}};

    // Discounted spot is a martingale with a stochastic short rate.
    {
        sim::TimeGrid grid(3.0, 36);
        auto s = sim::ScenarioGenerator({{100.0, 0.24}}, one, curve).simulate(grid, 100000, 3);
        double mean = 0.0;
        for (size_t p = 0; p < s.paths; ++p) mean += s.discount(p, 36) * s.spot(p, 36, 0);
        mean /= static_cast<double>(s.paths);
        printf("  E[D(3y) S(3y)] = %.4f, spot = 100\n", mean);
        expect(fabs(mean - 100.0) < 0.5, "discounted spot is a martingale");
    }

    sim::HullWhiteParams flat;
    flat.vol = 0.0;

    // The error of a call price falls like 1 / sqrt(paths).
    {
        sim::TimeGrid grid(1.0, 1);
        const double exact = blackScholesD(OptionType::Call, 100.0, 100.0, 0.03, 0.2, 1.0);
        const sim::ScenarioGenerator gen({{100.0, 0.2}}, one, curve, flat);
        auto rmse = [&](size_t paths) {
            double sq = 0.0;
            for (unsigned long seed = 1; seed <= 40; ++seed) {
                auto s = gen.simulate(grid, paths, seed);
                double sum = 0.0;
                for (size_t p = 0; p < paths; ++p)
                    sum += s.discount(p, 1) * max(s.spot(p, 1, 0) - 100.0, 0.0);
                double err = sum / static_cast<double>(paths) - exact;
                sq += err * err;
            }
            return sqrt(sq / 40);
        };
        double coarse = rmse(1000), mid = rmse(4000), fine = rmse(16000);
        printf("  RMSE at 1k / 4k / 16k paths: %.4f / %.4f / %.4f\n", coarse, mid, fine);
        // Theory gives a factor of 4 between 1k and 16k paths.
        expect(coarse > mid && mid > fine && coarse / fine > 2.5 && coarse / fine < 6.5,
               "error converges at the Monte Carlo rate");
    }

    // Autocallable: Monte Carlo against quadrature.
    {
        sim::TimeGrid grid(3.0, 36);
        AutocallableSpec spec;
        spec.autocallBarrier = 1.05;
        spec.couponBarrier = 0.65;
        spec.coupon = 0.08;
        for (size_t i = 4; i < grid.size(); i += 4) spec.observationNodes.push_back(i);

        const size_t paths = 200000;
        auto s = sim::ScenarioGenerator({{100.0, 0.24}}, one, curve, flat)
                     .simulate(grid, paths, 2026);
        auto v = AutocallablePricer(spec, curve).conditionalValues(s, grid);
        double reference = quadratureAutocallable(spec, grid, 0.03, 0.24);
        printf("  autocallable: Monte Carlo %.5f, quadrature %.5f\n", v[0][0], reference);
        expect(fabs(v[0][0] - reference) < 0.002, "autocallable price matches quadrature");
    }

    printf(failures == 0 ? "ALL ACCURACY TESTS PASSED\n" : "ACCURACY TESTS FAILED: %d\n",
           failures);
    return failures == 0 ? 0 : 1;
}
