// Accuracy against results obtained independently of the Monte Carlo engine.
#include "aadxva/products/Autocallable.hpp"
#include "aadxva/products/Products.hpp"
#include "aadxva/sim/ScenarioGenerator.hpp"
#include "aadxva/xva/WrongWayRiskEngine.hpp"
#include "aadxva/xva/XvaCalculator.hpp"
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
                                     double rate, double vol) {  // shares no library code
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

    // Stochastic rates: discounting, forwards and option prices are all exact.
    {
        sim::TimeGrid grid(3.0, 12);
        const sim::HullWhiteParams volatileRates{0.1, 0.015};
        const math::Matrix withRate = {{1.0, 0.5}, {0.5, 1.0}};  // equity-rate 0.5
        auto s = sim::ScenarioGenerator({{100.0, 0.24, 0.02}}, withRate, curve, volatileRates)
                     .simulate(grid, 400000, 3);
        double bond = 0.0, spot = 0.0, call = 0.0;
        for (size_t p = 0; p < s.paths; ++p) {
            double d = s.discount(p, 12) / static_cast<double>(s.paths);
            bond += d;
            spot += d * s.spot(p, 12, 0);
            call += d * max(s.spot(p, 12, 0) - 110.0, 0.0);
        }
        double analytic = analyticValue<double>(Trade::option(0, OptionType::Call, 110.0, 3.0),
                                                100.0, 0.24, 0.0, 0.0, 0.02, 0.5, s.model);
        printf("  bond %.6f (%.6f), discounted spot %.4f (%.4f), call %.4f (%.4f)\n", bond,
               exp(-0.09), spot, 100.0 * exp(-0.06), call, analytic);
        expect(fabs(bond - exp(-0.09)) < 1e-4, "Monte Carlo bond price matches the curve");
        expect(fabs(spot - 100.0 * exp(-0.06)) < 0.15,
               "discounted spot with dividend is a martingale");
        expect(fabs(call - analytic) < 0.15, "Hull-White option price matches Monte Carlo");
    }

    sim::HullWhiteParams flat;
    flat.vol = 0.0;

    // The error of a call price falls like 1 / sqrt(paths).
    {
        sim::TimeGrid grid(1.0, 1);
        const sim::ScenarioGenerator gen({{100.0, 0.2}}, one, curve, flat);
        const double exact = analyticValue<double>(Trade::option(0, OptionType::Call, 100.0, 1.0),
                                                   100.0, 0.2, 0.0, 0.0, 0.0, 0.0,
                                                   {0.03, 0.1, 0.0});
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

    // Autocallable: regression and surface against quadrature, then each other.
    {
        sim::TimeGrid grid(3.0, 36);
        AutocallableSpec spec;
        spec.autocallBarrier = 1.05;
        spec.couponBarrier = 0.65;
        spec.coupon = 0.08;
        for (size_t i = 4; i < grid.size(); i += 4) spec.observationNodes.push_back(i);

        auto s = sim::ScenarioGenerator({{100.0, 0.24}}, one, curve, flat)
                     .simulate(grid, 200000, 2026);
        auto v = regressionValues(spec, s, grid);
        AutocallableSurface surface(spec, grid, 0.03, 0.0, 0.24);
        double reference = quadratureAutocallable(spec, grid, 0.03, 0.24);
        printf("  autocallable: regression %.5f, surface %.5f, quadrature %.5f\n", v[0],
               surface.value(0, 100.0), reference);
        expect(fabs(v[0] - reference) < 0.002, "regression price matches quadrature");
        expect(fabs(surface.value(0, 100.0) - reference) < 0.001, "surface matches quadrature");

        for (size_t node : {6u, 14u, 22u, 30u}) {
            double gap = 0.0, count = 0.0;
            for (size_t p = 0; p < s.paths; ++p) {
                if (redemption(spec, s, p).node <= node) continue;
                gap += fabs(v[s.at(p, node)] - surface.value(node, s.spot(p, node, 0)));
                ++count;
            }
            printf("  node %zu: mean conditional value gap %.5f\n", node, gap / count);
            expect(gap / count < 0.01, "conditional values match at later nodes");
        }
    }

    // Wrong-way risk with no correlation against the CIR closed form.
    {
        sim::TimeGrid grid(3.0, 300);
        const xva::CirHazardParams c{0.6, 0.03, 0.10, 0.02, 0.0};
        xva::WrongWayRiskEngine engine(c);
        vector<vector<double>> shock(20000, vector<double>(grid.size() - 1, 0.0));
        auto survival = xva::WrongWayRiskEngine::survivalFromHazard(
            grid, engine.simulateHazardPaths(grid, shock, 9));
        double mean = 0.0;
        for (const auto& path : survival) mean += path.back() / static_cast<double>(shock.size());
        double g = sqrt(c.kappa * c.kappa + 2 * c.sigma * c.sigma), T = 3.0;
        double den = (g + c.kappa) * (exp(g * T) - 1) + 2 * g;
        double a = pow(2 * g * exp((c.kappa + g) * T / 2) / den,
                       2 * c.kappa * c.theta / (c.sigma * c.sigma));
        double exact = a * exp(-2 * (exp(g * T) - 1) / den * c.h0);
        printf("  CIR survival %.5f, closed form %.5f\n", mean, exact);
        expect(fabs(mean - exact) < 0.001, "simulated survival matches CIR closed form");
    }

    // Bilateral CVA and DVA for constant exposure have closed forms.
    {
        sim::TimeGrid grid(5.0, 500);
        xva::ExposureProfiles profile;
        for (auto* v : {&profile.discountedEpe, &profile.discountedEne, &profile.discountedEpeCsa,
                        &profile.discountedEneCsa})
            v->assign(grid.size(), 0.0);
        profile.discountedEpeCsa.assign(grid.size(), 10.0);
        profile.discountedEneCsa.assign(grid.size(), -4.0);
        xva::XvaCalculator calc(grid, market::SurvivalCurve(0.04), market::SurvivalCurve(0.02), {},
                                {});
        auto r = calc.compute(profile, profile, vector<double>(grid.size(), 0.0));
        double first = 1.0 - exp(-0.06 * 5.0);
        expect(fabs(r.cva - 0.6 * 10.0 * 0.04 / 0.06 * first) < 1e-4 &&
                   fabs(r.dva - 0.6 * 4.0 * 0.02 / 0.06 * first) < 1e-4,
               "bilateral CVA and DVA match closed forms");
    }

    printf(failures == 0 ? "ALL ACCURACY TESTS PASSED\n" : "ACCURACY TESTS FAILED: %d\n",
           failures);
    return failures == 0 ? 0 : 1;
}
