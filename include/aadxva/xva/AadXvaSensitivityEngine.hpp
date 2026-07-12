#pragma once

#include "aadxva/aad/Number.hpp"
#include "aadxva/market/Curves.hpp"
#include "aadxva/math/LinearAlgebra.hpp"
#include "aadxva/products/Instruments.hpp"

#include <chrono>
#include <random>
#include <vector>

using namespace std;

namespace aadxva::xva {

// One European trade specification for the AAD sensitivity demo. This module
// deliberately restricts itself to analytic payoffs so the entire path
// simulation and pricing graph can be taped: this is the piece of the project
// that stands in for the Citi bullet "developed and rolled out new XVA engine
// for equities in C++", except every sensitivity now falls out of a single
// reverse sweep instead of one bump per risk factor.
struct AadTradeSpec {
    size_t underlying;
    products::OptionType type;
    double strike;
    double maturity;
    double notional = 1.0;
};

struct SensitivityResult {
    vector<double> deltaBySpot;   // d(CVA) / d(S0_i)
    vector<double> vegaByVol;     // d(CVA) / d(sigma_i)
    double cva = 0.0;
    double adjointSeconds = 0.0;
    double bumpSeconds = 0.0;
    size_t tapeNodes = 0;
};

// Simulates correlated GBM paths for the given underlyings entirely in AAD
// Number arithmetic, prices the analytic portfolio at each grid node, builds
// the discounted expected positive exposure, integrates CVA against a hazard
// curve, and returns the CVA value together with its full gradient with
// respect to every initial spot and every flat volatility, obtained from one
// backward sweep over the tape.
class AadXvaSensitivityEngine {
public:
    AadXvaSensitivityEngine(vector<double> spots, vector<double> vols,
                            math::Matrix correlation, double flatRate, double hazard)
        : spots_(move(spots)), vols_(move(vols)), rate_(flatRate), hazard_(hazard) {
        chol_ = math::cholesky(correlation);
    }

    void addTrade(const AadTradeSpec& trade) { trades_.push_back(trade); }

    SensitivityResult run(double horizon, int steps, size_t paths, unsigned long seed) {
        using namespace aad;
        SensitivityResult result;
        size_t nEq = spots_.size();

        // Pre-generate the correlated normal increments once as plain doubles so
        // the identical random path can be reused for the bump and revalue cross
        // check, which isolates simulation noise from the comparison.
        vector<vector<vector<double>>> z = generateIncrements(steps, paths, seed);

        auto t0 = chrono::steady_clock::now();
        tape().clear();
        tape().reserve(paths * static_cast<size_t>(steps + 1) * (trades_.size() * 8 + nEq * 4) + 1024);

        vector<Number> spot0(nEq), vol(nEq);
        for (size_t u = 0; u < nEq; ++u) {
            spot0[u] = Number::variable(spots_[u]);
            vol[u] = Number::variable(vols_[u]);
        }

        double dt = horizon / steps;
        double sqrtdt = std::sqrt(dt);
        vector<double> gridTimes(steps + 1);
        for (int i = 0; i <= steps; ++i) gridTimes[i] = i * dt;

        vector<Number> discountedEpeSum(steps + 1, Number(0.0));

        for (size_t p = 0; p < paths; ++p) {
            vector<Number> logS(nEq);
            for (size_t u = 0; u < nEq; ++u) logS[u] = log(spot0[u]);

            for (int node = 0; node <= steps; ++node) {
                if (node > 0) {
                    for (size_t u = 0; u < nEq; ++u) {
                        double dW = z[static_cast<size_t>(node - 1)][p][u] * sqrtdt;
                        Number drift = (Number(rate_) - vol[u] * vol[u] * Number(0.5)) * Number(dt);
                        logS[u] = logS[u] + drift + vol[u] * Number(dW);
                    }
                }
                Number portfolioValue(0.0);
                double tNode = gridTimes[static_cast<size_t>(node)];
                for (const auto& trade : trades_) {
                    Number spot = exp(logS[trade.underlying]);
                    double tau = trade.maturity - tNode;
                    if (tau < 0.0) continue;
                    Number price = products::blackScholes<Number>(
                        trade.type, spot, trade.strike, rate_, vol[trade.underlying], tau);
                    portfolioValue = portfolioValue + Number(trade.notional) * price;
                }
                Number exposure = max(portfolioValue, Number(0.0));
                double df = std::exp(-rate_ * tNode);
                discountedEpeSum[static_cast<size_t>(node)] =
                    discountedEpeSum[static_cast<size_t>(node)] + exposure * Number(df);
            }
        }

        Number invPaths(1.0 / static_cast<double>(paths));
        Number cva(0.0);
        double lgd = 0.6;
        for (int i = 0; i + 1 < steps + 1; ++i) {
            double t0d = gridTimes[static_cast<size_t>(i)];
            double t1d = gridTimes[static_cast<size_t>(i + 1)];
            double survivalDensity = std::exp(-hazard_ * t0d) - std::exp(-hazard_ * t1d);
            Number epeAvg = (discountedEpeSum[static_cast<size_t>(i)] * invPaths
                             + discountedEpeSum[static_cast<size_t>(i + 1)] * invPaths) * Number(0.5);
            cva = cva + Number(lgd * survivalDensity) * epeAvg;
        }

        result.tapeNodes = tape().size();
        auto adjoints = tape().computeAdjoints(cva.node());
        result.cva = cva.value();
        result.deltaBySpot.resize(nEq);
        result.vegaByVol.resize(nEq);
        for (size_t u = 0; u < nEq; ++u) {
            result.deltaBySpot[u] = adjoints[static_cast<size_t>(spot0[u].node())];
            result.vegaByVol[u] = adjoints[static_cast<size_t>(vol[u].node())];
        }
        auto t1 = chrono::steady_clock::now();
        result.adjointSeconds = chrono::duration<double>(t1 - t0).count();
        return result;
    }

    // Bump and revalue baseline using plain doubles and the identical random
    // increments, used purely to validate the adjoint gradient and to time the
    // classical alternative for the speedup comparison in the report.
    SensitivityResult runBumpAndRevalue(double horizon, int steps, size_t paths,
                                        unsigned long seed, double bump = 1e-4) {
        SensitivityResult result;
        size_t nEq = spots_.size();
        vector<vector<vector<double>>> z = generateIncrements(steps, paths, seed);

        auto price = [&](const vector<double>& s0, const vector<double>& v) {
            double dt = horizon / steps;
            double sqrtdt = std::sqrt(dt);
            vector<double> gridTimes(steps + 1);
            for (int i = 0; i <= steps; ++i) gridTimes[i] = i * dt;
            vector<double> epeSum(steps + 1, 0.0);
            for (size_t p = 0; p < paths; ++p) {
                vector<double> logS(nEq);
                for (size_t u = 0; u < nEq; ++u) logS[u] = std::log(s0[u]);
                for (int node = 0; node <= steps; ++node) {
                    if (node > 0) {
                        for (size_t u = 0; u < nEq; ++u) {
                            double dW = z[static_cast<size_t>(node - 1)][p][u] * sqrtdt;
                            double drift = (rate_ - 0.5 * v[u] * v[u]) * dt;
                            logS[u] += drift + v[u] * dW;
                        }
                    }
                    double portfolioValue = 0.0;
                    double tNode = gridTimes[static_cast<size_t>(node)];
                    for (const auto& trade : trades_) {
                        double spot = std::exp(logS[trade.underlying]);
                        double tau = trade.maturity - tNode;
                        if (tau < 0.0) continue;
                        portfolioValue += trade.notional *
                            products::blackScholesD(trade.type, spot, trade.strike, rate_, v[trade.underlying], tau);
                    }
                    double exposure = max(portfolioValue, 0.0);
                    double df = std::exp(-rate_ * tNode);
                    epeSum[static_cast<size_t>(node)] += exposure * df;
                }
            }
            double lgd = 0.6;
            double cva = 0.0;
            for (int i = 0; i + 1 < steps + 1; ++i) {
                double t0d = gridTimes[static_cast<size_t>(i)];
                double t1d = gridTimes[static_cast<size_t>(i + 1)];
                double survivalDensity = std::exp(-hazard_ * t0d) - std::exp(-hazard_ * t1d);
                double epeAvg = 0.5 * (epeSum[static_cast<size_t>(i)] / paths + epeSum[static_cast<size_t>(i + 1)] / paths);
                cva += lgd * survivalDensity * epeAvg;
            }
            return cva;
        };

        auto t0 = chrono::steady_clock::now();
        double base = price(spots_, vols_);
        result.cva = base;
        result.deltaBySpot.resize(nEq);
        result.vegaByVol.resize(nEq);
        for (size_t u = 0; u < nEq; ++u) {
            vector<double> up = spots_; up[u] += bump * spots_[u];
            vector<double> dn = spots_; dn[u] -= bump * spots_[u];
            result.deltaBySpot[u] = (price(up, vols_) - price(dn, vols_)) / (2 * bump * spots_[u]);
        }
        for (size_t u = 0; u < nEq; ++u) {
            vector<double> up = vols_; up[u] += bump;
            vector<double> dn = vols_; dn[u] -= bump;
            result.vegaByVol[u] = (price(spots_, up) - price(spots_, dn)) / (2 * bump);
        }
        auto t1 = chrono::steady_clock::now();
        result.bumpSeconds = chrono::duration<double>(t1 - t0).count();
        return result;
    }

private:
    vector<vector<vector<double>>> generateIncrements(int steps, size_t paths, unsigned long seed) {
        // z[node][path][underlying], correlated via the Cholesky factor, shared
        // between the AAD run and the bump and revalue run for a fair comparison.
        size_t nEq = spots_.size();
        mt19937_64 engine(seed);
        normal_distribution<double> nd(0.0, 1.0);
        vector<vector<vector<double>>> z(static_cast<size_t>(steps),
            vector<vector<double>>(paths, vector<double>(nEq, 0.0)));
        for (int node = 0; node < steps; ++node) {
            for (size_t p = 0; p < paths; ++p) {
                vector<double> raw(nEq);
                for (size_t u = 0; u < nEq; ++u) raw[u] = nd(engine);
                for (size_t u = 0; u < nEq; ++u) {
                    double acc = 0.0;
                    for (size_t k = 0; k <= u; ++k) acc += chol_[u][k] * raw[k];
                    z[static_cast<size_t>(node)][p][u] = acc;
                }
            }
        }
        return z;
    }

    vector<double> spots_;
    vector<double> vols_;
    double rate_;
    double hazard_;
    math::Matrix chol_;
    vector<AadTradeSpec> trades_;
};

} // namespace aadxva::xva
