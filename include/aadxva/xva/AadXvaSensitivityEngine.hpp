#pragma once

#include "aadxva/aad/Number.hpp"
#include "aadxva/market/Curves.hpp"
#include "aadxva/math/LinearAlgebra.hpp"
#include "aadxva/products/Instruments.hpp"

#include <chrono>
#include <random>
#include <stdexcept>
#include <vector>

namespace aadxva::xva {

struct AadTradeSpec {
    size_t underlying;
    products::OptionType type;
    double strike;
    double maturity;
    double notional = 1.0;
};

struct SensitivityResult {
    std::vector<double> deltaBySpot;
    std::vector<double> vegaByVol;
    double cva = 0.0;
    double adjointSeconds = 0.0;
    double bumpSeconds = 0.0;
    size_t tapeNodes = 0;
};

class AadXvaSensitivityEngine {
public:
    AadXvaSensitivityEngine(std::vector<double> spots, std::vector<double> vols,
                            math::Matrix correlation, double flatRate, double hazard,
                            double lgd = 0.6)
        : spots_(std::move(spots)), vols_(std::move(vols)), rate_(flatRate), hazard_(hazard), lgd_(lgd) {
        if (vols_.size() != spots_.size() || correlation.size() != spots_.size())
            throw std::invalid_argument("AadXvaSensitivityEngine: inconsistent input sizes");
        chol_ = math::cholesky(correlation);
    }

    void addTrade(const AadTradeSpec& trade) {
        if (trade.underlying >= spots_.size())
            throw std::invalid_argument("AadXvaSensitivityEngine: unknown underlying");
        trades_.push_back(trade);
    }

    SensitivityResult run(double horizon, int steps, size_t paths, unsigned long seed) {
        using namespace aad;
        SensitivityResult result;
        size_t nEq = spots_.size();

        std::vector<std::vector<std::vector<double>>> z = generateIncrements(steps, paths, seed);

        auto t0 = std::chrono::steady_clock::now();
        tape().clear();
        tape().reserve(paths * static_cast<size_t>(steps + 1) * (trades_.size() * 8 + nEq * 4) + 1024);

        std::vector<Number> spot0(nEq), vol(nEq);
        for (size_t u = 0; u < nEq; ++u) {
            spot0[u] = Number::variable(spots_[u]);
            vol[u] = Number::variable(vols_[u]);
        }

        double dt = horizon / steps;
        double sqrtdt = std::sqrt(dt);
        std::vector<double> gridTimes(steps + 1);
        for (int i = 0; i <= steps; ++i) gridTimes[i] = i * dt;

        std::vector<Number> discountedEpeSum(steps + 1, Number(0.0));

        for (size_t p = 0; p < paths; ++p) {
            std::vector<Number> logS(nEq);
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
                    if (tau < -products::kTimeEpsilon) continue;
                    Number price = products::blackScholes<Number>(
                        trade.type, spot, trade.strike, rate_, vol[trade.underlying], tau);
                    portfolioValue = portfolioValue + Number(trade.notional) * price;
                }
                Number exposure = std::max(portfolioValue, Number(0.0));
                double df = std::exp(-rate_ * tNode);
                discountedEpeSum[static_cast<size_t>(node)] =
                    discountedEpeSum[static_cast<size_t>(node)] + exposure * Number(df);
            }
        }

        Number invPaths(1.0 / static_cast<double>(paths));
        Number cva(0.0);
        for (int i = 0; i + 1 < steps + 1; ++i) {
            double t0d = gridTimes[static_cast<size_t>(i)];
            double t1d = gridTimes[static_cast<size_t>(i + 1)];
            double survivalDensity = std::exp(-hazard_ * t0d) - std::exp(-hazard_ * t1d);
            Number epeAvg = (discountedEpeSum[static_cast<size_t>(i)] * invPaths
                             + discountedEpeSum[static_cast<size_t>(i + 1)] * invPaths) * Number(0.5);
            cva = cva + Number(lgd_ * survivalDensity) * epeAvg;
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
        auto t1 = std::chrono::steady_clock::now();
        result.adjointSeconds = std::chrono::duration<double>(t1 - t0).count();
        return result;
    }

    SensitivityResult runBumpAndRevalue(double horizon, int steps, size_t paths,
                                        unsigned long seed, double bump = 1e-4) {
        SensitivityResult result;
        size_t nEq = spots_.size();
        std::vector<std::vector<std::vector<double>>> z = generateIncrements(steps, paths, seed);

        auto price = [&](const std::vector<double>& s0, const std::vector<double>& v) {
            double dt = horizon / steps;
            double sqrtdt = std::sqrt(dt);
            std::vector<double> gridTimes(steps + 1);
            for (int i = 0; i <= steps; ++i) gridTimes[i] = i * dt;
            std::vector<double> epeSum(steps + 1, 0.0);
            for (size_t p = 0; p < paths; ++p) {
                std::vector<double> logS(nEq);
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
                        if (tau < -products::kTimeEpsilon) continue;
                        portfolioValue += trade.notional *
                            products::blackScholesD(trade.type, spot, trade.strike, rate_, v[trade.underlying], tau);
                    }
                    double exposure = std::max(portfolioValue, 0.0);
                    double df = std::exp(-rate_ * tNode);
                    epeSum[static_cast<size_t>(node)] += exposure * df;
                }
            }
            double cva = 0.0;
            for (int i = 0; i + 1 < steps + 1; ++i) {
                double t0d = gridTimes[static_cast<size_t>(i)];
                double t1d = gridTimes[static_cast<size_t>(i + 1)];
                double survivalDensity = std::exp(-hazard_ * t0d) - std::exp(-hazard_ * t1d);
                double epeAvg = 0.5 * (epeSum[static_cast<size_t>(i)] / paths + epeSum[static_cast<size_t>(i + 1)] / paths);
                cva += lgd_ * survivalDensity * epeAvg;
            }
            return cva;
        };

        auto t0 = std::chrono::steady_clock::now();
        double base = price(spots_, vols_);
        result.cva = base;
        result.deltaBySpot.resize(nEq);
        result.vegaByVol.resize(nEq);
        for (size_t u = 0; u < nEq; ++u) {
            std::vector<double> up = spots_; up[u] += bump * spots_[u];
            std::vector<double> dn = spots_; dn[u] -= bump * spots_[u];
            result.deltaBySpot[u] = (price(up, vols_) - price(dn, vols_)) / (2 * bump * spots_[u]);
        }
        for (size_t u = 0; u < nEq; ++u) {
            std::vector<double> up = vols_; up[u] += bump;
            std::vector<double> dn = vols_; dn[u] -= bump;
            result.vegaByVol[u] = (price(spots_, up) - price(spots_, dn)) / (2 * bump);
        }
        auto t1 = std::chrono::steady_clock::now();
        result.bumpSeconds = std::chrono::duration<double>(t1 - t0).count();
        return result;
    }

private:
    std::vector<std::vector<std::vector<double>>> generateIncrements(int steps, size_t paths, unsigned long seed) {

        size_t nEq = spots_.size();
        std::mt19937_64 engine(seed);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<std::vector<std::vector<double>>> z(static_cast<size_t>(steps),
            std::vector<std::vector<double>>(paths, std::vector<double>(nEq, 0.0)));
        for (int node = 0; node < steps; ++node) {
            for (size_t p = 0; p < paths; ++p) {
                std::vector<double> raw(nEq);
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

    std::vector<double> spots_;
    std::vector<double> vols_;
    double rate_;
    double hazard_;
    double lgd_;
    math::Matrix chol_;
    std::vector<AadTradeSpec> trades_;
};

}
