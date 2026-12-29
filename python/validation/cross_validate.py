"""Checks the engine against QuantLib, an independent pricing library.

Run after building the bindings: python3 python/validation/cross_validate.py
"""

import math
import os
import sys

import QuantLib as ql

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import aadxva_py as ax

TODAY = ql.Date(4, 1, 2027)
DAY_COUNT = ql.Actual365Fixed()
RATE, REVERSION, RATE_VOL = 0.03, 0.1, 0.015
SPOT, VOL, DIVIDEND = 100.0, 0.24, 0.02
failures = 0


def check(name, ours, reference, tolerance):
    global failures
    ok = abs(ours - reference) <= tolerance
    failures += not ok
    print(
        f"[{'PASS' if ok else 'FAIL'}] {name}: {ours:.6f} vs QuantLib {reference:.6f}"
    )


def flat(rate):
    return ql.YieldTermStructureHandle(ql.FlatForward(TODAY, rate, DAY_COUNT))


def quantlib_option(spot, strike, years, rho, rate_vol, dividend=DIVIDEND):
    vol = ql.BlackVolTermStructureHandle(
        ql.BlackConstantVol(TODAY, ql.NullCalendar(), VOL, DAY_COUNT)
    )
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(spot)), flat(dividend), flat(RATE), vol
    )
    option = ql.VanillaOption(
        ql.PlainVanillaPayoff(ql.Option.Call, strike),
        ql.EuropeanExercise(TODAY + round(365 * years)),
    )
    if rate_vol > 0:
        model = ql.HullWhite(flat(RATE), REVERSION, rate_vol)
        option.setPricingEngine(ql.AnalyticBSMHullWhiteEngine(rho, process, model))
    else:
        option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    return option.NPV()


def profile(trade, rate_vol, grid):
    generator = ax.ScenarioGenerator(
        [ax.EquityParams(SPOT, VOL, DIVIDEND)],
        [[1.0]],
        ax.DiscountCurve(RATE),
        ax.HullWhiteParams(REVERSION, rate_vol),
    )
    engine = ax.ExposureEngine(generator.simulate(grid, 200000, 7), grid)
    engine.add_trade(trade)
    return engine.compute_profiles(ax.CsaParams())


def main():
    ours = ax.HullWhiteModel(RATE, REVERSION, RATE_VOL)
    theirs = ql.HullWhite(flat(RATE), REVERSION, RATE_VOL)
    for t, maturity, factor in [(0.5, 3.0, 0.01), (2.0, 7.0, -0.02)]:
        drift = RATE_VOL**2 / (2 * REVERSION**2) * (1 - math.exp(-REVERSION * t)) ** 2
        check(
            f"Hull-White bond P({t}, {maturity})",
            ours.bond(t, maturity, factor),
            theirs.discountBond(t, maturity, factor + RATE + drift),
            1e-8,
        )

    for rho in (-0.5, 0.0, 0.5):
        trade = ax.Trade.option(0, ax.OptionType.Call, 110.0, 3.0)
        value = ax.analytic_value(trade, SPOT, VOL, 0.0, 0.0, DIVIDEND, rho, ours)
        check(
            f"option under stochastic rates, rho={rho:+.1f}",
            value,
            quantlib_option(SPOT, 110.0, 3.0, rho, RATE_VOL),
            1e-4,
        )

    grid = ax.TimeGrid(3.0, 12)

    # The discounted expected exposure of a long option is its price today.
    call = ax.Trade.option(0, ax.OptionType.Call, 105.0, 3.0)
    epe = profile(call, RATE_VOL, grid).discounted_epe
    price = quantlib_option(SPOT, 105.0, 3.0, 0.0, RATE_VOL)
    for node in (2, 6, 10):
        check(f"option exposure at t={grid[node]:.2f}", epe[node], price, 0.15)

    # With flat rates, the exposure of a forward is an option expiring at t.
    forward = ax.Trade.forward(0, 102.0, 3.0)
    epe = profile(forward, 0.0, grid).discounted_epe
    for node in (2, 6, 10):
        t = grid[node]
        scale = math.exp(-DIVIDEND * (3.0 - t))
        strike = 102.0 * math.exp(-(RATE - DIVIDEND) * (3.0 - t))
        reference = scale * quantlib_option(SPOT, strike, t, 0.0, 0.0)
        check(f"forward exposure at t={t:.2f}", epe[node], reference, 0.15)

    print("ALL CHECKS PASSED" if not failures else f"{failures} CHECKS FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
