"""
Pure computation layer for the AADXVA Streamlit dashboard.

Deliberately has no Streamlit calls in it. run_engine() takes plain market
data and returns a plain dict of everything the dashboard renders, so this
module can be imported and tested from a normal Python shell or a headless
test script, independent of whether Streamlit itself is installed or running.

Reuses the same market-data and correlation-regularization helpers as
live_demo.py rather than duplicating them.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import aadxva_py as ax
from live_demo import fetch_market_data, fetch_risk_free_rate, nearest_positive_definite

# The five-asset hardcoded set used by apps/main.cpp and python/demo.py.
# Kept here as the "no live data" fallback so the dashboard works offline
# and gives numbers you can cross-check against the existing C++/Python demos.
HARDCODED_TICKERS = ["Equity 0", "Equity 1", "Equity 2", "Equity 3", "Equity 4"]
HARDCODED_SPOTS = {
    "Equity 0": 100.0,
    "Equity 1": 80.0,
    "Equity 2": 120.0,
    "Equity 3": 60.0,
    "Equity 4": 150.0,
}
HARDCODED_VOLS = {
    "Equity 0": 0.24,
    "Equity 1": 0.28,
    "Equity 2": 0.20,
    "Equity 3": 0.32,
    "Equity 4": 0.22,
}
HARDCODED_CORR = [
    [1.00, 0.30, 0.20, 0.10, 0.15],
    [0.30, 1.00, 0.25, 0.15, 0.10],
    [0.20, 0.25, 1.00, 0.20, 0.25],
    [0.10, 0.15, 0.20, 1.00, 0.30],
    [0.15, 0.10, 0.25, 0.30, 1.00],
]
HARDCODED_RATE = 0.03


def as_matrix(corr):
    """Accepts a numpy array or a plain nested list, returns a plain nested list."""
    return corr.tolist() if hasattr(corr, "tolist") else corr


def run_engine(
    tickers,
    spots,
    vols,
    corr,
    rate,
    counterparty_hazard=0.025,
    own_hazard=0.012,
    horizon=3.0,
    steps=36,
    paths=25000,
    sens_paths=6000,
    sens_steps=24,
    seed=2026,
):
    """
    Runs the full AADXVA pipeline: scenario generation, exposure profiles
    under a CSA, the XVA suite, adjoint sensitivities cross-checked against
    bump-and-revalue, and MVA by AAD. Every trade is one illustrative
    slightly out-of-the-money call per underlying; swap in real trade specs
    here for anything beyond a demo.

    Returns a plain dict, not Streamlit objects, so this function has no
    dependency on Streamlit being installed or running.
    """
    corr = as_matrix(corr)
    len(tickers)

    eq_params = []
    for t in tickers:
        p = ax.EquityParams()
        p.spot, p.vol = spots[t], vols[t]
        eq_params.append(p)
    vol_list = [vols[t] for t in tickers]
    spot_list = [spots[t] for t in tickers]

    curve = ax.DiscountCurve(rate)
    cpty_curve = ax.SurvivalCurve(counterparty_hazard)
    own_curve = ax.SurvivalCurve(own_hazard)

    gen = ax.ScenarioGenerator(eq_params, corr, curve)
    grid = ax.TimeGrid(horizon, steps)
    scenarios = gen.simulate(grid, paths, seed)

    strikes = {t: spots[t] * 1.05 for t in tickers}
    trade_maturity = max(horizon - 0.5, 0.5)

    engine = ax.ExposureEngine(scenarios, grid, vol_list, curve.rate)
    for i, t in enumerate(tickers):
        engine.add_european_option(
            ax.EuropeanOption(i, ax.OptionType.Call, strikes[t], trade_maturity, 1.0)
        )

    csa = ax.CsaParams()
    csa.collateralised = True
    csa.threshold = 3.0
    csa.margin_period_of_risk_nodes = 2
    profiles_csa = engine.compute_profiles(csa)
    profiles_uncoll = engine.compute_profiles(ax.CsaParams())

    calc = ax.XvaCalculator(
        grid, cpty_curve, own_curve, ax.CreditParams(), ax.FundingParams()
    )
    xva = calc.compute(profiles_uncoll, profiles_csa, profiles_csa.im_proxy)

    def build_sens_engine():
        e = ax.AadXvaSensitivityEngine(
            spot_list, vol_list, corr, rate, counterparty_hazard
        )
        for i, t in enumerate(tickers):
            spec = ax.AadTradeSpec()
            spec.underlying, spec.type, spec.strike, spec.maturity, spec.notional = (
                i,
                ax.OptionType.Call,
                strikes[t],
                trade_maturity,
                1.0,
            )
            e.add_trade(spec)
        return e

    aad_result = build_sens_engine().run(horizon, sens_steps, sens_paths, seed + 1)
    bump_result = build_sens_engine().run_bump_and_revalue(
        horizon, sens_steps, sens_paths, seed + 1
    )

    mva_engine = ax.MvaByAadEngine()
    for i, t in enumerate(tickers):
        spec = ax.MvaTradeSpec()
        spec.underlying, spec.type, spec.strike, spec.maturity, spec.notional = (
            i,
            ax.OptionType.Call,
            strikes[t],
            trade_maturity,
            1.0,
        )
        mva_engine.add_trade(spec)
    risk_weights = [0.8 * vols[t] for t in tickers]
    simm = ax.SimmDeltaProxy(risk_weights, corr)
    mva_result = mva_engine.run(
        scenarios,
        grid,
        vol_list,
        rate,
        simm,
        cpty_curve,
        own_curve,
        ax.FundingParams().mva_funding_spread,
    )

    return {
        "tickers": tickers,
        "spots": spots,
        "vols": vols,
        "corr": corr,
        "rate": rate,
        "strikes": strikes,
        "grid_times": list(grid.times()),
        "profiles_csa": profiles_csa,
        "profiles_uncoll": profiles_uncoll,
        "xva": xva,
        "aad_result": aad_result,
        "bump_result": bump_result,
        "mva_result": mva_result,
        "scenarios_paths": scenarios.paths,
        "scenarios_nodes": scenarios.nodes,
    }


def run_with_live_data(tickers, lookback, counterparty_hazard, own_hazard, **kwargs):
    """Convenience wrapper: fetches live data, regularizes it, then runs the engine."""
    spots, vols, raw_corr, as_of = fetch_market_data(tickers, lookback)
    corr = nearest_positive_definite(raw_corr)
    rate = fetch_risk_free_rate()
    result = run_engine(
        tickers, spots, vols, corr, rate, counterparty_hazard, own_hazard, **kwargs
    )
    result["as_of"] = as_of
    result["data_source"] = "live"
    return result


def run_with_hardcoded_data(counterparty_hazard=0.025, own_hazard=0.012, **kwargs):
    """Convenience wrapper: runs the engine on the fixed demo dataset, no network needed."""
    result = run_engine(
        HARDCODED_TICKERS,
        HARDCODED_SPOTS,
        HARDCODED_VOLS,
        HARDCODED_CORR,
        HARDCODED_RATE,
        counterparty_hazard,
        own_hazard,
        **kwargs,
    )
    result["data_source"] = "hardcoded"
    return result
