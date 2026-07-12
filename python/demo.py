"""
AADXVA Python demo.

Drives the C++ engine through the pybind11 layer (aadxva_py) exactly the way a
desk quant would from a notebook: build a market, build a netting set, pull
exposure profiles and the XVA suite, then pull the adjoint sensitivity vector
and the MVA-by-AAD forward IM profile.

Build the extension first:
    mkdir build && cd build
    cmake .. -DAADXVA_BUILD_PYTHON=ON -Dpybind11_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())")
    make aadxva_py -j4
    cp aadxva_py*.so ../python/

Then run this script from the python/ directory, or add build/ to PYTHONPATH.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import aadxva_py as ax


def main():
    curve = ax.DiscountCurve(0.03)
    cpty = ax.SurvivalCurve(0.025)
    own = ax.SurvivalCurve(0.012)

    eq0 = ax.EquityParams()
    eq0.spot, eq0.vol = 100.0, 0.24
    eq1 = ax.EquityParams()
    eq1.spot, eq1.vol = 80.0, 0.28
    correlation = [[1.0, 0.30], [0.30, 1.0]]

    gen = ax.ScenarioGenerator([eq0, eq1], correlation, curve)
    grid = ax.TimeGrid(3.0, 36)
    scenarios = gen.simulate(grid, 20000, 2026)
    print(
        f"Simulated {scenarios.paths} paths x {scenarios.nodes} nodes x {scenarios.underlyings} underlyings"
    )

    engine = ax.ExposureEngine(scenarios, grid, [0.24, 0.28], curve.rate)
    engine.add_european_option(
        ax.EuropeanOption(0, ax.OptionType.Call, 105.0, 3.0, 1.0)
    )
    engine.add_european_option(ax.EuropeanOption(1, ax.OptionType.Put, 78.0, 2.0, 1.0))
    engine.add_forward(ax.EquityForward(0, 102.0, 2.0, 0.5))

    csa = ax.CsaParams()
    csa.collateralised = True
    csa.threshold = 3.0
    csa.margin_period_of_risk_nodes = 2
    profiles = engine.compute_profiles(csa)

    print("\nExposure profile (discounted EPE under CSA):")
    for i in range(0, len(profiles.discounted_epe_csa), 6):
        print(
            f"  node {i:2d}: EPE = {profiles.discounted_epe_csa[i]:.4f}  PFE95 = {profiles.pfe[i]:.4f}"
        )

    calc = ax.XvaCalculator(grid, cpty, own, ax.CreditParams(), ax.FundingParams())
    prof_uncoll = engine.compute_profiles(ax.CsaParams())
    result = calc.compute(prof_uncoll, profiles, profiles.im_proxy)
    print(
        f"\nCVA={result.cva:.5f}  DVA={result.dva:.5f}  FVA={result.fva:.5f}  "
        f"MVA={result.mva:.5f}  Total={result.total_xva:.5f}"
    )

    sens = ax.AadXvaSensitivityEngine(
        [100.0, 80.0], [0.24, 0.28], correlation, 0.03, 0.025
    )
    t0 = ax.AadTradeSpec()
    t0.underlying, t0.type, t0.strike, t0.maturity, t0.notional = (
        0,
        ax.OptionType.Call,
        105.0,
        3.0,
        1.0,
    )
    t1 = ax.AadTradeSpec()
    t1.underlying, t1.type, t1.strike, t1.maturity, t1.notional = (
        1,
        ax.OptionType.Put,
        78.0,
        2.0,
        1.0,
    )
    sens.add_trade(t0)
    sens.add_trade(t1)
    sens_result = sens.run(3.0, 24, 6000, 77)
    print(
        f"\nAdjoint CVA sensitivities (one backward pass, {sens_result.tape_nodes} tape nodes, "
        f"{sens_result.adjoint_seconds:.3f}s):"
    )
    for u, (d, v) in enumerate(zip(sens_result.delta_by_spot, sens_result.vega_by_vol)):
        print(f"  underlying {u}: dCVA/dS0 = {d:+.6f}   dCVA/dVol = {v:+.6f}")


if __name__ == "__main__":
    main()
