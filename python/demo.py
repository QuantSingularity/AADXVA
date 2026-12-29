import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import aadxva_py as ax


def main():
    curve = ax.DiscountCurve(0.03)
    cpty = ax.SurvivalCurve(0.025)
    own = ax.SurvivalCurve(0.012)

    equities = [ax.EquityParams(100.0, 0.24), ax.EquityParams(80.0, 0.28)]
    correlation = [[1.0, 0.30], [0.30, 1.0]]
    gen = ax.ScenarioGenerator(equities, correlation, curve)
    grid = ax.TimeGrid(3.0, 36)
    scenarios = gen.simulate(grid, 20000, 2026)
    print(
        f"Simulated {scenarios.paths} paths x {scenarios.nodes} nodes x {scenarios.underlyings} underlyings"
    )

    note = ax.AutocallableSpec()
    note.autocall_barrier, note.coupon_barrier, note.coupon = 1.05, 0.65, 0.08
    note.observation_nodes = list(range(4, 37, 4))
    trades = [
        ax.Trade.option(0, ax.OptionType.Call, 105.0, 3.0),
        ax.Trade.option(1, ax.OptionType.Put, 78.0, 2.0),
        ax.Trade.forward(0, 102.0, 2.0, 0.5),
        ax.Trade.autocallable(note),
    ]

    engine = ax.ExposureEngine(scenarios, grid)
    for trade in trades:
        engine.add_trade(trade)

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

    settings = ax.SensitivitySettings()
    settings.counterparty_hazard, settings.own_hazard = 0.025, 0.012
    settings.csa = csa
    sens = ax.AadXvaSensitivityEngine(gen.simulate(grid, 4000, 77), grid, settings)
    for trade in trades:
        sens.add_trade(trade)
    sens_result = sens.run()
    print(f"\nAdjoint CVA sensitivities ({sens_result.adjoint_seconds:.3f}s):")
    for u, (d, v) in enumerate(zip(sens_result.delta_by_spot, sens_result.vega_by_vol)):
        print(f"  underlying {u}: dCVA/dS0 = {d:+.6f}   dCVA/dVol = {v:+.6f}")


if __name__ == "__main__":
    main()
