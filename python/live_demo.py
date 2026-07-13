import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import aadxva_py as ax

TRADING_DAYS = 252
DEFAULT_RATE = 0.03


def fetch_market_data(tickers, lookback="2y"):
    import yfinance as yf

    raw = yf.download(tickers, period=lookback, auto_adjust=True, progress=False)
    data = raw["Close"] if "Close" in raw else raw
    if isinstance(data, pd.Series):
        data = data.to_frame(tickers[0])
    data = data[tickers].dropna(how="any")

    if len(data) < 60:
        raise RuntimeError(
            f"Only {len(data)} overlapping trading days for {tickers}; "
            "need at least 60 for a stable vol/correlation estimate. "
            "Try a longer --lookback or check the tickers are valid."
        )

    log_returns = np.log(data / data.shift(1)).dropna()
    spots = data.iloc[-1].to_dict()
    ann_vol = (log_returns.std() * np.sqrt(TRADING_DAYS)).to_dict()
    corr = log_returns.corr().to_numpy()
    return spots, ann_vol, corr, data.index[-1]


def nearest_positive_definite(corr, min_eig=1e-6):
    corr = (corr + corr.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(corr)
    if eigvals.min() > min_eig:
        return corr
    clipped = np.clip(eigvals, min_eig, None)
    rebuilt = eigvecs @ np.diag(clipped) @ eigvecs.T
    d = np.sqrt(np.diag(rebuilt))
    rebuilt = rebuilt / np.outer(d, d)
    np.fill_diagonal(rebuilt, 1.0)
    return rebuilt


def fetch_risk_free_rate(default=DEFAULT_RATE):
    try:
        import yfinance as yf

        irx = yf.Ticker("^IRX").history(period="5d")["Close"]
        if irx.empty:
            print(f"  [warn] ^IRX returned no data, falling back to {default:.2%}")
            return default
        return float(irx.iloc[-1]) / 100.0
    except Exception as exc:
        print(
            f"  [warn] risk-free rate fetch failed ({exc}), falling back to {default:.2%}"
        )
        return default


def build_engine(tickers, spots, vols, corr, rate, atm_moneyness=1.05, maturity=2.0):
    eq_params = []
    for t in tickers:
        p = ax.EquityParams()
        p.spot, p.vol = spots[t], vols[t]
        eq_params.append(p)

    curve = ax.DiscountCurve(rate)
    gen = ax.ScenarioGenerator(eq_params, corr.tolist(), curve)
    grid = ax.TimeGrid(3.0, 36)
    scenarios = gen.simulate(grid, 25000, 2026)

    engine = ax.ExposureEngine(scenarios, grid, [vols[t] for t in tickers], curve.rate)
    for i, t in enumerate(tickers):
        engine.add_european_option(
            ax.EuropeanOption(
                i, ax.OptionType.Call, spots[t] * atm_moneyness, maturity, 1.0
            )
        )
    return engine, scenarios, curve


def main():
    parser = argparse.ArgumentParser(
        description="Drive AADXVA with live yfinance market data"
    )
    parser.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT", "GOOGL"])
    parser.add_argument(
        "--lookback", default="2y", help="yfinance period, e.g. 1y, 2y, 5y"
    )
    parser.add_argument("--counterparty-hazard", type=float, default=0.025)
    parser.add_argument("--own-hazard", type=float, default=0.012)
    args = parser.parse_args()

    print(f"Fetching {args.lookback} of history for {args.tickers} ...")
    try:
        spots, vols, raw_corr, as_of = fetch_market_data(args.tickers, args.lookback)
    except Exception as exc:
        print(f"Market data fetch failed: {exc}", file=sys.stderr)
        sys.exit(1)

    corr = nearest_positive_definite(raw_corr)
    rate = fetch_risk_free_rate()

    print(f"\nAs of {as_of.date()}:")
    for t in args.tickers:
        print(f"  {t}: spot={spots[t]:.2f}   annualized vol={vols[t] * 100:.1f}%")
    print(f"  risk-free rate (13w T-bill, ^IRX): {rate * 100:.2f}%")
    print("\n  correlation matrix (regularized to be positive-definite):")
    print(
        pd.DataFrame(corr, index=args.tickers, columns=args.tickers)
        .round(3)
        .to_string()
    )

    engine, scenarios, curve = build_engine(args.tickers, spots, vols, corr, rate)

    csa = ax.CsaParams()
    csa.collateralised = True
    csa.threshold = 3.0
    csa.margin_period_of_risk_nodes = 2
    profiles_csa = engine.compute_profiles(csa)
    profiles_uncoll = engine.compute_profiles(ax.CsaParams())

    print("\nExposure profile (discounted EPE under CSA):")
    for i in range(0, len(profiles_csa.discounted_epe_csa), 6):
        print(
            f"  node {i:2d}: EPE = {profiles_csa.discounted_epe_csa[i]:.4f}   "
            f"PFE95 = {profiles_csa.pfe[i]:.4f}"
        )

    cpty_curve = ax.SurvivalCurve(args.counterparty_hazard)
    own_curve = ax.SurvivalCurve(args.own_hazard)
    grid = ax.TimeGrid(3.0, 36)
    calc = ax.XvaCalculator(
        grid, cpty_curve, own_curve, ax.CreditParams(), ax.FundingParams()
    )
    result = calc.compute(profiles_uncoll, profiles_csa, profiles_csa.im_proxy)

    print(
        f"\nCVA={result.cva:.5f}  DVA={result.dva:.5f}  FVA={result.fva:.5f}  "
        f"MVA={result.mva:.5f}  Total={result.total_xva:.5f}"
    )


if __name__ == "__main__":
    main()
