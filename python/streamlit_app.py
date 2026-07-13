"""
AADXVA Streamlit dashboard.

An interactive, browser-based alternative to the terminal output of
aadxva_demo and python/demo.py. All the actual computation happens through
dashboard_core.run_engine(), which calls the same pybind11 bindings as the
other Python entry points; this file is presentation only.

Run with:
    streamlit run python/streamlit_app.py
"""

import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))
from dashboard_core import (
    HARDCODED_TICKERS,
    run_with_hardcoded_data,
    run_with_live_data,
)

st.set_page_config(page_title="AADXVA Dashboard", layout="wide")

st.title("AADXVA")
st.caption(
    "Adjoint automatic differentiation XVA engine for equity derivatives. "
    "This dashboard drives the C++ engine through its Python bindings; "
    "every number here is computed by the same core as the terminal demo."
)

with st.sidebar:
    st.header("Configuration")

    data_source = st.radio(
        "Market data source", ["Hardcoded demo values", "Live (yfinance)"]
    )

    if data_source == "Live (yfinance)":
        tickers_input = st.text_input("Tickers (comma separated)", "AAPL, MSFT, GOOGL")
        tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
        lookback = st.selectbox("Lookback window", ["6mo", "1y", "2y", "5y"], index=2)
    else:
        tickers = HARDCODED_TICKERS
        st.caption("Same five-asset dataset used by aadxva_demo and python/demo.py.")

    st.divider()
    counterparty_hazard = st.slider(
        "Counterparty hazard rate", 0.0, 0.10, 0.025, 0.001, format="%.3f"
    )
    own_hazard = st.slider("Own hazard rate", 0.0, 0.10, 0.012, 0.001, format="%.3f")

    st.divider()
    horizon = st.slider("Simulation horizon (years)", 1.0, 5.0, 3.0, 0.5)
    steps = st.slider("Time grid nodes", 12, 48, 24, 2)
    paths = st.select_slider(
        "Exposure Monte Carlo paths", options=[2000, 5000, 10000, 25000], value=10000
    )
    sens_paths = st.select_slider(
        "Sensitivity Monte Carlo paths", options=[1000, 3000, 6000, 12000], value=3000
    )

    st.divider()
    run_clicked = st.button("Run engine", type="primary", use_container_width=True)

if "result" not in st.session_state:
    st.session_state["result"] = None

if run_clicked:
    with st.spinner("Running scenario generation, exposure, XVA, and sensitivities..."):
        try:
            if data_source == "Live (yfinance)":
                if len(tickers) < 2:
                    st.error(
                        "Enter at least two tickers for a correlation matrix to make sense."
                    )
                    st.stop()
                result = run_with_live_data(
                    tickers,
                    lookback,
                    counterparty_hazard,
                    own_hazard,
                    horizon=horizon,
                    steps=int(steps),
                    paths=int(paths),
                    sens_paths=int(sens_paths),
                    sens_steps=min(int(steps), 24),
                )
            else:
                result = run_with_hardcoded_data(
                    counterparty_hazard,
                    own_hazard,
                    horizon=horizon,
                    steps=int(steps),
                    paths=int(paths),
                    sens_paths=int(sens_paths),
                    sens_steps=min(int(steps), 24),
                )
            st.session_state["result"] = result
        except Exception as exc:
            st.error(f"Run failed: {exc}")
            st.stop()

result = st.session_state["result"]

if result is None:
    st.info("Configure the run in the sidebar, then click **Run engine**.")
    st.stop()

if result.get("data_source") == "live":
    st.success(f"Live data as of {result['as_of'].date()}")

tab_market, tab_exposure, tab_xva, tab_sens, tab_mva = st.tabs(
    ["Market data", "Exposure profiles", "XVA summary", "Adjoint sensitivities", "MVA"]
)

with tab_market:
    st.subheader("Spot and volatility")
    market_df = pd.DataFrame(
        {
            "Spot": [result["spots"][t] for t in result["tickers"]],
            "Annualized vol": [result["vols"][t] for t in result["tickers"]],
            "Strike (illustrative call)": [
                result["strikes"][t] for t in result["tickers"]
            ],
        },
        index=result["tickers"],
    )
    st.dataframe(
        market_df.style.format(
            {
                "Spot": "{:.2f}",
                "Annualized vol": "{:.1%}",
                "Strike (illustrative call)": "{:.2f}",
            }
        ),
        use_container_width=True,
    )
    st.metric("Flat discount rate", f"{result['rate']:.2%}")

    st.subheader("Correlation matrix")
    corr_df = pd.DataFrame(
        result["corr"], index=result["tickers"], columns=result["tickers"]
    )
    fig_corr = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig_corr.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_corr, use_container_width=True)

with tab_exposure:
    st.subheader("Discounted expected exposure and 95% PFE")
    times = result["grid_times"]
    csa = result["profiles_csa"]
    uncoll = result["profiles_uncoll"]

    fig_exp = go.Figure()
    fig_exp.add_trace(
        go.Scatter(
            x=times,
            y=uncoll.discounted_epe,
            name="EPE, uncollateralised",
            line=dict(dash="dot"),
        )
    )
    fig_exp.add_trace(
        go.Scatter(x=times, y=csa.discounted_epe_csa, name="EPE, under CSA")
    )
    fig_exp.add_trace(
        go.Scatter(x=times, y=csa.pfe, name="PFE (95%)", line=dict(color="firebrick"))
    )
    fig_exp.update_layout(
        xaxis_title="Time (years)",
        yaxis_title="Exposure",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig_exp, use_container_width=True)
    st.caption(
        "Collateralisation under the CSA caps expected exposure at the threshold; "
        "PFE is the 95th percentile of exposure, uncapped by the CSA in this view."
    )

with tab_xva:
    st.subheader("Valuation adjustments")
    xva = result["xva"]
    cols = st.columns(5)
    cols[0].metric("CVA", f"{xva.cva:.5f}")
    cols[1].metric("DVA", f"{xva.dva:.5f}")
    cols[2].metric(
        "FVA", f"{xva.fva:.5f}", help=f"FCA {xva.fca:.5f} minus FBA {xva.fba:.5f}"
    )
    cols[3].metric("MVA", f"{xva.mva:.5f}")
    cols[4].metric("Total XVA", f"{xva.total_xva:.5f}")

    xva_df = pd.DataFrame(
        {
            "Component": ["CVA", "DVA", "FCA", "FBA", "FVA", "MVA", "Total XVA"],
            "Value": [
                xva.cva,
                xva.dva,
                xva.fca,
                xva.fba,
                xva.fva,
                xva.mva,
                xva.total_xva,
            ],
        }
    )
    fig_xva = px.bar(xva_df, x="Component", y="Value", text_auto=".4f")
    fig_xva.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_xva, use_container_width=True)

with tab_sens:
    st.subheader("Adjoint sensitivities vs bump-and-revalue")
    aad = result["aad_result"]
    bump = result["bump_result"]

    st.metric(
        "Wall time, adjoint sweep vs bump-and-revalue",
        f"{aad.adjoint_seconds:.4f}s vs {bump.bump_seconds:.4f}s",
        help=(
            "One forward pass plus one backward pass, vs 2N+1 full revaluations for N "
            "risk factors. The gap widens as the netting set grows; at this small a "
            "number of underlyings the two can be close, or bump-and-revalue can even "
            "be faster in wall-clock terms."
        ),
    )

    sens_df = pd.DataFrame(
        {
            "dCVA/dSpot (adjoint)": aad.delta_by_spot,
            "dCVA/dSpot (bump)": bump.delta_by_spot,
            "dCVA/dVol (adjoint)": aad.vega_by_vol,
            "dCVA/dVol (bump)": bump.vega_by_vol,
        },
        index=result["tickers"],
    )
    st.dataframe(sens_df.style.format("{:.6f}"), use_container_width=True)

    max_delta_diff = max(
        abs(a - b) for a, b in zip(aad.delta_by_spot, bump.delta_by_spot)
    )
    max_vega_diff = max(abs(a - b) for a, b in zip(aad.vega_by_vol, bump.vega_by_vol))
    st.caption(
        f"Largest adjoint vs bump-and-revalue disagreement across all underlyings: "
        f"{max_delta_diff:.2e} (delta), {max_vega_diff:.2e} (vega). "
        f"CVA from the two methods: {aad.cva:.6f} (adjoint) vs {bump.cva:.6f} (bump)."
    )

    fig_sens = go.Figure()
    fig_sens.add_trace(go.Bar(name="Adjoint", x=result["tickers"], y=aad.delta_by_spot))
    fig_sens.add_trace(
        go.Bar(name="Bump-and-revalue", x=result["tickers"], y=bump.delta_by_spot)
    )
    fig_sens.update_layout(
        barmode="group",
        yaxis_title="dCVA/dSpot",
        height=350,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_sens, use_container_width=True)

with tab_mva:
    st.subheader("Forward SIMM-proxy initial margin, by AAD")
    mva_result = result["mva_result"]
    st.metric(
        "MVA",
        f"{mva_result.mva:.5f}",
        help=f"Computed in {mva_result.aad_seconds:.4f}s",
    )

    im_times = result["grid_times"][: len(mva_result.forward_im_profile)]
    fig_im = go.Figure()
    fig_im.add_trace(
        go.Scatter(
            x=im_times,
            y=mva_result.forward_im_profile,
            fill="tozeroy",
            name="Forward IM",
        )
    )
    fig_im.update_layout(
        xaxis_title="Time (years)",
        yaxis_title="SIMM-proxy initial margin",
        height=400,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_im, use_container_width=True)
    st.caption(
        "Every node on this profile comes from one adjoint sweep of the net risk "
        "sensitivities, not from an inner repricing loop. SimmDeltaProxy is a "
        "risk-weighted quadratic form in the structure of ISDA SIMM's delta margin, "
        "not a calibrated SIMM implementation."
    )

st.divider()
st.caption(
    "See README.md for the project overview, docs/METHODOLOGY.md for full model "
    "derivations, and docs/VALIDATION.md for the C++ test suite results this "
    "dashboard's numbers are cross-checked against."
)
