# AADXVA

**Adjoint automatic differentiation XVA engine for equity derivatives, in C++20.**

AADXVA is a Monte Carlo counterparty risk engine for an equity derivatives
netting set. It simulates equities under a Hull-White short rate, builds
exposure profiles under a CSA, and computes CVA, DVA, FVA and MVA. A
hand-written reverse-mode AAD tape produces CVA sensitivities and forward
SIMM-style margin without bumping each risk factor.

[![CI](https://github.com/QuantSingularity/AADXVA/actions/workflows/cicd.yml/badge.svg)](https://github.com/QuantSingularity/AADXVA/actions/workflows/cicd.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

| Capability     | Details                                                             |
| -------------- | ------------------------------------------------------------------- |
| Products       | European options, forwards, autocallable note                       |
| Model          | GBM with dividends, Hull-White rates, exact simulation and pricing  |
| Exposure       | Netting, CSA threshold and margin period of risk, EE, ENE, PFE      |
| Adjustments    | Bilateral CVA and DVA, FCA, FBA, FVA, MVA                           |
| Sensitivities  | CVA delta and vega for the whole netting set, one sweep per path    |
| Initial margin | Regression margin, and forward SIMM-style delta and vega margin     |
| Wrong-way risk | CIR hazard rate correlated with an equity driver                    |
| Interfaces     | C++ headers, demo application, Python bindings, Streamlit dashboard |
| Dependencies   | None for the C++ core                                               |

## Contents

- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Python and Dashboard](#python-and-dashboard)
- [Valuation Adjustments](#valuation-adjustments)
- [Conventions](#conventions)
- [Why AAD](#why-aad)
- [Validation](#validation)
- [Project Structure](#project-structure)
- [Modelling Assumptions](#modelling-assumptions)
- [License](#license)

---

## Architecture

```mermaid
flowchart LR
    market(["Market inputs<br/>spots, vols, correlation,<br/>rates, hazards"])
    trades(["Netting set<br/>options, forwards,<br/>autocallable"])
    gen["Scenario generator<br/>GBM, Hull-White"]
    exposure["Exposure engine<br/>netting, CSA"]
    sens["AAD sensitivities<br/>CVA delta, vega"]
    mva["MVA by AAD<br/>SIMM proxy"]
    xva["XVA calculator<br/>CVA, DVA, FVA, MVA"]
    wwr["Wrong-way risk<br/>CIR hazard"]
    tape[["AAD tape"]]

    market --> gen
    gen --> exposure & sens & mva
    trades --> exposure & sens & mva
    exposure --> xva & wwr
    tape -.-> sens & mva

    classDef core fill:#1f6feb,stroke:#58a6ff,color:#fff
    class market,trades,tape core
```

All three engines read the same kind of scenarios and the same trade list.

| Path             | Autocallable valuation                      |
| ---------------- | ------------------------------------------- |
| Exposure and XVA | Regression on the simulated paths           |
| Sensitivities    | Quadrature surface, smoothed barriers       |
| MVA by AAD       | Quadrature surface, barriers as on the path |

---

## Quick Start

Requires CMake 3.16+ (3.20+ for `ctest --test-dir`) and a C++20 compiler
(GCC 13 and Clang 18 tested).

```bash
git clone https://github.com/QuantSingularity/AADXVA.git
cd AADXVA
bash scripts/build.sh      # configure and compile
bash scripts/test.sh       # run the six test binaries
bash scripts/run_demo.sh   # print the end-to-end report
```

Or call CMake directly:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/aadxva_demo
```

---

## Python and Dashboard

Activate a virtual environment first, because the helper scripts install missing
packages with `pip`.

```bash
pip install -r python/requirements.txt
bash scripts/build.sh --python     # build the extension into python/
bash scripts/run_python_demo.sh    # fixed market data, no network needed
bash scripts/run_dashboard.sh      # Streamlit dashboard
bash scripts/run_live_demo.sh --tickers AAPL MSFT NVDA --lookback 1y
python3 python/validation/cross_validate.py   # compare with QuantLib
```

The dashboard has tabs for market data, exposure, XVA, sensitivities and MVA.
The live demo estimates spot, volatility and correlation from Yahoo Finance,
takes a rate proxy from T-bill data, and regularises the correlation matrix.

| Argument                | Default           | Meaning                  |
| ----------------------- | ----------------- | ------------------------ |
| `--tickers`             | `AAPL MSFT GOOGL` | Equities in the book     |
| `--lookback`            | `2y`              | Price history window     |
| `--counterparty-hazard` | `0.025`           | Flat counterparty hazard |
| `--own-hazard`          | `0.012`           | Flat own hazard          |

---

## Valuation Adjustments

CVA and DVA use collateralised exposure, which is what is at risk on default.
FCA and FBA use uncollateralised exposure.

| Quantity | Formula                                           |
| -------- | ------------------------------------------------- |
| CVA      | `LGD_cpty * integral of EPE_coll S_own dPD_cpty`  |
| DVA      | `LGD_own * integral of ENE_coll S_cpty dPD_own`   |
| FCA      | `s_fund * integral of EPE_uncoll S_cpty S_own dt` |
| FBA      | `s_fund * integral of ENE_uncoll S_cpty S_own dt` |
| FVA      | `FCA - FBA`                                       |
| MVA      | `s_mva * integral of IM S_cpty S_own dt`          |
| Total    | `CVA - DVA + FVA + MVA`                           |

Exposures are discounted expected values, `ENE` is taken as a positive amount,
`PD` is default probability and `S` is survival probability. See
[Methodology](docs/METHODOLOGY.md) for the model.

---

## Conventions

- Correlation is `N x N` for equities only, or `(N+1) x (N+1)` with the rate
  factor first.
- Monte Carlo paths are antithetic in pairs, so use an even path count.
- Trades pay at maturity and carry no value afterwards.

---

## Why AAD

Bump-and-revalue reprices every path twice per input. The adjoint method records
one tape per path and gets every first-order sensitivity from one sweep, so
memory does not grow with the path count.

In the demo, with five underlyings, delta and vega took about 0.35 s by AAD and
2.8 s by bumping, single threaded. The ratio depends on the machine and widens
with more inputs.

---

## Validation

| Check                | Coverage                                          |
| -------------------- | ------------------------------------------------- |
| `test_aad`           | Tape against closed forms                         |
| `test_sensitivities` | Adjoint against bumping, with and without CSA     |
| `test_mva`           | Net delta and vega against bumping                |
| `test_integration`   | Netting, CSA, XVA and wrong-way risk end to end   |
| `test_regressions`   | Previously fixed defects and input validation     |
| `test_accuracy`      | Closed forms, convergence, quadrature             |
| `cross_validate.py`  | Bond, option and exposure values against QuantLib |

Results are in [Validation](docs/VALIDATION.md). CI builds with GCC and Clang,
runs the tests under sanitizers and checks the Python layer. See
[CI](.github/readme/README.md).

---

## Project Structure

| Path                       | Contents                                     |
| -------------------------- | -------------------------------------------- |
| `include/aadxva/aad/`      | Tape and differentiable `Number` type        |
| `include/aadxva/market/`   | Discount and survival curves                 |
| `include/aadxva/math/`     | Cholesky factorisation and linear solver     |
| `include/aadxva/products/` | Trade description and pricers                |
| `include/aadxva/sim/`      | Time grid, Hull-White, scenario generator    |
| `include/aadxva/xva/`      | Exposure, XVA, sensitivity, MVA, WWR engines |
| `apps/`                    | Demo application                             |
| `tests/`                   | Six test binaries                            |
| `python/`                  | Bindings, demos, validation and dashboard    |
| `scripts/`                 | Build, test and run helpers                  |
| `docs/`                    | Methodology and validation notes             |

---

## Modelling Assumptions

| Area            | Assumption                                                                           |
| --------------- | ------------------------------------------------------------------------------------ |
| Market          | Constant volatilities with no smile, and Hull-White fitted to a flat curve           |
| Autocallable    | The adjoint engines value it at a flat rate, ignoring rate volatility                |
| Sensitivities   | Autocall barriers are smoothed, adding a small bias. No rate or credit sensitivities |
| Margin          | SIMM-style weights are user inputs. This is not a calibrated or licensed ISDA SIMM   |
| Default         | Bilateral CVA and DVA assume independent default times                               |
| Exposure values | Autocallable values between observations are regression estimates                    |

---

## License

MIT. See [LICENSE](LICENSE).
