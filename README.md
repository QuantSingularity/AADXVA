# AADXVA

**Adjoint automatic differentiation XVA engine for equity derivatives, in C++20.**

AADXVA is a Monte Carlo counterparty risk engine for an equity derivatives
netting set. It simulates equity paths under a stochastic short rate, builds
exposure profiles under a CSA, and computes CVA, DVA, FVA and MVA. A
hand-written reverse-mode AAD tape produces CVA sensitivities and forward
SIMM-proxy margin without bumping each risk factor.

[![CI](https://github.com/QuantSingularity/AADXVA/actions/workflows/cicd.yml/badge.svg)](https://github.com/QuantSingularity/AADXVA/actions/workflows/cicd.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

| Capability     | Details                                                             |
| -------------- | ------------------------------------------------------------------- |
| Products       | European options, forwards, regression-priced autocallable          |
| Exposure       | Netting, CSA threshold and margin period of risk, EE, ENE, PFE      |
| Adjustments    | CVA, DVA, FCA, FBA, FVA, MVA                                        |
| Sensitivities  | CVA delta and vega for European options from one backward pass      |
| Initial margin | Forward SIMM-style delta proxy without nested simulation            |
| Wrong-way risk | CIR hazard rate correlated with the equity driver                   |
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
- [Known Limitations](#known-limitations)
- [License](#license)

---

## Architecture

```mermaid
flowchart LR
    market(["Market inputs<br/>spots, vols, correlation,<br/>rates, hazards"])
    gen["Scenario generator<br/>GBM, Hull-White"]
    products["Products<br/>options, forwards,<br/>autocallable"]
    exposure["Exposure engine<br/>netting, CSA"]
    xva["XVA calculator<br/>CVA, DVA, FVA, MVA"]
    wwr["Wrong-way risk<br/>CIR hazard"]
    mva["MVA by AAD<br/>SIMM proxy"]
    sens["AAD sensitivities<br/>own paths, flat rate"]
    tape[["AAD tape"]]

    market --> gen --> exposure --> xva
    products --> exposure
    exposure --> wwr
    gen --> wwr
    gen --> mva
    market --> sens
    tape -.-> mva
    tape -.-> sens

    classDef core fill:#1f6feb,stroke:#58a6ff,color:#fff
    class market,tape core
```

The library has three calculation paths:

| Path             | Flow                                                              |
| ---------------- | ----------------------------------------------------------------- |
| Exposure and XVA | Scenarios and trades feed the exposure engine, then XVA and WWR   |
| MVA by AAD       | Reuses the scenarios, with one backward pass per path and node    |
| CVA sensitivity  | Self-contained: own paths, flat rate, uncollateralised, fixed LGD |

The two AAD engines take their own European option specifications. They do not
read the netting set held by the exposure engine.

---

## Quick Start

Requires CMake 3.16+ (3.20+ for `ctest --test-dir`) and a C++20 compiler
(GCC 13 tested).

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

Activate a virtual environment first, because the helper scripts install
missing packages with `pip`.

```bash
pip install -r python/requirements.txt
bash scripts/build.sh --python     # build the extension into python/
bash scripts/run_python_demo.sh    # fixed market data, no network needed
bash scripts/run_dashboard.sh      # Streamlit dashboard
bash scripts/run_live_demo.sh --tickers AAPL MSFT NVDA --lookback 1y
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

| Quantity | Formula                                              |
| -------- | ---------------------------------------------------- |
| CVA      | `LGD_cpty * integral of EPE_coll(t) dPD_cpty(t)`     |
| DVA      | `LGD_own * integral of ENE_coll(t) dPD_own(t)`       |
| FCA      | `s_fund * integral of EPE_uncoll(t) S_cpty S_own dt` |
| FBA      | `s_fund * integral of ENE_uncoll(t) S_cpty S_own dt` |
| FVA      | `FCA - FBA`                                          |
| MVA      | `s_mva * integral of IM(t) S_cpty S_own dt`          |
| Total    | `CVA - DVA + FVA + MVA`                              |

Exposures are discounted expected values, `ENE` is taken as a positive amount,
`PD` is default probability and `S` is survival probability. The XVA calculator
in the demo uses a variance-based IM proxy; the AAD engine computes a separate
SIMM-style MVA. See [Methodology](docs/METHODOLOGY.md) for derivations.

---

## Conventions

- Correlation is `N x N` for equities only, or `(N+1) x (N+1)` with the rate
  factor first.
- Monte Carlo paths are antithetic in pairs, so use an even path count.
- Trades pay at maturity and carry no value afterwards.

---

## Why AAD

Bump-and-revalue needs a repricing for every bumped input. An adjoint sweep
returns all first-order sensitivities for a small multiple of one valuation.

| Approach            | Cost for N inputs              |
| ------------------- | ------------------------------ |
| Bump-and-revalue    | `2N + 1` valuations            |
| Adjoint (AAD) sweep | One forward, one backward pass |

At this size the gain is modest: about 1.1x with 3 underlyings and 1.6x with 5
in a single-threaded run. Timings depend on the machine. The tape holds every
operation in memory, so its size grows with paths, steps and trades.

---

## Validation

| Test binary          | Checks                                          |
| -------------------- | ----------------------------------------------- |
| `test_aad`           | Tape against closed forms                       |
| `test_sensitivities` | Adjoint CVA delta and vega against bumping      |
| `test_mva`           | AAD deltas against nested bumping               |
| `test_integration`   | Netting, CSA, XVA and wrong-way risk end to end |
| `test_regressions`   | Previously fixed defects and input validation   |
| `test_accuracy`      | Martingale, convergence, autocallable reference |

Figures and tolerances are in [Validation](docs/VALIDATION.md). CI builds with
GCC and Clang, runs the tests under sanitizers and smoke-tests the Python
layer. See [CI](.github/readme/README.md).

---

## Project Structure

| Path                       | Contents                                     |
| -------------------------- | -------------------------------------------- |
| `include/aadxva/aad/`      | Tape and differentiable `Number` type        |
| `include/aadxva/market/`   | Discount and survival curves                 |
| `include/aadxva/math/`     | Cholesky factorisation and linear solver     |
| `include/aadxva/products/` | Options, forwards, autocallable              |
| `include/aadxva/sim/`      | Time grid and scenario generator             |
| `include/aadxva/xva/`      | Exposure, XVA, sensitivity, MVA, WWR engines |
| `apps/`                    | Demo application                             |
| `tests/`                   | Six test binaries                            |
| `python/`                  | Bindings, demos and dashboard                |
| `scripts/`                 | Build, test and run helpers                  |
| `docs/`                    | Methodology and validation notes             |

---

## License

MIT. See [LICENSE](LICENSE).
