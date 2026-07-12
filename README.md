# AADXVA

**An adjoint automatic differentiation XVA engine for equity derivatives, in C++20.**

AADXVA is a Monte Carlo counterparty risk and valuation adjustment engine for
an equity derivatives netting set. It simulates correlated equity paths under
a stochastic short rate, prices vanilla options, forwards, and a
Longstaff-Schwartz autocallable, builds exposure profiles under a CSA, and
computes CVA, DVA, FVA, and MVA. Its distinguishing feature is a reverse-mode
adjoint AD (AAD) core: full CVA sensitivity vectors and forward SIMM-proxy
margin sensitivities are obtained from a single backward pass, rather than
from bumping each risk factor and repricing the whole portfolio.

This project is written to demonstrate the specific skill set behind an
equity derivatives XVA desk: a C++ pricing and exposure engine, Python
bindings for calibration and reporting, netting and collateral mechanics, and
the sensitivity infrastructure a real XVA desk needs to hedge and to feed
downstream capital and margin models.

## At a glance

| Property              | Value                                                                   |
| --------------------- | ----------------------------------------------------------------------- |
| Language              | C++20, header-only core, single compiled demo and four test binaries    |
| Build system          | CMake 3.16+                                                             |
| Optional bindings     | Python, via pybind11                                                    |
| License               | MIT                                                                     |
| Test binaries         | 4, run through `ctest`                                                  |
| Approximate size      | around 2,200 lines across `include/`, `apps/`, and `tests/`             |
| External dependencies | none for the core library, pybind11 only for the optional Python module |

## Why AAD, specifically

Every XVA desk eventually hits the same wall: exposure and valuation
adjustments are cheap to estimate once, but the risk sensitivities that
matter for hedging and for margin (SIMM-based initial margin, funding costs
under stress) require re-pricing the whole book under a bump to every single
risk factor. For a netting set with `N` risk factors, bump-and-revalue costs
`2N + 1` full valuations. Adjoint differentiation costs one forward pass plus
one backward pass, regardless of `N`. The gap widens linearly with book size,
and initial margin models in particular need this sensitivity vector at every
future date along every scenario, which is exactly where naive approaches
resort to nested simulation (a simulation inside a simulation) because the
inner repricing is otherwise too expensive to run at scale.

This project implements that adjoint core from scratch (a hand-written
reverse-mode tape, not an external AD library), applies it to CVA sensitivity
computation, and then applies it a second time to remove the inner loop from
forward initial margin estimation entirely. Both applications are validated
against brute-force alternatives in the test suite.

| Approach            | Cost for N risk factors             | Scales with N        |
| ------------------- | ----------------------------------- | -------------------- |
| Bump-and-revalue    | 2N + 1 full valuations              | Yes, linearly        |
| Adjoint (AAD) sweep | 1 forward pass plus 1 backward pass | No, roughly constant |

## What is in the box

| Module                 | Location                                                       | What it does                                                                                                                                                                |
| ---------------------- | -------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| AAD core               | `include/aadxva/aad/`                                          | Hand-rolled reverse-mode tape and an active `Number` type with operator overloads for `+ - * /`, `exp log sqrt pow`, `max min`, and `normalCdf`.                            |
| Scenario generation    | `include/aadxva/sim/`                                          | Correlated multi-asset equity GBM paths with a one-factor Hull-White short rate, Cholesky-factorised correlation.                                                           |
| Products               | `include/aadxva/products/`                                     | Analytic European options and forwards (templated on scalar type so the same code prices under `double` or under AAD `Number`), and a Longstaff-Schwartz autocallable note. |
| Netting and collateral | `include/aadxva/xva/ExposureEngine.hpp`                        | Netting set aggregation, CSA variation margin with threshold and margin period of risk, EE/ENE/PFE profiles.                                                                |
| XVA suite              | `include/aadxva/xva/XvaCalculator.hpp`                         | CVA, DVA, FCA/FBA (FVA), and MVA, integrated against survival curves and funding spreads.                                                                                   |
| Adjoint sensitivities  | `include/aadxva/xva/AadXvaSensitivityEngine.hpp`               | Full CVA delta and vega vector across every underlying from a single backward pass, cross-validated against bump-and-revalue.                                               |
| MVA by AAD             | `include/aadxva/xva/MvaByAadEngine.hpp`, `SimmDeltaProxy.hpp`  | Forward SIMM-proxy initial margin without nested simulation: net risk sensitivities at every node come from one adjoint sweep instead of an inner repricing loop.           |
| Wrong-way risk         | `include/aadxva/xva/WrongWayRiskEngine.hpp`                    | A CIR stochastic hazard rate correlated with the equity driver, quantifying the CVA add-on from correlated default risk.                                                    |
| Demo application       | `apps/main.cpp`                                                | End-to-end report across every module above.                                                                                                                                |
| Python bindings        | `python/bindings.cpp`, `python/demo.py`, `python/live_demo.py` | pybind11 layer exposing the engine to a notebook workflow, plus a driver that estimates market inputs from live data instead of hardcoded values.                           |
| Tests                  | `tests/`                                                       | Four independent test binaries, described in `docs/VALIDATION.md`.                                                                                                          |

## The XVA quantities

`xva::XvaCalculator` integrates exposure profiles against survival curves and
funding spreads by trapezoidal quadrature on the simulation grid. CVA and DVA
use the collateralised exposure, since that is the exposure actually at risk
to default; FCA/FBA use the uncollateralised exposure, following the standard
argument that funding is required for the exposure the desk would otherwise
have to fund.

| Quantity | Exposure used                     | Formula                                                       |
| -------- | --------------------------------- | ------------------------------------------------------------- |
| CVA      | Collateralised, positive (EPE)    | `LGD_counterparty * integral of EPE(t) dQ_counterparty(t)`    |
| DVA      | Collateralised, negative (ENE)    | `LGD_own * integral of ENE(t) dQ_own(t)`                      |
| FCA      | Uncollateralised, positive        | `s_funding * integral of EPE_uncoll(t) Q_cpty(t) Q_own(t) dt` |
| FBA      | Uncollateralised, negative        | `s_funding * integral of ENE_uncoll(t) Q_cpty(t) Q_own(t) dt` |
| FVA      | FCA and FBA combined              | `FCA minus FBA`                                               |
| MVA      | Forward SIMM-proxy initial margin | `s_mva_funding * integral of IM(t) Q_cpty(t) Q_own(t) dt`     |

Full derivations, the scenario dynamics, the Longstaff-Schwartz autocallable
pricing, and the wrong-way-risk mechanism are written up in
`docs/METHODOLOGY.md`.

## Validation summary

Four independent test binaries run through `ctest`. Figures below are from an
actual recorded run (GCC 13.3, Release build, single-threaded); exact numbers
vary slightly by seed and compiler, but the pass/fail structure and orders of
magnitude should not. Full detail, including the reasoning behind each
tolerance, is in `docs/VALIDATION.md`.

| Test binary          | What it checks                                                                   | Representative result                                                 |
| -------------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `test_aad`           | Reverse-mode tape against closed-form derivatives and central finite differences | Gradients agree to machine precision, error as low as 0.00e+00        |
| `test_sensitivities` | Adjoint CVA delta and vega vs bump-and-revalue on identical paths                | Most sensitivities agree to 9 to 10 significant figures               |
| `test_mva`           | MVA-by-AAD net delta vs brute-force nested bump-and-revalue                      | Sampled points agree to 6 to 7 significant figures                    |
| `test_integration`   | Full netting set, CSA, XVA suite, and wrong-way risk, end to end                 | CVA, DVA, and MVA all finite, non-negative, and internally consistent |

The `test_sensitivities` binary also times both approaches. At only 3 to 5
underlyings the crossover between the two methods is modest; the point of the
architecture is that bump-and-revalue cost grows as `2N + 1` while the
adjoint sweep does not scale with `N` at all, so the advantage widens as the
netting set grows.

## Building

Requires CMake 3.16+ and a C++20 compiler (developed and tested against GCC 13).

| Requirement         | Minimum version    | Notes                                          |
| ------------------- | ------------------ | ---------------------------------------------- |
| CMake               | 3.16               | Configures the core library and tests          |
| C++ compiler        | C++20 support      | Developed and tested against GCC 13            |
| pybind11 (optional) | any recent release | Only needed for the Python bindings target     |
| Python (optional)   | 3.8+               | Only needed to run `demo.py` or `live_demo.py` |

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

This builds `aadxva_demo` (the report application) and four test binaries.
Run the full test suite:

```bash
ctest --output-on-failure
```

Run the demo:

```bash
./aadxva_demo
```

A convenience script does the same steps for you: `./scripts/build.sh` (pass
`--python` to also build the bindings described below).

### Python bindings (optional)

```bash
pip install pybind11
cd build
cmake .. -DAADXVA_BUILD_PYTHON=ON -Dpybind11_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())")
make aadxva_py -j$(nproc)
cp aadxva_py*.so ../python/
cd ../python && python3 demo.py
```

`demo.py` drives the engine with the same hand-picked market data as the C++
demo, so it is a good first check that the bindings built correctly.

### Live market data driver

`python/live_demo.py` builds on the same bindings but estimates every market
input from real data instead of hardcoded values: spot prices and
annualized volatility from Yahoo Finance closes, a correlation matrix from
historical log returns, and a risk-free rate proxy from 13-week T-bill data.
It also regularises the correlation matrix so it is guaranteed
positive-definite before it reaches the engine's Cholesky factor, since a
real, empirically estimated correlation matrix over a short window or a
small number of names is often only marginally positive-definite, or not
positive-definite at all once floating point noise is involved.

```bash
pip install yfinance pandas numpy --break-system-packages
python3 python/live_demo.py --tickers AAPL MSFT GOOGL NVDA AMZN --lookback 2y
```

| Argument                | Default           | Meaning                                                          |
| ----------------------- | ----------------- | ---------------------------------------------------------------- |
| `--tickers`             | `AAPL MSFT GOOGL` | Space-separated list of equity tickers to price a netting set on |
| `--lookback`            | `2y`              | yfinance history window used to estimate vol and correlation     |
| `--counterparty-hazard` | `0.025`           | Flat counterparty hazard rate used for the survival curve        |
| `--own-hazard`          | `0.012`           | Flat own hazard rate used for the survival curve                 |

Every ticker gets one illustrative slightly out-of-the-money call in the
default configuration. Swap in real trade specifications (strikes,
maturities, puts, forwards) in `build_engine()` for anything beyond a demo.

## Project structure

| Path                       | Contents                                                                             |
| -------------------------- | ------------------------------------------------------------------------------------ |
| `include/aadxva/aad/`      | The AAD tape and the differentiable `Number` type                                    |
| `include/aadxva/market/`   | Discount and survival curves                                                         |
| `include/aadxva/math/`     | Cholesky factorisation and a small dense linear solver                               |
| `include/aadxva/products/` | European options, forwards, and the autocallable pricer                              |
| `include/aadxva/sim/`      | The scenario generator and time grid                                                 |
| `include/aadxva/xva/`      | Exposure engine, XVA calculator, adjoint sensitivity and MVA engines, wrong-way risk |
| `apps/main.cpp`            | The end-to-end demo application                                                      |
| `tests/`                   | The four test binaries described above                                               |
| `python/`                  | pybind11 bindings, the hardcoded demo, and the live market data driver               |
| `docs/METHODOLOGY.md`      | Full derivation of every model and formula in the engine                             |
| `docs/VALIDATION.md`       | Full validation results and what the test suite does not cover                       |
| `scripts/build.sh`         | Convenience build script                                                             |

## Known limitations

| Area                       | Limitation                                                                                                                                       |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| SIMM proxy                 | `SimmDeltaProxy` is a risk-weighted quadratic form in the structure of ISDA SIMM's delta margin, explicitly not a calibrated SIMM implementation |
| Convergence study          | No study varying path count to confirm Monte Carlo standard error shrinks at the expected rate                                                   |
| External pricing reference | The Longstaff-Schwartz autocallable price is checked internally and by sanity bounds, not against an independent PDE or binomial reference       |
| Performance profiling      | Wall-clock comparisons are reported; no flamegraph or allocation profiling has been done                                                         |
| Continuous integration     | The CI workflow runs Python and Prettier formatting checks; it does not currently build or run the C++ test suite                                |

## License

MIT License. Copyright 2025 QuantSingularity Research Institute.
