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

## What is in the box

| Module                 | Location                                                      | What it does                                                                                                                                                                |
| ---------------------- | ------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| AAD core               | `include/aadxva/aad/`                                         | Hand-rolled reverse-mode tape and an active `Number` type with operator overloads for `+ - * /`, `exp log sqrt pow`, `max min`, and `normalCdf`.                            |
| Scenario generation    | `include/aadxva/sim/`                                         | Correlated multi-asset equity GBM paths with a one-factor Hull-White short rate, Cholesky-factorised correlation.                                                           |
| Products               | `include/aadxva/products/`                                    | Analytic European options and forwards (templated on scalar type so the same code prices under `double` or under AAD `Number`), and a Longstaff-Schwartz autocallable note. |
| Netting and collateral | `include/aadxva/xva/ExposureEngine.hpp`                       | Netting set aggregation, CSA variation margin with threshold and margin period of risk, EE/ENE/PFE profiles.                                                                |
| XVA suite              | `include/aadxva/xva/XvaCalculator.hpp`                        | CVA, DVA, FCA/FBA (FVA), and MVA, integrated against survival curves and funding spreads.                                                                                   |
| Adjoint sensitivities  | `include/aadxva/xva/AadXvaSensitivityEngine.hpp`              | Full CVA delta and vega vector across every underlying from a single backward pass, cross-validated against bump-and-revalue.                                               |
| MVA by AAD             | `include/aadxva/xva/MvaByAadEngine.hpp`, `SimmDeltaProxy.hpp` | Forward SIMM-proxy initial margin without nested simulation: net risk sensitivities at every node come from one adjoint sweep instead of an inner repricing loop.           |
| Wrong-way risk         | `include/aadxva/xva/WrongWayRiskEngine.hpp`                   | A CIR stochastic hazard rate correlated with the equity driver, quantifying the CVA add-on from correlated default risk.                                                    |
| Demo application       | `apps/main.cpp`                                               | End-to-end report across every module above.                                                                                                                                |
| Python bindings        | `python/bindings.cpp`, `python/demo.py`                       | pybind11 layer exposing the engine to a notebook workflow.                                                                                                                  |
| Tests                  | `tests/`                                                      | Four independent test binaries, described in `docs/VALIDATION.md`.                                                                                                          |

## Building

Requires CMake 3.16+ and a C++20 compiler (developed and tested against GCC 13).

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

### Python bindings (optional)

```bash
pip install pybind11
cd build
cmake .. -DAADXVA_BUILD_PYTHON=ON -Dpybind11_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())")
make aadxva_py -j$(nproc)
cp aadxva_py*.so ../python/
cd ../python && python3 demo.py
```
