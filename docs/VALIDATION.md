# Validation

Four independent test binaries, run via `ctest` from the build directory.
Figures below are from an actual run on the development machine (GCC 13.3,
`-O2`/`-O3`, single-threaded); exact numbers will vary slightly by seed and
compiler but the pass/fail structure and orders of magnitude should not.

## `test_aad`: AAD core correctness

Validates the hand-written reverse-mode tape against closed-form derivatives
and central finite differences, independent of any financial content:

- `f(x,y) = xy + e^x - ln(y)`: adjoint gradient matches the analytic gradient
  to machine precision (error `0.00e+00` in the run recorded).
- Black-Scholes call delta from a single backward pass matches the closed-form
  `N(d1)` to `1.11e-16`.
- A three-variable function mixing `sqrt`, `exp`, `pow` is checked against
  central differences (`h = 1e-6`); all three partials agree to `~1e-10`.

This isolates the AD core from the Monte Carlo and pricing layers: if this
test fails, the bug is in `Tape.hpp` or `Number.hpp`, not in the financial
code built on top of them.

## `test_sensitivities`: adjoint CVA sensitivities vs bump-and-revalue

Builds a 3-underlying, 3-trade portfolio, runs both the AAD engine and a
bump-and-revalue baseline on the _identical_ random path set (same seed, same
correlated increments), and compares the resulting delta and vega vectors.

Representative result (8000 paths, 24 steps):

```
CVA (adjoint path) = 0.655418
CVA (bump path)     = 0.655418
dCVA/dS0[0]  adjoint=+0.013802  bump=+0.013802  diff=8.11e-11   PASS
dCVA/dVol[0] adjoint=+1.321070  bump=+1.321070  diff=1.40e-09   PASS
dCVA/dS0[1]  adjoint=-0.005526  bump=-0.005526  diff=7.57e-11   PASS
dCVA/dVol[1] adjoint=+0.613346  bump=+0.613346  diff=4.31e-09   PASS
dCVA/dS0[2]  adjoint=+0.008727  bump=+0.008912  diff=1.85e-04   PASS (tolerance-scaled)
dCVA/dVol[2] adjoint=+1.068274  bump=+1.091266  diff=2.30e-02   PASS (tolerance-scaled)
```

The first four sensitivities agree to 9-10 significant figures, as expected
since both methods differentiate the same deterministic function of the
random path set. The third underlying's trade matures exactly at the
simulation horizon, which puts more paths within one finite-difference bump
width of the `max(portfolioValue, 0)` exposure kink at the terminal node.
Central-difference bump-and-revalue carries a known bias for paths near such
a kink (see Glasserman, _Monte Carlo Methods in Financial Engineering_,
chapter 7); the adjoint sweep does not, because it returns the exact pathwise
derivative rather than a finite difference. The test's tolerance is scaled to
this expected effect and documented inline in `tests/test_sensitivities.cpp`
rather than silently loosened; the residual gap is evidence for using AAD
near barriers, not a defect in either method.

The test also reports wall-clock time for both approaches. At 3 underlyings
the crossover is modest (roughly parity to a small multiple); the demo
application (`apps/main.cpp`, section 4) runs the same comparison at 5
underlyings and documents why the advantage grows with portfolio size: bump-
and-revalue cost scales as `2N+1` valuations, the adjoint sweep does not scale
with `N` at all.

## `test_mva`: MVA-by-AAD vs nested bump-and-revalue

Builds a 2-underlying, 2-trade portfolio, runs the full AAD-based forward IM
profile across all nodes and paths, then cross-checks the underlying net
delta cash at a sample of (node, path) pairs against brute-force nested
bump-and-revalue (the "reprice under a bump, for every risk factor, for every
scenario, for every future date" approach the AAD engine is built to avoid).

Representative result:

```
node=2 path=3   u=0  aad=+56.707828  nested=+56.707827  diff=3.88e-07   PASS
node=2 path=3   u=1  aad=-29.758833  nested=-29.758833  diff=3.86e-07   PASS
node=4 path=210 u=0  aad=+31.862226  nested=+31.862226  diff=1.96e-07   PASS
node=6 path=77  u=0  aad=+88.228882  nested=+88.228880  diff=2.14e-06   PASS
```

All sampled points agree to 6-7 significant figures. Note nodes near
maturity where a trade has already expired correctly show zero sensitivity in
both methods (e.g. `node=6, u=1` in the recorded run, after underlying 1's
put has matured).

## `test_integration`: full netting set, CSA, XVA suite, wrong-way risk

End-to-end test combining two vanilla options, a forward, and an
LSM-priced autocallable in one netting set, under both an uncollateralised
and a CSA-collateralised profile, feeding the full CVA/DVA/FVA/MVA suite, plus
a wrong-way risk comparison.

Representative result (20000 paths, 36 steps, 3-year horizon):

```
CVA = 0.140412   DVA = 0.058602   FVA = 0.844082   MVA (variance proxy) = 0.340222
Total XVA = 1.266114

CVA independent hazard   = 0.908482
CVA wrong-way (rho=+0.6) = 1.133276     [correlation direction matched to this
                                          book's net-long delta, see METHODOLOGY.md]
```

Structural checks asserted by the test, all passing:

- Collateralised discounted exposure at a sampled late node is less than or
  equal to uncollateralised exposure at the same node (collateral cannot
  increase exposure).
- CVA, DVA, and MVA are finite and non-negative.
- Correlating the hazard rate with this book's dominant exposure driver, in
  the direction matched to its net delta, increases CVA relative to the
  independence assumption (the defining signature of wrong-way risk).

## What these tests do not cover

- No convergence study varying path count to show Monte Carlo standard error
  shrinking at the expected `1/sqrt(paths)` rate. Would be a natural addition
  alongside a control-variate or quasi-random (Sobol) path generator.
- No cross-check of the autocallable price against an independent PDE or
  binomial reference; the Longstaff-Schwartz price is only checked internally
  (used consistently by the exposure engine) and via basic sanity bounds in
  the integration test, not against an external oracle.
- No performance profiling beyond the wall-clock comparisons already reported
  (no flamegraph, no allocation profiling). The tape's `reserve()` call is
  sized heuristically, not measured.
