# Validation

Six test binaries run through `ctest`. The figures below come from a run with
GCC 13.3 in Release mode. Exact numbers vary with compiler and standard
library, because `std::normal_distribution` is implementation defined.

| Test binary          | Purpose                                                      |
| -------------------- | ------------------------------------------------------------ |
| `test_aad`           | Tape against closed forms and central differences            |
| `test_sensitivities` | Adjoint CVA delta and vega against bump-and-revalue          |
| `test_mva`           | AAD net deltas against nested bump-and-revalue               |
| `test_integration`   | Netting, CSA, XVA suite and wrong-way risk end to end        |
| `test_regressions`   | One check per previously fixed defect, plus input validation |
| `test_accuracy`      | Martingale, convergence rate and autocallable reference      |

## AAD core

The tape matches analytic gradients and Black-Scholes delta to machine
precision, and central differences to about `1e-10`.

## Adjoint CVA sensitivities

Three underlyings, three trades, 8000 paths and 24 steps, with identical
increments for both methods.

```
CVA (adjoint) = 0.655418    CVA (bump) = 0.655418
dCVA/dS0[0]   +0.013802     diff 8.11e-11
dCVA/dVol[0]  +1.321070     diff 1.40e-09
dCVA/dS0[1]   -0.005526     diff 7.57e-11
dCVA/dVol[1]  +0.613346     diff 4.31e-09
dCVA/dS0[2]   +0.008912     diff 1.18e-08
dCVA/dVol[2]  +1.091266     diff 3.60e-09
```

The relative tolerance is `1e-5`. An earlier version of this document blamed a
2% gap on the third underlying on finite-difference bias. The real cause was
that the adjoint pricer dropped the payoff derivative at maturity, which has
been fixed.

## MVA by AAD

Net delta cash from the adjoint sweep is compared with nested bumping at sampled
(node, path) pairs. The largest absolute difference is about `1.2e-6`, and the
relative tolerance is `1e-4`.

## Integration

Two options, a forward and an autocallable, with 20000 paths and 36 steps.

```
CVA = 0.212407   DVA = 0.083442   FVA = 1.097550   MVA = 0.530196
Total XVA = 1.756711

Uncollateralised CVA, independent hazard = 1.191297
Uncollateralised CVA, rho = +0.6         = 1.691652
```

The test asserts that the adjustments are finite and non-negative, that
collateral does not raise exposure at a sampled node, and that wrong-way
correlation raises CVA.

## Accuracy

| Check                         | Result                                     |
| ----------------------------- | ------------------------------------------ |
| `E[D(3y) S(3y)]`, spot 100    | 99.9947 with a stochastic short rate       |
| Call RMSE at 1k, 4k, 16k path | 0.2815, 0.1840, 0.0694 over 40 seeds       |
| Autocallable price            | Monte Carlo 1.05474 and quadrature 1.05503 |

The quadrature reference integrates backwards over log-spot and shares no code
with the Monte Carlo pricer. It assumes a flat rate, so the comparison sets the
Hull-White volatility to zero.

## What these tests do not cover

- Exposure profiles are not compared with an external library.
- The autocallable reference covers the price at time zero, not the conditional
  values at later nodes.
- Wrong-way risk has only a directional check.
- There is no profiling. The tape reservation is a heuristic.
