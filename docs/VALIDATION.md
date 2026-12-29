# Validation

Six C++ test binaries and one Python cross-validation script. Figures below come
from GCC 13.3 in Release mode. Exact values depend on the standard library,
because `std::normal_distribution` is implementation defined.

## Against QuantLib

`python/validation/cross_validate.py`, QuantLib 1.44.1:

| Quantity                                    | Agreement        |
| ------------------------------------------- | ---------------- |
| Hull-White bond price given the short rate  | within `1e-8`    |
| Option under stochastic rates, three rho    | within `1e-4`    |
| Discounted exposure of a long option        | within 0.15 (MC) |
| Discounted exposure of a forward, flat rate | within 0.15 (MC) |

## Against closed forms and quadrature

| Check                                | Result                                 |
| ------------------------------------ | -------------------------------------- |
| Monte Carlo bond price `P(0, 3)`     | 0.913931 against 0.913931              |
| Discounted spot with dividend        | 94.161 against 94.176                  |
| Hull-White option, Monte Carlo       | 13.739 against 13.766                  |
| Call RMSE at 1k, 4k, 16k paths       | 0.3706, 0.1997, 0.0816                 |
| Autocallable at time zero            | regression 1.05490, quadrature 1.05503 |
| Autocallable conditional values      | mean gap at most 0.0062 per unit       |
| CIR survival probability             | 0.92687 against 0.92705                |
| Bilateral CVA and DVA, flat exposure | within `1e-4`                          |

## Adjoint against bumping

| Check                       | Result                        |
| --------------------------- | ----------------------------- |
| CVA sensitivities, with CSA | relative tolerance `2e-3`     |
| Net delta cash for MVA      | worst relative error `1e-8`   |
| Net vega cash for MVA       | worst relative error `1.3e-5` |

The netting set includes an option, a forward and an autocallable. Sensitivity
tolerance is wider than machine precision because collateral floors and barrier
smoothing put kinks in the value, which affect finite differences.

## Regression tests

`test_regressions` covers correlation input shapes, antithetic path pairing,
expired trades, the derivative at expiry and input validation.

## Not covered

- No comparison of a full netting-set CVA with another XVA system.
- Initial margin has no independent benchmark.
- Wrong-way risk with non-zero correlation has only a directional check.
