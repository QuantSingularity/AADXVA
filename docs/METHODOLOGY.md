# Methodology

## 1. Scenario generation

`sim::ScenarioGenerator` simulates `N` equities under geometric Brownian
motion with a shared stochastic short rate:

    d log S_i(t) = (r(t) - q_i - 0.5 sigma_i^2) dt + sigma_i dW_i(t)
    dr(t) = a (r0 - r(t)) dt + eta dW_r(t)

`W_i` and `W_r` are correlated through a user-supplied matrix, factorised once
by Cholesky. An `N x N` matrix gives equity correlations only, with an
independent rate factor. An `(N + 1) x (N + 1)` matrix places the rate factor
first, followed by the equities in order. Any other shape is rejected.

The short rate is advanced by an Euler step, and the same updated value is used
for the equity drift and for the path discount factor, `exp(-sum of r dt)`.
This keeps discounted equity prices martingales on the discrete grid.

Paths are antithetic in pairs: path `2k + 1` uses the negated draws of path
`2k`, for every factor and time step.

## 2. Products

European options and forwards are priced by the standard closed forms.
`products::blackScholes<Real>` is templated on the scalar type; instantiated
at `double` it is the fast path used inside the exposure Monte Carlo loop,
and instantiated at `aad::Number` it is differentiable and used by the
sensitivity engines. Both instantiations execute identical control flow, so
there is no risk of the AAD path silently pricing something different from
the valuation path.

Options and forwards pay at maturity and are worth zero afterwards. At maturity
itself the adjoint pricer returns the payoff as a function of spot, so its
derivative is preserved.

The autocallable note uses a Longstaff-Schwartz style regression. Each path
first gets its realised cash flow: it autocalls at the first observation date
at or above the barrier, and otherwise redeems at maturity at the coupon-bearing
amount, par, or the equity-linked loss. A path that redeems on a node is worth
that cash flow exactly. For paths still alive, the discounted cash flow is
regressed on a cubic polynomial in moneyness. Where all spots are equal, as at
time zero, the conditional value is the plain average. There is no early
exercise decision, because the barrier determines redemption.

## 3. Netting, collateral, and exposure

`xva::ExposureEngine` sums trade-level conditional values into a netting set
value at every (path, node) pair. Given a `CsaParams`, it computes the
collateral posted at each node as a function of the netting set's value at an
earlier node offset by the margin period of risk (the delay between the last
exchange of collateral and a default event), applying a threshold and
independent amount in the standard bilateral CSA structure:

    collateral(t) = max(V(t - MPOR) - threshold, 0) + min(V(t - MPOR) + threshold, 0) + IA

Exposure profiles reported are: expected positive/negative exposure (EE/ENE)
in raw time-t value terms, potential future exposure at a configurable
quantile (default 95%), and discounted expected exposure both with and
without collateral netting.

## 4. CVA, DVA, FVA, MVA

`xva::XvaCalculator` integrates the exposure profiles against survival curves
and funding spreads by trapezoidal quadrature on the simulation grid:

    CVA = LGD_counterparty * integral of EPE(t) * dQ_counterparty(t)
    DVA = LGD_own * integral of ENE(t) * dQ_own(t)
    FCA = s_funding * integral of EPE_uncollateralised(t) * Q_cpty(t) Q_own(t) dt
    FBA = s_funding * integral of ENE_uncollateralised(t) * Q_cpty(t) Q_own(t) dt
    FVA = FCA - FBA
    MVA = s_mva_funding * integral of IM(t) * Q_cpty(t) Q_own(t) dt

CVA and DVA are computed on the _collateralised_ exposure (residual exposure
after CSA netting), since that is the exposure actually at risk to default.
FCA/FBA are computed on the _uncollateralised_ exposure, following the
standard argument that funding is required for the exposure the desk would
actually have to fund, which is the pre-collateral number less whatever
funding benefit collateral provides (a simplification; a fuller treatment
would separately fund the collateral posting itself).

## 5. Adjoint CVA sensitivities

`xva::AadXvaSensitivityEngine` re-expresses the entire path simulation and
portfolio valuation in `aad::Number` arithmetic for a restricted analytic-only
portfolio (European options), tapes every operation, and takes a single
reverse sweep from the final CVA value. Because every intermediate quantity
(log-spot at each node, each option price, each exposure term, the CVA
integral itself) is a node on the same tape, one backward pass yields the
partial derivative of CVA with respect to every initial spot and every
volatility used anywhere in the simulation. This is validated against
bump-and-revalue on the identical random path set in `tests/test_sensitivities.cpp`.

The cost model: for `N` underlyings, computing delta and vega for all of them
by bump-and-revalue requires `2N` bumped valuations plus 1 base valuation. The
adjoint sweep requires 1 forward pass (which also produces the base value)
plus 1 backward pass, whose cost is a small constant multiple of the forward
pass (typically 2 to 4x) regardless of `N`. The crossover point where AAD
wins is low; the margin by which it wins grows linearly in `N`.

## 6. MVA by AAD

Forward-looking initial margin under a SIMM-style model requires, at every
future date and every scenario, a net sensitivity vector to feed the delta
margin formula. Computing that vector by bumping is a simulation inside a
simulation: an inner repricing loop nested inside the outer Monte Carlo.
`xva::MvaByAadEngine` removes the inner loop by taping the portfolio valuation
at each (path, node) pair with that node's simulated spot as the independent
variable, taking one backward pass, and reading off the net delta cash to
every underlying directly. Those net deltas feed `xva::SimmDeltaProxy`, a
risk-weighted quadratic form in the structure of ISDA SIMM's delta margin
(explicitly not a full SIMM calibration; see the README). The resulting
forward IM profile is integrated against survival and a margin funding spread
to produce MVA, using the same trapezoidal structure as the other XVA terms.
This is validated against brute-force nested bump-and-revalue on a sample of
(path, node) pairs in `tests/test_mva.cpp`.

## 7. Wrong-way risk

`xva::WrongWayRiskEngine` simulates a CIR-style stochastic hazard rate whose
Brownian driver is correlated with the equity factor that dominates the
netting set's exposure. The correlation sign must be chosen to match the
book's net delta: a book that is net long the underlying has exposure that
rises with the underlying, so its wrong-way direction is positive
equity-hazard correlation; a net short book's wrong-way direction is negative.
This dependency is not a simplification introduced for the demo; it reflects
how wrong-way risk actually works, and the code documents it rather than
picking a universal sign.

CVA under wrong-way risk is computed per path, using that path's own realised
survival curve rather than a shared deterministic one, then averaged: paths
where the equity move (and therefore the exposure) and the hazard move
together are naturally overweighted relative to the independence assumption,
which is exactly the mechanism a constant-hazard CVA model cannot represent.
