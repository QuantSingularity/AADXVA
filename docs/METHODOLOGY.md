# Methodology

## 1. Scenario generation

Each underlying follows a geometric Brownian motion with continuous dividend
yield `q`, under a shared one-factor Hull-White short rate:

```
r(t) = x(t) + phi(t),      dx = -a x dt + eta dW_r
ln S(t) = ln S(0) + integral of r - (q + sigma^2 / 2) t + sigma W(t)
```

`phi` fits a flat initial curve. Over each step the Brownian increments, the
noise of `x` and the noise of its time integral are jointly Gaussian, so they
are sampled exactly from their joint covariance. Discounted bond and equity
prices are therefore martingales for any step size.

The correlation matrix is `N x N` for equities only, or `(N + 1) x (N + 1)` with
the rate factor first. Paths are antithetic in pairs: path `2k + 1` negates all
draws of path `2k`.

## 2. Pricing

A trade list describes the netting set, and every engine reads it.

**Options and forwards** are priced in closed form under Hull-White. With
`P = P(t, T)` given `x(t)`, `tau = T - t` and `B = (1 - exp(-a tau)) / a`, the
log forward has variance

```
w = sigma^2 tau + 2 rho eta sigma (tau - B) / a + Var(integral of x over tau)
call = S exp(-q tau) N(d1) - K P N(d2)
d1 = (ln(S / K) - q tau - ln P) / sqrt(w) + sqrt(w) / 2,   d2 = d1 - sqrt(w)
```

where `rho` is the equity-rate correlation. Trades pay at maturity and are worth
zero afterwards.

**Autocallable, exposure engine.** Each path gets its realised cash flow. Paths
redeeming on a node are worth it exactly. Live paths are sorted into moneyness
buckets, and in each the discounted cash flow is regressed on moneyness and the
rate factor.

**Autocallable, adjoint engines.** The value of a live note is computed on a
grid of log-spot by backward quadrature at a flat rate, then interpolated with a
cubic. Its delta comes from the interpolant and its vega from two nearby grids.
Both enter the tape as a single node.

## 3. Netting, CSA and exposure

Trade values are summed path by path before any floor is applied. Collateral at
node `i` uses the value `m` nodes earlier, the margin period of risk:

```
C(i) = max(V(i-m) - H, 0) + min(V(i-m) + H, 0) + IA
```

**Initial margin.** For each node the squared one-step change in value of live
trades is regressed on a quadratic in portfolio value. The 99% normal quantile
of that conditional standard deviation, scaled to a ten-day margin period, gives
path-wise margin. The profile is its discounted mean.

## 4. Valuation adjustments

```
CVA = LGD_c * integral of EPE(t) S_own(t) dPD_c(t)
DVA = LGD_o * integral of ENE(t) S_cpty(t) dPD_o(t)
FVA = FCA - FBA
MVA = s_mva * integral of IM(t) S_cpty(t) S_own(t) dt
```

CVA and DVA are bilateral: each default leg is weighted by the other party's
survival, assuming independent default times. Set `bilateral = false` for the
unilateral forms.

## 5. Adjoint sensitivities

One tape is recorded and swept for each path, so memory does not grow with the
number of paths. Differentiation is through `ln S(t)` with respect to `S(0)` and
`sigma`, and through the pricers, CSA and exposure floor.

An autocall barrier is a jump in value. A pathwise derivative misses jumps, so
the sensitivity engine replaces each barrier indicator with a narrow call spread
(default width 2% of initial spot). This is a small, deliberate bias.

## 6. MVA by AAD

At every path and node one adjoint sweep gives net delta and vega of the netting
set. `SimmProxy` combines them as correlated delta and vega margins:

```
margin = sqrt((w_d s)' C (w_d s)) + sqrt((w_v v)' C (w_v v))
s = dV/dS * S,   v = dV/dsigma * sigma
```

The weights are user inputs. This follows the shape of SIMM but is not a
calibrated ISDA SIMM.

## 7. Wrong-way risk

The counterparty hazard follows a CIR process, simulated with full truncation,
whose driver has correlation `rho` with one equity's Brownian increments. CVA is
averaged over paths of exposure and hazard together.
