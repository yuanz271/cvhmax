# Architecture

This page describes the high-level design of cvhmax and the separation of
concerns between its core components.

## Three-Way Separation

The codebase enforces a strict boundary between three components.  Each
component works in its own space and communicates through CVHM, which acts
as a bridge.

```
CVI (observation model)     CVHM (bridge)     Filtering (dynamics)
    latent space (K)     ←——— M ———→          state space (L)
```

| Component | Space | Knows about | Responsibility |
|-----------|-------|-------------|----------------|
| CVI | latent `(K)` | observations only | information updates, readout params |
| Filtering | state `(L)` | dynamics only | information-form smoothing |
| CVHM | both via `M` | bridge | `lift`, `project`, loop orchestration |

### Data Flow

```
CVI                          CVHM                         Filtering
(latent space)               (bridge)                     (state space)

observations ──→ initialize_info ──→ j_latent, J_latent
                                           │
                                     lift (j @ M, M.T @ J @ M)
                                           │
                                           ▼                      ← warm-up
                              j, J ──→ forward_filter ──→ zp, Zp  (predicted)
                                           │
                                     project (sde2gp)
                                           │
                                           ▼
                              m_w, V_w ─→ update_pseudo ──→ j_latent, J_latent
                                           │
                                     lift (j @ M, M.T @ J @ M)
                                           │
                                           ▼                      ← CVI loop
                              j, J ──→ bifilter ──→ z, Z
                                           │
                                     project (sde2gp)
                                           │
                                           ▼
                              m, V ──→ update_pseudo ──→ j_latent, J_latent
                                           │
                                         (repeat)
                                           │
                                           ▼
                              m, V ──→ CVI.solve_readout ──→ params
```

## Spaces and Dimensions

| Space | Dimension | Owner | Purpose |
|-------|-----------|-------|---------|
| state | `L = 2 * sum(nple)` | Filtering | SDE dynamics |
| latent | `K = n_components` | CVI | observation model |

The selection mask `M` (shape `(K, L)`) is a structural constant
determined by the kernel configuration.  It is owned by CVHM and never
passed to CVI.

## Conversion Formulas (owned by CVHM)

**lift** (latent → state information):
```
j_state = j_latent @ M              # (..., K) → (..., L)
J_state = M.T @ J_latent @ M        # (..., K, K) → (..., L, L)
```

**project** (state information → latent moments):
```
m, V = sde2gp(z, Z, M)
# L_chol = cholesky(Z)
# X = solve_triangular(L_chol, M.T)     # (..., L, K)
# u = solve_triangular(L_chol, z)       # (..., L)
# m = X.T @ u                           # (..., K)
# V = X.T @ X                           # (..., K, K)
```

During E-step iterations, CVHM lifts `(j, J)` one time step at a time inside
the forward and backward scans and fuses the backward merge with Cholesky
projection, so only the forward-filtered state precision `Zf` is materialized
across time; `CVHM.latent` is computed once from the final pseudo-observations.

## Forward-Filter Warm-Up

After `initialize_info` returns per-time-step pseudo-observations (computed
independently at each time step), CVHM runs a single forward information
filter pass before the CVI loop.  This propagates causal information
across time steps so that each time step's pseudo-observations are seeded from a
sequentially coherent prediction rather than a zero-mean prior.

The warm-up is a state-space operation (it uses `Af`, `Pf`) and therefore
belongs in CVHM, not CVI.  It uses the **predicted** (one-step-ahead)
states — not the posteriors — to avoid double-counting the current time step's
observation.  The resulting latent moments are passed to `update_pseudo`
with the configured `lr`, so damping applies from the first update.

The warm-up runs when an E-step starts afresh: on the first EM iteration,
once after EM to compute the final posterior, and in `CVHM.infer`. Later EM
iterations continue from the previous E-step's pseudo-observations and
posterior instead.

For conjugate readouts (Gaussian) the warm-up is idempotent because
`update_pseudo` returns the exact information for the current readout
regardless of the posterior or the pseudo-observations it is given.

## Observation Model Interface

CVI subclasses describe an observation model through stateless class methods,
all operating in latent space:

| Method | Input | Output |
|--------|-------|--------|
| `initialize_params` | observations, loading penalty | data-driven starting readout params |
| `initialize_info` | params, observations | `(j, J)` in latent space |
| `update_pseudo` | params, observations, posterior `(m, V)`, current `(j, J)` | updated `(j, J)` in latent space |
| `readout_objective` | params, flattened observations and posterior `(m, V)`, penalty | penalised negative expected log-likelihood |
| `solve_readout` | loading kind, settings, params, observations, posterior | updated params and a score; flattens, then calls `solve_ridge` or `solve_ard` |
| `solve_ridge` | settings, params, flattened observations and posterior | ridge fit; L-BFGS on `readout_objective` unless overridden |
| `check_ard_fit` | observations | raises when the data cannot support ARD |
| `readout_failure` | loading kind, fitted params, score | integer failure code; 0 is healthy |
| `check_params` | caller-supplied params, feature count | raises on an invalid readout |

The readout M-step belongs to the observation model, because the conditional
distribution of the loadings depends on the data term. `CVI.solve_readout`
handles `"ridge"` and `"fixed"` generically and raises for `"ard"`;
`Gaussian` and `Poisson` override it with their own ARD implementation.
`CVI.supported_loadings` declares the kinds a readout accepts.

### Readout params

Readout algorithms receive their parameter state explicitly. The built-in
`Gaussian` and `Poisson` readouts use the Equinox `Params` container with
fields `C`, `d`, `R`, and `alpha` (the loading precisions); CVHM's convergence
metric compares `C`, `d`, and `R`.

## Benefits

1. **Clean separation**: CVI knows nothing about state space; filtering
   knows nothing about observations; CVHM bridges the two.
2. **Easy to extend**: new observation models implement the stateless
   methods above in latent space, including whichever loading kinds it
   supports.
3. **Smaller arrays in CVI**: latent dimension `K ≤ L`, less computation.
4. **Testable**: each CVI method is a pure function of its inputs.
