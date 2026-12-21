# Algorithms

This page outlines the core algorithms used by cvhmax.

> **Dimension conventions.** This page uses `N` (observation dimension),
> `K` (latent dimension, number of GP kernels), and `L` (state dimension,
> SDE state = `2 * sum(nple)`).  See `data-model.md` for the full glossary.

## Three-Way Separation

CVI works in latent space `(K)`, filtering works in state space `(L)`,
and CVHM bridges the two via the selection mask `M`.  See
`architecture.md` for the full design rationale, data flow diagram, and
conversion formulas.

## CVI-EM Loop

The `CVHM.fit` method runs the outer EM loop in Python over two module-level
`@jax.jit` steps (the E-step and M-step), so compiled executables are reused
across fits of the same shape, shared with `CVHM.infer`, and compatible with
JAX's persistent compilation cache (`JAX_COMPILATION_CACHE_DIR`). Each
iteration alternates between:

1) Starting pseudo-observations: on the first iteration, `initialize_info` in
   latent space followed by a forward-filter warm-up (lift → forward filter →
   project predictions → `update_pseudo`); on every later iteration, an
   `update_pseudo` under the new readout at the previous E-step's final
   pseudo-observations and posterior
2) CVI iterations: lift → bifilter → project → `update_pseudo` (repeated)
3) Readout update: `CVI.solve_readout` in latent space

The inner CVI loop runs up to `cvi_iter` iterations (default 50) with step size
`lr` (default `0.5`), stopping early once the largest per-time relative change
across posterior means and covariances falls to or below `cvi_tol` (default
`1e-3`). Because each E-step
continues from where the previous one ended, the inner iterations accumulate
across EM iterations rather than restarting, and converged steps exit early.
Restarting every E-step from `initialize_info` made the readout chase
posteriors that never converged: on a 476-trial, 523-unit Poisson session the
restarted fit oscillated without meeting `tol` within 50 iterations, while the
continued fit decreased its readout score monotonically and stopped after 17.
After EM, `fit` starts a fresh E-step at the final readout, using the same
procedure as `CVHM.infer`, so the stored posterior matches inference on the
training data. `CVHM.infer` also accepts per-call `max_iter`, `tol`, and `lr`
overrides when test-set inference needs a different budget than EM. A capped
iteration count does not guarantee that a fresh E-step has settled.

For the built-in Gaussian readout, `update_pseudo` recomputes the exact
observation information for the current readout, so `cvi_iter=0` gives the
same posterior. For Poisson, CVI iterations refine the non-conjugate
approximation. `lr` controls their step size; damping can reduce oscillation,
but its effect on stability and convergence speed depends on the problem.

```
CVHM loop:
    if first EM iteration:
        j, J = CVI.initialize_info(params, y, valid_y)          # latent (per-time-step)
        j_s, J_s = lift(j, J, M)                                # latent → state
        zp, Zp = forward_filter(j_s, J_s, ...)                  # state (predicted)
        m_w, V_w = project(zp, Zp, M)                           # state → latent
        j, J = CVI.update_pseudo(params, y, valid_y, m_w, V_w, ...)  # warm-up
    else:
        j, J = CVI.update_pseudo(params, y, valid_y, m, V, j, J, lr)  # continue
    for each CVI iteration:
        j_s, J_s = lift(j, J, M)                                # latent → state
        z, Z = bifilter(j_s, J_s, ...)                          # state
        m, V = project(z, Z, M)                                  # state → latent
        j, J = CVI.update_pseudo(params, y, valid_y, m, V, ...) # latent
    params = CVI.solve_readout(loading, settings, params, y, valid_y, m, V)
```

### Convergence detection

`CVHM.fit` always performs convergence detection and stops either when the
configured criteria are met or when it reaches the hard `max_iter` cap. Set
`tol` to a positive value to control the threshold.
Stopping uses training-fit state only; held-out likelihood or predictive
metrics are not used.

After each outer iteration, the implementation compares the loading Gram
matrix `C C^T`, the bias `d`, and the noise covariance `R`. Poisson uses a
scalar zero sentinel for `R`. The Gram comparison is invariant to orthogonal
rotations and is computed with a reduced QR decomposition of the loading
matrices, avoiding feature-by-feature products. Its difference is divided by
`(||C_new|| + ||C_old||) * max(1, ||C_old||)`, so small loadings are not
suppressed quadratically. Bias and covariance differences are divided by
`max(1, ||reference||)`.

ARD also checks the normalized change in `C` itself and the largest absolute
change in log precision. Its column-wise prior breaks rotation symmetry, so a
stable Gram matrix alone does not imply stable relevance. The detector does
not compare full latent posterior arrays or map them into observation space.

Convergence requires the maximum of these changes to be at most `tol` for
`convergence_patience` consecutive iterations after at least `min_iter`
iterations. The first iteration is always unconditional because no previous
posterior exists for comparison. Non-finite metrics never pass. If the cap is
reached first, the fit is marked non-converged.

The diagnostics are available after fitting as `model.converged_`,
`model.n_iter_`, and `model.history_`, which records per iteration the readout
score, the metric, each compared change (`gram_change`, `bias_change`,
`noise_change`, and for ARD `loading_change` and `log_alpha_change`), and the
inner E-step diagnostics (`cvi_iter` and `cvi_change`). There is
no fixed-iteration mode that disables convergence detection.

Every iteration also checks the posterior moments and the fitted loadings and
biases for finiteness, whatever the loading kind, and stops with
`FloatingPointError` naming the iteration; the posterior of the final readout
is checked the same way. Supplied `params` must have finite `C` and `d`.

The forward-filter warm-up provides sequentially coherent initial
pseudo-observations — each time step's starting point incorporates causal
information from all prior time steps.  This is a state-space operation owned
by CVHM, keeping CVI free of dynamics knowledge.

Gaussian and Poisson readouts use the fitted latent-space loading `Params.C`.
The state-space observation matrix is `H = C @ M`: CVHM applies `M` when
lifting the latent information increments into the SDE state space. The fixed
GP kernel amplitudes set the prior scale of the latent processes; `C` retains
observation-specific gains. The convergence metric compares the same loading
matrix. After the last readout update, `fit()` performs a final inference pass:
`posterior` describes the posterior under the final parameters.

Gaussian observation noise is diagonal. For observed feature mask `w` and
variance vector `r = diag(R)`, Gaussian information increments are
`J = C.T @ diag(w / r) @ C` and `j = C.T @ (w * (y - d) / r)`. The readout
update, under the default `loading="ridge"`, solves a ridge objective per
feature from the masked first and second moments, then refreshes that feature's
noise variance from its expected residual squares. The penalty is `alpha_k` on
each loading and **zero on the bias**: the prior is
`C[:, k] ~ N(0, alpha_k^-1)` with a flat bias, so the fit does not shrink the
baseline rate. Poisson CVI and the Poisson readout objective likewise sum only
observed feature contributions.
Initialization fills missing entries with per-feature observed means for Factor
Analysis only; subsequent updates use the actual observation mask. When
`kernels` are not all identical and `params` is not supplied, `CVHM.fit`
applies a Haar-distributed orthogonal rotation to the initialized loadings `C`
(preserving `C C^T`) so Factor Analysis's static variance ordering does not
bias earlier kernel slots. For Poisson,
FA count-space loadings are scaled to log-rate space using each feature's
observed mean count (requiring positive total counts per feature). The Poisson
readout objective matches the negative expected log-likelihood,
`exp(eta + q/2) - y * eta` with `eta = C m + d` and `q = diag(C V C^T)`,
while the rate cap is inactive. Only the rate carries the variance correction.
Masking does not change it. It adds the same Gaussian-prior penalty
`0.5 * sum_k alpha_k * ||C[:, k]||²`, averaged with the data term. Beyond
`MAX_LOGRATE` the rate continues along its tangent line rather than remaining
flat. This avoids the flat clip's runaway for mean counts below the capped rate;
it does not keep the objective bounded for all possible counts. For ridge, training progress reports the unpenalized negative
expected log-likelihood. For ARD, it reports the conditional loading evidence
(Laplace-approximated for Poisson). Ridge reports its configured precision in
`Params.alpha`.

## Gaussian ARD Loadings

ARD fits Gaussian loadings under a per-latent automatic relevance
determination prior. It is a conditional analysis: the latent moments
are held fixed, and it answers which latent columns the readout needs, not which
latents the latent prior supports.

The construction uses the fact that the expected readout log-likelihood is
quadratic in `beta = [d, C]`. With `q(z) = N(m, V)`,

```
E_q[log p(y | z, C, d)] = -0.5 sum_t [log(2 pi R) + (y - C m - d)^2 / R + C V C / R]
```

so `exp(E_q[log p])` is a Gaussian kernel in `beta` and the integral against
`C[:, k] ~ N(0, alpha_k^-1 I)` is available in closed form. The prior on the
bias is flat. The evidence is therefore

```
log p(y | alpha) = sum_n [ -0.5 N_n log(2 pi R_n) - 0.5 sum_t y^2 / R_n
                           - 0.5 log|Prec_n / R_n + diag(0, alpha)|
                           + 0.5 (c_n / R_n)' (Prec_n / R_n + diag(0, alpha))^-1 (c_n / R_n) ]
                   + 0.5 N (sum_k log(alpha_k / 2 pi) + (K + 1) log 2 pi)
```

where `Prec_n` and `c_n` are the sufficient statistics built from `y`, `m`, and
`V`, and `R_n` is the diagonal observation variance. Because `E_q[log p]` is a
Jensen *lower* bound on `log E_q[p]`, the value is a lower bound on the evidence
at the supplied moments.

Precisions and observation variances are both maximised against the evidence,
jointly, mirroring the evidence-based noise update used in the ARD literature.
The maximisers are reached by the fixed-point iteration described under
*Loading Kinds*, so no optimiser runs inside the EM loop.

Sparsity is *not* exact. A fitted precision plateaus at a large but finite
value and the column is shrunk towards zero rather than deleted, because the
evidence tends to the reduced model's evidence as a precision grows, and with
fitted latent moments a small non-zero loading can beat removal. Exact zeros
require an explicit selection step; this package reports the precisions and
leaves that choice to the caller. The reference ARD implementation behaves the
same way: with pruning disabled its precisions plateau, and its exact zeros
come from a hard precision threshold rather than from divergence.

ARD and ridge regularise the same block of loadings, so choosing between them is
the choice of `loading`, not a second update step.

With `V = 0` the Jensen bound is tight: `E_q[log p]` becomes the ordinary
Gaussian log-likelihood at the latent means, so the evidence is the exact
marginal likelihood of an ARD linear regression on that design and the fit
matches a standard ARD regression. With `V > 0` the fit maximises a lower
bound instead, because the latents are uncertain.

The bias is a parameter of this model, integrated under a flat prior, so the
fitted observation variance carries residual degrees of freedom
`n - sum(gamma) - 1`. An implementation that centers the design away has no bias
column in its Gram and uses `n - sum(gamma)`; the two agree as `n` grows. The
relevance precisions are shared across features here, so the structure is
hierarchical rather than one ARD regression per feature.

The residual degrees-of-freedom denominator is `N_n - sum_k gamma_nk - 1`, where
the `-1` is the bias's effective parameter count. Since each `gamma_nk` is at
most 1, the denominator is at least `N_n - K - 1`. `CVHM.fit` therefore rejects
a fit whose features have `K + 1` or fewer observed time steps. That is a
conservative contract: it guarantees a positive denominator without relying on
the fitted `gamma_nk` values, and it fails at the API boundary rather than
producing a non-finite variance inside the fixed-point iteration. The fit also
stops loudly if an ARD loading precision becomes non-positive or non-finite,
or if the evidence becomes non-finite.

## Poisson ARD Loadings

For Poisson observations, ARD leaves the CVI latent E-step unchanged and
approximates only the conditional loading integral. Holding the latent moments
fixed, it finds each feature's penalized loading and bias MAP using damped
Newton steps. The inverse Hessian at that MAP approximates the loading
covariance, and the fixed-point update below fits one precision per latent,
shared across features. `iterations` controls the number of precision updates;
each uses three Newton steps, followed by nine final MAP steps. These are fixed
counts, not a convergence guarantee.

The update treats the Hessian as locally fixed. Because the Hessian also
changes through the MAP as precisions change, this is not the exact gradient of
the full Laplace evidence and need not increase it at every iteration. The
reported score is conditional loading evidence with the Gamma precision prior;
count-factorial constants are omitted. It is neither an exact marginal
likelihood nor a guaranteed bound on it. Latent uncertainty enters the
expected Poisson rate through the CVI posterior covariance.

The bias has a flat prior. If an observed feature's total count is zero, its
loading evidence integral diverges as the bias tends to negative infinity. With
the linearly extended rate used by the readout objective, a mean count at least
`exp(MAX_LOGRATE)` likewise makes the bias tail non-integrable. `CVHM.fit`
rejects these cases for Poisson ARD. Sparse counts can make relevance ranking
unreliable even when these conditions hold; evaluate the ranking and held-out
predictions rather than assuming a fixed precision threshold recovers rank.

## Loading Kinds

The loading kind is a choice of prior and fit, not of observation model. Ridge
and ARD share one prior, `C[:, k] ~ N(0, alpha_k^-1 I)` with a flat bias, and
differ in whether `alpha` is fitted. `"fixed"` leaves the initialized readout
untouched, including a supplied `alpha`; ridge always takes `alpha` from
`loading_config`, and ARD warm starts from a supplied one.

The readout M-step belongs to the observation model, because the conditional
distribution of the loadings depends on the data term. `CVI.solve_readout`
flattens the posterior and dispatches: `"fixed"` returns the parameters,
`"ridge"` calls `solve_ridge`, which by default runs L-BFGS on
`readout_objective`, and `"ard"` calls `solve_ard`. `Gaussian` overrides
`solve_ridge` with its closed form and both built-in readouts override
`solve_ard`. A new observation model therefore gets ridge and fixed for free
from `readout_objective`, and adds ARD only if it implements the conditional
evidence. `CVI.supported_loadings` declares what a
readout accepts, and `CVHM` rejects any other kind at construction.

Gaussian exposes conjugate loading terms. Poisson does not, because `exp(eta)`
breaks conjugacy in the loadings: ridge uses a gradient solve and ARD uses a
Laplace approximation restricted to the loading M-step.

The ridge path solves the penalised conjugate objective directly. Note that
solving each feature against its own noise variance brings an `R_nn` factor into
the regulariser; that is the unit conversion for an absolute precision, not a
different penalty strength.

For Gaussian observations, ARD maximises the evidence over the
precisions and observation variances jointly, with the loadings integrated out.
Both stationary points are reached by a fixed-point iteration:

```
gamma_nk = 1 - alpha_k * Sigma_n[k, k]
alpha_k  = (sum_n gamma_nk + 2a - 2) / (sum_n C[n, k]^2 + 2b)
R_n      = RSS_n / (N_n - 1 - sum_k gamma_nk)
```

with `Sigma_n = (Prec_n / R_n + diag(0, alpha))^-1` and `RSS_n` the expected
residual sum of squares including latent uncertainty. The observation variance
is estimated from expected residuals alone, with the effective parameter count
removed; it needs no prior, and its denominator is bounded away from zero
whenever a feature has more observed time steps than parameters. The iteration
warm starts from the previous `Params.alpha` when it is available, falling back
to the configured initial precision otherwise. This lets a fit continue across
EM steps from the previous precisions instead of resetting them on every
update.

The loading precisions do need one. `gamma_k` and `||C[:, k]||^2` vanish
together as a column is pruned, so the bare rule is a `0 / 0` limit; measured
over a grid of problems it diverges or reaches precisions of order `1e17` in a
majority of cases. `(a, b)` is a weak Gamma prior -- the reference ARD
regression's defaults -- that removes the corner. The fixed-point update requires
`a > 1` and `b > 0` to maintain positive precisions. It is a guard on the updater
rather than a modelling claim, which is why the shape and rate are not meant to
be tuned: the fit is insensitive to them across many orders of magnitude, and
their only visible effect is how large an inactive column's precision
plateaus. Precisions are shared across features, because a latent is one shared object here, so this is a
hierarchical ARD rather than one ARD regression per feature.

An irrelevant column's loadings are driven to numerical zero -- as small as
`1e-130` in a full fit -- but the column is not deleted from `C`, and its precision
plateaus at a large finite value that the guard prior's constants set, not the
data, because the evidence tends to the reduced model's evidence as a precision
grows. The precisions are reported on `Params.alpha` and any threshold is left
to the caller. What makes a threshold workable is the size of the gap, from one
to several orders of magnitude; the absolute value is gauge dependent, so a
fixed threshold does not transfer between fits. Without ARD, fixed
ridge only shrinks surplus latents to a small nonzero norm.

At `V = 0` the Jensen bound is tight, so the evidence is the exact marginal
likelihood of an ARD linear regression on the latent means and the fit matches a
standard ARD regression up to one residual degree of freedom: the bias is a
parameter of this model and costs one, whereas an implementation that centers
the design away uses one fewer.

## Gaussian Parameterizations

The codebase uses two parameterizations of multivariate Gaussians:
**information form** for filtering/smoothing and **mean-variance (moment)
form** for observation model updates and loss computation.

### Information form `(z, Z)`

| Symbol | Definition | Properties |
|---|---|---|
| `Z = Σ⁻¹` | Precision matrix | Positive definite |
| `z = Σ⁻¹ μ` | Precision-weighted mean | — |

Convert to latent moments via the selection mask `M` and Cholesky factor `L` of `Z`:

```
X = L⁻¹ Mᵀ,  u = L⁻¹ z
m = M Z⁻¹ z = Xᵀ u
V = M Z⁻¹ Mᵀ = Xᵀ X
```

Where it appears:

- `filtering.py` — predict/update steps, `bifilter` smoother
- `cvhm.py`, `inference.py` — initial conditions (`z0 = 0`, `Z0 = inv(Q0)`), E/M steps, `sde2gp` (Cholesky solve for both `m` and `V` via `X = L⁻¹ Mᵀ`, `u = L⁻¹ z`), and per-step lifted smoother scans
- `cvi.py`, `gaussian.py`, `poisson.py` — CVI loop inputs/outputs, pseudo-observation updates

Key property: the filter update is additive.

```
z_post = z_pred + j
Z_post = Z_pred + J
```

### Mean-variance (moment) form `(m, V)`

| Symbol | Definition | Properties |
|---|---|---|
| `m` (or `μ`) | Mean vector | — |
| `V` (or `Σ`) | Covariance matrix | Positive definite |

Where it appears:

- `sde2gp` output — converts information form to `(m, V)` for downstream use
- Readout updates (`CVI.solve_readout`)
- Poisson readout objective (`poisson_readout_objective`)

### Observation information increments `(j, J)`

Same convention as `(z, Z)`:

```
J = Hᵀ R⁻¹ H       observation information matrix (positive semi-definite)
j = Hᵀ R⁻¹ (y − d)  observation information vector
```

Computed by `step_info_repr` in `utils.py` (with `sequence_info_repr` and
`batch_info_repr` as vmapped wrappers over the time and sequence axes,
respectively). In the Poisson CVI path, `(j, J)` are pseudo-observations updated
iteratively rather than computed from a closed-form likelihood.

When an entire time step is masked (`valid_y = 0` for every feature), `j` and `J`
are zero, so the filtering update is a no-op. Smoothing may still use
observations from other time steps. A partially masked time step contributes
information only from its observed features.

### Variable name glossary

| Variable | Form | Meaning |
|---|---|---|
| `z, Z` | Information | Posterior information vector / matrix |
| `z0, Z0` | Information | Prior (initial) information vector / matrix |
| `zp, Zp` | Information | Predicted (prior for current step) |
| `zf, Zf` | Information | Forward-filtered |
| `zpb, Zpb` | Information | Backward-predicted |
| `j, J` | Information | Observation information increments |
| `k, K` | Information | CVI pseudo-observation gradient updates |
| `m, V` | Moment | Posterior mean / covariance |
| `P` | Information | State noise precision `Q⁻¹` |

### Note on exponential-family natural parameters

The exponential-family natural parameters `(η₁, η₂)` for a Gaussian are
`η₁ = Σ⁻¹ μ` and `η₂ = −½ Σ⁻¹`. These differ from information form by a
factor of `−½` on the matrix component (`η₂ = −½ Z`). The moment recovery
formulas are `μ = −½ η₂⁻¹ η₁` and `Σ = −½ η₂⁻¹`.

**This codebase uses information form, not natural parameters.** The
correct conversion is `μ = Z⁻¹ z` with no `−0.5` factor.

## Information-Form Filtering

Filtering is performed in information form (precision matrices). The prediction
step uses the Woodbury–Joseph form (`S = Z + Fᵀ P F`, `K = P F S⁻¹`,
`L = I - K Fᵀ`, `Zp = K Z Kᵀ + L P Lᵀ`, `zp = K z`), which avoids inverting `F`
and preserves symmetry and positive-definiteness across both small and large
`dt / rho`. The forward and backward passes are combined by `bifilter` to
obtain smoothed latents.

Key code:

- `information_filter_step` (forward update)
- `information_filter` (scan over time)
- `bifilter` (merge forward and backward results)

Source: `src/cvhmax/filtering.py`

## Hida-Matern Kernels

`HidaMatern.kernel(tau)` evaluates the real scalar covariance

    sigma^2 * matern(abs(tau), rho, order) * cos(omega * tau)

without state derivatives or jitter. The state-space implementation uses the
related complex auxiliary kernel

    k_z(tau) = sigma^2 * matern(abs(tau), rho, order) * exp(i * omega * tau)

and recovers the real process through `Re(k_z)`. This is an exact
representation of the real oscillatory covariance, since
`cos(omega * tau) = Re(exp(i * omega * tau))`.

The complex form is not an assumption that the observed GP is complex. It is
a compact realization of the two conjugate spectral components centered at
`+omega` and `-omega`. A direct real realization carries both components
explicitly, whereas one complex state represents the pair. The number of
real degrees of freedom is unchanged: one complex state corresponds to two
real states. In this repository, `real_repr` converts the complex state
matrices to an equivalent real block representation for real-valued filtering.

The numerical benefit comes from the resulting algebraic structure and from
state scaling, rather than from complex arithmetic by itself. The covariance
blocks are Hermitian and obey conjugate-symmetry constraints, which avoids
redundant calculations and enables structure-preserving operations. The
stationary block is factored with Cholesky before dynamics are derived; a
bounded machine-scale jitter ladder is used only if that factorization is not
finite. The paper also proposes a correlation transform that normalizes
derivative states using
the stationary variances, reducing the condition number of `K(0)` before
filtering. Without this scaling, high-order derivative covariance matrices can
be badly conditioned even in the complex representation. `CVHM` applies this transform when constructing its filtering dynamics and
stationary prior. The standalone `HidaMatern.Af/Qf/Ab/Qb/K` methods remain
unscaled so they continue to expose the raw kernel state coordinates. Their
dynamics use the jittered stationary block and raw positive-lag block; the
Cholesky fallback is a numerical safeguard, not a replacement for correlation
scaling.

The kernel order determines the per-kernel complex state dimension
`nple = order + 1`. The total state dimension is `L = 2 * sum(nple)`
across all kernels (factor of 2 from the real-valued representation).

The kernel API has two layers with deliberately different roles:

- `Ks(kernelparam, tau)` is the canonical JAX functional path. Its mapping
  parameter container is a pytree, so it is suitable for `jax.jit`, `jax.vmap`,
  and `jax.scan`. It returns the raw complex state covariance.
- `HidaMatern.K(tau)` is a convenience wrapper. It packs the dataclass fields,
  delegates to `Ks`, and adds the object's optional dimensionless relative
  instantaneous component `s * diag(Re(diag(K_raw(0))))` only at zero lag
  (preserving time-unit and amplitude invariance across derivative states).
  Positive-lag cross-covariances remain raw; with `s=0`, it agrees with `Ks`
  up to dtype.
- Functional dynamics use the jittered stationary block and raw positive-lag
  cross-covariance. Cholesky solves are used for the stationary block, with a
  bounded machine-scale fallback ladder. Derived process-noise blocks are
  Hermitian-symmetrized but are not eigenvalue-clipped. Correlation scaling
  remains the primary high-order conditioning mechanism. The default practical
  path is `JAX_ENABLE_X64=1`, correlation scaling, and `s=1e-5`.

Orders 0, 1, and 2 use built-in closed-form implementations. Higher orders
are rejected explicitly because this package does not validate their
state-space construction. The inference engine remains extensible through
direct kernel-object injection: users can pass custom objects implementing the
kernel interface required by `CVHM` without modifying the built-in Hida–Matern
implementation.

This representation follows Dowling, Sokół, and Park, “Hida–Matérn Kernel,”
arXiv:2107.07098, especially the complex decomposition and state-space
construction in Eqs. 25–31 and the conditioning discussion in Section 6.
