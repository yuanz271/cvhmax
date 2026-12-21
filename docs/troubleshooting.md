# Troubleshooting

## Shape Errors

- Verify `y` is `(sequences, time, features)` or `(time, features)`.
- Use `(sequences, time)` or `(sequences, time, 1)` for time-step masks, or a mask
  broadcastable to `y`, such as `(sequences, 1, features)`, for feature masks.
- During fitting, each feature must be observed in at least one time step.

## Numerical Instability

- In float32, keep a non-zero `HidaMatern(s=...)`: the default `1e-5` is what
  keeps the process noise positive definite. The dynamics form
  `Q = K(0) - K(t) K(0)^{-1} K(t)^H`, a difference of nearly equal covariances,
  which loses positive definiteness in float32 when `s=0` and `dt` is small
  relative to `rho`; the fit then stops with `FloatingPointError` on the
  iteration where the posterior or the fitted readout goes non-finite.
  `JAX_ENABLE_X64=1` removes the constraint by computing
  the kernel blocks in float64, and the benchmark and examples reach the same
  accuracy in either precision, with roundoff about `1e-7` instead of `1e-16`.
  Note that `utils.TAU = 1e-6` is only eight float32 epsilons.
- On an accelerator, float32 matmuls default to a reduced-precision mode (TF32
  on CUDA). `CVHM.fit`, `CVHM.infer`, `filtering.predict`, and the kernel
  dynamics all pin full IEEE-754 matmul precision (`"highest"`) internally, so
  fitting and inference do not require `JAX_DEFAULT_MATMUL_PRECISION=highest`.
  Standalone low-level helpers (such as `sequence_info_repr`) still inherit
  JAX's default matmul precision unless you set that environment variable or
  use `jax.default_matmul_precision("highest")`.
- CVHM applies correlation scaling internally; retain this transformation
  when implementing custom filtering or kernel code because it improves
  conditioning of derivative-state covariance blocks.
- `HidaMatern(s=1e-5)` is the conservative default. It adds a small relative
  instantaneous diagonal component `s * diag(Re(diag(K_raw(0))))` only at
  `K(0)` (so scaling time units or `sigma` leaves the correlation dynamics
  invariant); it is not a universal replacement for correlation scaling.
- Dynamics use Cholesky stationary solves and a bounded machine-scale fallback
  ladder. Derived process noise is symmetrized, not eigenvalue-clipped. The
  built-in Hida–Matérn state-space path supports orders 0, 1, and 2.
- If float64 is disabled, expect larger roundoff at small lags. For custom
  higher-order kernels, validate numerical conditioning separately rather than
  silently increasing jitter indefinitely.
- Poisson rates are capped at `exp(MAX_LOGRATE)`, about 1100 counts per time
  step, as a guard against overflow. It should never be active at a solution.
  If a fit needs it, check the units of `y` (counts per bin, not per second) and
  the scale of the data; the posterior covariance is not meaningful at the
  affected time steps.
- Start with smaller `max_iter`/`cvi_iter` and gradually increase. Convergence
  detection is mandatory; adjust the positive `tol`, `min_iter`, and
  `convergence_patience` settings and inspect `model.converged_`,
  `model.n_iter_`, and `model.history_`. The progress bar shows the readout
  score and the convergence metric (`Change`) of each iteration; when a fit
  does not converge, `history_` shows which compared quantity keeps it above
  `tol`. Held-out metrics are not used as the stopping criterion.

## Training progress shows `Readout score n/a`

`n/a` indicates a non-finite or unreported readout score. Gaussian ridge and
fixed-readout models do not report a score. For Poisson ridge, the score is the
unpenalized negative expected log-likelihood per observed time step; for ARD,
it is the conditional evidence plus the precision-prior term
(Laplace-approximated for Poisson). These scores
have different scales and directions and should not be compared across
loading kinds. Non-finite posterior moments, loadings, or biases raise
`FloatingPointError`; the ridge score itself is not checked.

## Capacity: how large a problem fits on one device

The E-step's jitted input/output arguments scale as `trials * bins * L^2`, with
`L = 2 * sum(kernel.nple)` and `nple = order + 1`. XLA refuses to schedule a
computation whose arguments exceed its base limit, which on one L40S (46068 MiB)
is **38.13 GB**; the limit is reported as

```text
The byte size of input/output arguments (68345856004) exceeds the base limit (38134192537).
```

The usable bin count follows directly:

```text
bins_max = 3.813e10 / (trials * L^2 * 4)
```

Measured on `data/graf/array_5` (148 units, 3600 trials, order 2, `tau_bins=1`,
alpha=0.1, Poisson ridge, `max_iter=100`, seed 0, one L40S with
`XLA_PYTHON_CLIENT_ALLOCATOR=platform`):

| K | `L` | bins | jitted I/O args | bins_max | outcome |
|---|---|---|---|---|---|
| 8 | 48 | 256 | 8.5 GB | 1149 | fits, 3 iters, 317 s |
| 8 | 48 | 512 | 17.0 GB | 1149 | fits, 5 iters, 445 s |
| 8 | 48 | 1024 | 34.0 GB | 1149 | fits, 6 iters, 1001 s |
| 16 | 96 | 256 | 34.2 GB | 287 | fits, 4 iters, 1160 s |
| 16 | 96 | 512 | 68.3 GB | 287 | **fails**, exceeds the base limit |

Both failures and successes fall on the predicted side of `bins_max`, so the
ceiling is the base limit rather than free device memory: at K=16 / 512 bins XLA
first rejects the schedule and then also fails an actual 63.3 GiB allocation,
i.e. the problem does not become feasible merely by raising the limit. Reducing
trials or `K`, or fitting in chunks over the trial axis, is what changes it.

This limit is unrelated to the removed `CVHM.latent` full-state cache; shrinking
intermediate state does not move it.
