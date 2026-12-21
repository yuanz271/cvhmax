# Changelog

## Unreleased

## 0.7.1

### Fixed

- Replaced the double-`F`-inversion information-filter prediction in
  `filtering.predict` with the algebraically equivalent Woodbury–Joseph form
  (`S = Z + Fᵀ P F`, `K = P F S⁻¹`, `L = I - K Fᵀ`,
  `Zp = K Z Kᵀ + L P Lᵀ`, `zp = K z`), eliminating numerical blowup and loss of
  positive-definiteness at moderate-to-large `dt / rho` and supporting singular
  or zero transition matrices with 1 solve instead of 3 (#21).
- Scaled zero-lag jitter `HidaMatern.s` proportionally to the stationary
  diagonal (`s * diag(Re(diag(K_raw(0))))`), restoring physical time-unit and
  amplitude invariance across derivative states, and enforced exact Hermiticity
  of `K(0)` at zero lag (#21).
- Centered per-feature observations in `Gaussian.loading_terms` (restoring the
  shift to the flat-prior bias in solvers), eliminating catastrophic
  cancellation in `ard_evidence` under nonzero observation baselines (#21).
- Added a `MAX_NEWTON_STEP` trust-region cap and non-finite loss masking in
  `ard_fit_laplace` so Poisson ARD Newton updates escape flat curvature above
  `MAX_LOGRATE` and ignore `NaN` candidate losses (#21).
- Validated `n_components >= 1`, finite `dt > 0`, and
  `len(kernels) == n_components` in `CVHM.__post_init__`, and masked `y` with
  `valid_y` in `Poisson.check_ard_fit` (#21).
- Fixed the complex auxiliary kernel formula in `docs/algorithms.md`
  (`exp(i * omega * tau)`).

### Improved

- Unified `ard_fit_conjugate`, `ard_fit_laplace`, and `ard_evidence` on single
  Cholesky factorizations, removed the redundant `alpha_arg` path in favor of
  `params.alpha`, and added an optional `rng` parameter to `sample_matern`
  (#21).

## 0.7.0

### Improved

- When fitting with heterogeneous `kernels` and no caller-supplied `params`,
  `CVHM.fit` now applies a Haar orthogonal rotation to the FA-initialized
  loadings `C` (seeded by `random_state`), preserving `C C^T` while removing
  Factor Analysis's slot-order bias in multi-scale kernel banks.

### Removed

- Removed `cvhmax.hp` (experimental Whittle hyperparameter estimator).
- Removed the `+ 0.5` pseudo-count in `Poisson.initialize_params`; Poisson
  initialization now computes `mean_rate = sum(y) / counts` directly and raises
  `ValueError` if any feature has zero observed total counts.
- Removed the `[cuda12]` optional dependency extra from `pyproject.toml`;
  `cvhmax` depends only on `jax>=0.4.38`, leaving backend selection (e.g.
  `jax[cuda13]`, `jax[cuda12]`, `jax[tpu]`) to the user's environment.

## 0.6.5

### Removed

- Removed `CVHM.latent` (the full state-space precision cache `(z, Z)`),
  eliminating the end-of-fit full-state smoothing pass and its device memory
  allocation. Callers read latent means and covariances from `CVHM.posterior`.

### Improved

- Substantially reduced intermediate device memory usage during `CVHM.fit`,
  `CVHM.infer`, `bifilter`, and Poisson readout optimization (#18), allowing
  larger sequence/time problems to run on a single device:
  - State-to-latent projection (`sde2gp` and E-step smoothing) now reuses a
    single Cholesky factorization instead of separate LU and matrix-inversion
    passes.
  - E-step warm-up, smoothing, and CVI iterations project directly to latent
    moments per step without materializing full state-space precision arrays.
  - Poisson readout optimization avoids materializing per-step loading
    outer products across all time steps.

## 0.6.4

### Fixed

- Pinned full IEEE-754 matmul precision (`jax.default_matmul_precision("highest")`)
  around `CVHM.fit`, `CVHM.infer`, and `filtering.predict` (joining kernel
  dynamics in `hm.py`). On Ampere/Ada/Hopper GPUs, default 10-bit TF32 matmuls
  destroyed positive-definiteness in order-2 information filtering on iteration
  1; GPU float32 fitting and inference now run cleanly without setting
  `JAX_DEFAULT_MATMUL_PRECISION=highest`.

## 0.6.3

### Added

- `CVHM.history_`: per-iteration readout score, convergence metric, each
  compared change (`gram_change`, `bias_change`, `noise_change`, and for ARD
  `loading_change` and `log_alpha_change`), and inner E-step diagnostics
  (`cvi_iter`, `cvi_change`). The progress bar also shows the metric as
  `Change`.
- Inner CVI early stopping via `CVHM.cvi_tol` (default `1e-3`): E-steps stop
  once the largest per-time relative change in posterior mean and covariance
  falls to or below `cvi_tol`, up to `cvi_iter` (default `50`). `CVHM.infer`
  also accepts per-call `max_iter`, `tol`, and `lr` overrides without mutating
  the model.

### Changed

- Changed default CVI step size `lr` from `1.0` to `0.5` and raised the default
  `cvi_iter` cap from `20` to `50` (with `cvi_tol = 1e-3` early stopping, easy
  steps exit well before the cap while damped updates avoid undamped
  oscillations on stiffer Poisson readouts). Poisson fit results change;
  Gaussian results are unchanged.
- During EM, each E-step after the first continues from the previous E-step's
  pseudo-observations and posterior instead of restarting from
  `initialize_info`. The final posterior still starts afresh, like `infer`, so
  both agree on the training data under the same settings. On a 476-trial,
  523-unit Poisson session the restarted fit did not meet `tol` in 50 iterations,
  while the continued fit decreased its readout score monotonically and stopped
  after 17. Poisson results change; Gaussian results are unchanged.
- The fresh-start forward-filter warm-up now uses the configured `lr` instead
  of hardcoded `1.0`, so damping applies from the first update.
- `Gaussian.update_pseudo` returns the exact information for the current
  readout instead of its input, as continued E-steps require.
- `fit` stops with `FloatingPointError`, naming the iteration, as soon as the
  posterior or the fitted loadings and biases become non-finite, for every
  loading kind. Before, a ridge or fixed fit that went non-finite ran to
  `max_iter` and returned a non-finite posterior.
- Extracted pure jitted inference steps (`_e_step`, `_m_step`, `lift`,
  `project`, `sde2gp`) into `cvhmax.inference` (package-root exports
  `from cvhmax import lift, project` are unchanged) and moved `ReadoutChange` /
  `readout_change` into `cvhmax.readout` next to `Params`.
- Supplied `params` must have finite `C` and `d`; `CVI.check_params` checks it.

## 0.6.2

### Changed

- Replaced the monolithic `jax.lax.while_loop` and `jax.debug.callback` in
  `CVHM.fit` with a Python outer EM loop calling cached, module-level
  `@jax.jit` E- and M-steps (plus jitted kernel dynamics and Poisson
  initialization). Compiled steps are now reused across fits of the same shape,
  shared by the post-loop posterior pass and `CVHM.infer`, and no longer require
  a CPU host device for progress callbacks on GPU-only runs.
- Lowered the default `max_iter` from 200 to 100. Fits stop on the convergence
  criterion, so this only lowers the cap; a fit that needs more now has to ask
  for it.

## 0.6.1

### Added

- float32 support. The kernel compute dtype follows the session's precision
  instead of requesting float64, which JAX only truncated in a 32-bit session,
  so `JAX_ENABLE_X64=0` no longer warns on every kernel call. Mixed precision
  (float64 blocks, float32 outputs) is unchanged when x64 is enabled. The test
  suite passes in float32 on CPU, and on a GPU at full matmul precision.
- Kernel dynamics are computed at full matmul precision. The process noise
  `K(0) - K(t) K(0)^{-1} K(t)^H` subtracts nearly equal covariances, and TF32
  matmuls turned it indefinite on a GPU even with the default jitter. The rest
  of a float32 GPU pipeline still inherits TF32 rounding, so set
  `JAX_DEFAULT_MATMUL_PRECISION=highest` there to match float64 within the
  documented accuracies.
- float32 requires a non-zero `HidaMatern(s=...)`, the default `1e-5`: with
  `s=0` the process noise loses positive definiteness at small `dt`.

## 0.6.0

### Breaking changes

- Removed the loading-estimator classes. `CVHM(estimator=..., estimator_config=...)`
  becomes `CVHM(loading="ridge" | "ard" | "fixed", loading_config=...)`, and
  `Estimator`, `RidgeEstimator`, `ARDEstimator` and `FrozenEstimator` are no
  longer exported. The observation model now owns its readout M-step, because
  the conditional loading distribution depends on the data term; `Gaussian` and
  `Poisson` implement the three loading kinds, and `CVI.supported_loadings`
  declares which are available.
- Moved `Params` and `LoadingTerms` to `cvhmax.readout`, next to the code that fills
  them; neither is exported from `cvhmax.utils` or `cvhmax.cvi` any more.
- Removed `poisson_cvi_step_stats`. The inference loop has used the
  latent-space `poisson_cvi_step_stats_latent` since the move to latent space; the
  state-space variant was only reachable from tests.
- Bumped the archive format version to 3. Manifests record `loading` and
  `loading_config` in place of `estimator` and `estimator_config`.

### Added

- Added Poisson support to ARD using a Laplace approximation for the loading
  M-step while retaining CVI for latent inference.
- Added `cvhmax.readout` with the shared readout fitting functions: penalty,
  conjugate solve, ridge fit, both ARD fits, and the loading evidence.

### Changed

- Split `cvhmax.cvi` by observation model: `Gaussian` is in `cvhmax.gaussian`, and
  `Poisson` with `MAX_LOGRATE` and its numerics is in `cvhmax.poisson`. `CVI` and
  the shared Factor Analysis start stay in `cvhmax.cvi`. `from cvhmax import
  Gaussian, Poisson` is unchanged.
- Moved `TAU = 1e-6` from `cvhmax.cvi` to `cvhmax.utils` as the single diagonal
  jitter for numerical positive-definiteness. It damps the loading Hessian in the
  new Laplace ARD path and is the default of `sample_matern`, which already used
  `1e-6`.
- Raised the default number of inner CVI iterations from 5 to 20. Poisson
  inference may be more accurate at additional computational cost; set
  `cvi_iter` explicitly to choose a different count.
- Renamed the training progress label to `Readout score`, since ARD reports
  evidence rather than a negative expected log-likelihood.

## 0.5.1

### Fixed

- Fixed a runaway in the Poisson readout fit. Since 0.4.0 the objective clipped the
  rate at `MAX_LOGRATE` but not the `y * lin` term, so once an optimiser step
  crossed the cap the objective fell without limit. On a 2-sequence, 20-feature
  test problem, initialization returned a bias of order `1e34`. The rate now
  continues along its tangent beyond the cap, which leaves the objective
  unchanged wherever the cap is inactive.

## 0.5.0

### Breaking changes

- Replaced `CVI.update_readout` with `Estimator.estimate` and added estimator
  fields to `CVHM`, changing positional constructor arguments. #12
- Changed the archive format to version 2, recording estimator configuration and
  optional `Params.alpha`. Version 1 archives are rejected. #12
- Changed the default CVI step size from `lr=0.1` to `lr=1.0` and replaced the
  Poisson loading penalty `gamma=1.5` with ridge precision `alpha=0.1`. #12

### Added

- Added `RidgeEstimator`, `FrozenEstimator`, and `ARDEstimator`, selected by
  `CVHM(estimator=...)`, and exported them at the package top level. #12
- Added Gaussian ARD with per-latent evidence-fitted loading precisions, a weak
  Gamma prior, and jointly fitted observation variances. ARD requires each
  feature to have more than `n_components + 1` observed time steps. #12
- Added `examples/demo_ard.py` to compare ridge and ARD on synthetic data. #12

### Changed

- Changed convergence detection to use a loading Gram comparison computed with
  reduced matrices; ARD additionally checks loading-basis and precision changes.
  The revised normalization avoids suppressing small loading changes. #12
- Applied the same Gaussian-prior precision to Poisson and Gaussian loadings,
  without penalizing the bias. Ridge reports its configured `Params.alpha`, and
  Poisson training reports the unpenalized readout objective. #12
- Made array-valued estimator configurations JSON-serializable and restricted
  archived estimators to the supported built-in classes. #12

### Fixed

- Warm-started ARD from fitted precisions and rejected invalid precision, variance,
  evidence, and insufficient-observation cases instead of silently fitting an
  invalid model. #12

## 0.4.0

### Changed

- Raised the default `max_iter` from 10 to 200. Fits stop on the convergence
  criterion, so this only lifts the cap; a converged Poisson fit on the
  two-sequence test problem needs about 100 outer iterations.
- Corrected the Poisson readout objective to the exact negative expected
  log-likelihood. It had applied the posterior-variance correction to the count
  term as well as the rate, which rewarded inflating `C`: on a two-sequence
  problem `||C||` grew from 2.8 to 21.8 over 400 iterations along the latent-scale
  gauge without converging. The exact objective converges in under 100
  iterations with stable scale.
- Changed the Poisson readout loading penalty from the L2 norm `‖C‖` to the
  squared L2 norm `‖C‖²`. The norm penalty has a constant-magnitude gradient, so
  it either left the fit unchanged or drove the loading matrix to exactly zero;
  the squared penalty shrinks smoothly and monotonically. The default `gamma`
  drops from 10.0 to 1.5 so the effective strength is unchanged: the old
  gradient magnitude was `gamma`, the new one is `2 * gamma * ‖C‖`.

## 0.3.0

### Breaking changes

- Restricted Gaussian observation noise to positive diagonal covariance.
- Renamed `pad_trials` and `unpad_trials` to `pad_sequences` and
  `unpad_sequences`; the unpadding keyword is now `sequence_lengths`.
- Renamed `trial_info_repr` to `sequence_info_repr`, `bin_info_repr` to
  `step_info_repr`, and `poisson_trial_nell` to `poisson_readout_objective`.
  The Poisson CVI `*_bin_stats` helpers are now `*_step_stats`.

### Added

- Added broadcastable element-wise observation masks for fitting and inference,
  while retaining time-step masks shaped `(sequences, time)`.
- Added a synthetic two-sequence VdP example with partially overlapping features.

### Changed

- Updated the Gaussian readout using masked posterior second moments.
- Recomputed the final posterior after fitting so it matches the final readout.
- Removed loading normalization from Gaussian and Poisson readouts and the
  convergence metric. Fixed GP kernels set the latent prior scale, and fitted
  loadings retain observation-specific gains.

## 0.2.1

### Added

- Added mandatory EM convergence detection with configurable tolerance,
  minimum iterations, patience, and post-fit diagnostics.
- Added GLM loading convergence comparison up to the latent orthogonal rotation
  gauge.

### Fixed

- Hardened convergence and serialized-parameter validation, including
  observation-specific `R` shape checks and strict iteration settings.
- Simplified positive numerical and serialization test coverage.

### Documentation

- Clarified research-code priorities and validation practices for agents.

## 0.2.0

### Breaking changes

- Removed the unvalidated symbolic kernel generator and its `kergen`
  dependency. Built-in Hida–Matérn state-space kernels now support orders 0,
  1, and 2.
- Removed the multi-device batch sharding path from `CVHM.fit`.

### Added

- Added optional CUDA 12 JAX installation through `cvhmax[cuda12]`.
- Added opt-in CUDA integration and CPU–GPU parity tests.
- Added `CVHM.get_config()`, `CVHM.from_config()`, `CVHM.save()`,
  `CVHM.load()`, and `CVHM.infer()`.
- Added a single-archive, data-only model format using JSON metadata and
  Equinox parameter serialization; posterior and latent caches are excluded.

### Fixed

- Replaced deprecated `optax.tree_utils.tree_l2_norm` with
  `optax.tree_utils.tree_norm`.
