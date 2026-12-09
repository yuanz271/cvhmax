# Selecting Kernel Timescales

`CVHM` holds its GP kernels fixed during fitting: `sigma` is fixed to set the
latent prior scale (since scaling a latent is degenerate with scaling the
corresponding column of `C`), `order` is a discrete smoothness choice
(`0`, `1`, or `2`), and the main continuous hyperparameter to choose is the
timescale `rho` (and optionally an oscillation frequency `omega`).

When all latents can share one timescale, the simplest and most reliable method
is cross-validation over a small log-spaced `rho` grid using held-out
observations. When you expect **multiple timescales** (for example, slow trends
alongside fast responses) and want to discover which timescales are present
without implementing kernel optimization, use a **fixed multi-scale kernel bank
with ARD**.

## Why a Fixed Bank + ARD Is More Practical Than Learning `rho`

Optimizing kernel hyperparameters directly inside EM runs into four practical
obstacles on real time-series data:

1. **Overdispersion collapse:** Real count data often exhibit more bin-to-bin
   variability than an idealized Poisson model. Given an unconstrained `rho`,
   maximizing the training ELBO or marginal likelihood can push `rho` down
   toward `dt` so a fast latent absorbs single-bin overdispersion, improving
   training fit while hurting held-out prediction and interpretability.
2. **Non-stationarity:** Real sequences mix sharp transients with slow plateaus.
   A single learned stationary timescale is pulled toward whichever regime
   dominates the log-likelihood rather than the bands of scientific interest.
3. **Slow EM coupling on higher-order kernels:** An exact state-space EM M-step
   over `(rho, omega)` holds the smoothed state posterior fixed. For `order=1`
   and `order=2`, most state coordinates (derivatives and the complex realization's
   imaginary partner) are unobserved through `M`, so missing-information damping
   makes EM converge very slowly on `rho` and can trap `omega` near zero.
   (Frequency-domain Whittle approximations from marginal `(m, V)` are even
   weaker: they ignore off-diagonal temporal covariances, suffer spectral
   leakage and aliasing, and cannot handle masked or padded sequences.)
4. **Cost of profiled marginal likelihood:** Integrating out the unobserved
   state coordinates analytically via the forward-filter log-normalizer removes
   the EM slowdown, but differentiating through a `T`-step scan at every
   optimizer step adds substantial compute and reverse-mode tape memory on
   large datasets, and still requires rotational unmixing against `C` and a
   lower-bound prior against overdispersion collapse.

A **fixed multi-scale kernel bank + ARD** avoids all four issues using
machinery already built into `cvhmax`:

- **Hard floor against overdispersion:** `rho` cannot shrink below the fastest
  band you place in the bank.
- **Matched-filter selection:** When multiple fixed kernels compete for a
  shared signal, the two-filter smoother assigns higher signal-to-uncertainty
  ratio to the kernel whose prior spectrum matches the data; ARD then amplifies
  that loading column and shrinks mismatched bands toward zero.
- **No extra solver or tape memory:** Only the standard E-step and readout ARD
  M-step run, with full support for element-wise masks and padded sequences.
- **Joint rank and timescale screening:** Inspecting `model.params.alpha` after
  fitting reveals both how many latents are active and which timescale bands
  they occupy.

## Pipeline

### 1. Build a Compact Log-Spaced Bank

Pick 3–4 well-separated bands (roughly **3×–5× spacing** in `rho`) spanning the
range between a few time steps and a fraction of the sequence length, with 1–2
replicates per band. Adjacent Matérn kernels with tighter spacing have heavily
overlapping spectra and will split variance across neighbors.

Use `order=1` for screening: state dimension is $L = 2 K (\text{order} + 1)$,
so `order=1` keeps the $O(S \cdot T \cdot L^2)$ E-step memory 2.25× smaller
than `order=2` at the same bank size $K$.

```python
import jax.numpy as jnp
import numpy as np

from cvhmax import CVHM, HidaMatern, Params

dt = 0.05
bank_rhos = [0.05, 0.25, 1.25]  # 5x spacing, bounded above dt
reps = 2
kernels = [HidaMatern(order=1, rho=r) for r in bank_rhos for _ in range(reps)]
n_components = len(kernels)
```

If you also want to screen for a narrowband oscillation at a known frequency
range, add one or two oscillatory kernels (`omega > 0`) to the same bank.

### 2. Initialize Loadings Symmetrically Across All Slots

**Do not use the default Factor Analysis initialization for a multi-scale bank.**
Factor Analysis ignores time order and packs almost all variance into the first
few columns, leaving the remaining columns near zero. On the first EM
iteration, ARD's default `iterations=50` drives those weak columns to numerical
zero—an absorbing corner where the E-step returns zero latents and EM can never
recover them. Whichever kernels happen to occupy the leading slots then win
regardless of timescale.

Instead, supply an explicit `Params` with comparable random loadings across
every column so every band starts on equal footing:

```python
rng = np.random.default_rng(0)
n_features = y.shape[-1]

# Gaussian observations
obs_mean = np.sum(np.where(valid_y, y, 0.0), axis=(0, 1)) / np.sum(valid_y, axis=(0, 1))
obs_var = np.sum(
    np.where(valid_y, (y - obs_mean) ** 2, 0.0), axis=(0, 1)
) / np.sum(valid_y, axis=(0, 1))
init_params = Params(
    C=jnp.asarray(0.5 * rng.standard_normal((n_features, n_components))),
    d=jnp.asarray(obs_mean),
    R=jnp.diag(jnp.asarray(np.maximum(obs_var, 1e-3))),
)
```

For **Poisson** observations (every feature must have positive total observed
counts), initialize `d` to the log observed mean rate and use moderate random
loadings so initial log-rates stay well below `MAX_LOGRATE`:

```python
mean_rate = np.sum(np.where(valid_y, y, 0.0), axis=(0, 1)) / np.sum(valid_y, axis=(0, 1))
init_params = Params(
    C=jnp.asarray(0.2 * rng.standard_normal((n_features, n_components))),
    d=jnp.asarray(np.log(mean_rate)),
    R=jnp.asarray(0.0),
)
```

### 3. Screen with Gentle Inner ARD Updates

Lower ARD's inner fixed-point count from the default `50` to `5`–`10`
(`loading_config={"iterations": 5}`). This prevents ARD from pruning slots
before the E-step has had several EM iterations to route signal into the
matching timescale bands.

For very large datasets, run this screening stage on a random subset of
sequences (keeping all features observed) to keep runtime and memory small.

```python
screen = CVHM(
    n_components=n_components,
    dt=dt,
    kernels=kernels,
    params=init_params,
    observation="Gaussian",  # or "Poisson"
    loading="ard",
    loading_config={"iterations": 5},
    max_iter=40,
    min_iter=10,
    tol=0.01,
    cvi_iter=0,  # use e.g. 50 for Poisson
)
screen.fit(y, valid_y=valid_y, random_state=0)
```

### 4. Inspect Surviving Bands

Rank slots by `screen.params.alpha` (lower precision = more active) alongside
loading column norms `||C[:, k]||`:

```python
alphas = np.asarray(screen.params.alpha)
norms = np.linalg.norm(np.asarray(screen.params.C), axis=0)
for idx, (kern, alpha, norm) in enumerate(zip(kernels, alphas, norms)):
    print(f"slot {idx:2d} | rho={kern.rho:6.3f} | alpha={alpha:10.3g} | ||C||={norm:.4f}")
```

Look for a clear gap in `alpha` (typically one or more orders of magnitude) and
near-zero `||C[:, k]||` on pruned slots rather than applying a fixed universal
threshold, since absolute precision scales with the data and readout gain.

### 5. Refit a Lean Production Model

Once screening identifies the active timescale bands (and how many components
each band needs), discard the pruned slots and refit a compact `loading="ridge"`
model on the **full dataset** at your desired smoothness order (`order=1` or
`order=2`):

```python
selected_kernels = [
    HidaMatern(order=2, rho=0.25),
    HidaMatern(order=2, rho=1.25),
]
model = CVHM(
    n_components=len(selected_kernels),
    dt=dt,
    kernels=selected_kernels,
    observation="Poisson",
    loading="ridge",
)
model.fit(y_full, valid_y=valid_y_full, random_state=0)
```

Compare candidate kernel sets (including a single shared-`rho` baseline) on
held-out sequences or held-out features to verify that the multi-scale model
improves generalization.

## Practical Limits and Caveats

- **State-space memory:** Screening memory grows as $O(S \cdot T \cdot L^2)$
  with total bank size $K$. Keep `K` modest (e.g. 6–8 slots at `order=1`) and
  subsample sequences during screening if needed.
- **Between-band timescales:** If a true latent has a timescale midway between
  two adjacent bands, its power may split across both bands; treat the bank as
  identifying the relevant *regime*, not as a continuous point estimator.
- **Poisson Laplace ARD cost and sparsity:** Poisson ARD differentiates the
  readout objective per feature via damped Newton steps, which is heavier than
  Gaussian ARD on large `(S * T, N)` tables, and very sparse counts narrow the
  precision gap between active and inactive columns. Screening on a subset of
  sequences (or starting from a coarse shared-`rho` held-out grid when only one
  timescale is needed) is often faster.
- **When a single shared `rho` is enough:** If you do not need distinct
  timescales per latent, fitting a small grid of 4–6 log-spaced `rho` values
  with `loading="ridge"` and selecting by held-out predictive log-likelihood is
  simpler, faster, and directly optimizes generalization.
