# Fresh-start E-step accuracy

Status: resolved in `0.6.3` (with known limitations noted below). `fit` carries
pseudo-observations between EM E-steps, and both the final E-step and `infer`
start afresh with damped warm-up and inner early stopping.

## W_160429: disjoint train/test probe

Seed 2026 selects 48 training and 12 test trials from the extended session;
features with no training counts are excluded (521 remain). The model is
Poisson ridge (`K=8`, order 2, `rho=0.224 s`, `alpha=0.1`, `cvi_iter=20`). The
fit uses `lr=0.5`, 16 iterations. The same fit at `lr=1` failed with a
non-finite posterior at iteration 4 in this run.

On four held-out trials, the public `infer` at defaults (`lr=1`, 20 CVI steps,
including the undamped forward-filter warm-up) returns finite results, but its
observed-bin relative mean errors are 0.54, 1.03, 0.039 and 0.57 against a
fixed-readout reference. The corresponding covariance errors are 0.11, 0.32,
0.29 and 0.29. Errors are per-trial Frobenius norms divided by the reference
norm over observed bins. The reference is an `lr=0.1` run at 800 steps in
float64; at step 800 its maximum per-time normalized changes in mean and
covariance are `2e-11` and `2e-12`, respectively.

Damping the first update **and** subsequent updates to 0.5 reduces the error:
at 40 steps its worst mean and covariance errors against that reference are
0.0014 and 0.014. However, it does not converge: at step 800, the maximum
per-time relative changes are 0.024 and 0.034. Damping to 0.25 still leaves
changes of 0.0037 and 0.0064 after 800 steps. Damping to 0.1 removes the
oscillation on these four trials: in float64 at 400 steps, the maximum changes
are `1.9e-6` and `1.8e-7` and the worst reference errors are `5.0e-6` and
`3.3e-6`. Float32 at 400 steps has maximum changes `3.6e-4` and `5.7e-6`, and
similar reference errors. These are empirical checks, not a convergence proof.

At a readout fitted using the full session, reducing the initial variance in
`Poisson.initialize_info` from `I` to `0` or `0.1 I` did not eliminate the
large fresh-start errors in the selected difficult trials. The proposed
variance-only fix is therefore insufficient. Damping must include the
forward-filter warm-up: leaving it undamped, then using `lr=0.5`, stayed far
from the reference after 80 iterations on those trials.

## 500-step inference timing

Measured `CVHM.infer` directly on four of the held-out trials above, with shape
`(4, 344, 521)`, `K=8`, float32, and four OpenBLAS/OMP threads. Calls were
synchronized before timing. On an L40S GPU at full matmul precision, 20 steps
took 3.7 s on a repeated call and 500 took 83 s; on CPU, they took 8.9 s and
271 s, respectively. These are single-run timings on this dataset; compilation
made the first 20-step call slower.

More steps alone are insufficient for this readout. With the existing
undamped warm-up and `lr=1`, at 500 steps the four observed-bin mean errors
against the reference were approximately 0.006, 0.018, 0.039, 0.037, and
covariance errors 0.073, 0.206, 0.284, 0.261. Errors are per-trial relative
Frobenius norms. A prototype that damps both the initial warm-up and all
subsequent updates to `lr=0.1` took 83 s for 500 steps on the same GPU and
matched the float64 800-step reference to within `3e-6` in mean and `1e-6` in
covariance on these four trials. It is not the current `infer` implementation,
and this single comparison does not guarantee convergence on other data.

## Ordered checks: convergence, speed, consistency, annealing

### Independent variational reference

For a single Poisson count with one latent, prior variance `P`, loading `c`,
intercept `d`, and count `y`, a Gaussian approximation with mean `m` and
variance `v` has the stationary equations
`r = exp(c*m + d + c*c*v/2)`, `m = P*c*(y-r)`, and
`v = 1/(1/P + c*c*r)`. Eliminating `m` and `v` gives a strictly monotone
scalar equation in `log(r)`; its root is an independent reference for the
Gaussian variational optimum, not the true non-Gaussian posterior. The
negative Gaussian ELBO is strictly convex in `(m, v)` for this case with the
rate cap inactive at the optimum.

Six scalar synthetic cases were checked in float64 against this reference.
In the case `P=1.00001, c=4, d=-3, y=10`, the reference is
`m=1.3045, v=0.0064192`. Current fresh inference (`lr=1`) has absolute mean
error about 24 after 20 steps, 4.4 after 100, and `4e-12` after 500. The
prototype with fixed `lr=0.5` on both warm-up and inner updates has mean
error `5e-5` after 20; the candidate `lr_t=0.5/sqrt(t+1)` has errors 0.83,
0.0013, and `6e-8` at 20, 100, and 500 steps. The manually evaluated current
path was checked against public `infer` on this fixture. These are selected
fixtures, not general convergence guarantees.

### Held-out convergence and speed

On all 12 held-out W_160429 trials from the above split, with the same fixed
readout, the 400- versus 800-step float64 `lr=0.1` references differ by at
most `5e-6` in mean and `3.3e-6` in covariance (per-trial relative Frobenius
norms on observed bins). They are settled CVI approximations, not ground
truth.

Float32 GPU results at equal step counts, with an L40S and full matmul
precision, are below. Errors are the maximum across held-out trials of those
per-trial relative errors against the 800-step reference. Prototype warm-up
uses the same damping as the first inner update; the current method uses its
existing undamped warm-up. Timings are cumulative, include initial tracing and
compilation, and are single runs.

| Method | Steps | Max mean error | Max covariance error | Time |
|---|---:|---:|---:|---:|
| Current `lr=1` | 20 / 100 / 500 | 1.41 / 0.54 / 0.060 | 0.37 / 0.34 / 0.31 | 7.9 / 21.7 / 90.5 s |
| Fixed `lr=0.5` | 20 / 100 / 500 | 0.27 / 0.0015 / 0.0019 | 0.12 / 0.021 / 0.028 | 5.7 / 19.6 / 88.4 s |
| Fixed `lr=0.1` | 20 / 100 / 500 | 0.90 / 0.41 / `4e-6` | 0.72 / 0.18 / `1e-6` | 5.6 / 19.5 / 88.4 s |
| `0.5/sqrt(t+1)` | 20 / 100 / 500 | 0.86 / 0.41 / 0.0020 | 0.62 / 0.19 / 0.0015 | 5.6 / 19.5 / 88.3 s |

At 500 steps the maximum per-time normalized undamped site residuals were
approximately 694, 12.5, `2.9e-4`, and 0.023, respectively. Small posterior
changes are not themselves a guarantee that the site fixed point is solved.
The annealing candidate is slower than fixed `lr=0.1` on the real fixture and
some independent scalar fixtures; it is not a proven improvement. The single
schedule was tested as proposed, not selected by searching the session.

### Training-set consistency

In the warm-final-posterior experiment, a fit to the same 48 training trials
(`lr=0.5`, default outer convergence settings) reported `converged_=True`
after three EM iterations. For four training trials, its continued posterior
and fresh `infer` used the identical final readout but disagreed on observed
bins. This comparison characterizes the warm-final variant; the current
`fit` instead starts its final E-step afresh to match `infer`:

| Fresh `infer` steps | Per-trial mean differences from `fit` | Covariance differences |
|---|---|---|
| 20 | 0.32–3.50 | 0.10–0.60 |
| 100 | 0.16–3.15 | 0.06–0.57 |
| 500 | 0.004–1.79 | 0.032–0.43 |

Against a damped 800-step float64 reference for this fixed readout, the fit's
mean errors were 0.002–0.003 and covariance errors 0.022–0.076; the reference
at 400 and 800 steps differed by at most `2e-5`. The fresh inference warm-up
remains undamped even though this model's `lr=0.5`. This is a case study, not a
claim that `fit` is exact: the outer stopping rule checks parameter change,
not whether the inner posterior has settled.

## Long padded stretches

In the full-session comparison, most full-array error and the largest posterior
means occurred in padding after trials ended. On trial 64 (210 of 344 bins
observed), the cold-start posterior reached `|m|=6.65` in padding versus `5.0`
inside; a continued, damped posterior had `2.77` and `3.54`. Whether propagation
through long unobserved stretches is ill-conditioned, or simply reflects the
unconverged in-trial posterior, remains untested. Do not assume a masked gap is
padding: internal missing observations are also permitted by the data model.

## Next decision

An inference convergence check should consider both posterior mean and
covariance, and should not hide a single bad trial in a batch aggregate. It is
a numerical stopping diagnostic, not a proof of posterior accuracy. A bounded
solve must report non-convergence explicitly; the test-set experiment shows
that 20 fixed steps and `lr=0.5` are not reliable defaults on every readout.

Choose the accuracy/runtime budget and API before changing `infer`: in this
one case a fixed `lr=0.1` takes hundreds of inner iterations, while stronger
damping yields a persistent cycle. A possible adaptive damping strategy must
be tested against both the held-out session and small synthetic fixtures; the
maximum budget must be visible to callers. Do not select an iterate using the
readout score or claim ELBO monotonicity. Keep `fit`'s `lr` and E-step behavior
separate from any fresh-inference policy.

## Literature on step size

- Khan and Lin, *Conjugate-Computation Variational Inference* (AISTATS 2017),
  [Theorem 1 and equation 12](https://arxiv.org/html/1703.04265v2), derive a
  natural-parameter site update that averages the previous site and the new
  expected-likelihood gradient with step size `beta_t`. With exact gradients
  and `beta_t=1`, they identify NC-VMP as a special case. Their convergence
  discussion is conditional on regularity and step-size assumptions; it does
  not establish a universally safe learning rate for this implementation.
- Knowles and Minka, *Non-conjugate Variational Message Passing* (NeurIPS
  2011), [section 3](https://papers.nips.cc/paper/4407-non-conjugate-variational-message-passing-for-multinomial-and-binary-regression),
  show the link between fixed points and variational stationarity and note
  that the fixed-point updates need not improve the objective at every step;
  they report convergence problems requiring damping.

No literature-derived schedule has yet been selected for this model. The
Poisson implementation's capped exponential and finite-iteration E-step are
additional details to account for before applying generic convergence claims.

## Resolution (0.6.3)

Implemented in `0.6.3` (PR #16):

- The fresh-start forward-filter warm-up now uses the configured `lr` rather
  than hardcoded `1.0`.
- Defaults changed to `lr=0.5`, `cvi_iter=50`, and `cvi_tol=1e-3`, with inner
  early stopping on the largest per-time relative change across both `m` and
  `V` over all sequences.
- `CVHM.infer(y, valid_y=None, *, max_iter=None, tol=None, lr=None)` exposes
  per-call overrides without mutating the model; `fit` runs a fresh final
  E-step matching `infer` and records inner `cvi_iter` and `cvi_change` in
  `history_`.
- Derived the local stability mechanism: for a unit with loading $c_n$, the
  variance–rate feedback loop has gain $-\frac{1}{2} a_n q_n$ where
  $a_n = \lambda_n c_n^\top V c_n \in (0, 1)$ and $q_n = c_n^\top V c_n$,
  giving critical step size $\mathrm{lr} < 2 / (1 - \mu_{\min})$. On W_160429
  ($\mu_{\min} = -7.23$, threshold `0.243`), `model.infer(..., max_iter=200,
  lr=0.2)` settled in 112 steps with max mean/covariance error `0.0010 / 0.0007`.

Deferred / accepted limitations:

- `infer()` still returns `(m, V)` only and does not expose whether `max_iter`
  was reached without meeting `tol`.
- Extreme readouts with $\mu_{\min} < -3$ still require an explicit `lr`
  override rather than an adaptive damping rule.
- Propagation conditioning over long masked/padded stretches has not been
  tested separately from the undamped cold-start overshoot.
