# Fresh-start E-step accuracy

Status: open. Found while diagnosing the W_160429 stall (s41593-023-01445-x,
476 trials x 344 bins x 523 units, Poisson ridge, K=8, order 2, rho 0.224 s,
float32 on GPU at full matmul precision).

## Problem

`fit` continues each E-step from the previous one, but `infer` on a test set
has nothing to continue from and starts afresh with `cvi_iter` steps. At the
readout of a continued fit (iteration 16), a fresh E-step's posterior mean,
against the continued fit's converged posterior on observed bins, has
relative error:

| steps | `lr = 1.0` | `lr = 0.5` |
|---|---|---|
| 20 | 4.98 | 4.87 |
| 150 | 3.53 | 4.55 |
| 300 | 1.55 | 3.52 |
| 600 | 8.4e-3 | — |

Five trials carry 91% of the error. On a small fixture (80 steps, 8 features)
a fresh start converges to machine precision in 40 steps at `lr = 1.0` and 80
at `lr = 0.5`, so the slowness is specific to some problems.

## Long padded stretches

In the same comparison most of the full-array error, and the largest posterior
means, sat in the padding after a trial ends, where every observation is masked
and the posterior should relax towards the prior. On trial 64 (210 of 344 bins
observed) the fresh-start posterior reached |m| = 6.65 in the padding against
5.0 inside the trial; the converged posterior had 2.77 and 3.54. Whether the
information-form propagation over long unobserved stretches is ill-conditioned
in float32, or only reflects the unconverged in-trial posterior, is untested.

## Hypotheses and checks

- `Poisson.initialize_info` expands at `m = 0, V = I`, which inflates the
  expected rate `exp(eta + c^T V c / 2)` by `exp(|c_n|^2 / 2)` per unit. Check:
  per-trial fresh-start error after 20 steps against firing rate and `|C|`,
  then repeat with the expansion at a small `V`.
- Padding: compare float32 and float64 posteriors over padded bins at a fixed
  readout, and a trial truncated to its observed bins against the padded one.

## Constraints

- A fix must not slow the continued E-steps in `fit`.
- `lr` stays 1.0 until a fresh start converges quickly; damping (`lr = 0.5`)
  removes a late period-2 oscillation of about 0.9% of the posterior norm in
  `fit`, but halves fresh-start convergence speed.
