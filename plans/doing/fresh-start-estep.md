# Fresh-start E-step accuracy

Status: open. `fit` carries pseudo-observations between E-steps, but `infer`
starts afresh for new sequences. Its fixed `cvi_iter` count provides no
convergence diagnostic.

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
