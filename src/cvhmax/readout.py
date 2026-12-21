"""Readout fitting: penalty convention, solvers, and loading evidence.

These are pure functions over a likelihood's data term. The observation model
decides *which* fit to run, per loading kind; the mechanics live here so the
same code serves every observation model, and nothing here depends on the
observation model's class.

All functions expect leading sequence and time axes already collapsed by
:func:`flattened`; the readout is fitted per feature across all observed steps.
"""

import math
from collections.abc import Callable
from typing import Any, Literal, NamedTuple

import equinox as eqx
import jax
import numpy as np
from jax import Array, numpy as jnp, scipy as jsp

from .utils import TAU, lbfgs_solve

#: ``(params, y, valid_y, m, V, penalty) -> scalar`` as ``CVI.readout_objective``.
ReadoutObjective = Callable[..., float | Array]

# Work per Laplace precision update. Three damped Newton steps track the moving
# loading mode closely enough that the MacKay step sees a settled curvature;
# nine further steps refine the mode once, before the evidence is evaluated. A
# halving ladder of fifteen scales is enough backtracking for the objectives
# these readouts expose.
NEWTON_STEPS_PER_UPDATE = 3
EVIDENCE_SETTLE_STEPS = 9
BACKTRACKING_STEPS = 15
# Cap per-step Newton displacement norm so flat curvature (e.g. above
# MAX_LOGRATE) cannot overshoot the entire halving ladder and stall updates.
MAX_NEWTON_STEP = 10.0

# Failure codes reported by ``CVI.readout_failure``; ``READOUT_OK`` is healthy.
READOUT_OK = 0
NONFINITE_VARIANCE = 1
NONFINITE_PRECISION = 2
NONFINITE_EVIDENCE = 3
NONFINITE_READOUT = 4
FAILURE_MESSAGES = {
    NONFINITE_VARIANCE: "Gaussian observation variance became non-positive or non-finite",
    NONFINITE_PRECISION: "ARD loading precisions became non-positive or non-finite",
    NONFINITE_EVIDENCE: "ARD evidence became non-finite",
    NONFINITE_READOUT: "readout loadings or biases became non-finite",
}

#: How the readout loadings are fitted. Keep in step with :data:`DEFAULTS`.
Loading = Literal["ridge", "ard", "fixed"]

# Per-kind defaults. ``alpha`` is held fixed for ridge and fixed readouts and is
# only a starting point for ARD, so the two kinds keep their own default.
DEFAULTS: dict[Loading, dict[str, Any]] = {
    "ridge": {"alpha": 0.1},
    "ard": {"alpha": 1.0, "alpha_shape": 1.0 + 1e-6, "alpha_rate": 1e-6, "iterations": 50},
    "fixed": {"alpha": 0.1},
}


class Params(eqx.Module):
    """Container of readout parameters.

    Shared by the built-in Gaussian and Poisson readouts. CVHM's convergence
    metric compares ``C``, ``d``, and ``R``; ARD also compares the loading
    basis and ``alpha``.

    Attributes
    ----------
    C : Array
        Loading matrix with shape ``(obs_dim (N), latent_dim (K))``.
    d : Array
        Bias vector with shape ``(obs_dim (N),)``.
    R : Array
        Diagonal Gaussian observation covariance with shape ``(N, N)``.
        For Poisson readouts, the scalar sentinel ``jnp.asarray(0.0)``.
    alpha : Array or None
        Loading precisions with shape ``(latent_dim (K),)`` when supplied by
        the loading kind, otherwise ``None``. For ARD, a large value
        indicates stronger shrinkage of a loading column; the precision ranking
        can help assess effective dimensionality but does not guarantee the
        true rank.
    """

    C: Array
    d: Array
    R: Array
    alpha: Array | None = None


class LoadingTerms(NamedTuple):
    """Conjugate representation of a readout's dependence on ``(d, C)``.

    The expected readout log-likelihood is ``-0.5 beta' precision beta
    + beta' linear`` up to terms independent of ``beta = [d, C]``, which is what
    makes a Gaussian loading prior conjugate and lets a fit integrate
    the loadings out rather than profile them. The bias is index 0.

    Attributes
    ----------
    precision : Array
        Shape ``(features (N), K + 1, K + 1)``.
    linear : Array
        Shape ``(N, K + 1)``.
    counts : Array
        Observed count per feature, shape ``(N,)``.
    squared : Array
        Sum of squared (centered) observations per feature, shape ``(N,)``,
        needed for the data-dependent Gaussian normalisation.
    offset : Array
        Per-feature observation shift subtracted before forming ``linear`` and
        ``squared``, shape ``(N,)``. Solvers restore it to the unpenalised bias
        column; the flat-bias evidence is invariant to this shift.
    """

    precision: Array
    linear: Array
    counts: Array
    squared: Array
    offset: Array


def flattened(
    y: Array, valid_y: Array, m: Array, V: Array
) -> tuple[Array, Array, Array, Array]:
    """Collapse sequence and time into one axis."""
    y = y.reshape(-1, y.shape[-1])
    valid_y = valid_y.reshape(y.shape)
    m = m.reshape(-1, m.shape[-1])
    V = V.reshape(-1, *V.shape[-2:])
    return y, valid_y, m, V


def loading_settings(
    loading: Loading, config: dict | None, n_latents: int | None = None
) -> dict[str, Any]:
    """Merge user configuration over the defaults for one loading kind.

    Parameters
    ----------
    loading : str
        Loading kind, one of :data:`DEFAULTS`.
    config : dict or None
        Overrides for the kind's defaults.
    n_latents : int, optional
        When given, a per-column ``alpha`` must have exactly this length.
    """
    if loading not in DEFAULTS:
        raise ValueError(
            f"unknown loading kind {loading!r}; expected one of {sorted(DEFAULTS)}"
        )
    defaults = DEFAULTS[loading]
    settings = {**defaults, **(config or {})}
    unknown = set(settings) - set(defaults)
    if unknown:
        raise ValueError(
            f"unknown loading_config keys for {loading!r}: {sorted(unknown)}"
        )

    alpha = np.asarray(settings["alpha"], dtype=float)
    if alpha.ndim > 1:
        raise ValueError("alpha must be a scalar or one value per latent column")
    if n_latents is not None and alpha.shape not in ((), (n_latents,)):
        raise ValueError(
            f"alpha has shape {alpha.shape}; expected a scalar or ({n_latents},)"
        )
    positive = loading == "ard"
    if not np.all(np.isfinite(alpha)) or np.any(alpha < 0) or (positive and np.any(alpha == 0)):
        bound = "positive" if positive else "non-negative"
        raise ValueError(f"{loading!r} alpha must be finite and {bound}")

    if loading == "ard":
        shape = float(settings["alpha_shape"])
        rate = float(settings["alpha_rate"])
        iterations = float(settings["iterations"])
        if not math.isfinite(shape) or shape <= 1:
            raise ValueError(
                f"alpha_shape must be finite and greater than one, got {shape!r}"
            )
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"alpha_rate must be finite and positive, got {rate!r}")
        if not math.isfinite(iterations) or iterations < 1 or not iterations.is_integer():
            raise ValueError(f"iterations must be an integer >= 1, got {iterations!r}")
        settings = {**settings, "iterations": int(iterations)}
    return settings


def resolve_alpha(
    loading: Loading, settings: dict[str, Any], supplied: Array | None, n_latents: int
) -> Array:
    """Per-column loading precision a fit starts from.

    ``"ridge"`` always uses the configured hyperparameter. ``"ard"`` warm starts
    from a supplied precision, and ``"fixed"`` keeps one, so neither discards a
    precision the caller fitted earlier.
    """
    dtype = jnp.result_type(1.0)
    if loading == "ridge" or supplied is None:
        alpha = jnp.broadcast_to(jnp.asarray(settings["alpha"], dtype=dtype), (n_latents,))
    else:
        alpha = jnp.broadcast_to(jnp.asarray(supplied, dtype=dtype), (n_latents,))
    if loading == "ard" and not bool(jnp.all(jnp.isfinite(alpha) & (alpha > 0))):
        raise ValueError("params.alpha must be finite and strictly positive")
    return alpha


def fitted_alpha(params: Params) -> Array:
    """The loading precision of a readout that has been through ``fit``."""
    if params.alpha is None:
        raise ValueError("ARD needs Params.alpha; CVHM.fit fills it before the M-step")
    return params.alpha


def penalty(alpha: Array, n_latents: int) -> Array:
    """Return the penalty diagonal, zero at the bias index."""
    alpha = jnp.asarray(alpha)
    return jnp.concatenate(
        (jnp.zeros(1, dtype=alpha.dtype), jnp.broadcast_to(alpha, (n_latents,)))
    )


def _posterior_precision(
    terms: LoadingTerms, penalty_diagonal: Array, variance: Array
) -> Array:
    """Per-feature posterior precision ``P_n / R_n + diag(penalty_diagonal)``."""
    return (
        terms.precision / variance[:, None, None]
        + jnp.diag(penalty_diagonal)[None]
    )


def _cholesky_logdet(chol: Array) -> Array:
    """Log-determinant ``2 * sum(log(diag(L)))``; returns NaN if non-PD."""
    return 2.0 * jnp.sum(
        jnp.log(jnp.diagonal(chol, axis1=-2, axis2=-1)), axis=-1
    )


def _cholesky_inv_diag(chol: Array) -> Array:
    """Diagonal of ``(L L^T)^{-1}`` computed directly from Cholesky factor ``L``."""
    eye = jnp.broadcast_to(
        jnp.eye(chol.shape[-1], dtype=chol.dtype), chol.shape
    )
    inv_chol = jsp.linalg.solve_triangular(chol, eye, lower=True)
    return jnp.sum(inv_chol**2, axis=-2)


def stack_readout(params: Params) -> Array:
    """Stack readout coefficients as ``[d, C]`` with the bias in column 0."""
    return jnp.concatenate((params.d[:, None], params.C), axis=1)


def split_readout(beta: Array) -> tuple[Array, Array]:
    """Split ``[d, C]`` coefficients into ``(C, d)``."""
    return beta[:, 1:], beta[:, 0]


def unstack_readout(beta: Array, R: Array, alpha: Array) -> Params:
    """Split ``[d, C]`` coefficients back into readout parameters."""
    C, d = split_readout(beta)
    return Params(C=C, d=d, R=R, alpha=alpha)


def mackay_update(
    alpha: Array, covariance_diagonal: Array, loadings: Array,
    alpha_shape: float, alpha_rate: float,
) -> Array:
    """Per-column precision after one MacKay fixed-point step.

    ``covariance_diagonal`` is ``(features, K + 1)`` including the unpenalised
    bias column, which is dropped here so callers never slice it themselves.
    """
    effective = 1.0 - alpha[None, :] * covariance_diagonal[:, 1:]
    denominator = jnp.sum(loadings**2, axis=0) + 2.0 * alpha_rate
    return (jnp.sum(effective, axis=0) + 2.0 * alpha_shape - 2.0) / denominator


def expected_squared_error(
    y: Array, valid_y: Array, m: Array, V: Array, loadings: Array, bias: Array
) -> Array:
    """Per-feature sum over observed steps of ``E[(y - C z - d)^2]`` under ``q``."""
    residual = jnp.where(valid_y, y - (m @ loadings.T + bias), 0.0)
    uncertainty = jnp.einsum("nk,tkl,nl->tn", loadings, V, loadings)
    return jnp.sum(jnp.where(valid_y, residual**2 + uncertainty, 0.0), axis=0)


def conjugate_solve(
    terms: LoadingTerms,
    penalty_diagonal: Array,
    params: Params,
    y: Array,
    valid_y: Array,
    m: Array,
    V: Array,
) -> Params:
    """Solve the penalised conjugate objective and refresh the variances.

    The penalty is applied in absolute precision units: solving each feature
    against its own noise variance brings an ``R_nn`` factor into the
    regulariser, which is a unit conversion rather than a change in strength.
    """
    variance = jnp.diag(params.R)
    posterior = _posterior_precision(terms, penalty_diagonal, variance)
    beta = jnp.linalg.solve(
        posterior, (terms.linear / variance[:, None])[..., None]
    )[..., 0].at[:, 0].add(terms.offset)
    C, d = split_readout(beta)
    variance = expected_squared_error(y, valid_y, m, V, C, d) / terms.counts
    return unstack_readout(beta, jnp.diag(variance), penalty_diagonal[1:])


def gradient_ridge_fit(
    readout_objective: ReadoutObjective,
    params: Params,
    y: Array,
    valid_y: Array,
    m: Array,
    V: Array,
    alpha: Array,
) -> tuple[Params, float | Array]:
    """Fit loadings at a fixed precision by L-BFGS on the readout objective.

    The second return value is the unpenalised objective at the solution.
    """
    penalty_diagonal = penalty(alpha, m.shape[-1])
    C, d = lbfgs_solve(
        (params.C, params.d),
        lambda readout: readout_objective(
            readout, y, valid_y, m, V, penalty=penalty_diagonal
        ),
    )
    objective = readout_objective(
        (C, d), y, valid_y, m, V, penalty=jnp.zeros_like(penalty_diagonal)
    )
    return Params(C=C, d=d, R=params.R, alpha=penalty_diagonal[1:]), objective


def ard_fit_conjugate(
    terms: LoadingTerms,
    params: Params,
    y: Array,
    valid_y: Array,
    m: Array,
    V: Array,
    *,
    alpha: Array,
    alpha_shape: float,
    alpha_rate: float,
    iterations: int,
) -> tuple[Params, Array]:
    """Fit precisions and observation variances against the exact evidence.

    Both stationary points have closed forms, so this is a fixed-point iteration
    rather than an optimisation. ``alpha`` is the starting precision.
    """
    n_latents = m.shape[-1]

    def solve(alpha_: Array, variance_: Array) -> tuple[Array, Array]:
        """Posterior mean and covariance diagonal at the current hyperparameters."""
        precision = _posterior_precision(
            terms, penalty(alpha_, n_latents), variance_
        )
        chol = jnp.linalg.cholesky(precision)
        rhs = (terms.linear / variance_[:, None])[..., None]
        beta = jsp.linalg.cho_solve((chol, True), rhs)[..., 0].at[:, 0].add(
            terms.offset
        )
        return beta, _cholesky_inv_diag(chol)

    def step(carry, _):
        alpha_, variance_ = carry
        beta, diagonal = solve(alpha_, variance_)
        loadings, bias = split_readout(beta)
        alpha_next = mackay_update(alpha_, diagonal, loadings, alpha_shape, alpha_rate)
        rss = expected_squared_error(y, valid_y, m, V, loadings, bias)
        # The residual degrees of freedom remove each loading's effective count
        # plus one for the unpenalised bias.
        effective_count = 1.0 - alpha_[None, :] * diagonal[:, 1:]
        variance_next = rss / (
            terms.counts - 1.0 - jnp.sum(effective_count, axis=-1)
        )
        return (alpha_next, variance_next), None

    initial = (jnp.broadcast_to(alpha, (n_latents,)), jnp.diag(params.R))
    (alpha, variance), _ = jax.lax.scan(step, initial, None, length=iterations)

    beta, _ = solve(alpha, variance)
    evidence = ard_evidence(
        terms,
        jnp.log(alpha),
        jnp.log(variance),
        alpha_shape=alpha_shape,
        alpha_rate=alpha_rate,
    )
    return unstack_readout(beta, jnp.diag(variance), alpha), evidence


def ard_fit_laplace(
    readout_objective: ReadoutObjective,
    params: Params,
    y: Array,
    valid_y: Array,
    m: Array,
    V: Array,
    *,
    alpha_shape: float,
    alpha_rate: float,
    iterations: int,
) -> tuple[Params, Array]:
    """Fit loadings and shared precisions using a local Laplace approximation.

    Each feature has its own bias and loading MAP, while the loading precisions
    are shared across features and warm start from ``params.alpha``. The
    fixed-point update treats the MAP Hessian as locally constant; its full
    derivative through the MAP is not included.
    """
    n_latents = m.shape[-1]
    beta = stack_readout(params)
    alpha = fitted_alpha(params)

    def objective(beta_n, alpha_, y_n, mask_n):
        penalty_diagonal = penalty(alpha_, n_latents)
        # The readout objective averages over observed steps. Undo that
        # averaging before forming the per-feature posterior curvature.
        return jnp.sum(mask_n) * readout_objective(
            split_readout(beta_n[None, :]),
            y_n[:, None], mask_n[:, None], m, V, penalty_diagonal,
        )

    gradient = jax.grad(objective)

    def curvature(beta_n, alpha_, y_n, mask_n):
        """Local curvature, damped so a flat feature stays positive definite.

        A feature whose likelihood is locally flat (saturated probabilities,
        empty counts) otherwise has a singular Hessian, which breaks both the
        Newton step and the evidence log-determinant.
        """
        hessian = jax.hessian(objective)(beta_n, alpha_, y_n, mask_n)
        return hessian + TAU * jnp.eye(hessian.shape[-1])

    def newton_step(beta_n, alpha_, y_n, mask_n):
        grad = gradient(beta_n, alpha_, y_n, mask_n)
        direction = jnp.linalg.solve(curvature(beta_n, alpha_, y_n, mask_n), grad)
        step_norm = jnp.linalg.norm(direction)
        direction = direction * (
            MAX_NEWTON_STEP / jnp.maximum(step_norm, MAX_NEWTON_STEP)
        )
        scales = 0.5 ** jnp.arange(BACKTRACKING_STEPS)
        candidates = beta_n[None, :] - scales[:, None] * direction[None, :]
        losses = jax.vmap(lambda candidate: objective(candidate, alpha_, y_n, mask_n))(
            candidates
        )
        safe_losses = jnp.where(jnp.isfinite(losses), losses, jnp.inf)
        best = jnp.argmin(safe_losses)
        return jnp.where(
            safe_losses[best] < objective(beta_n, alpha_, y_n, mask_n),
            candidates[best], beta_n,
        )

    newton = jax.vmap(newton_step, in_axes=(0, None, 1, 1))
    curvatures = jax.vmap(curvature, in_axes=(0, None, 1, 1))

    def update(carry, _):
        beta_, alpha_ = carry
        beta_ = jax.lax.fori_loop(
            0,
            NEWTON_STEPS_PER_UPDATE,
            lambda _, value: newton(value, alpha_, y, valid_y),
            beta_,
        )
        local = curvatures(beta_, alpha_, y, valid_y)
        loadings, _ = split_readout(beta_)
        alpha_ = mackay_update(
            alpha_, _cholesky_inv_diag(jnp.linalg.cholesky(local)), loadings,
            alpha_shape, alpha_rate,
        )
        return (beta_, alpha_), None

    (beta, alpha), _ = jax.lax.scan(update, (beta, alpha), None, length=iterations)
    # Refine the loadings at the final precision before evaluating the evidence.
    beta = jax.lax.fori_loop(
        0,
        EVIDENCE_SETTLE_STEPS,
        lambda _, value: newton(value, alpha, y, valid_y),
        beta,
    )
    local = curvatures(beta, alpha, y, valid_y)
    logdet = _cholesky_logdet(jnp.linalg.cholesky(local))
    objective_values = jax.vmap(objective, in_axes=(0, None, 1, 1))(
        beta, alpha, y, valid_y
    )
    evidence = (
        -jnp.sum(objective_values)
        + 0.5 * y.shape[-1] * (jnp.sum(jnp.log(alpha)) + jnp.log(2.0 * jnp.pi))
        - 0.5 * jnp.sum(logdet)
        + (alpha_shape - 1.0) * jnp.sum(jnp.log(alpha))
        - alpha_rate * jnp.sum(alpha)
    )
    return unstack_readout(beta, params.R, alpha), evidence


def ard_evidence(
    terms: LoadingTerms,
    log_alpha: Array,
    log_variance: Array,
    *,
    alpha_shape: float | None = None,
    alpha_rate: float | None = None,
) -> Array:
    """Marginal log-evidence under per-column loading precisions.

    Parameters
    ----------
    terms : LoadingTerms
        Conjugate loading representation from the likelihood.
    log_alpha : Array
        Log loading precisions, shape ``(latent_dim (K),)``.
    log_variance : Array
        Log diagonal observation variances, shape ``(features (N),)``.
    alpha_shape : float, optional
        Shape of a Gamma prior on the precisions. Both this and
        `alpha_rate` are needed to enable it.
    alpha_rate : float, optional
        Rate of the Gamma prior on the precisions.

    Returns
    -------
    Array
        Scalar marginal log-evidence.

    Notes
    -----
    The likelihood used is ``exp(E_q[log p(y | z, C, d)])``, which Jensen bounds
    below the latent-averaged likelihood, so the value is a lower bound at the
    supplied latent moments. With ``V = 0`` the bound is tight and this is the
    exact marginal likelihood of an ARD linear regression on the latent means.
    """
    n_obs = terms.precision.shape[0]
    variance = jnp.exp(log_variance)
    scaled = terms.linear / variance[:, None]
    posterior = _posterior_precision(
        terms, penalty(jnp.exp(log_alpha), log_alpha.shape[0]), variance
    )
    chol = jnp.linalg.cholesky(posterior)
    logdet = _cholesky_logdet(chol)
    whitened = jsp.linalg.solve_triangular(chol, scaled[..., None], lower=True)[..., 0]
    # Per feature: the Gaussian normalisation of the observation term, the
    # proper-Gaussian normalisation of the precision prior, and the
    # normalisation of the Gaussian integral over (d, C).
    normalisation = 0.5 * n_obs * (
        jnp.sum(log_alpha - jnp.log(2 * jnp.pi))
        + (log_alpha.shape[0] + 1) * jnp.log(2 * jnp.pi)
    )
    evidence = (
        jnp.sum(
            -0.5 * terms.counts * jnp.log(2 * jnp.pi * variance)
            - 0.5 * terms.squared / variance
            - 0.5 * logdet
            + 0.5 * jnp.sum(whitened**2, axis=-1)
        )
        + normalisation
    )
    if alpha_shape is not None and alpha_rate is not None:
        # Gamma(shape, rate) on the loading precisions, shared across features.
        evidence = evidence + (alpha_shape - 1.0) * jnp.sum(log_alpha)
        evidence = evidence - alpha_rate * jnp.sum(jnp.exp(log_alpha))
    return evidence


def _relative_change(value_new: Array, value_old: Array) -> Array:
    """Normalized change between successive readout parameters.

    Uses the Frobenius norm for matrices and the 2-norm for vectors,
    normalized by ``max(1, ||reference||)``.
    """
    denom = jnp.maximum(jnp.linalg.norm(value_old), 1.0)
    return jnp.linalg.norm(value_new - value_old) / denom


class ReadoutChange(NamedTuple):
    """Normalized changes between successive readouts, one per compared quantity.

    ``loading`` and ``log_alpha`` are compared only for ARD and are ``None``
    otherwise.
    """

    gram: Array
    bias: Array
    noise: Array
    loading: Array | None = None
    log_alpha: Array | None = None

    def largest(self) -> Array:
        """The convergence metric: the largest of the compared changes."""
        return jnp.max(jnp.stack([value for value in self if value is not None]))

    def as_history(self) -> dict[str, float]:
        """Scalar history entries keyed by ``<quantity>_change``."""
        out = {
            "gram_change": float(self.gram),
            "bias_change": float(self.bias),
            "noise_change": float(self.noise),
        }
        if self.loading is not None:
            out["loading_change"] = float(self.loading)
        if self.log_alpha is not None:
            out["log_alpha_change"] = float(self.log_alpha)
        return out


def readout_changes(
    params_new: Params, params_old: Params, *, ard: bool = False
) -> ReadoutChange:
    """Return the normalized change of each compared readout quantity.

    Ridge compares the loading Gram matrices modulo rotations, using a reduced
    QR decomposition instead of feature-by-feature matrices. ARD also compares
    the loadings in their current basis and log precisions: rotations change
    the column-wise prior and hence relevance, even when the Gram is unchanged.

    Parameters
    ----------
    params_new, params_old : Params
        Successive readout parameters.
    ard : bool, default=False
        Include basis-sensitive loading and precision changes.

    Returns
    -------
    ReadoutChange
        Gram, bias, and noise changes, plus loading and log-precision changes
        for ARD.
    """
    new, old = params_new.C, params_old.C
    k = old.shape[1]
    _, r = jnp.linalg.qr(jnp.concatenate((new - old, new + old), axis=1), mode="reduced")
    diff, total = r[:, :k], r[:, k:]
    gram_delta = 0.5 * (diff @ total.T + total @ diff.T)
    scale = (jnp.linalg.norm(new) + jnp.linalg.norm(old)) * jnp.maximum(
        1.0, jnp.linalg.norm(old)
    )
    changes = ReadoutChange(
        gram=jnp.linalg.norm(gram_delta) / jnp.where(scale > 0, scale, 1.0),
        bias=_relative_change(params_new.d, params_old.d),
        noise=_relative_change(params_new.R, params_old.R),
    )
    if not ard:
        return changes
    alpha_new, alpha_old = params_new.alpha, params_old.alpha
    if alpha_new is None or alpha_old is None:
        raise ValueError("ARD convergence needs fitted loading precisions in both states")
    return changes._replace(
        loading=_relative_change(new, old),
        log_alpha=jnp.max(jnp.abs(jnp.log(alpha_new) - jnp.log(alpha_old))),
    )


def readout_change(params_new: Params, params_old: Params, *, ard: bool = False) -> Array:
    """Return the largest normalized readout change; see :func:`readout_changes`."""
    return readout_changes(params_new, params_old, ard=ard).largest()
