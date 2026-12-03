"""Pure jitted CVI-EM inference steps and latent/state-space projections.

These functions own the compiled numerical inner loop (state-space dynamics
assembly, ``lift``/``project``/``sde2gp``, the bounded CVI E-step, and the
readout M-step) with no model-instance state or host I/O.
"""

from functools import partial
from typing import Any, NamedTuple

import jax
from jax import Array, vmap
from jax import numpy as jnp
from jax import scipy as jsp
from jax.scipy.linalg import block_diag

from .cvi import CVI
from .filtering import predict
from .readout import Loading, Params, ReadoutChange, readout_changes
from .utils import cho_inv, real_repr, symm


class _ScaledDynamics(NamedTuple):
    """Correlation-scaled state-space quantities for one kernel."""

    stationary: Array
    forward: Array
    forward_noise: Array
    backward: Array
    backward_noise: Array


class _InferenceContext(NamedTuple):
    Af: Array
    Pf: Array
    Ab: Array
    Pb: Array
    z0: Array
    Z0: Array
    M: Array


class _EStepState(NamedTuple):
    """Where an E-step ended: latent pseudo-observations and the posterior they give."""

    j: Array
    J: Array
    m: Array
    V: Array


class _EStepResult(NamedTuple):
    """Outputs of one E-step: latent state and inner convergence diagnostics."""

    state: _EStepState
    steps: Array
    change: Array
    finite: Array


@jax.jit
def _assemble_dynamics_matrices(
    forwards: tuple[Array, ...],
    forward_noises: tuple[Array, ...],
    backwards: tuple[Array, ...],
    backward_noises: tuple[Array, ...],
    stationaries: tuple[Array, ...],
) -> tuple[Array, Array, Array, Array, Array]:
    """Assemble real block-diagonal dynamics matrices from per-kernel blocks."""
    Af = real_repr(block_diag(*forwards))
    Qf = symm(real_repr(block_diag(*forward_noises)))
    Ab = real_repr(block_diag(*backwards))
    Qb = symm(real_repr(block_diag(*backward_noises)))
    Q0 = symm(real_repr(block_diag(*stationaries)))
    return Af, Qf, Ab, Qb, Q0


@jax.jit
def _invert_dynamics_noises(
    Qf: Array, Qb: Array, Q0: Array
) -> tuple[Array, Array, Array]:
    """Invert forward, backward, and stationary state-space covariances."""
    return cho_inv(Qf), cho_inv(Qb), cho_inv(Q0)


def lift(j_latent: Array, J_latent: Array, M: Array) -> tuple[Array, Array]:
    """Lift latent-space information to state-space.

    Parameters
    ----------
    j_latent : Array
        Information vectors in latent space, shape ``(..., latent_dim (K))``.
    J_latent : Array
        Information matrices in latent space,
        shape ``(..., latent_dim (K), latent_dim (K))``.
    M : Array
        Selection mask shaped ``(latent_dim (K), state_dim (L))``.

    Returns
    -------
    tuple[Array, Array]
        Information vectors and matrices in state space with trailing
        dimensions ``(state_dim (L),)`` and ``(state_dim (L), state_dim (L))``.
    """
    j = j_latent @ M
    J = M.T @ J_latent @ M
    return j, J


def project(z: Array, Z: Array, M: Array) -> tuple[Array, Array]:
    """Project state-space information posterior to latent-space moments.

    Converts information-form state ``(z, Z)`` to moment-form latent
    ``(m, V)`` by selecting the components indicated by ``M``.

    Parameters
    ----------
    z : Array
        Information vectors shaped ``(sequences, time, state_dim (L))``.
    Z : Array
        Information matrices shaped
        ``(sequences, time, state_dim (L), state_dim (L))``.
    M : Array
        Selection mask shaped ``(latent_dim (K), state_dim (L))``.

    Returns
    -------
    tuple[Array, Array]
        Posterior means ``(sequences, time, latent_dim (K))`` and covariances
        ``(sequences, time, latent_dim (K), latent_dim (K))`` in latent space.
    """
    return sde2gp(z, Z, M)


def _project_step(zk: Array, Zk: Array, M: Array) -> tuple[Array, Array]:
    """Project one state-space information pair ``(zk, Zk)`` via Cholesky."""
    L_chol = jnp.linalg.cholesky(Zk)
    X = jsp.linalg.solve_triangular(L_chol, M.T, lower=True)
    u = jsp.linalg.solve_triangular(L_chol, zk, lower=True)
    return X.T @ u, X.T @ X


def sde2gp(z: Array, Z: Array, M: Array) -> tuple[Array, Array]:
    """Convert information-form SDE state into GP mean and covariance.

    Parameters
    ----------
    z : Array
        Information vectors shaped `(sequences, time, state_dim (L))`.
    Z : Array
        Information matrices shaped `(sequences, time, state_dim (L), state_dim (L))`.
    M : Array
        Selection mask shaped `(latent_dim (K), state_dim (L))` mapping
        SDE state coordinates to GP components.

    Returns
    -------
    tuple[Array, Array]
        Posterior means and covariances induced by the mask `M`.
    """
    return vmap(vmap(_project_step, in_axes=(0, 0, None)), in_axes=(0, 0, None))(z, Z, M)


def _forward_predict_and_project(
    jl: Array, Jl: Array, context: _InferenceContext
) -> tuple[Array, Array]:
    """Propagate initial latent info forward and project predicted priors to ``(m, V)``."""
    Af, Pf, _, _, z0, Z0, M = context
    jl_t = jnp.swapaxes(jl, 0, 1)
    Jl_t = jnp.swapaxes(Jl, 0, 1)

    def step(state, obs):
        z_prev, Z_prev = state
        j_l, J_l = obs
        zp, Zp = vmap(lambda zk, Zk: predict(zk, Zk, Af, Pf))(z_prev, Z_prev)
        m_step, V_step = vmap(_project_step, in_axes=(0, 0, None))(zp, Zp, M)
        j_s, J_s = lift(j_l, J_l, M)
        return (zp + j_s, Zp + J_s), (m_step, V_step)

    _, (m_t, V_t) = jax.lax.scan(step, (z0, Z0), (jl_t, Jl_t))
    return jnp.swapaxes(m_t, 0, 1), jnp.swapaxes(V_t, 0, 1)


def _smooth_lifted(
    jl: Array, Jl: Array, context: _InferenceContext, emit: Any
) -> tuple[Array, Array]:
    """Smooth latent pseudo-observations, lifting per step and applying ``emit`` on merge.

    Lifting ``(jl, Jl)`` one time step at a time inside the scans avoids
    materializing ``(sequences, time, L, L)`` observation precisions; fusing the
    backward merge with ``emit(z, Z, M)`` keeps only the forward precision
    ``Zf`` across time when projecting directly to latent moments.
    """
    Af, Pf, Ab, Pb, z0, Z0, M = context
    jl_t = jnp.swapaxes(jl, 0, 1)
    Jl_t = jnp.swapaxes(Jl, 0, 1)

    def fwd_step(state, obs):
        z_prev, Z_prev = state
        j_l, J_l = obs
        zp, Zp = vmap(lambda zk, Zk: predict(zk, Zk, Af, Pf))(z_prev, Z_prev)
        j_s, J_s = lift(j_l, J_l, M)
        z_next = zp + j_s
        Z_next = Zp + J_s
        return (z_next, Z_next), (z_next, Z_next)

    _, (zf_t, Zf_t) = jax.lax.scan(fwd_step, (z0, Z0), (jl_t, Jl_t))

    def bwd_step(state, xs):
        z_prev, Z_prev = state
        j_l, J_l, zf, Zf = xs
        zpb, Zpb = vmap(lambda zk, Zk: predict(zk, Zk, Ab, Pb))(z_prev, Z_prev)
        out = emit(zf + zpb, Zf + Zpb - Z0, M)
        j_s, J_s = lift(j_l, J_l, M)
        return (zpb + j_s, Zpb + J_s), out

    _, (out0, out1) = jax.lax.scan(
        bwd_step, (z0, Z0), (jl_t, Jl_t, zf_t, Zf_t), reverse=True
    )
    return jnp.swapaxes(out0, 0, 1), jnp.swapaxes(out1, 0, 1)


def _smooth_and_project(
    jl: Array, Jl: Array, context: _InferenceContext
) -> tuple[Array, Array]:
    """Smooth latent pseudo-observations and project directly to ``(m, V)``."""
    return _smooth_lifted(jl, Jl, context, vmap(_project_step, in_axes=(0, 0, None)))


@jax.jit
def _smooth_latent(
    jl: Array, Jl: Array, context: _InferenceContext
) -> tuple[Array, Array]:
    """Compute smoothed state-space information ``(z, Z)`` from latent pseudo-observations."""
    return _smooth_lifted(jl, Jl, context, lambda z, Z, _: (z, Z))


def _posterior_change(
    m_new: Array, V_new: Array, m_old: Array, V_old: Array
) -> Array:
    """Largest per-time relative change across posterior means and covariances."""
    mean_change = jnp.linalg.norm(m_new - m_old, axis=-1) / jnp.maximum(
        1.0, jnp.linalg.norm(m_old, axis=-1)
    )
    cov_change = jnp.linalg.norm(V_new - V_old, axis=(-2, -1)) / jnp.maximum(
        1.0, jnp.linalg.norm(V_old, axis=(-2, -1))
    )
    return jnp.maximum(jnp.max(mean_change), jnp.max(cov_change))


@partial(jax.jit, static_argnames=("cvi",))
def _e_step(
    params: Any,
    y: Array,
    valid_y: Array,
    context: _InferenceContext,
    cvi_iter: int,
    cvi_tol: float,
    lr: float,
    start: _EStepState | None,
    *,
    cvi: type[CVI],
) -> _EStepResult:
    """Infer latent pseudo-observations and posterior moments for fixed readout.

    Runs up to ``cvi_iter`` inner CVI updates, stopping early once the largest
    per-time relative change in posterior mean and covariance falls to or below
    ``cvi_tol`` (or becomes non-finite).

    With ``start``, the CVI iterations continue from where the previous E-step
    ended: the pseudo-observations are first updated under ``params`` at the
    previous posterior. Without it, the iterations begin from the observation
    model's initial pseudo-observations, propagated through one forward filter.
    """
    if start is None:
        jl, Jl = vmap(cvi.initialize_info, in_axes=(None, 0, 0))(params, y, valid_y)
        m, V = _forward_predict_and_project(jl, Jl, context)
        jl, Jl = cvi.update_pseudo(params, y, valid_y, m, V, jl, Jl, lr)
    else:
        jl, Jl = cvi.update_pseudo(
            params, y, valid_y, start.m, start.V, start.j, start.J, lr
        )

    m, V = _smooth_and_project(jl, Jl, context)

    init_carry = (
        jnp.asarray(0, dtype=jnp.int32),
        jl,
        Jl,
        m,
        V,
        jnp.asarray(jnp.inf, dtype=m.dtype),
    )

    def cond(carry):
        it, _, _, _, _, delta = carry
        return (it < cvi_iter) & ((it == 0) | ((delta > cvi_tol) & jnp.isfinite(delta)))

    def body(carry):
        it, jl, Jl, m_prev, V_prev, _ = carry
        njl, nJl = cvi.update_pseudo(params, y, valid_y, m_prev, V_prev, jl, Jl, lr)
        m, V = _smooth_and_project(njl, nJl, context)
        delta = _posterior_change(m, V, m_prev, V_prev)
        return (it + 1, njl, nJl, m, V, delta)

    it, jl, Jl, m, V, delta = jax.lax.while_loop(cond, body, init_carry)
    finite = jnp.all(jnp.isfinite(m)) & jnp.all(jnp.isfinite(V))
    return _EStepResult(_EStepState(jl, Jl, m, V), it, delta, finite)


@partial(jax.jit, static_argnames=("cvi", "loading", "ard_iterations"))
def _m_step(
    params: Params,
    y: Array,
    valid_y: Array,
    m: Array,
    V: Array,
    alpha: Array,
    alpha_shape: float | Array | None,
    alpha_rate: float | Array | None,
    *,
    cvi: type[CVI],
    loading: Loading,
    ard_iterations: int | None,
) -> tuple[Params, Array, ReadoutChange, Array, Array]:
    """Fit readout parameters for one EM iteration and evaluate readout diagnostics."""
    settings: dict[str, Any] = {"alpha": alpha}
    if loading == "ard":
        settings["alpha_shape"] = alpha_shape
        settings["alpha_rate"] = alpha_rate
        settings["iterations"] = ard_iterations
    updated, score = cvi.solve_readout(loading, settings, params, y, valid_y, m, V)
    changes = readout_changes(updated, params, ard=(loading == "ard"))
    failure = cvi.readout_failure(loading, updated, score).astype(jnp.int32)
    return updated, jnp.asarray(score), changes, changes.largest(), failure
