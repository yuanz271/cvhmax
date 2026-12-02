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
from jax.scipy.linalg import block_diag

from .cvi import CVI
from .filtering import bifilter, information_filter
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
    """Outputs of one E-step: state-space posterior, latent state, and inner diagnostics."""

    z: Array
    Z: Array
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
    m = vmap(lambda zk, Zk: jnp.linalg.solve(Zk, zk[..., None])[..., 0] @ M.T)(z, Z)
    V = vmap(vmap(lambda Zk: M @ cho_inv(Zk) @ M.T))(Z)
    return m, V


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
    """Infer SDE information and projected GP moments for fixed readout.

    Runs up to ``cvi_iter`` inner CVI updates, stopping early once the largest
    per-time relative change in posterior mean and covariance falls to or below
    ``cvi_tol`` (or becomes non-finite).

    With ``start``, the CVI iterations continue from where the previous E-step
    ended: the pseudo-observations are first updated under ``params`` at the
    previous posterior. Without it, the iterations begin from the observation
    model's initial pseudo-observations, propagated through one forward filter.
    """
    Af, Pf, Ab, Pb, z0, Z0, M = context
    smooth_batch = vmap(
        lambda jk, Jk, zk0, Zk0: bifilter(jk, Jk, zk0, Zk0, Af, Pf, Ab, Pb)
    )
    if start is None:
        jl, Jl = vmap(cvi.initialize_info, in_axes=(None, 0, 0))(params, y, valid_y)
        fwd_batch = vmap(
            lambda jk, Jk, zk0, Zk0: information_filter((zk0, Zk0), (jk, Jk), Af, Pf)
        )
        j, J = lift(jl, Jl, M)
        zp, Zp, _, _ = fwd_batch(j, J, z0, Z0)
        m, V = project(zp, Zp, M)
        jl, Jl = cvi.update_pseudo(params, y, valid_y, m, V, jl, Jl, lr)
    else:
        jl, Jl = cvi.update_pseudo(
            params, y, valid_y, start.m, start.V, start.j, start.J, lr
        )

    j, J = lift(jl, Jl, M)
    z, Z = smooth_batch(j, J, z0, Z0)
    m, V = project(z, Z, M)

    init_carry = (
        jnp.asarray(0, dtype=jnp.int32),
        jl,
        Jl,
        z,
        Z,
        m,
        V,
        jnp.asarray(jnp.inf, dtype=m.dtype),
    )

    def cond(carry):
        it, _, _, _, _, _, _, delta = carry
        return (it < cvi_iter) & ((it == 0) | ((delta > cvi_tol) & jnp.isfinite(delta)))

    def body(carry):
        it, jl, Jl, _, _, m_prev, V_prev, _ = carry
        njl, nJl = cvi.update_pseudo(params, y, valid_y, m_prev, V_prev, jl, Jl, lr)
        j, J = lift(njl, nJl, M)
        z, Z = smooth_batch(j, J, z0, Z0)
        m, V = project(z, Z, M)
        delta = _posterior_change(m, V, m_prev, V_prev)
        return (it + 1, njl, nJl, z, Z, m, V, delta)

    it, jl, Jl, z, Z, m, V, delta = jax.lax.while_loop(cond, body, init_carry)
    finite = jnp.all(jnp.isfinite(m)) & jnp.all(jnp.isfinite(V))
    return _EStepResult(z, Z, _EStepState(jl, Jl, m, V), it, delta, finite)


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
