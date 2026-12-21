# - SSM
# y[k] = H x[k] + N(0, R[k])
# x[k] = F x[k-1] + B u[k] + N(0, Q[k])

# - Information vector and matrix
# Z[k] = P[k]^-1
# z[k] = P[k]^-1 x[k]

# - Information filtering
# Predict (Woodbury-Joseph form; avoids inverting F):
# S[k] = Z[k-1] + F[k]' Q[k]^-1 F[k]
# K[k] = Q[k]^-1 F[k] S[k]^-1
# L[k] = I - K[k] F[k]'
# Z[k|k-1] = K[k] Z[k-1] K[k]' + L[k] Q[k]^-1 L[k]'
# z[k|k-1] = K[k] z[k-1]

# Update:
# J[k] = H[k]' R[k]^-1 H[k]
# j[k] = H[k]' R[k]^-1 y[k]
# Z[k] = Z[k|k-1] + J[k]
# z[k] = z[k|k-1] + j[k]

from functools import partial

import jax
from jax import Array, lax, numpy as jnp
from jax.numpy.linalg import multi_dot, solve


def predict(z, Z, F, P):
    """Run the information filter prediction step.

    Pinned to full matmul precision: repeated information-matrix products and
    solves lose positive-definiteness under reduced-precision float32 matmuls
    (TF32 on CUDA).

    Parameters
    ----------
    z : Array
        Information vector at the previous time step.
    Z : Array
        Information matrix at the previous time step.
    F : Array
        State transition matrix.
    P : Array
        State noise precision matrix.

    Returns
    -------
    tuple[Array, Array]
        Predicted information vector and matrix.
    """
    with jax.default_matmul_precision("highest"):
        S = Z + multi_dot((F.T, P, F))
        K = solve(S.T, (P @ F).T).T
        L = jnp.eye(F.shape[0], dtype=Z.dtype) - K @ F.T
        Zp = multi_dot((K, Z, K.T)) + multi_dot((L, P, L.T))
        zp = K @ z

    return zp, Zp


def information_filter_step(
    state: tuple[Array, Array],
    measure: tuple[Array, Array],
    F: Array,
    P: Array,
):
    """Advance the information filter by one observation.

    Parameters
    ----------
    state : tuple[Array, Array]
        Previous posterior information vector and matrix `(z, Z)`.
    measure : tuple[Array, Array]
        Observation information vector and matrix `(j, J)` for the current step.
    F : Array
        State transition matrix.
    P : Array
        State noise precision matrix.

    Returns
    -------
    tuple[tuple[Array, Array], tuple[Array, Array, Array, Array]]
        Updated posterior `(z, Z)` together with the predicted and updated
        information tuples `(zp, Zp, z, Z)` emitted for downstream use.
    """
    # carries
    z, Z = state
    j, J = measure

    # predict
    zp, Zp = predict(z, Z, F, P)
    # M = solve(F.T, solve(F.T, Z.T).T)
    # C = solve((M + P).T, M.T).T
    # eye = jnp.eye(C.shape[0])
    # L = eye - C
    # Zp = multi_dot((L, M, L.T)) + multi_dot((C, P, C.T))
    # zp = L @ solve(F.T, z)

    # update
    Z = Zp + J
    z = zp + j

    return (z, Z), (zp, Zp, z, Z)


def information_filter(
    init: tuple[Array, Array],
    measure: tuple[Array, Array],
    F: Array,
    P: Array,
    reverse: bool = False,
):
    """Filter an information-state sequence given observation information.

    Parameters
    ----------
    init : tuple[Array, Array]
        Initial information vector and matrix `(z0, Z0)`.
    measure : tuple[Array, Array]
        Observation information sequences `(j, J)`.
    F : Array
        State transition matrix.
    P : Array
        State noise precision matrix.
    reverse : bool, default=False
        Whether to scan the observation sequence in reverse order.

    Returns
    -------
    tuple[Array, Array, Array, Array]
        Tuple of predicted and posterior information vectors and matrices from
        each filtering step.
    """
    _, ret = lax.scan(
        partial(information_filter_step, F=F, P=P),
        init=init,
        xs=measure,
        reverse=reverse,
    )

    return ret


def bifilter(j, J, z0, Z0, Af, Pf, Ab, Pb) -> tuple[Array, Array]:
    """Run forward and backward information filters and merge the results.

    Assumes a stationary zero-mean Gaussian Markov prior: ``z0 == 0`` and
    ``Z0 == Q0⁻¹`` where ``Af Q0 Afᵀ + Pf⁻¹ == Q0`` (and symmetrically for
    ``Ab, Pb``). Under that precondition, the initial prediction step leaves
    ``(z0, Z0)`` unchanged and ``Z = Zf + Zpb - Z0`` yields the exact smoothed
    information matrix.

    Parameters
    ----------
    j : Array
        Observation information vectors.
    J : Array
        Observation information matrices.
    z0 : Array
        Stationary zero-mean prior information vector (zero vector).
    Z0 : Array
        Stationary prior information matrix ``Q0⁻¹``.
    Af : Array
        Forward transition matrix.
    Pf : Array
        Forward state noise precision matrix.
    Ab : Array
        Backward transition matrix.
    Pb : Array
        Backward state noise precision matrix.

    Returns
    -------
    tuple[Array, Array]
        Smoothed information vector and matrix.
    """
    def fwd_step(state, measure):
        zp, Zp = predict(state[0], state[1], Af, Pf)
        z_next = zp + measure[0]
        Z_next = Zp + measure[1]
        return (z_next, Z_next), (z_next, Z_next)

    def bwd_step(state, xs):
        j_t, J_t, zf_t, Zf_t = xs
        zpb, Zpb = predict(state[0], state[1], Ab, Pb)
        return (zpb + j_t, Zpb + J_t), (zf_t + zpb, Zf_t + Zpb - Z0)

    _, (zf, Zf) = lax.scan(fwd_step, (z0, Z0), (j, J))
    _, (z, Z) = lax.scan(bwd_step, (z0, Z0), (j, J, zf, Zf), reverse=True)
    return z, Z
