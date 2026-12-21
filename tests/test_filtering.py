import jax
from jax import numpy as jnp
import numpy as np
import numpy.testing as npt

from cvhmax.filtering import predict, bifilter, information_filter

X64_ENABLED = jax.config.read("jax_enable_x64")
RTOL_TIGHT = 1e-10 if X64_ENABLED else 1e-6


def test_predict_1d_ar1():
    """predict() on a 1D AR(1) matches the analytic information-form formula."""
    # AR(1): x_t = a * x_{t-1} + N(0, q)
    a = 0.9
    q = 0.5
    F = jnp.array([[a]])
    P = jnp.array([[1.0 / q]])  # precision of process noise

    z_prev = jnp.array([2.0])
    Z_prev = jnp.array([[4.0]])  # precision of previous posterior

    zp, Zp = predict(z_prev, Z_prev, F, P)

    # Analytic: covariance form
    # P_prev = 1/Z_prev = 0.25
    # P_pred = a^2 * P_prev + q = 0.81 * 0.25 + 0.5 = 0.7025
    # Z_pred = 1/P_pred
    P_prev = 1.0 / 4.0
    P_pred = a**2 * P_prev + q
    Z_pred_expected = 1.0 / P_pred
    m_prev = z_prev / Z_prev  # = 0.5
    m_pred = a * m_prev
    z_pred_expected = Z_pred_expected * m_pred

    npt.assert_allclose(np.asarray(Zp).item(), Z_pred_expected, rtol=RTOL_TIGHT)
    npt.assert_allclose(
        np.asarray(zp).item(), np.asarray(z_pred_expected).item(), rtol=RTOL_TIGHT
    )


def test_forward_filter_recovers_state():
    """Forward filter on a known linear-Gaussian SSM: filtered MSE < prior MSE."""
    rng = np.random.default_rng(123)
    T, L = 100, 2
    F = jnp.eye(L) * 0.95
    Q = jnp.eye(L) * 0.1
    P = jnp.linalg.inv(Q)
    H = jnp.array([[1.0, 0.5], [0.3, 1.0], [0.0, 0.8]])
    R = jnp.eye(3) * 0.2

    # Generate truth
    x = np.zeros((T, L))
    x[0] = rng.standard_normal(L)
    for t in range(1, T):
        x[t] = 0.95 * x[t - 1] + rng.standard_normal(L) * np.sqrt(0.1)
    y = x @ np.asarray(H.T) + rng.standard_normal((T, 3)) * np.sqrt(0.2)

    # Observation information
    Rinv = jnp.linalg.inv(R)
    J_obs = H.T @ Rinv @ H
    j_obs = (H.T @ Rinv @ jnp.array(y).T).T  # (T, L)
    J_obs = jnp.tile(J_obs, (T, 1, 1))

    z0 = jnp.zeros(L)
    Z0 = jnp.eye(L)

    _, _, z_filt, Z_filt = information_filter((z0, Z0), (j_obs, J_obs), F, P)

    # Recover mean from information form
    m_filt = np.array(
        [
            np.linalg.solve(np.asarray(Z_filt[t]), np.asarray(z_filt[t]))
            for t in range(T)
        ]
    )

    mse_filtered = np.mean((m_filt - x) ** 2)
    mse_prior = np.mean(x**2)  # zero-mean prior
    assert mse_filtered < mse_prior, (
        f"Filtered MSE {mse_filtered} >= prior MSE {mse_prior}"
    )


def test_bifilter_better_than_forward():
    """Smoothed (bifilter) MSE should be less than or equal to forward-only MSE."""
    rng = np.random.default_rng(456)
    T, L = 80, 2
    a = 0.9
    F = jnp.eye(L) * a
    Q = jnp.eye(L) * 0.2
    P = jnp.linalg.inv(Q)
    H = jnp.array([[1.0, 0.0], [0.0, 1.0]])
    R = jnp.eye(2) * 0.5

    x = np.zeros((T, L))
    x[0] = rng.standard_normal(L)
    for t in range(1, T):
        x[t] = a * x[t - 1] + rng.standard_normal(L) * np.sqrt(0.2)
    y = x + rng.standard_normal((T, 2)) * np.sqrt(0.5)

    Rinv = jnp.linalg.inv(R)
    J_obs = H.T @ Rinv @ H
    j_obs = (H.T @ Rinv @ jnp.array(y).T).T
    J_obs = jnp.tile(J_obs, (T, 1, 1))

    z0 = jnp.zeros(L)
    Z0 = jnp.eye(L)

    # Forward only
    _, _, z_fwd, Z_fwd = information_filter((z0, Z0), (j_obs, J_obs), F, P)
    m_fwd = np.array(
        [np.linalg.solve(np.asarray(Z_fwd[t]), np.asarray(z_fwd[t])) for t in range(T)]
    )

    # Bifilter (smoothed)
    z_sm, Z_sm = bifilter(j_obs, J_obs, z0, Z0, F, P, F, P)
    m_sm = np.array(
        [np.linalg.solve(np.asarray(Z_sm[t]), np.asarray(z_sm[t])) for t in range(T)]
    )

    mse_fwd = np.mean((m_fwd - x) ** 2)
    mse_sm = np.mean((m_sm - x) ** 2)
    assert mse_sm <= mse_fwd + 1e-8, f"Smoothed MSE {mse_sm} > forward MSE {mse_fwd}"


def test_bifilter_no_observations():
    """With j=0, J=0 (no observations), the posterior precision should stay near Z0."""
    L = 2
    T = 10
    j = jnp.zeros((T, L))
    J = jnp.zeros((T, L, L))
    z0 = jnp.zeros(L)
    Z0 = jnp.eye(L) * 5.0

    F = jnp.eye(L) * 0.9
    P = jnp.eye(L) * 10.0  # precision of Q

    z_sm, Z_sm = bifilter(j, J, z0, Z0, F, P, F, P)
    # Without observations, the smoothed information should be close to the prior
    # z should remain near zero (no data to pull it away)
    npt.assert_allclose(np.asarray(z_sm), 0.0, atol=1e-6)


def test_bifilter_matches_explicit_information_filter_merge():
    """Fused bifilter matches separate forward and backward information filters."""
    rng = np.random.default_rng(17)
    T, L = 25, 4
    Af = jnp.eye(L) * 0.85
    Ab = jnp.eye(L) * 0.8
    Qf = jnp.eye(L) * 0.15 + 0.02 * jnp.ones((L, L))
    Qb = jnp.eye(L) * 0.20 + 0.02 * jnp.ones((L, L))
    Pf = jnp.linalg.inv(Qf)
    Pb = jnp.linalg.inv(Qb)
    z0 = jnp.asarray(rng.standard_normal(L) * 0.1)
    Z0 = jnp.eye(L) * 2.0
    j = jnp.asarray(rng.standard_normal((T, L)))
    J_raw = rng.standard_normal((T, L, L))
    J = jnp.einsum("tij,tkj->tik", J_raw, J_raw) + 0.5 * jnp.eye(L)

    _, _, zf, Zf = information_filter((z0, Z0), (j, J), Af, Pf)
    zpb, Zpb, _, _ = information_filter((z0, Z0), (j, J), Ab, Pb, reverse=True)
    z_sm, Z_sm = bifilter(j, J, z0, Z0, Af, Pf, Ab, Pb)

    npt.assert_allclose(np.asarray(z_sm), np.asarray(zf + zpb), rtol=RTOL_TIGHT, atol=1e-6)
    npt.assert_allclose(
        np.asarray(Z_sm), np.asarray(Zf + Zpb - Z0), rtol=RTOL_TIGHT, atol=1e-6
    )


def test_predict_stable_for_large_dt_over_rho_and_singular_F():
    """Woodbury-Joseph predict stays accurate and SPD at large dt/rho and singular F."""
    from cvhmax.cvhm import CVHM
    from cvhmax.hm import HidaMatern

    atol = 1e-12 if X64_ENABLED else 5e-6
    for order in (1, 2):
        for dt_over_rho in (1e-3, 1.0, 5.0, 10.0, 20.0):
            model = CVHM(
                n_components=1,
                dt=dt_over_rho,
                kernels=[HidaMatern(sigma=1.0, rho=1.0, omega=0.0, order=order)],
            )
            Af, Pf, _, _, z0_b, Z0_b, _ = model._inference_context(1)
            z0, Z0 = z0_b[0], Z0_b[0]
            zp, Zp = predict(z0, Z0, Af, Pf)
            npt.assert_allclose(np.asarray(zp), 0.0, atol=atol)
            npt.assert_allclose(np.asarray(Zp), np.asarray(Z0), rtol=RTOL_TIGHT, atol=atol)
            assert np.linalg.eigvalsh(np.asarray(Zp)).min() > 0

    # Singular and zero transition matrices are well-defined without inverting F.
    Z = jnp.array([[3.0, 1.0], [1.0, 2.0]])
    P = jnp.array([[5.0, -1.0], [-1.0, 4.0]])
    z = jnp.array([2.0, -1.0])
    for F in (jnp.zeros((2, 2)), jnp.array([[0.5, 0.5], [0.5, 0.5]])):
        zp, Zp = predict(z, Z, F, P)
        Z_np, P_np, F_np, z_np = map(lambda a: np.asarray(a, dtype=np.float64), (Z, P, F, z))
        Zp_ref = np.linalg.inv(F_np @ np.linalg.inv(Z_np) @ F_np.T + np.linalg.inv(P_np))
        zp_ref = Zp_ref @ F_np @ np.linalg.solve(Z_np, z_np)
        npt.assert_allclose(np.asarray(Zp), Zp_ref, rtol=RTOL_TIGHT, atol=atol)
        npt.assert_allclose(np.asarray(zp), zp_ref, rtol=RTOL_TIGHT, atol=atol)
