import numpy as np
import pytest
from jax import numpy as jnp

from cvhmax.cvhm import CVHM
from cvhmax.cvi import CVI
from cvhmax.gaussian import Gaussian
from cvhmax.inference import lift, project, sde2gp
from cvhmax.poisson import MAX_LOGRATE, Poisson
from cvhmax.hm import HidaMatern, sample_matern
from cvhmax.readout import (
    NONFINITE_EVIDENCE,
    NONFINITE_PRECISION,
    NONFINITE_READOUT,
    NONFINITE_VARIANCE,
    READOUT_OK,
    Params,
    readout_change,
)
from cvhmax.utils import real_repr

from .helpers import ATOL_TIGHT, X64_ENABLED, sample_gp_latents

# Tighter than the shared budget: these compare two runs of identical code.
ATOL_MED = 1e-12 if X64_ENABLED else 1e-6


@pytest.mark.parametrize("order", [0, 1, 2])
def test_correlation_scaling_matches_reference_transform(order):
    kernel = HidaMatern(sigma=1.5, rho=0.8, omega=2.0, order=order, s=0.0)
    model = CVHM(n_components=1, dt=0.5, kernels=[kernel])

    scale = np.asarray(kernel.state_scale())
    K0 = np.asarray(kernel.K(0.0))
    expected_K0 = scale[:, None] * K0 * scale[None, :]
    Q0 = np.asarray(model.Q0())

    np.testing.assert_allclose(
        Q0,
        np.asarray(real_repr(expected_K0)),
        atol=ATOL_TIGHT,
    )
    np.testing.assert_allclose(
        np.diag(Q0), np.ones(2 * kernel.nple), atol=ATOL_TIGHT
    )

    # The real observation coordinate is recovered from the normalized state
    # with the inverse function-coordinate scale.
    np.testing.assert_allclose(
        model.latent_mask()[0, 0], 1.0 / scale[0], atol=ATOL_TIGHT
    )

    Af = np.asarray(model.Af())
    Qf = np.asarray(model.Qf())
    np.testing.assert_allclose(Af @ Q0 @ Af.T + Qf, Q0, atol=ATOL_TIGHT)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_scaled_dynamics_stable_for_supported_orders(order):
    """Correlation scaling keeps built-in filtering dynamics numerically valid."""
    kernel = HidaMatern(sigma=0.5, rho=0.3, omega=10.0, order=order, s=0.0)
    model = CVHM(n_components=1, dt=0.01, kernels=[kernel])

    K0 = np.asarray(model.Q0())
    Af = np.asarray(model.Af())
    Qf = np.asarray(model.Qf())
    eigvals = np.linalg.eigvalsh((Qf + Qf.T) / 2)
    residual = Af @ K0 @ Af.T + Qf - K0

    assert np.all(np.isfinite(K0))
    assert np.all(np.isfinite(Af))
    assert np.all(np.isfinite(Qf))
    assert eigvals.min() >= -1e-8
    np.testing.assert_allclose(residual, 0.0, atol=ATOL_TIGHT, rtol=ATOL_TIGHT)


@pytest.mark.parametrize(
    "orders",
    [
        [0],
        [0, 0],
        [1, 1],
        [2, 2],
        [0, 1],
        [1, 0],
        [0, 1, 2],
    ],
)
def test_latent_mask(orders):
    kernels = [HidaMatern(order=p) for p in orders]
    K = len(orders)
    L = 2 * sum(k.nple for k in kernels)

    model = CVHM(n_components=K, dt=1.0, kernels=kernels)
    M = model.latent_mask()

    assert M.shape == (K, L)
    # The mask contains the inverse state-correlation scale in the observed
    # coordinate, so its row sums are not exactly one when jitter is nonzero.
    assert jnp.all(M.sum(axis=1) > 0.0)
    assert int(jnp.count_nonzero(M)) == K

    # Each kernel block gets [1, 2, ..., nple]; M selects the first element.
    parts = [jnp.arange(1, k.nple + 1, dtype=float) for k in kernels]
    real_half = jnp.concatenate(parts)
    z = jnp.concatenate([real_half, jnp.zeros_like(real_half)])
    assert jnp.allclose(M @ z, jnp.ones(K))


def test_lift_shapes():
    """``lift`` maps latent-space info to state-space info with correct shapes."""
    T, K, L = 20, 3, 8
    M = jnp.zeros((K, L)).at[0, 0].set(1).at[1, 2].set(1).at[2, 4].set(1)
    j_latent = jnp.ones((T, K))
    J_latent = jnp.eye(K)[None, ...].repeat(T, axis=0)

    j, J = lift(j_latent, J_latent, M)

    assert j.shape == (T, L)
    assert J.shape == (T, L, L)


def test_lift_values():
    """``lift`` correctly applies M to information parameters."""
    K, L = 2, 4
    M = jnp.zeros((K, L)).at[0, 0].set(1).at[1, 2].set(1)
    j_latent = jnp.array([3.0, 5.0])
    J_latent = jnp.array([[2.0, 1.0], [1.0, 4.0]])

    j, J = lift(j_latent, J_latent, M)

    # j = j_latent @ M
    np.testing.assert_allclose(j, j_latent @ M)
    # J = M.T @ J_latent @ M
    np.testing.assert_allclose(J, M.T @ J_latent @ M)


def test_lift_batched():
    """``lift`` handles leading batch dimensions."""
    sequences, T, K, L = 2, 10, 2, 6
    M = jnp.zeros((K, L)).at[0, 0].set(1).at[1, 2].set(1)
    j_latent = jnp.ones((sequences, T, K))
    J_latent = jnp.eye(K)[None, None, ...].repeat(T, axis=1).repeat(sequences, axis=0)

    j, J = lift(j_latent, J_latent, M)

    assert j.shape == (sequences, T, L)
    assert J.shape == (sequences, T, L, L)
    np.testing.assert_allclose(j[0, 0], j_latent[0, 0] @ M)
    np.testing.assert_allclose(J[0, 0], M.T @ J_latent[0, 0] @ M)


def test_project_roundtrip():
    """``project`` recovers latent moments consistent with state embedding."""
    K, L = 2, 4
    M = jnp.zeros((K, L)).at[0, 0].set(1).at[1, 2].set(1)

    # Start from known latent moments
    m_true = jnp.array([[1.0, 2.0]])  # (1, K)
    V_true = jnp.array([[[0.5, 0.1], [0.1, 0.3]]])  # (1, K, K)

    # Build a full-rank state covariance embedding the latent moments
    V_state = jnp.eye(L) * 0.1 + M.T @ V_true[0] @ M
    Z_state = jnp.linalg.inv(V_state)
    m_state = m_true[0] @ M  # (L,)
    z_state = Z_state @ m_state  # (L,)

    # Shape: (sequences=1, time=1, ...)
    z = z_state[None, None, :]
    Z = Z_state[None, None, :, :]

    m_rec, V_rec = project(z, Z, M)

    # m_rec = solve(Z, z) @ M.T = m_state @ M.T = m_true
    np.testing.assert_allclose(m_rec[0, 0], m_true[0], atol=ATOL_TIGHT)
    # V_rec = M @ inv(Z) @ M.T
    V_exp = M @ jnp.linalg.inv(Z_state) @ M.T
    np.testing.assert_allclose(V_rec[0, 0], V_exp, atol=ATOL_TIGHT)


def test_project_matches_sde2gp():
    """``project`` delegates to ``sde2gp`` and returns identical results."""
    T, K, L = 5, 2, 4
    rng = np.random.default_rng(99)
    M = jnp.zeros((K, L)).at[0, 0].set(1).at[1, 2].set(1)

    z = jnp.array(rng.standard_normal((1, T, L)))
    Z_raw = rng.standard_normal((1, T, L, L))
    Z = jnp.einsum("...ij,...kj->...ik", Z_raw, Z_raw) + 10 * jnp.eye(L)

    m1, V1 = project(z, Z, M)
    m2, V2 = sde2gp(z, Z, M)

    np.testing.assert_allclose(np.asarray(m1), np.asarray(m2), atol=ATOL_MED)
    np.testing.assert_allclose(np.asarray(V1), np.asarray(V2), atol=ATOL_MED)


def test_default_poisson_cvi_refines_posterior():
    """The default resolves a nonlinear Poisson posterior better than five steps."""
    rng = np.random.default_rng(7)
    n_time, n_features, n_latents, dt = 80, 8, 2, 0.2
    kernel = HidaMatern(sigma=1.0, rho=1.0, omega=0.0, order=1, s=1e-5)
    latent = sample_gp_latents(kernel, n_time, dt, n_latents, rng)[0]
    C = 0.9 * rng.standard_normal((n_features, n_latents))
    d = np.full(n_features, 1.5)
    y = jnp.asarray(rng.poisson(np.exp(latent @ C.T + d)).astype(float)[None])
    mask = jnp.ones(y.shape, dtype=bool)
    params = Params(C=jnp.asarray(C), d=jnp.asarray(d), R=jnp.asarray(0.0))

    def model(**kwargs):
        return CVHM(
            n_components=n_latents, dt=dt, kernels=[kernel] * n_latents,
            observation="Poisson", **kwargs,
        )

    default = model()
    assert default.cvi_iter == 50
    assert default.lr == 0.5
    context = default._inference_context(1)
    means = [
        np.asarray(m._infer_state(params, y, mask, context).state.m)
        for m in (model(cvi_iter=5), default, model(cvi_iter=200, cvi_tol=0.0))
    ]
    reference = means[-1]
    old_error, default_error = [
        np.linalg.norm(mean - reference) / np.linalg.norm(reference)
        for mean in means[:2]
    ]
    assert old_error > 0.1
    assert default_error < 0.05


def test_gaussian_inference_does_not_require_cvi_iterations():
    kernel = HidaMatern(sigma=1.0, rho=1.0, omega=0.0, order=1)
    y = jnp.asarray(np.random.default_rng(4).normal(size=(1, 20, 2)))
    mask = jnp.ones(y.shape, dtype=bool)
    params = Params(C=jnp.asarray([[0.4], [-0.7]]), d=jnp.zeros(2), R=jnp.eye(2))
    default = CVHM(n_components=1, dt=0.2, kernels=[kernel])
    no_iterations = CVHM(n_components=1, dt=0.2, kernels=[kernel], cvi_iter=0)
    context = default._inference_context(1)
    default_state = default._infer_state(params, y, mask, context).state
    direct_state = no_iterations._infer_state(params, y, mask, context).state
    default_moments = (default_state.m, default_state.V)
    direct_moments = (direct_state.m, direct_state.V)
    for actual, expected in zip(default_moments, direct_moments):
        np.testing.assert_allclose(actual, expected, rtol=ATOL_TIGHT, atol=ATOL_TIGHT)


def test_CVHM(capsys):
    np.random.seed(1234)
    T = 2000
    n_obs = 50
    n_factors = 2
    dt = 1.0
    sigma = 1.0
    rho = 50.0

    kernels = [HidaMatern(sigma, rho, 0.0, 0) for k in range(n_factors)]
    # params = Params()

    x = np.column_stack(
        [sample_matern(T, dt, sigma, rho), sample_matern(T, dt, sigma, rho)]
    )

    C = np.random.rand(n_obs, n_factors)
    d = np.ones(n_obs) + 1

    y = np.random.poisson(np.exp(x @ C.T + np.expand_dims(d, 0)))
    y = jnp.array(y, dtype=float)
    y = jnp.expand_dims(y, 0)

    with capsys.disabled():
        model = CVHM(n_factors, dt, kernels, max_iter=20, observation="Poisson")
        result = model.fit(y)
    m, V = result.posterior
    m = m[0]
    V = V[0]

    assert m.shape == (T, n_factors)
    assert V.shape == (T, n_factors, n_factors)


def test_readout_change_is_invariant_to_glm_rotation():
    C = jnp.asarray([[1.0, 0.0], [0.0, 2.0], [1.0, -1.0]])
    theta = 0.37
    rotation = jnp.asarray(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    old = Params(C=C, d=jnp.zeros(3), R=jnp.eye(3))
    new = Params(C=C @ rotation, d=old.d, R=old.R)
    assert float(readout_change(new, old)) < 1e-6


def test_readout_change_detects_loading_gain():
    C = jnp.asarray([[0.2], [2.0]])
    old = Params(C=C, d=jnp.zeros(2), R=jnp.eye(2))
    new = Params(C=2 * C, d=old.d, R=old.R)
    np.testing.assert_allclose(readout_change(new, old), 1.0, atol=1e-6)


def test_readout_change_detects_small_loading_change():
    old = Params(C=jnp.array([[0.1]]), d=jnp.zeros(1), R=jnp.eye(1))
    new = Params(C=jnp.array([[0.2]]), d=old.d, R=old.R)
    np.testing.assert_allclose(readout_change(new, old), 0.1, atol=1e-10)


def test_readout_change_reduced_gram_matches_explicit():
    rng = np.random.default_rng(84)
    for n, k in ((5, 2), (2, 5), (50, 3)):
        old_C, new_C = rng.normal(size=(2, n, k))
        old = Params(C=jnp.asarray(old_C), d=jnp.zeros(n), R=jnp.eye(n))
        new = Params(C=jnp.asarray(new_C), d=old.d, R=old.R)
        expected = np.linalg.norm(new_C @ new_C.T - old_C @ old_C.T) / (
            (np.linalg.norm(new_C) + np.linalg.norm(old_C)) * max(1, np.linalg.norm(old_C))
        )
        np.testing.assert_allclose(readout_change(new, old), expected, rtol=ATOL_TIGHT)


def test_ard_change_detects_rotation_and_precision():
    C = jnp.array([[1., 0.], [0., 2.]])
    old = Params(C=C, d=jnp.zeros(2), R=jnp.eye(2), alpha=jnp.array([1., 2.]))
    rotated = Params(C=C @ jnp.array([[0., -1.], [1., 0.]]), d=old.d, R=old.R, alpha=old.alpha)
    assert float(readout_change(rotated, old)) < ATOL_TIGHT
    assert float(readout_change(rotated, old, ard=True)) > 0.05
    changed_alpha = Params(C=C, d=old.d, R=old.R, alpha=old.alpha * 2)
    np.testing.assert_allclose(readout_change(changed_alpha, old, ard=True), np.log(2))


def test_readout_change_detects_a_change_across_features():
    """Only latent rotations are gauge; re-weighting features is a real change."""
    C = jnp.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    old = Params(C=C, d=jnp.zeros(3), R=jnp.eye(3))
    new = Params(C=C[jnp.asarray([2, 1, 0])], d=old.d, R=old.R)
    assert float(readout_change(new, old)) > 0.3


def test_ard_fit_does_not_converge_while_precisions_change():
    class ChangingPrecisionGaussian(Gaussian):
        @classmethod
        def solve_readout(cls, loading, settings, params, y, valid_y, m, V):
            return (
                Params(C=params.C, d=params.d, R=params.R, alpha=2 * params.alpha),
                jnp.array(0.0),
            )

    params = Params(C=jnp.array([[0.2], [0.4]]), d=jnp.zeros(2),
                    R=jnp.eye(2), alpha=jnp.ones(1))
    kernel = HidaMatern(1.0, 1.0, 0.0, 0)
    try:
        model = CVHM(
            1, 1.0, [kernel], params=params, observation="ChangingPrecisionGaussian",
            loading="ard", max_iter=4, min_iter=1, convergence_patience=1, cvi_iter=0,
        )
        model.fit(jnp.asarray(np.random.default_rng(8).normal(size=(8, 2))), random_state=0)
    finally:
        CVI.registry.pop("ChangingPrecisionGaussian", None)
    assert model.n_iter_ == 4
    assert not model.converged_
    np.testing.assert_allclose(model.params.alpha, [16.0])


def test_convergence_stops_a_fit_and_reports_diagnostics():
    model = CVHM(
        n_components=1,
        dt=0.5,
        kernels=[HidaMatern(sigma=1.2, rho=2.0, omega=0.3, order=1, s=1e-5)],
        lr=0.2,
        max_iter=10,
        cvi_iter=1,
        tol=1.0,
    ).fit(jnp.asarray(np.random.default_rng(0).normal(size=(1, 16, 2))), random_state=0)
    assert model.converged_ is True
    assert model.min_iter <= model.n_iter_ < model.max_iter


def test_ard_recovers_latent_dimensionality_in_the_full_fit():
    """Inside the EM loop, ARD zeroes surplus latents that fixed ridge only shrinks."""
    rng = np.random.default_rng(0)
    n_time, n_features, n_true, n_fit = 160, 16, 2, 4
    kernel = HidaMatern(sigma=1.0, rho=8.0, omega=0.0, order=1)
    C = rng.normal(scale=0.8, size=(n_features, n_true))
    latents = sample_gp_latents(kernel, n_time, 1.0, n_true, rng, n_sequences=2)
    y = latents @ C.T + rng.normal(scale=0.3, size=(2, n_time, n_features))

    def loading_norms(loading):
        model = CVHM(
            n_components=n_fit,
            dt=1.0,
            kernels=[kernel] * n_fit,
            observation="Gaussian",
            loading=loading,
            max_iter=200,
            tol=1e-4,
            min_iter=5,
            convergence_patience=3,
        ).fit(jnp.asarray(y), random_state=0)
        norms = np.sort(np.linalg.norm(np.asarray(model.params.C), axis=0))[::-1]
        return norms, np.sort(np.asarray(model.params.alpha))

    ard_norms, ard_alpha = loading_norms("ard")
    ridge_norms, _ = loading_norms("ridge")

    # ARD: surplus columns are pruned to numerical zero and carry far larger precision.
    assert ard_norms[n_true:].max() < 1e-6 * ard_norms[n_true - 1]
    assert ard_alpha[n_true] > 100 * ard_alpha[n_true - 1]
    # Ridge only shrinks them, leaving nonzero loadings.
    assert ridge_norms[n_true:].min() > 1e-3 * ridge_norms[n_true - 1]


def test_fixed_loading_keeps_a_supplied_precision():
    """``fixed`` leaves the whole supplied readout alone, including ``alpha``."""
    start = Params(
        C=jnp.asarray([[0.5], [0.2], [0.3], [0.1]]),
        d=jnp.zeros(4),
        R=jnp.eye(4),
        alpha=jnp.asarray([7.0]),
    )
    y = jnp.asarray(np.random.default_rng(0).normal(size=(1, 30, 4)))
    model = CVHM(
        1, 1.0, [HidaMatern(order=0)], params=start, loading="fixed", max_iter=2, min_iter=1
    ).fit(y, random_state=0)
    np.testing.assert_array_equal(np.asarray(model.params.alpha), [7.0])


def test_loading_configuration_is_read_when_fitting_not_when_constructing():
    """Changing ``loading_config`` or ``loading`` on a built model takes effect."""
    y = jnp.asarray(np.random.default_rng(1).normal(size=(1, 30, 4)))
    model = CVHM(
        1, 1.0, [HidaMatern(order=0)], loading_config={"alpha": 0.5}, max_iter=2, min_iter=1
    )
    model.loading_config = {"alpha": 9.0}
    np.testing.assert_allclose(model.fit(y, random_state=0).params.alpha, [9.0])

    model.loading, model.loading_config = "ard", None
    fitted = model.fit(y, random_state=0)
    assert np.isfinite(np.asarray(fitted.params.alpha)).all()


def test_invalid_loading_configuration_fails_at_construction():
    with pytest.raises(ValueError, match="alpha"):
        CVHM(1, 1.0, [HidaMatern(order=0)], loading_config={"alpha": [-1.0]})


@pytest.mark.parametrize(
    "loading, variance, alpha, score, expected",
    [
        ("ridge", 1.0, 1.0, 0.0, READOUT_OK),
        ("ard", 1.0, 1.0, 5.0, READOUT_OK),
        ("ard", 1.0, 1.0, jnp.nan, NONFINITE_EVIDENCE),
        ("ard", 1.0, -1.0, 5.0, NONFINITE_PRECISION),
        ("ridge", 0.0, 1.0, 0.0, NONFINITE_VARIANCE),
        ("ard", jnp.nan, -1.0, jnp.nan, NONFINITE_VARIANCE),  # reported first
    ],
)
def test_gaussian_readout_failure_codes(loading, variance, alpha, score, expected):
    params = Params(
        C=jnp.ones((2, 1)), d=jnp.zeros(2), R=variance * jnp.eye(2), alpha=jnp.asarray([alpha])
    )
    assert int(Gaussian.readout_failure(loading, params, score)) == expected


def test_poisson_ridge_cannot_fail_on_a_missing_score():
    """A NaN score is only a failure for ARD, where it is the evidence."""
    params = Params(C=jnp.ones((2, 1)), d=jnp.zeros(2), R=jnp.asarray(0.0), alpha=jnp.ones(1))
    assert int(Poisson.readout_failure("ridge", params, jnp.nan)) == READOUT_OK
    assert int(Poisson.readout_failure("ard", params, jnp.nan)) == NONFINITE_EVIDENCE


def test_fixed_loading_leaves_the_supplied_readout_untouched():
    """A frozen fit infers latents under the given readout and never refits it."""
    rng = np.random.default_rng(0)
    kernels = [HidaMatern(1.0, 8.0, 0.0, 1)]
    start = Params(
        C=jnp.asarray(rng.normal(size=(4, 1))),
        d=jnp.asarray(rng.normal(size=4)),
        R=jnp.diag(jnp.asarray([0.5, 0.6, 0.7, 0.8])),
    )
    y = jnp.asarray(rng.normal(size=(1, 40, 4)))

    model = CVHM(
        n_components=1, dt=1.0, kernels=kernels, observation="Gaussian",
        loading="fixed", params=start, max_iter=5,
    ).fit(y, random_state=0)

    for name in ("C", "d", "R"):
        np.testing.assert_array_equal(
            np.asarray(getattr(model.params, name)), np.asarray(getattr(start, name))
        )
    assert np.isfinite(np.asarray(model.posterior[0])).all()


def test_poisson_ard_recovers_relevance_in_full_fit():
    """Poisson ARD prunes surplus latents while fitting partially observed data."""
    rng = np.random.default_rng(3)
    n_sequences, n_time, n_features = 2, 120, 12
    n_true, n_fit, dt = 2, 4, 0.1
    kernel = HidaMatern(sigma=1.0, rho=1.0, omega=0.0, order=1, s=1e-5)
    latent = sample_gp_latents(kernel, n_time, dt, n_true, rng, n_sequences)
    C = rng.normal(size=(n_features, n_true))
    C = 0.7 * C / np.linalg.norm(C, axis=1, keepdims=True)
    d = np.log(0.5) + rng.normal(scale=0.15, size=n_features)
    y = jnp.asarray(rng.poisson(np.exp(latent @ C.T + d)).astype(float))
    valid = jnp.asarray(rng.random(y.shape) > 0.2).at[0, 0, :].set(True)
    initial = Poisson.initialize_params(y, valid, n_fit, random_state=3)
    initial = Params(C=initial.C, d=initial.d, R=initial.R, alpha=jnp.ones(n_fit))

    model = CVHM(
        n_components=n_fit, dt=dt, kernels=[kernel] * n_fit, params=initial,
        observation="Poisson", loading="ard", loading_config={"iterations": 10},
        max_iter=150, min_iter=5, tol=1e-3, convergence_patience=3,
    ).fit(y, valid, random_state=3)
    alpha = np.sort(np.asarray(model.params.alpha))
    assert model.converged_
    assert alpha[n_true] > 10 * alpha[n_true - 1]
    means, covariances = map(np.asarray, model.posterior)
    estimated_C = np.asarray(model.params.C)
    log_rate = means @ estimated_C.T + np.asarray(model.params.d)
    log_rate += 0.5 * np.einsum("ni,stij,nj->stn", estimated_C, covariances, estimated_C)
    rate = np.exp(np.minimum(log_rate, MAX_LOGRATE))
    observations, mask = np.asarray(y), np.asarray(valid)
    baseline = np.sum(np.where(mask, observations, 0), axis=(0, 1)) / np.sum(mask, axis=(0, 1))
    baseline = np.broadcast_to(baseline, observations.shape)

    def deviance(prediction):
        counts, expected = observations[~mask], prediction[~mask]
        term = np.zeros_like(counts)
        positive = counts > 0
        term[positive] = counts[positive] * np.log(counts[positive] / expected[positive])
        return 2 * np.sum(term - counts + expected)

    assert 1 - deviance(rate) / deviance(baseline) > 0.1


def test_poisson_ard_does_not_require_gaussian_residual_degrees_of_freedom():
    """Poisson has no fitted variance, so its loading Hessian permits three steps and two latents."""
    kernel = HidaMatern(1.0, 1.0, 0.0, 0)
    params = Params(C=0.3 * jnp.eye(2), d=jnp.zeros(2), R=jnp.asarray(0.0), alpha=jnp.ones(2))
    model = CVHM(
        2, 1.0, [kernel, kernel], params=params, observation="Poisson",
        loading="ard", loading_config={"iterations": 5},
        max_iter=1, min_iter=1, cvi_iter=0,
    ).fit(jnp.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), random_state=0)
    assert np.isfinite(np.asarray(model.params.alpha)).all()


@pytest.mark.parametrize("count", [0.0, 1100.0])
def test_poisson_ard_rejects_unbounded_bias_evidence(count):
    """A flat bias prior yields a divergent integral at either count extreme."""
    kernel = HidaMatern(1.0, 1.0, 0.0, 0)
    model = CVHM(1, 1.0, [kernel], observation="Poisson", loading="ard")
    with pytest.raises(ValueError, match="positive total counts and a mean count"):
        model.fit(jnp.full((10, 1), count), random_state=0)


def test_poisson_rejects_zero_count_feature_on_init():
    """Poisson initialization rejects dead features instead of smoothing counts."""
    kernel = HidaMatern(1.0, 1.0, 0.0, 0)
    y = jnp.array([[1.0, 0.0], [2.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    model = CVHM(1, 1.0, [kernel], observation="Poisson", loading="ridge")
    with pytest.raises(ValueError, match="positive total counts"):
        model.fit(y, random_state=0)


def test_loading_kind_is_rejected_when_the_readout_lacks_it():
    """A readout declares the loading kinds it implements."""

    class RidgeOnlyReadout(CVI):
        pass

    try:
        with pytest.raises(ValueError, match="not supported by observation"):
            CVHM(1, 1.0, [HidaMatern(1.0, 1.0, 0.0, 0)],
                 observation="RidgeOnlyReadout", loading="ard")
        # ``fit`` reads the live loading kind, so it rejects the same pair rather
        # than failing later inside the solver.
        model = CVHM(1, 1.0, [HidaMatern(1.0, 1.0, 0.0, 0)],
                     observation="RidgeOnlyReadout")
        model.loading = "ard"
        with pytest.raises(ValueError, match="not supported by observation"):
            model.fit(jnp.zeros((1, 10, 1)), random_state=0)
    finally:
        CVI.registry.pop("RidgeOnlyReadout", None)


def test_builtin_readouts_declare_their_loading_kinds():
    assert CVI.supported_loadings == frozenset({"ridge", "fixed"})
    for readout in (Gaussian, Poisson):
        assert readout.supported_loadings == frozenset({"ridge", "ard", "fixed"})


def test_progress_updates_per_iteration(monkeypatch):
    class FakeProgress:
        def __init__(self):
            self.add_task_calls = []
            self.update_calls = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def add_task(self, description, total, **fields):
            self.add_task_calls.append(
                {"description": description, "total": total, "fields": fields}
            )
            return 123

        def update(self, task_id, **kwargs):
            self.update_calls.append((task_id, kwargs))

    fake_pbar = FakeProgress()

    import cvhmax.cvhm as cvhm_mod

    monkeypatch.setattr(cvhm_mod, "training_progress", lambda: fake_pbar)

    rng = np.random.default_rng(0)
    y = jnp.asarray(rng.poisson(3.0, size=(2, 12, 3)).astype(float))
    valid_y = jnp.ones_like(y, dtype=bool)
    kernels = [HidaMatern(1.0, 1.0, 0.0, 0)]

    model = CVHM(
        n_components=1,
        dt=1.0,
        kernels=kernels,
        observation="Poisson",
        loading="ridge",
        cvi_iter=2,
        max_iter=3,
        min_iter=3,
    )
    model.fit(y, valid_y=valid_y, random_state=0)

    assert len(fake_pbar.add_task_calls) == 1
    assert fake_pbar.add_task_calls[0]["fields"]["nell_display"] == "n/a"
    assert fake_pbar.add_task_calls[0]["fields"]["change_display"] == "n/a"
    assert [kwargs["completed"] for _, kwargs in fake_pbar.update_calls] == [1, 2, 3]

    for (task_id, kwargs), change in zip(fake_pbar.update_calls, model.history_["change"]):
        assert task_id == 123
        assert "advance" not in kwargs
        assert isinstance(kwargs["nell"], float) and np.isfinite(kwargs["nell"])
        assert kwargs["nell_display"] == f"{kwargs['nell']:.3f}"
        assert kwargs["change_display"] == f"{change:.3g}"


def test_repeated_fit_and_infer_reuse_compiled_steps():
    """Refitting with changed hyperparameters and calling infer() do not recompile."""
    from cvhmax.inference import _e_step, _m_step

    rng = np.random.default_rng(1)
    y = jnp.asarray(rng.standard_normal((2, 20, 4)))
    kernels = [HidaMatern(1.0, 1.0, 0.0, 0) for _ in range(2)]

    e_before = _e_step._cache_size()
    m_before = _m_step._cache_size()

    first = CVHM(
        n_components=2,
        dt=1.0,
        kernels=kernels,
        observation="Gaussian",
        loading="ridge",
        loading_config={"alpha": 0.1},
        cvi_iter=1,
        lr=1,
        max_iter=3,
        min_iter=3,
    ).fit(y, random_state=0)

    e_cached = _e_step._cache_size()
    m_cached = _m_step._cache_size()
    assert e_cached - e_before <= 2  # the cold first E-step and the warm continuation
    assert m_cached - m_before <= 1

    second = CVHM(
        n_components=2,
        dt=1.0,
        kernels=kernels,
        observation="Gaussian",
        loading="ridge",
        loading_config={"alpha": [0.2, 0.5]},
        cvi_iter=3,
        lr=0.5,
        max_iter=4,
        min_iter=4,
    ).fit(y, random_state=1)
    second.infer(y)
    second.infer(y, max_iter=10, tol=1e-4, lr=0.5)
    first.infer(y)

    assert _e_step._cache_size() == e_cached
    assert _m_step._cache_size() == m_cached


@pytest.mark.parametrize("loading", ["ridge", "fixed"])
def test_nonfinite_supplied_params_are_rejected(loading):
    """Supplied loadings and biases must be finite; a fit could not recover from them."""
    params = Params(
        C=jnp.array([[0.5], [-0.5]]),
        d=jnp.array([jnp.nan, 0.0]),
        R=jnp.eye(2),
    )
    with pytest.raises(ValueError, match="must be finite"):
        CVHM(
            n_components=1,
            dt=1.0,
            kernels=[HidaMatern(1.0, 1.0, 0.0, 0)],
            params=params,
            loading=loading,
        )


@pytest.mark.parametrize("readout", [Gaussian, Poisson])
@pytest.mark.parametrize("loading", ["ridge", "fixed"])
def test_nonfinite_readout_is_a_failure_for_every_loading_kind(readout, loading):
    R = jnp.eye(2) if readout is Gaussian else jnp.asarray(0.0)
    finite = Params(C=jnp.ones((2, 1)), d=jnp.zeros(2), R=R, alpha=jnp.ones(1))
    assert int(readout.readout_failure(loading, finite, jnp.nan)) == READOUT_OK
    nonfinite = Params(C=jnp.array([[1.0], [jnp.inf]]), d=finite.d, R=R, alpha=finite.alpha)
    assert int(readout.readout_failure(loading, nonfinite, jnp.nan)) == NONFINITE_READOUT


def test_nonfinite_posterior_fails_with_finite_readout():
    """A fixed readout cannot go non-finite, so the posterior is checked itself."""

    class PoisonedGaussian(Gaussian):
        @classmethod
        def initialize_info(cls, params, y, valid_y):
            j, J = Gaussian.initialize_info(params, y, valid_y)
            return j.at[0, 0].set(jnp.nan), J

    y = jnp.asarray(np.random.default_rng(3).normal(size=(1, 12, 2)))
    params = Params(C=jnp.array([[0.5], [-0.5]]), d=jnp.zeros(2), R=jnp.eye(2))
    try:
        model = CVHM(
            n_components=1,
            dt=1.0,
            kernels=[HidaMatern(1.0, 1.0, 0.0, 0)],
            params=params,
            observation="PoisonedGaussian",
            loading="fixed",
            max_iter=3,
            cvi_iter=0,
        )
        with pytest.raises(FloatingPointError, match="posterior became non-finite at iteration 1"):
            model.fit(y, random_state=0)
    finally:
        CVI.registry.pop("PoisonedGaussian", None)


def test_history_records_every_iteration_and_its_components():
    rng = np.random.default_rng(4)
    y = jnp.asarray(rng.poisson(3.0, size=(2, 16, 3)).astype(float))
    kernels = [HidaMatern(1.0, 1.0, 0.0, 0) for _ in range(2)]
    base = {
        "score", "change", "gram_change", "bias_change", "noise_change",
        "cvi_iter", "cvi_change",
    }

    ridge = CVHM(2, 1.0, kernels, observation="Poisson", loading="ridge",
                 cvi_iter=2, max_iter=4, min_iter=4).fit(y, random_state=0)
    assert set(ridge.history_) == base
    assert all(len(values) == ridge.n_iter_ for values in ridge.history_.values())
    compared = ("gram_change", "bias_change", "noise_change")
    components = np.stack([ridge.history_[key] for key in compared])
    np.testing.assert_array_equal(ridge.history_["change"], components.max(axis=0))
    assert np.all((ridge.history_["cvi_iter"] >= 1) & (ridge.history_["cvi_iter"] <= 2))
    assert np.all(np.isfinite(ridge.history_["cvi_change"]))

    ard = CVHM(2, 1.0, kernels, observation="Poisson", loading="ard",
               loading_config={"iterations": 2}, cvi_iter=2, max_iter=2,
               min_iter=2).fit(y, random_state=0)
    assert set(ard.history_) == base | {"loading_change", "log_alpha_change"}

    fixed = CVHM(2, 1.0, kernels, observation="Poisson", params=ridge.params,
                 loading="fixed", cvi_iter=2, max_iter=3, min_iter=1,
                 convergence_patience=1).fit(y, random_state=0)
    np.testing.assert_array_equal(fixed.history_["change"], 0.0)
    assert fixed.converged_ and fixed.n_iter_ == 2


def test_cvi_early_stopping_and_infer_overrides():
    """Inner CVI stops once posterior change falls below cvi_tol, and infer accepts overrides."""
    rng = np.random.default_rng(9)
    n_time, n_features, n_latents, dt = 40, 6, 2, 0.1
    kernel = HidaMatern(sigma=1.0, rho=1.0, omega=0.0, order=1, s=1e-5)
    latent = sample_gp_latents(kernel, n_time, dt, n_latents, rng)[0]
    C = 0.5 * rng.standard_normal((n_features, n_latents))
    d = np.full(n_features, 0.5)
    y = jnp.asarray(rng.poisson(np.exp(latent @ C.T + d)).astype(float)[None])
    mask = jnp.ones(y.shape, dtype=bool)
    params = Params(C=jnp.asarray(C), d=jnp.asarray(d), R=jnp.asarray(0.0))

    model = CVHM(
        n_components=n_latents,
        dt=dt,
        kernels=[kernel] * n_latents,
        params=params,
        observation="Poisson",
        cvi_iter=40,
        cvi_tol=1e-3,
    )
    ctx = model._inference_context(1)
    stopped = model._infer_state(params, y, mask, ctx)
    full = model._infer_state(params, y, mask, ctx, cvi_tol=0.0)
    assert 1 <= int(stopped.steps) < 40
    assert float(stopped.change) <= 1e-3
    assert int(stopped.steps) < int(full.steps)
    np.testing.assert_allclose(stopped.state.m, full.state.m, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(stopped.state.V, full.state.V, rtol=1e-2, atol=1e-2)

    # Conjugate Gaussian settles in one check with zero change.
    g_params = Params(C=jnp.asarray(C), d=jnp.asarray(d), R=jnp.eye(n_features))
    g_model = CVHM(n_latents, dt, [kernel] * n_latents, params=g_params, cvi_iter=20)
    g_result = g_model._infer_state(g_params, y, mask, ctx)
    assert int(g_result.steps) == 1
    assert float(g_result.change) == 0.0

    # infer() per-call overrides do not mutate the model and match an explicit model.
    explicit = CVHM(
        n_components=n_latents,
        dt=dt,
        kernels=[kernel] * n_latents,
        params=params,
        observation="Poisson",
        cvi_iter=5,
        cvi_tol=0.0,
        lr=0.5,
    )
    for actual, expected in zip(
        model.infer(y, max_iter=5, tol=0.0, lr=0.5), explicit.infer(y)
    ):
        np.testing.assert_allclose(actual, expected, rtol=ATOL_TIGHT, atol=ATOL_TIGHT)
    assert (model.cvi_iter, model.cvi_tol, model.lr) == (40, 1e-3, 0.5)

    # Fresh-start warm-up obeys lr (visible with zero subsequent CVI iterations).
    undamped_warmup = model.infer(y, max_iter=0, lr=1.0)[0]
    damped_warmup = model.infer(y, max_iter=0, lr=0.2)[0]
    assert not np.allclose(undamped_warmup, damped_warmup)


@pytest.mark.parametrize("bad_dt", [0.0, -0.5, float("nan"), float("inf")])
def test_invalid_dt_is_rejected_at_construction(bad_dt):
    with pytest.raises(ValueError, match="dt must be finite and strictly positive"):
        CVHM(1, bad_dt, [HidaMatern(order=0)])


def test_invalid_n_components_and_kernel_count_rejected_at_construction():
    with pytest.raises(ValueError, match="n_components must be >= 1"):
        CVHM(0, 0.1, [])
    with pytest.raises(ValueError, match="len\\(kernels\\)"):
        CVHM(2, 0.1, [HidaMatern(order=0)])
    with pytest.raises(ValueError, match="len\\(kernels\\)"):
        CVHM(2, 0.1, [HidaMatern(order=0)] * 3)


@pytest.mark.parametrize("bad_lr", [0.0, -0.5, float("nan"), float("inf")])
def test_invalid_lr_is_rejected_at_construction_and_in_infer(bad_lr):
    kernel = HidaMatern(order=0)
    with pytest.raises(ValueError, match="lr must be finite and strictly positive"):
        CVHM(1, 1.0, [kernel], lr=bad_lr)

    params = Params(C=jnp.ones((2, 1)), d=jnp.zeros(2), R=jnp.eye(2))
    model = CVHM(1, 1.0, [kernel], params=params)
    with pytest.raises(ValueError, match="lr must be finite and strictly positive"):
        model.infer(jnp.zeros((1, 4, 2)), lr=bad_lr)


def test_nan_component_in_readout_change_prevents_convergence():
    """A NaN in a later change component (e.g. R) must propagate to history_['change']."""

    class NaNNoiseReadout(Poisson):
        @classmethod
        def solve_readout(cls, loading, settings, params, y, valid_y, m, V):
            return (
                Params(C=params.C, d=params.d, R=jnp.asarray(jnp.nan), alpha=params.alpha),
                jnp.asarray(0.0),
            )

    y = jnp.asarray(np.random.default_rng(11).poisson(2.0, size=(1, 10, 2)).astype(float))
    params = Params(C=jnp.array([[0.3], [-0.3]]), d=jnp.zeros(2), R=jnp.asarray(0.0))
    try:
        model = CVHM(
            1,
            1.0,
            [HidaMatern(order=0)],
            params=params,
            observation="NaNNoiseReadout",
            loading="ridge",
            max_iter=3,
            min_iter=1,
            convergence_patience=1,
            cvi_iter=0,
        ).fit(y, random_state=0)
    finally:
        CVI.registry.pop("NaNNoiseReadout", None)

    assert not model.converged_
    assert model.n_iter_ == 3
    assert np.all(np.isnan(model.history_["change"]))


def test_heterogeneous_kernels_rotate_initialized_loadings():
    """Heterogeneous kernels rotate FA-initialized C orthogonally; identical kernels do not."""
    rng = np.random.default_rng(19)
    T, N = 40, 8
    f = rng.standard_normal((1, T, 1))
    C_true = rng.standard_normal((N, 1))
    y = jnp.asarray(f @ C_true.T + 0.1 * rng.standard_normal((1, T, N)))
    valid = jnp.ones_like(y, dtype=bool)
    raw = Gaussian.initialize_params(y, valid, 3, random_state=4)

    same = CVHM(
        3, 0.1, [HidaMatern(order=1, rho=0.5)] * 3,
        observation="Gaussian", loading="fixed", max_iter=1, min_iter=1, cvi_iter=0,
    ).fit(y, valid, random_state=4)
    np.testing.assert_allclose(np.asarray(same.params.C), np.asarray(raw.C), atol=ATOL_TIGHT)

    mixed = CVHM(
        3, 0.1, [HidaMatern(order=1, rho=r) for r in (0.05, 0.25, 1.25)],
        observation="Gaussian", loading="fixed", max_iter=1, min_iter=1, cvi_iter=0,
    ).fit(y, valid, random_state=4)
    # Orthogonal rotation preserves the Gram C C^T while changing the column basis.
    np.testing.assert_allclose(
        np.asarray(mixed.params.C @ mixed.params.C.T),
        np.asarray(raw.C @ raw.C.T),
        rtol=ATOL_MED,
        atol=ATOL_MED,
    )
    assert not np.allclose(np.asarray(mixed.params.C), np.asarray(raw.C))


@pytest.mark.parametrize("bank", [(0.06, 1.2), (1.2, 0.06)])
def test_multiscale_ard_selects_true_timescale_regardless_of_kernel_order(bank):
    """Multi-scale ARD keeps the matching slow kernel in either slot ordering."""
    rng = np.random.default_rng(42)
    S, T, N, dt = 6, 100, 16, 0.1
    slow = HidaMatern(sigma=1.0, rho=1.2, omega=0.0, order=1, s=1e-5)
    f_true = sample_gp_latents(slow, T, dt, 1, rng, n_sequences=S)
    C_true = rng.standard_normal((N, 1)) * 0.8
    y = jnp.asarray(f_true @ C_true.T + rng.standard_normal((S, T, N)) * 0.4)

    kernels = [HidaMatern(order=1, rho=r, s=1e-5) for r in bank]
    model = CVHM(
        2, dt, kernels,
        observation="Gaussian",
        loading="ard",
        loading_config={"iterations": 5},
        max_iter=35,
        min_iter=10,
        tol=0.005,
        cvi_iter=0,
    ).fit(y, random_state=0)

    alphas = np.asarray(model.params.alpha)
    slow_idx = bank.index(1.2)
    fast_idx = bank.index(0.06)
    assert alphas[fast_idx] > 10.0 * alphas[slow_idx], (bank, alphas)
