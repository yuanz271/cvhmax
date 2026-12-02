"""CUDA-backed JAX integration tests."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cvhmax.cvhm import CVHM
from cvhmax.hm import HidaMatern
from cvhmax.readout import Params


def _gpu_available():
    try:
        return bool(jax.devices("gpu"))
    except RuntimeError:
        return False


def _cpu_available():
    try:
        return bool(jax.devices("cpu"))
    except RuntimeError:
        return False


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _gpu_available(), reason="CUDA JAX backend unavailable"),
    pytest.mark.skipif(not _cpu_available(), reason="CPU JAX backend unavailable"),
]


def _fit_on_device(y, device, mask):
    """Fit the small integration model with all arrays on ``device``."""
    with jax.default_device(device):
        model = CVHM(
            n_components=1,
            dt=1.0,
            kernels=[HidaMatern(sigma=1.0, rho=2.0, omega=0.0, order=0)],
            observation="Gaussian",
            max_iter=2,
            cvi_iter=1,
        )
        model.fit(jax.device_put(y, device), jax.device_put(mask, device), random_state=0)
    return model.posterior


@pytest.mark.parametrize("partial", [False, True])
def test_cvhm_cpu_gpu_parity(partial):
    """A representative CVHM fit agrees between CPU and CUDA backends."""
    gpu = jax.devices("gpu")[0]
    cpu = jax.devices("cpu")[0]
    n_sequences = 1
    n_time = 6
    n_features = 2
    rng = np.random.default_rng(0)
    y = rng.normal(size=(n_sequences, n_time, n_features))
    mask = np.ones_like(y, dtype=bool)
    if partial:
        mask[0, ::2, 0] = False
        mask[0, 1::2, 1] = False

    cpu_posterior = _fit_on_device(y, cpu, mask)
    gpu_posterior = _fit_on_device(y, gpu, mask)
    cpu_means, cpu_covariances = cpu_posterior
    gpu_means, gpu_covariances = gpu_posterior

    assert all(device.platform == "cpu" for device in cpu_means.devices())
    assert all(device.platform == "cpu" for device in cpu_covariances.devices())
    assert all(device.platform == "gpu" for device in gpu_means.devices())
    assert all(device.platform == "gpu" for device in gpu_covariances.devices())
    assert cpu_means.shape == gpu_means.shape == (n_sequences, n_time, 1)
    assert cpu_covariances.shape == gpu_covariances.shape == (
        n_sequences,
        n_time,
        1,
        1,
    )
    np.testing.assert_allclose(
        np.asarray(cpu_means), np.asarray(gpu_means), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(cpu_covariances),
        np.asarray(gpu_covariances),
        rtol=1e-5,
        atol=1e-6,
    )
    assert np.isfinite(np.asarray(gpu_means)).all()
    assert np.isfinite(np.asarray(gpu_covariances)).all()


def test_gpu_order2_poisson_inference_is_finite_under_default_matmul_precision():
    """Order-2 K=8 T=344 Poisson inference stays finite on GPU without TF32 env vars."""
    gpu = jax.devices("gpu")[0]
    rng = np.random.default_rng(12)
    n_sequences, n_time, n_features, n_components = 4, 344, 64, 8
    dt, rho = 0.05, 0.224
    dtype = jnp.result_type(1.0)
    y = rng.poisson(1.5, size=(n_sequences, n_time, n_features))
    C = 0.3 * rng.standard_normal((n_features, n_components))
    d = np.full(n_features, np.log(1.5))

    with jax.default_device(gpu):
        kernels = [HidaMatern(order=2, rho=rho) for _ in range(n_components)]
        params = Params(
            C=jnp.asarray(C, dtype=dtype),
            d=jnp.asarray(d, dtype=dtype),
            R=jnp.asarray(0.0, dtype=dtype),
        )
        model = CVHM(
            n_components=n_components,
            dt=dt,
            kernels=kernels,
            params=params,
            observation="Poisson",
            loading="ridge",
            cvi_iter=20,
            max_iter=2,
            min_iter=2,
        )
        y_gpu = jax.device_put(jnp.asarray(y, dtype=dtype), gpu)

        # Default JAX matmul precision (TF32 on Ampere+/Ada GPUs) must match
        # explicit full IEEE-754 matmul precision and stay finite.
        m_default, V_default = model.infer(y_gpu)
        with jax.default_matmul_precision("highest"):
            m_highest, V_highest = model.infer(y_gpu)

        assert np.isfinite(np.asarray(m_default)).all()
        assert np.isfinite(np.asarray(V_default)).all()
        np.testing.assert_allclose(
            np.asarray(m_default), np.asarray(m_highest), rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(V_default), np.asarray(V_highest), rtol=1e-5, atol=1e-5
        )

        fitted = model.fit(y_gpu, random_state=0)
        assert np.isfinite(np.asarray(fitted.posterior[0])).all()
        assert np.isfinite(np.asarray(fitted.posterior[1])).all()
