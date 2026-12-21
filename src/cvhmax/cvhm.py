import math
import secrets
from collections.abc import Sequence
from dataclasses import dataclass, field
from os import PathLike
from typing import Any

import jax
import numpy as np
from jax import Array
from jax import numpy as jnp

from .cvi import CVI
from .gaussian import Gaussian
from .hm import _dynamics_from_covariances
from .inference import (
    _assemble_dynamics_matrices,
    _e_step,
    _EStepResult,
    _InferenceContext,
    _invert_dynamics_noises,
    _m_step,
    _ScaledDynamics,
)
from .readout import (
    FAILURE_MESSAGES,
    READOUT_OK,
    Loading,
    Params,
    loading_settings,
    penalty,
    resolve_alpha,
)
from .serialization import portable_config
from .utils import training_progress


def _prepare_observations(y: Array, valid_y: Array | None) -> tuple[Array, Array]:
    """Broadcast the observation mask and add a sequence axis when needed."""
    y = jnp.asarray(y)
    if valid_y is None:
        valid_y = jnp.ones_like(y, dtype=bool)
    else:
        valid_y = jnp.asarray(valid_y, dtype=bool)
        if valid_y.shape == y.shape[:-1]:
            valid_y = valid_y[..., None]
        valid_y = jnp.broadcast_to(valid_y, y.shape)
    if y.ndim == 2:
        y, valid_y = y[None, ...], valid_y[None, ...]
    return jnp.where(valid_y, y, 0.0), valid_y


def _display(value: float, spec: str) -> str:
    """Format a progress-bar value, showing ``n/a`` when it is not finite."""
    return format(value, spec) if math.isfinite(value) else "n/a"


def _validated_integer(value: Any, name: str, *, minimum: int) -> int:
    """Validate and normalize an integer configuration field."""
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value


def _validated_float(value: Any, name: str, *, strict: bool) -> float:
    """Validate and normalize a finite non-negative (or strictly positive) float."""
    parsed = float(value)
    bad = parsed <= 0 if strict else parsed < 0
    if not math.isfinite(parsed) or bad:
        bound = "strictly positive" if strict else "non-negative"
        raise ValueError(f"{name} must be finite and {bound}, got {value!r}")
    return parsed


def _orthogonal_rotation(n_components: int, random_state: int, dtype) -> Array:
    """Draw a Haar-distributed orthogonal matrix in ``O(n_components)``."""
    rng = np.random.default_rng(random_state)
    q, r = np.linalg.qr(rng.standard_normal((n_components, n_components)))
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return jnp.asarray(q * signs[None, :], dtype=dtype)


@dataclass
class CVHM:
    """Variational CVHM model wrapper for latent state inference and smoothing.

    Sequences have independent latent trajectories and share the kernels,
    time step, and readout. Feature indices identify the same variables across
    sequences.

    Parameters
    ----------
    n_components : int
        Number of latent components to infer.
    dt : float
        Time step used to discretize the latent SDE.
    kernels : Sequence[Any]
        Sequence of kernel objects providing SSM parameters.
    params : optional
        Initial CVI parameter state. Defaults to ``None``.
    observation : str, default="Gaussian"
        Name of the CVI observation model registered in `CVI.registry`.
    loading : {"ridge", "ard", "fixed"}, default="ridge"
        How the readout loadings are fitted: ``"ridge"`` holds a fixed
        precision, ``"ard"`` fits one precision per latent from conditional
        evidence, and ``"fixed"`` leaves supplied parameters untouched. The
        observation model decides which kinds it supports; see
        `CVI.supported_loadings`.
    loading_config : dict or None, default=None
        Overrides for the loading kind's defaults, for example
        ``{"alpha": 0.5}`` or ``{"iterations": 20}``.
    lr : float, default=0.5
        Step size for CVI pseudo-observation updates, including the fresh-start
        forward-filter warm-up. Damping can reduce oscillation, but convergence
        speed and stability depend on the model; a nonzero step size does not
        change the fixed points.
    max_iter : int, default=100
        Maximum number of outer EM iterations.
    cvi_iter : int, default=50
        Maximum number of inner CVI smoothing iterations per E-step. During EM,
        each E-step after the first continues from the previous one. Inner
        iterations stop early once the posterior change falls to or below
        ``cvi_tol``. The final posterior and :meth:`infer` start afresh with
        these same defaults. Gaussian readouts require no refinement, so 0 is
        sufficient.
    cvi_tol : float, default=1e-3
        Convergence tolerance on the largest per-time relative change in
        posterior mean and covariance during inner CVI iterations. Set to
        ``0.0`` to disable early stopping unless the posterior is unchanged.
    tol : float, default=0.05
        Convergence tolerance on the readout-parameter change.
    min_iter : int, default=2
        Minimum number of completed outer iterations before a stop is allowed.
    convergence_patience : int, default=2
        Number of consecutive passing outer iterations required for convergence.

    Attributes
    ----------
    posterior : tuple[Array, Array]
        Posterior mean and covariance. Shapes are
        `(sequences, time, latent_dim (K))` and `(sequences, time, latent_dim (K), latent_dim (K))`
        after calling :meth:`fit`.
    history_ : dict[str, numpy.ndarray]
        Per-iteration diagnostics recorded by :meth:`fit`, one entry per
        completed outer iteration: ``"score"`` (the readout score),
        ``"change"`` (the convergence metric), its components
        ``"gram_change"``, ``"bias_change"``, ``"noise_change"`` (plus
        ``"loading_change"`` and ``"log_alpha_change"`` for ARD), and the
        inner E-step diagnostics ``"cvi_iter"`` and ``"cvi_change"``. Changes
        are measured against the readout entering the iteration, which for the
        first iteration is the initial one.

    Raises
    ------
    ValueError
        If the observation model does not support the loading kind, a fit setting
        is invalid, or ``loading_config`` contains invalid values or keys.
    """

    n_components: int
    dt: float
    kernels: Sequence[Any]
    params: Any = None
    observation: str = "Gaussian"
    loading: Loading = "ridge"
    loading_config: dict | None = None
    lr: float = 0.5
    cvi: type[CVI] = field(init=False, default=Gaussian)
    max_iter: int = 100
    cvi_iter: int = 50
    cvi_tol: float = 1e-3
    tol: float = 0.05
    min_iter: int = 2
    convergence_patience: int = 2
    posterior: tuple[Array, Array] = field(init=False)

    def __post_init__(self):
        """Resolve the selected CVI subclass and validate fit settings."""
        self.cvi = CVI.registry[self.observation]
        self.n_components = _validated_integer(
            self.n_components, "n_components", minimum=1
        )
        self.dt = _validated_float(self.dt, "dt", strict=True)
        if len(self.kernels) != self.n_components:
            raise ValueError(
                f"len(kernels) ({len(self.kernels)}) must equal "
                f"n_components ({self.n_components})"
            )
        self._loading_settings()  # fail at construction, not at the first fit
        self.tol = _validated_float(self.tol, "tol", strict=True)
        self.cvi_tol = _validated_float(self.cvi_tol, "cvi_tol", strict=False)
        self.lr = _validated_float(self.lr, "lr", strict=True)
        self.max_iter = _validated_integer(self.max_iter, "max_iter", minimum=1)
        self.cvi_iter = _validated_integer(self.cvi_iter, "cvi_iter", minimum=0)
        self.min_iter = _validated_integer(self.min_iter, "min_iter", minimum=1)
        self.convergence_patience = _validated_integer(
            self.convergence_patience, "convergence_patience", minimum=1
        )
        if self.min_iter > self.max_iter:
            raise ValueError(
                f"min_iter ({self.min_iter}) must not exceed max_iter ({self.max_iter})"
            )
        if self.params is not None:
            self.cvi.check_params(self.params, self.params.C.shape[0])

    def _loading_settings(self) -> dict:
        """Settings of the current loading kind, read from the live configuration.

        Also checks that the observation model implements the kind, because
        ``fit`` reads ``loading`` from the live instance rather than from the
        value validated at construction.
        """
        if self.loading not in self.cvi.supported_loadings:
            raise ValueError(
                f"loading {self.loading!r} is not supported by observation "
                f"model {self.observation!r}"
            )
        return loading_settings(self.loading, self.loading_config, self.n_components)

    def _has_heterogeneous_kernels(self) -> bool:
        """Return whether the model assigns distinct kernels across components."""
        return any(kernel != self.kernels[0] for kernel in self.kernels[1:])

    def _scaled_kernel_dynamics(self, tau):
        """Return correlation-scaled, Cholesky-stabilized dynamics."""
        dynamics = []
        for kernel in self.kernels:
            scale = kernel.state_scale()
            K0 = kernel.K(0.0)
            Kt = kernel.K(tau)
            K0 = scale[:, None] * K0 * scale[None, :]
            Kt = scale[:, None] * Kt * scale[None, :]
            raw = _dynamics_from_covariances(K0, Kt)
            dynamics.append(
                _ScaledDynamics(
                    stationary=K0,
                    forward=raw.forward,
                    forward_noise=raw.forward_noise,
                    backward=raw.backward,
                    backward_noise=raw.backward_noise,
                )
            )
        return dynamics

    def _matrices_from_dynamics(self, dynamics):
        """Assemble real block matrices from one prepared dynamics bundle."""
        return _assemble_dynamics_matrices(
            tuple(item.forward for item in dynamics),
            tuple(item.forward_noise for item in dynamics),
            tuple(item.backward for item in dynamics),
            tuple(item.backward_noise for item in dynamics),
            tuple(item.stationary for item in dynamics),
        )

    def Af(self):
        """Forward transition matrix for the normalized latent SSM.

        Returns
        -------
        Array
            Block-diagonal real-valued transition matrix.
        """
        return self._matrices_from_dynamics(self._scaled_kernel_dynamics(self.dt))[0]

    def Qf(self):
        """Forward process noise covariance for the latent SSM.

        Returns
        -------
        Array
            Block-diagonal process noise covariance.
        """
        return self._matrices_from_dynamics(self._scaled_kernel_dynamics(self.dt))[1]

    def Ab(self):
        """Backward transition matrix for the latent SSM.

        Returns
        -------
        Array
            Block-diagonal real-valued transition matrix.
        """
        return self._matrices_from_dynamics(self._scaled_kernel_dynamics(self.dt))[2]

    def Qb(self):
        """Backward process noise covariance for the latent SSM.

        Returns
        -------
        Array
            Block-diagonal process noise covariance.
        """
        return self._matrices_from_dynamics(self._scaled_kernel_dynamics(self.dt))[3]

    def Q0(self):
        """Stationary prior covariance of the latent process.

        Returns
        -------
        Array
            Block-diagonal stationary covariance.
        """
        return self._matrices_from_dynamics(self._scaled_kernel_dynamics(0.0))[4]

    def latent_mask(self):
        """Construct the block-diagonal selection matrix from latent to state space.

        Returns
        -------
        Array
            Mask of shape ``(latent_dim (K), state_dim (L))`` selecting the
            GP-value coordinate of each kernel in the real-valued SDE state.
        """
        ssm_dim = sum(kernel.nple for kernel in self.kernels)
        M = jnp.zeros((self.n_components, 2 * ssm_dim))
        offset = 0
        for i, kernel in enumerate(self.kernels):
            # The normalized state is x_z = D x. Recover f(t) from the
            # function coordinate with D^{-1}; the imaginary coordinate is
            # not observed for the real GP.
            M = M.at[i, offset].set(1.0 / kernel.state_scale()[0])
            offset += kernel.nple

        return M

    def _inference_context(self, n_sequences: int) -> _InferenceContext:
        """Prepare the fixed dynamics and stationary state for inference."""
        dynamics = self._scaled_kernel_dynamics(self.dt)
        Af, Qf, Ab, Qb, Q0 = self._matrices_from_dynamics(dynamics)
        Pf, Pb, Z0_single = _invert_dynamics_noises(Qf, Qb, Q0)
        L = Af.shape[0]
        return _InferenceContext(
            Af, Pf, Ab, Pb,
            jnp.tile(jnp.zeros(L), (n_sequences, 1)),
            jnp.tile(Z0_single, (n_sequences, 1, 1)),
            self.latent_mask(),
        )

    def _infer_state(
        self,
        params,
        y,
        valid_y,
        context,
        start=None,
        *,
        cvi_iter: int | None = None,
        cvi_tol: float | None = None,
        lr: float | None = None,
    ) -> _EStepResult:
        """Infer SDE information and the E-step state for fixed readout; see `_e_step`."""
        return _e_step(
            params,
            y,
            valid_y,
            context,
            self.cvi_iter if cvi_iter is None else cvi_iter,
            float(self.cvi_tol if cvi_tol is None else cvi_tol),
            float(self.lr if lr is None else lr),
            start,
            cvi=self.cvi,
        )

    def fit(self, y: Array, valid_y: Array | None = None, *, random_state=None):
        """Fit the CVHM model to observations using CVI-EM.

        Parameters
        ----------
        y : Array
            Observations shaped `(sequences, time, features)` or `(time, features)`.
        valid_y : Array, optional
            Boolean mask broadcastable to `y`, or a time-step mask shaped
            `(sequences, time)` (or `(time,)` for one sequence). Defaults to all observed.
        random_state : int | None, optional
            Seed used for initialization. Drawn from `secrets` when absent.

        Returns
        -------
        CVHM
            Fitted instance for chaining.

        Raises
        ------
        ValueError
            If a feature is never observed, if the observation model rejects the
            loading kind for this data through `CVI.check_ard_fit`, or if
            ARD's ``params.alpha`` is not finite and strictly positive.
        FloatingPointError
            If Gaussian variances or ARD precisions become non-positive or
            non-finite, or ARD evidence becomes non-finite.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> from cvhmax.cvhm import CVHM
        >>> from cvhmax.hm import HidaMatern
        >>> y = jnp.asarray(...)  # (sequences, time, features)
        >>> valid_y = jnp.ones_like(y, dtype=bool)
        >>> kernels = [HidaMatern(order=0) for _ in range(2)]
        >>> model = CVHM(n_components=2, dt=1.0, kernels=kernels, observation="Gaussian")
        >>> model.fit(y, valid_y=valid_y, random_state=0)
        """
        y, valid_y = _prepare_observations(y, valid_y)
        if not bool(jnp.all(jnp.any(valid_y, axis=(0, 1)))):
            raise ValueError("Every feature must be observed at least once during fitting")
        settings = self._loading_settings()
        fits_ard = self.loading == "ard"
        if fits_ard:
            self.cvi.check_ard_fit(y, valid_y, self.n_components)
        if random_state is None:
            random_state = secrets.randbits(32)
        if self.params is not None:
            self.cvi.check_params(self.params, y.shape[-1])

        # Pin full IEEE matmul precision across the whole fit so float32
        # state-space filtering and readout updates do not fall back to 10-bit
        # TF32 on accelerators.
        with jax.default_matmul_precision("highest"):
            params = self.cvi.initialize_params(
                y,
                valid_y,
                self.n_components,
                random_state=random_state,
                penalty=penalty(jnp.asarray(settings["alpha"]), self.n_components),
                params=self.params,
            )
            alpha = resolve_alpha(self.loading, settings, params.alpha, self.n_components)
            C = params.C
            if self.params is None and self._has_heterogeneous_kernels():
                # Factor Analysis orders columns by static variance, starving
                # later slots when kernels differ across components. Rotating C
                # preserves C C^T while spreading the initial subspace across
                # all kernels.
                C = C @ _orthogonal_rotation(self.n_components, random_state, C.dtype)
            params = Params(C=C, d=params.d, R=params.R, alpha=alpha)
            context = self._inference_context(y.shape[0])

            float_dtype = jnp.result_type(1.0)
            alpha_arg = jnp.broadcast_to(
                jnp.asarray(settings["alpha"], dtype=float_dtype), (self.n_components,)
            )
            alpha_shape = (
                jnp.asarray(settings["alpha_shape"], dtype=float_dtype)
                if fits_ard
                else None
            )
            alpha_rate = (
                jnp.asarray(settings["alpha_rate"], dtype=float_dtype)
                if fits_ard
                else None
            )
            ard_iterations = settings["iterations"] if fits_ard else None

            iteration = 0
            patience = 0
            converged = False
            history: dict[str, list[float | int]] = {}
            with training_progress() as pbar:
                task_id = pbar.add_task(
                    "Training",
                    total=self.max_iter,
                    nell=jnp.nan,
                    nell_display="n/a",
                    change_display="n/a",
                )
                state = None
                for step in range(self.max_iter):
                    iteration = step + 1
                    e_result = self._infer_state(params, y, valid_y, context, state)
                    state = e_result.state
                    if not bool(e_result.finite):
                        raise FloatingPointError(
                            f"latent posterior became non-finite at iteration {iteration}"
                        )
                    updated, score, changes, change, failure = _m_step(
                        params,
                        y,
                        valid_y,
                        state.m,
                        state.V,
                        alpha_arg,
                        alpha_shape,
                        alpha_rate,
                        cvi=self.cvi,
                        loading=self.loading,
                        ard_iterations=ard_iterations,
                    )
                    score, changes, change, failure, cvi_steps, cvi_change = jax.device_get(
                        (score, changes, change, failure, e_result.steps, e_result.change)
                    )
                    score = float(score)
                    change = float(change)
                    entries: dict[str, float | int] = {
                        "score": score,
                        "change": change,
                        **changes.as_history(),
                        "cvi_iter": int(cvi_steps),
                        "cvi_change": float(cvi_change),
                    }
                    for key, value in entries.items():
                        history.setdefault(key, []).append(value)

                    params = updated
                    # The first iteration has no fitted predecessor, so it never passes.
                    passing = (
                        step > 0
                        and math.isfinite(change)
                        and change <= self.tol
                        and iteration >= self.min_iter
                    )
                    patience = patience + 1 if passing else 0
                    converged = passing and (patience >= self.convergence_patience)
                    pbar.update(
                        task_id,
                        completed=iteration,
                        nell=score,
                        nell_display=_display(score, ".3f"),
                        change_display=_display(change, ".3g"),
                    )
                    if int(failure) != READOUT_OK:
                        raise FloatingPointError(
                            f"{FAILURE_MESSAGES[int(failure)]} at iteration {iteration}"
                        )
                    if converged:
                        break

            # Match infer() on the training data: start the final E-step afresh,
            # rather than carrying the warm state used during EM.
            state = None
            e_result = None
            final = self._infer_state(params, y, valid_y, context)
            if not bool(final.finite):
                raise FloatingPointError(
                    "latent posterior became non-finite at the final readout"
                )
        self.params = params
        self.posterior = (final.state.m, final.state.V)
        self.converged_ = converged
        self.n_iter_ = iteration
        self.history_ = {key: np.asarray(values) for key, values in history.items()}
        return self

    def get_config(self) -> dict:
        """Return a JSON-compatible configuration dict.

        Returns
        -------
        dict
            Configuration with keys ``n_components``, ``dt``, ``lr``, ``max_iter``,
            ``cvi_iter``, ``cvi_tol``, ``tol``, ``min_iter``, ``convergence_patience``,
            ``observation``, ``loading``, ``loading_config``, and ``kernels``
            (each kernel via its ``get_config()``). ``loading_config`` is
            emitted as finite JSON primitives, so a numpy or JAX ``alpha`` array
            becomes a list while keeping its logical shape.
        """
        return {
            "n_components": int(self.n_components),
            "dt": float(self.dt),
            "lr": float(self.lr),
            "max_iter": int(self.max_iter),
            "cvi_iter": int(self.cvi_iter),
            "cvi_tol": float(self.cvi_tol),
            "tol": float(self.tol),
            "min_iter": int(self.min_iter),
            "convergence_patience": int(self.convergence_patience),
            "observation": str(self.observation),
            "loading": str(self.loading),
            "loading_config": portable_config(self.loading_config),
            "kernels": [k.get_config() for k in self.kernels],
        }

    @classmethod
    def from_config(cls, config: dict) -> "CVHM":
        """Reconstruct a CVHM from a configuration dict.

        Parameters
        ----------
        config : dict
            Configuration dict with keys ``n_components``, ``dt``, ``lr``,
            ``max_iter``, ``cvi_iter``, ``tol``, ``min_iter``,
            ``convergence_patience``, ``observation``, and ``kernels``.

        Returns
        -------
        CVHM
            Reconstructed model without posterior or fitted params.

        Raises
        ------
        ValueError
            If required keys are missing, observation is unknown, or kernel
            config is invalid.
        """
        from .hm import HidaMatern

        required = (
            "n_components", "dt", "lr", "max_iter", "cvi_iter",
            "tol", "min_iter", "convergence_patience",
            "observation", "loading", "loading_config", "kernels",
        )
        for key in required:
            if key not in config:
                raise ValueError(f"CVHM.from_config missing required key: {key!r}")
        kernels = [HidaMatern.from_config(k) for k in config["kernels"]]
        return cls(
            n_components=config["n_components"],
            dt=config["dt"],
            kernels=kernels,
            observation=config["observation"],
            loading=config["loading"],
            loading_config=config["loading_config"],
            lr=config["lr"],
            max_iter=config["max_iter"],
            cvi_iter=config["cvi_iter"],
            cvi_tol=config.get("cvi_tol", 1e-3),
            tol=config["tol"],
            min_iter=config["min_iter"],
            convergence_patience=config["convergence_patience"],
        )

    def save(self, path: str | PathLike[str]) -> None:
        """Save model configuration and fitted readout parameters.

        The posterior cache is intentionally excluded.
        The archive is a data-only format; custom kernels and observation
        models are not supported by the initial serializer.
        """
        from .serialization import save

        save(self, path)

    @classmethod
    def load(cls, path: str | PathLike[str]) -> "CVHM":
        """Load a model saved by :meth:`save`."""
        from .serialization import load

        return load(path)

    def infer(
        self,
        y: Array,
        valid_y: Array | None = None,
        *,
        max_iter: int | None = None,
        tol: float | None = None,
        lr: float | None = None,
    ):
        """Compute a posterior using fitted parameters without refitting.

        Parameters
        ----------
        y : Array
            Observations shaped `(sequences, time, features)` or `(time, features)`.
        valid_y : Array, optional
            Boolean mask broadcastable to `y`, or a time-step mask shaped
            `(sequences, time)` (or `(time,)` for one sequence). Defaults to all observed.
        max_iter : int, optional
            Maximum inner CVI iterations for this call. Defaults to ``self.cvi_iter``.
        tol : float, optional
            Inner posterior-change tolerance for this call. Defaults to ``self.cvi_tol``.
        lr : float, optional
            CVI step size for this call. Defaults to ``self.lr``.

        Returns
        -------
        tuple[Array, Array]
            Posterior mean and covariance in latent space.

        Raises
        ------
        RuntimeError
            If the model has no fitted readout parameters.
        ValueError
            If ``max_iter``, ``tol``, or ``lr`` is invalid.
        """
        if self.params is None:
            raise RuntimeError("Cannot infer with an unfitted model")
        steps = (
            self.cvi_iter
            if max_iter is None
            else _validated_integer(max_iter, "max_iter", minimum=0)
        )
        inner_tol = (
            self.cvi_tol
            if tol is None
            else _validated_float(tol, "tol", strict=False)
        )
        step_lr = (
            self.lr
            if lr is None
            else _validated_float(lr, "lr", strict=True)
        )
        y, valid_y = _prepare_observations(y, valid_y)
        self.cvi.check_params(self.params, y.shape[-1])
        with jax.default_matmul_precision("highest"):
            context = self._inference_context(y.shape[0])
            result = self._infer_state(
                self.params,
                y,
                valid_y,
                context,
                cvi_iter=steps,
                cvi_tol=inner_tol,
                lr=step_lr,
            )
        return result.state.m, result.state.V

    def transform(self, y: Array, valid_y: Array):
        """Infer latent trajectories for new data.

        Parameters
        ----------
        y : Array
            Observations to transform.
        valid_y : Array
            Observation mask aligned with `y`.

        Raises
        ------
        NotImplementedError
            Raised until an out-of-sample transform implementation is provided.
        """
        raise NotImplementedError

    def fit_transform(self, y: Array, valid_y: Array) -> Array:
        """Fit the model and return the posterior mean in one call.

        Parameters
        ----------
        y : Array
            Observations to fit.
        valid_y : Array
            Observation mask aligned with `y`.

        Returns
        -------
        Array
            Posterior mean of the latent trajectories.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> from cvhmax.cvhm import CVHM
        >>> from cvhmax.hm import HidaMatern
        >>> y = jnp.asarray(...)
        >>> valid_y = jnp.ones_like(y, dtype=bool)
        >>> kernels = [HidaMatern(order=0) for _ in range(2)]
        >>> model = CVHM(n_components=2, dt=1.0, kernels=kernels)
        >>> m = model.fit_transform(y, valid_y)
        """
        self.fit(y, valid_y)
        return self.posterior[0]
