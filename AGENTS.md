# Agent Guide (cvhmax)

This file is for coding agents working in this repo. Keep changes small, follow existing JAX patterns, and prefer pure/jittable code. For project context, design specifications, API details, and other agent-agnostic information, consult `README.md`, `docs/`, source docstrings, and repository metadata as needed; do not duplicate that information here.

## Research-Code Priorities

Optimize for mathematical correctness, numerical stability, algorithmic fluency,
and readability—in that order where tradeoffs are real. Keep core algorithmic
components pure, minimal, and directly aligned with the mathematical
formulation. Prefer a clear specialized implementation over a generic
abstraction that obscures the computation.

Validate user inputs at public API boundaries. Within core numerical routines,
JAX transforms, and scan/loop bodies, assume inputs have the documented types,
shapes, and units; let ordinary Python or JAX exceptions expose invalid
internal use. Do not add defensive branches, speculative guards, redundant
validation, compatibility scaffolding, or silent fallbacks unless they protect
an explicit numerical or data-integrity invariant. When an edge case is not
part of the interface contract, do not add code or tests for it merely because
it is conceivable.

Preserve behavior while simplifying the implementation. Every behavioral
change needs a focused numerical or algorithmic test; prioritize tests of
mathematical identities, invariants, stability, and scientifically meaningful
outputs over tests of guardrails or implementation details.

## Hard Rules (Git + Safety)

- Commits are allowed autonomously at meaningful milestones, when a plan is
  complete, or when the task is being closed; do not commit every individual
  edit. Before each commit, inspect `git status` and the relevant diff, and
  commit only the scoped changes for the milestone.
- Never run `git push` without explicit user approval.
- Avoid destructive git commands (`reset --hard`, force-push, rewriting history)
  unless explicitly requested.
- Do not revert/overwrite unrelated local changes; work around them.

## Branching Model (GitHub Flow)

- `main` is the default branch and always deployable.
- Create feature branches from `main` (e.g., `feature/add-poisson-cvi`).
- Open a PR to merge feature branches back to `main`.
- No long-lived `develop` branch; delete feature branches after merge.



## Build / Lint / Test Commands

Assume Python >= 3.12 (`pyproject.toml`). The suite runs in either precision:
float64 (`JAX_ENABLE_X64=1`) or float32 (unset or `0`, the JAX default).

```bash
# Install (dev)
uv sync --group dev
# Optional GPU backend (keep it across runs with --no-sync, or resync with --inexact)
uv pip install "jax[cuda12]"  # or "jax[cuda13]"
uv run --no-sync pytest tests/test_gpu.py --run-gpu -q

# Lint
uv run ruff check src tests examples
uv run ruff check src tests examples --fix

# Format (optional; only run if the repo already uses it)
uv run ruff format src tests examples

# Test (full)
JAX_ENABLE_X64=1 uv run pytest

# Test (single file)
JAX_ENABLE_X64=1 uv run pytest tests/test_hp.py

# Test (single test function)
JAX_ENABLE_X64=1 uv run pytest tests/test_hp.py::test_whittle

# Test (by substring match)
JAX_ENABLE_X64=1 uv run pytest -k whittle

# Fast iteration options
JAX_ENABLE_X64=1 uv run pytest -q
JAX_ENABLE_X64=1 uv run pytest -x --maxfail=1
JAX_ENABLE_X64=1 uv run pytest --lf          # rerun last failures
JAX_ENABLE_X64=1 uv run pytest --ff          # run last failures first

# Benchmark (slow, skipped by default)
JAX_ENABLE_X64=1 uv run pytest tests/test_benchmark.py --run-slow

# Build (sdist/wheel; build is supplied ephemerally)
uv run --with build python -m build
```

Useful debugging env vars:

```bash
export JAX_ENABLE_X64=1
export XLA_FLAGS=--xla_force_host_platform_device_count=1  # CPU-only / debugging
```

## Where To Change What

| Task | Location | Notes |
|------|----------|-------|
| Add new observation model | `src/cvhmax/<name>.py` | Subclass `CVI` (`cvi.py`); registry via `__init_subclass__`; see `gaussian.py`, `poisson.py` |
| Adjust loading fits & change metrics | `src/cvhmax/readout.py` | Pure functions; observation models pick the fit per loading kind |
| Adjust E/M steps & state projections | `src/cvhmax/inference.py` | Jitted `_e_step`, `_m_step`, `lift`, `project`, `sde2gp` |
| Adjust EM orchestration / model API | `src/cvhmax/cvhm.py` | `CVHM.fit()`, `CVHM.infer()`, config |
| Filtering logic | `src/cvhmax/filtering.py` | `information_filter_step`, `bifilter` |
| Kernel / dynamics blocks | `src/cvhmax/hm.py` | `Af/Qf/Ab/Qb`, `K(tau)` |
| Hyperparameter fitting | `src/cvhmax/hp.py` | `whittle()` |
| Utilities | `src/cvhmax/utils.py` | Keep jittable + side-effect free |

## Common Workflows

### Adding a New Observation Model

1. Add a new `CVI` subclass in its own module next to `gaussian.py` and `poisson.py`.
2. Ensure it registers via `__init_subclass__` and is imported by `src/cvhmax/__init__.py`.
3. Add tests under `tests/` mirroring the module layout.
4. Update docstrings and `docs/api.md`.

## Benchmark Regression Guard

Any change that affects inference quality **must** pass the benchmark:

```bash
JAX_ENABLE_X64=1 uv run pytest tests/test_benchmark.py --run-slow
```

The benchmark runs three order-1 Poisson-VdP scenarios (frozen readout,
estimated readout, and variable-length sequences) and asserts R² ≥ 0.96.
Baseline R² is approximately 0.972 on all three. The standalone VdP demo also
compares frozen-readout kernel orders 0, 1, and 2; that smoothness comparison
is illustrative and is not the benchmark regression floor. If a benchmark
change drops below the floor, either fix the regression or update the floor
with justification.

## Docs Update Rule

**Every code change must include matching documentation updates.** This is a hard rule, not a suggestion. Check the touchpoints table below after every change and update all affected files before considering the task complete.

| Change Type | Update |
|-------------|--------|
| Public API surface | `docs/api.md` + docstrings + `__all__` in `__init__.py` |
| Shapes/masks/data model | `docs/data-model.md` + docstrings |
| Algorithms/logic changes | `docs/algorithms.md` + docstrings |
| Kernel generator | `docs/kernel-generator.md` + `docs/algorithms.md` |
| Examples / quickstart | `README.md` |
| Dev workflow/tooling | `AGENTS.md` + `README.md` (if user-facing) |

## Code Style Guidelines

The repo is linted with Ruff (ignores `E501` and `F722`). There is no required line length; readability wins.

### Imports

- Group imports: standard library, third-party, then local (`from .utils import ...`).
- Prefer `import jax.numpy as jnp` and `from jax import Array` for typing.
- Avoid `numpy` in core logic unless necessary; keep NumPy usage mainly in tests/IO.
- Keep `jax.numpy.linalg` ops (`solve`, `multi_dot`) explicitly imported when it improves clarity.

### Formatting

- Use f-strings; keep docstrings NumPy-style (`Parameters`, `Returns`, `Raises`).
- Use explicit names over single-letter variables unless it is standard math (`z`, `Z`, `J`, `Q`).
- Constants: `UPPER_SNAKE_CASE` near the code that uses them (e.g., `MAX_LOGRATE`); a constant shared across modules is defined once in `utils.py`.
- Prefer small, composable helpers over long monolithic functions (especially around `lax.scan`).

### Types

- Arrays: annotate as `jax.Array` (or `Array` from `jax`).
- Scalars: use `float`, `int`, `bool` unless a 0-d JAX array is required.
- Public functions/methods should have type hints and stable return types.
- Pytree containers: use `equinox.Module` (e.g., `Params`) or `@dataclass` with JAX-compatible fields.

### Naming

- Classes: `PascalCase` (`CVHM`, `HidaMatern`, `Poisson`).
- Functions/vars: `lower_snake_case`.
- Private helpers: prefix `_`.

### Error Handling and Validation

- Validate the public interface at API boundaries (e.g., `CVHM.fit`) using
  `chex.assert_*` or focused explicit checks.
- Inside `jax.jit`/`lax.scan` code paths, assume the validated contract holds;
  avoid defensive Python exceptions and redundant shape checks.
- Prefer direct operations whose natural Python/JAX errors expose invalid
  internal use. Add explicit errors only when they clarify a public boundary
  or protect a numerical/data-integrity invariant.
- Do not silently broadcast, reshape, clip, regularize, or fall back from
  invalid inputs unless that behavior is part of the mathematical contract.

### JAX + Numerical Conventions

- Prefer `jnp.linalg.solve(A, b)` over explicit inverses; keep `inv(...)` only when clearly justified.
- Diagonal jitter for numerical positive-definiteness is `utils.TAU`; do not define another module-level jitter. Model parameters that happen to regularize (e.g. `HidaMatern.s`) are not jitter.
- Keep core computations pure (no mutation except via `.at[...]`), and avoid Python side effects in jittable code.
- Randomness: use explicit seeds/keys; tests should be reproducible.
- Masking: use `jnp.where` with broadcastable masks; keep masks as integer/bool arrays.
- Be careful with dtype: never hardcode `jnp.float64` in `src` — request the session's precision (`jnp.result_type(1.0)`) instead. Tests take their tolerances from `X64_ENABLED`; add a dtype-aware constant rather than a float64-sized literal.
- Prefer `vmap` over Python loops for per-sequence/per-time computations; use `lax.scan` for recurrences.
