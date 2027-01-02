"""Tier III — strong-constraint 4D-Var inversion over the Eulerian transport model.

Recovers a time-resolved emission signal from a sequence of column observations
by directly minimising the strong-constraint 4D-Var cost
([design](https://github.com/jejjohnson/plumax/blob/main/docs/design/03_tier3_eulerian.md#tier3-cost)):

    J(S) = ½‖S − S_b‖²_B  +  ½ Σ_t ‖H_t c(S, t) − y_t‖²_{R_t}

where ``c(S, t)`` is the 3-D tracer field produced by the finite-volume solver
:func:`~plumax.les_fvm.simulate_eulerian_dispersion` for emission signal ``S``,
``H_t`` is the column observation operator (vertical integral → optional spatial
sampling), ``S_b`` / ``B`` the source prior, and ``R_t`` the observation-error
covariance at overpass ``t``. By default the initial field is pinned at zero and
only the source is inverted; a :class:`BackgroundControl` adds the IC / background
term ``½‖c_0 − c_b‖²_{B_c}`` of the three-term design cost and per-face lateral
boundary scaling factors to the control.

The inversion is a ``sesmax_experiment.problem.Problem``: a model
(:class:`EmissionTransport`), the unknowns with their priors, a window and the
observations. sesmax owns the whitening, the cost, L-BFGS (``Minimise``) and the
twin experiment; this module holds what is about plumes. The key enabler (design
§adjoint) is that **JAX reverse-mode autodiff through the diffrax FV solve is the
exact discrete adjoint** — there is no hand-written adjoint model. The diffrax
solve defines only a VJP, so the incremental variant (design §incremental),
Gauss–Newton outer and CG inner iterations, and its observation-space dual
(PSAS) form the Jacobian with one VJP per observation. They are vardax's
``IncrementalFourDVar`` and ``DualThreeDVar`` (the ``assim`` extra).

The control vector is either the **time-resolved scalar emission rate** ``S = q``
at a known source location (:class:`TemporalControl`, or the ``prior_mean`` and
``prior_covariance`` arguments of :func:`build_problem`), or a **per-cell surface
flux map** with a Matérn-3/2 prior (:class:`SpatialControl`). The analysis is
written against a flat control vector, so both share one solver.

Control-variable transform (design §control-transform): optimisation runs in
**whitened space** ``χ = L⁻¹ (S − S_b)`` where ``B = L Lᵀ``, through
``sesmax_param.priors.OperatorGaussian``. The prior term is then the identity
``½‖χ‖²``, which is what makes the problem well-conditioned; the Matérn-3/2
temporal prior from :mod:`plumax.lagrangian.inversion` supplies ``B``. The
misfit is whitened too (``(y − 𝒢(S)) / σ``), so the tiny concentration-scale
variances never enter a linear solve. The posterior is the Gauss–Newton Laplace
approximation of that whitened control, an argminax ``Laplace``.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import diffrax
import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx
import sesmax_core as sx
from functax.interp import Linear, Plan
from gridax.schemes import Centred, Upwind
from pipekit_array.arrays import check_positive
from sesmax_core.forcing import ConstantForcing, InterpolatedForcing
from sesmax_experiment.problem import (
    Minimise,
    Observations,
    OperatorGaussian,
    Problem,
    estimate,
)

from plumax._src.errors import ParameterError, PayloadError
from plumax._src.scalar_emission import GaussianEmission, gaussian_total, require_prior
from plumax._src.tracing import _is_traced
from plumax._src.vardax import PSD_TAGS, require_window_operator
from plumax.gauss_plume.observation import ColumnObservation
from plumax.lagrangian.inversion import matern32_covariance
from plumax.les_fvm._src.advection import _scheme
from plumax.les_fvm._src.gauss_newton import (
    DualGaussNewton,
    IncrementalGaussNewton,
    whitened_laplace,
)
from plumax.les_fvm._src.source import with_emission_series
from plumax.les_fvm.boundary import (
    LATERAL_FACES,
    build_default_concentration_bc,
    scale_dirichlet_faces,
)
from plumax.les_fvm.diffusion import make_eddy_diffusivity
from plumax.les_fvm.dynamics import dispersion_model
from plumax.les_fvm.grid import PlumeGrid3D, make_grid
from plumax.les_fvm.source import make_gaussian_source, make_surface_flux_source
from plumax.les_fvm.wind import uniform_wind_field


# ── control layouts ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class TemporalControl:
    """Prior of the scalar emission time series at a known source.

    The control of :func:`build_problem` when the forward has a source location.

    Attributes:
        prior_mean: Source prior mean ``S_b``, shape ``(n_t,)``.
        prior_covariance: Source prior covariance ``B``, shape ``(n_t, n_t)``.
    """

    prior_mean: jax.Array
    prior_covariance: jax.Array

    def prior(self) -> OperatorGaussian:
        """N(S_b, B) as a sesmax prior, whitened by the Cholesky factor of B."""
        return _cholesky_prior(self.prior_covariance, self.prior_mean)


@dataclass(frozen=True, eq=False)
class SpatialControl:
    """Per-cell surface flux control with a Matérn-3/2 prior.

    q(s, t) = Σ_k φ_k(t) q_k(s) on the active cells and 0 elsewhere, with
    independent coefficient fields sharing the spatial covariance,

        q_k(s) ~ N(a_k m(s), B_s),   B_s = Σ_σ ρ Σ_σ,   Φ a = 1.

    The coefficients a make the prior mean of the flux m(s) at every save time,
    so the time basis must span the constant. The flux at the save times then
    has covariance Φ Φᵀ ⊗ B_s, so a dense temporal prior B_t = L_t L_tᵀ is the
    basis Φ = L_t.

    The correlation ρ depends on ``separable``, and the two are different
    kernels. With d = s − s′ and h(r) = (1 + √3 r / ℓ) exp(−√3 r / ℓ):

    - ``separable=True`` is the product kernel ρ = h(|d_y|) h(|d_x|), stored as
      ``gaussx_linalg.Kronecker(ρ_y, ρ_x)`` when every cell is active.
    - ``separable=False`` is the isotropic kernel ρ = h(‖d‖), the dense
      :func:`~plumax.lagrangian.inversion.matern32_covariance`.

    The prior is Gaussian, so the MAP flux is not constrained to be positive.

    Attributes:
        mask: Active T-cells, shape ``(ny, nx)``. Flat control vectors list them
            row-major over ``(y, x)``, one block per basis function.
        prior_mean: Prior mean flux m [kg m⁻² s⁻¹], shape ``(ny, nx)``.
        length_scale_m: Correlation length ℓ [m].
        prior_std: Prior standard deviation σ [kg m⁻² s⁻¹], shape ``(ny, nx)``.
        time_basis: Basis Φ at the save times, shape ``(n_t, K)``, linearly
            interpolated between them. ``None`` makes the flux constant in time.
        separable: Use the product kernel rather than the isotropic one.

    Raises:
        ValueError: If the shapes disagree, no cell is active, ``length_scale_m``
            or an active ``prior_std`` is not positive, an input is not finite,
            or the basis does not span the constant.

    Examples:
        Two active cells of a 2 × 2 grid, constant in time:

        >>> import jax.numpy as jnp
        >>> control = SpatialControl(
        ...     mask=jnp.array([[True, False], [False, True]]),
        ...     prior_mean=jnp.ones((2, 2)),
        ...     length_scale_m=100.0,
        ...     prior_std=0.5 * jnp.ones((2, 2)),
        ... )
        >>> control.size
        2
        >>> control.to_field(jnp.array([2.0, 3.0])).tolist()
        [[[2.0, 0.0], [0.0, 3.0]]]
    """

    mask: jax.Array
    prior_mean: jax.Array
    length_scale_m: float
    prior_std: jax.Array
    time_basis: jax.Array | None = None
    separable: bool = True

    def __post_init__(self) -> None:
        shape = np.shape(self.mask)
        if len(shape) != 2:
            raise ValueError(f"SpatialControl: `mask` must be 2-D, got {shape}.")
        for name in ("prior_mean", "prior_std"):
            if np.shape(getattr(self, name)) != shape:
                raise ValueError(
                    f"SpatialControl: `{name}` must have the mask's shape {shape}, "
                    f"got {np.shape(getattr(self, name))}."
                )
        active = np.asarray(self.mask, dtype=bool)
        if not active.any():
            raise ValueError("SpatialControl: `mask` has no active cell.")
        check_positive(self.length_scale_m, "length_scale_m", error=ParameterError)
        mean = np.asarray(self.prior_mean, dtype=float)[active]
        std = np.asarray(self.prior_std, dtype=float)[active]
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std))):
            raise ValueError("SpatialControl: priors must be finite on active cells.")
        check_positive(std, "prior_std", error=ParameterError)
        if self.time_basis is not None:
            self._mean_coefficients()

    @property
    def n_active(self) -> int:
        """Number of active cells."""
        return int(np.count_nonzero(np.asarray(self.mask, dtype=bool)))

    @property
    def n_basis(self) -> int:
        """Number K of basis functions."""
        return 1 if self.time_basis is None else int(np.shape(self.time_basis)[1])

    @property
    def size(self) -> int:
        """Length of the flat control vector, n_active · K."""
        return self.n_active * self.n_basis

    def _mean_coefficients(self) -> jax.Array:
        """Coefficients a with Φ a = 1, shape ``(K,)``."""
        if self.time_basis is None:
            return jnp.ones(1, dtype=float)
        basis = np.asarray(self.time_basis, dtype=float)
        if basis.ndim != 2:
            raise ValueError("SpatialControl: `time_basis` must be 2-D (n_t, K).")
        constant = np.ones(basis.shape[0])
        coefficients, *_ = np.linalg.lstsq(basis, constant, rcond=None)
        # 1 ∈ span(Φ): otherwise no coefficient mean makes the flux mean m(s)
        if not np.allclose(basis @ coefficients, constant, rtol=0.0, atol=1e-8):
            raise ValueError(
                "SpatialControl: `time_basis` must span the constant, so that the "
                "prior mean of the flux is `prior_mean` at every save time."
            )
        return jnp.asarray(coefficients, dtype=float)

    def flat_prior_mean(self) -> jax.Array:
        """Prior mean μ_q of the flat control, shape ``(size,)``."""
        mean = jnp.asarray(self.prior_mean, dtype=float)[np.asarray(self.mask, bool)]
        # μ_q = a ⊗ m
        return jnp.kron(self._mean_coefficients(), mean)

    def to_field(self, flat: jax.Array) -> jax.Array:
        """Map a flat control vector onto the grid, with 0 on inactive cells.

        Args:
            flat: Flat control values, shape ``(..., size)``.

        Returns:
            The coefficient fields, shape ``(..., K, ny, nx)``.
        """
        num_rows, num_cols = np.shape(self.mask)
        rows, columns = np.nonzero(np.asarray(self.mask, dtype=bool))
        per_cell = einx.id(
            "... (basis cell) -> ... basis cell", flat, basis=self.n_basis
        )
        field_shape = (*per_cell.shape[:-1], num_rows, num_cols)
        return (
            jnp.zeros(field_shape, dtype=flat.dtype)
            .at[..., rows, columns]
            .set(per_cell)
        )

    def flux_forcing(
        self, flat: jax.Array, save_times: jax.Array
    ) -> ConstantForcing | InterpolatedForcing:
        """The flux q(·, t) of a flat control, a forcing on the ``(ny, nx)`` grid."""
        fields = self.to_field(flat)
        if self.time_basis is None:
            return ConstantForcing(fields[0])
        basis = jnp.asarray(self.time_basis, dtype=flat.dtype)
        # q(s, t_n) = Σ_k φ_k(t_n) q_k(s)
        flux = einx.dot("time basis, basis y x -> time y x", basis, fields)
        # linear between the save times and held past the ends
        return InterpolatedForcing.from_data(
            save_times, flux, Linear(), outside="clamp"
        )

    def _correlation_factors(
        self, northing: jax.Array, easting: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """The 1-D correlation matrices ρ_y and ρ_x of the product kernel."""
        correlation_y = matern32_covariance(
            northing, variance=1.0, length_scale=self.length_scale_m
        )
        correlation_x = matern32_covariance(
            easting, variance=1.0, length_scale=self.length_scale_m
        )
        return correlation_y, correlation_x

    def _active_correlation(self, northing: jax.Array, easting: jax.Array) -> jax.Array:
        """Dense correlation matrix ρ over the active cells."""
        active = np.flatnonzero(np.asarray(self.mask, dtype=bool))
        if self.separable:
            correlation_y, correlation_x = self._correlation_factors(northing, easting)
            return jnp.kron(correlation_y, correlation_x)[np.ix_(active, active)]
        grid_y, grid_x = jnp.meshgrid(northing, easting, indexing="ij")
        coordinates = einx.id("y x, y x -> (y x) (1 + 1)", grid_y, grid_x)
        return matern32_covariance(
            coordinates[active], variance=1.0, length_scale=self.length_scale_m
        )

    def _is_kronecker(self) -> bool:
        # a mask breaks the product structure of the matrix over the active cells
        return self.separable and bool(np.all(np.asarray(self.mask, dtype=bool)))

    def _scale(self) -> lx.DiagonalLinearOperator:
        # I_K ⊗ Σ_σ over the flat control
        std = jnp.asarray(self.prior_std, dtype=float)[np.asarray(self.mask, bool)]
        scale = einx.id("cell -> (basis cell)", std, basis=self.n_basis)
        return lx.DiagonalLinearOperator(scale)

    def _over_basis(
        self, block: lx.AbstractLinearOperator
    ) -> lx.AbstractLinearOperator:
        # I_K ⊗ block: the coefficient fields are independent
        if self.n_basis == 1:
            return block
        identity = lx.IdentityLinearOperator(
            jax.ShapeDtypeStruct((self.n_basis,), block.out_structure().dtype)
        )
        return gaussx_linalg.Kronecker(identity, block)

    def prior_covariance(self, y: jax.Array, x: jax.Array) -> lx.AbstractLinearOperator:
        """Prior covariance of the flat control, I_K ⊗ Σ_σ ρ Σ_σ.

        Args:
            y: T-cell centres along y [m], shape ``(ny,)``.
            x: T-cell centres along x [m], shape ``(nx,)``.

        Returns:
            The covariance, with ρ a ``gaussx_linalg.Kronecker(ρ_y, ρ_x)`` when the
            kernel is separable and every cell is active, dense otherwise.
        """
        if self._is_kronecker():
            correlation_y, correlation_x = self._correlation_factors(y, x)
            correlation = gaussx_linalg.Kronecker(
                lx.MatrixLinearOperator(correlation_y, PSD_TAGS),
                lx.MatrixLinearOperator(correlation_x, PSD_TAGS),
            )
        else:
            correlation = lx.MatrixLinearOperator(
                self._active_correlation(y, x), PSD_TAGS
            )
        # B = (I_K ⊗ Σ_σ) (I_K ⊗ ρ) (I_K ⊗ Σ_σ)
        covariance = self._scale() @ self._over_basis(correlation) @ self._scale()
        return lx.TaggedLinearOperator(covariance, lx.positive_semidefinite_tag)

    def prior_sqrt(self, y: jax.Array, x: jax.Array) -> lx.AbstractLinearOperator:
        """Lower-triangular square root S of :meth:`prior_covariance`, S Sᵀ = B.

        Factorises each block with ``gaussx_linalg.safe_cholesky``, whose adaptive
        jitter survives a smooth Matérn on a fine grid; a Kronecker block needs
        only its two 1-D factors.

        Args:
            y: T-cell centres along y [m], shape ``(ny,)``.
            x: T-cell centres along x [m], shape ``(nx,)``.

        Returns:
            S = (I_K ⊗ Σ_σ) (I_K ⊗ chol ρ).
        """
        if self._is_kronecker():
            correlation_y, correlation_x = self._correlation_factors(y, x)
            root = gaussx_linalg.Kronecker(
                lx.MatrixLinearOperator(_cholesky(correlation_y)),
                lx.MatrixLinearOperator(_cholesky(correlation_x)),
            )
        else:
            correlation = self._active_correlation(y, x)
            root = lx.MatrixLinearOperator(_cholesky(correlation))
        # S = (I_K ⊗ Σ_σ) (I_K ⊗ chol ρ)
        return self._scale() @ self._over_basis(root)

    def prior(self, y: jax.Array, x: jax.Array) -> OperatorGaussian:
        """N(S_b, S Sᵀ) of the flat control as a sesmax prior, S structured.

        Args:
            y: T-cell centres along y [m], shape ``(ny,)``.
            x: T-cell centres along x [m], shape ``(nx,)``.
        """
        return OperatorGaussian(self.prior_sqrt(y, x), mean=self.flat_prior_mean())


def _cholesky(covariance: jax.Array) -> jax.Array:
    # adaptive jitter: a fixed kick fails on badly scaled Matérn priors
    operator = lx.MatrixLinearOperator(covariance, PSD_TAGS)
    return gaussx_linalg.safe_cholesky(operator)


def _cholesky_prior(covariance: jax.Array, mean: jax.Array) -> OperatorGaussian:
    """N(mean, covariance), whitened by the Cholesky factor of the covariance."""
    factor = _cholesky(covariance)
    scale = lx.MatrixLinearOperator(factor, lx.lower_triangular_tag)
    return OperatorGaussian(scale, mean=mean)


@dataclass(frozen=True, eq=False)
class BackgroundControl:
    """Initial concentration and per-face inflow scaling in the control.

    The flat control becomes (S, δc₀, α), with priors independent of the source's,

        c₀ = c_b + δc₀,   δc₀ ~ N(0, B_c),   α_f ~ N(α̅, σ_α²) for each face f,

    and every Dirichlet lateral boundary value c_f of the forward becomes
    α_f c_f (:func:`~plumax.les_fvm.boundary.scale_dirichlet_faces`). The factors
    are ordered (west, east, south, north). This is the per-face Gaussian of the
    design page; a per-face Matérn along the boundary is its open v2.

    Attributes:
        c_b: Background initial concentration c_b on the interior cells [kg m⁻³],
            shape ``(nz, ny, nx)``.
        B_c: Covariance of δc₀, a lineax operator on the flattened interior.
        bc_scale_prior: Mean α̅ and standard deviation σ_α of each factor.

    Raises:
        ValueError: If ``c_b`` is not a finite 3-D array, ``B_c`` has the wrong
            size, or ``bc_scale_prior`` has no positive standard deviation.

    Examples:
        A background on a 2 × 3 × 4 interior adds 24 + 4 entries to the control:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> covariance = lx.DiagonalLinearOperator(jnp.ones(24))
        >>> background = BackgroundControl(jnp.zeros((2, 3, 4)), covariance)
        >>> background.size
        28
    """

    c_b: jax.Array
    B_c: lx.AbstractLinearOperator
    bc_scale_prior: tuple[float, float] = (1.0, 0.1)

    def __post_init__(self) -> None:
        c_b = np.asarray(self.c_b, dtype=float)
        if c_b.ndim != 3 or not np.all(np.isfinite(c_b)):
            raise ValueError(
                "BackgroundControl: `c_b` must be a finite (nz, ny, nx) array."
            )
        if self.B_c.in_size() != c_b.size or self.B_c.out_size() != c_b.size:
            raise ValueError(
                f"BackgroundControl: `B_c` must act on {c_b.size} interior cells, "
                f"got {self.B_c.in_size()} → {self.B_c.out_size()}."
            )
        mean, std = self.bc_scale_prior
        if not (np.isfinite(mean) and np.isfinite(std) and std > 0.0):
            raise ValueError(
                "BackgroundControl: `bc_scale_prior` needs a finite mean and a "
                "finite standard deviation > 0."
            )

    @property
    def size(self) -> int:
        """Length of the control's (δc₀, α) part."""
        return int(np.size(self.c_b)) + _N_FACES

    def split(self, flat: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Split a flat control into (S, δc₀ as a field, α)."""
        source_size = flat.shape[-1] - self.size
        increment = flat[..., source_size:-_N_FACES]
        num_levels, num_rows, num_cols = np.shape(self.c_b)
        increment_field = einx.id(
            "... (z y x) -> ... z y x",
            increment,
            z=num_levels,
            y=num_rows,
            x=num_cols,
        )
        return flat[..., :source_size], increment_field, flat[..., -_N_FACES:]

    def flat_prior_mean(self) -> jax.Array:
        """Prior mean of the (δc₀, α) part, (0, α̅)."""
        increment_mean = jnp.zeros(np.size(self.c_b), dtype=float)
        scale_mean = jnp.full(_N_FACES, self.bc_scale_prior[0], dtype=float)
        return jnp.concatenate([increment_mean, scale_mean])

    def priors(self) -> dict[str, OperatorGaussian]:
        """The priors of c₀ and of α, by their paths in the 4D-Var problem.

        ``"state"`` is the initial field itself, N(c_b, B_c), and
        ``"bc_scale"`` the factors.
        """
        mean, std = self.bc_scale_prior
        background = jnp.asarray(self.c_b, dtype=float)
        scale_std = lx.DiagonalLinearOperator(jnp.full(_N_FACES, std, dtype=float))
        return {
            "state": _cholesky_prior(self.B_c.as_matrix(), background),
            "bc_scale": OperatorGaussian(
                scale_std, mean=jnp.full(_N_FACES, mean, dtype=float)
            ),
        }


#: Lateral faces with a boundary scaling factor.
_N_FACES = len(LATERAL_FACES)


# ── differentiable forward: emission signal → column-observation time series ──


@dataclass(frozen=True, eq=False)
class ColumnObservationOperator:
    """Sample the column-integrated field at fixed receptor cells.

    ``H_t`` in the 4D-Var cost: vertically integrate the 3-D concentration to a
    column (``∑_z c · dz``), then gather the values at a set of receptor pixels.
    With ``receptor_index = None`` every interior column is an observation.
    A thin wrapper over the shared
    :class:`~plumax.gauss_plume.observation.ColumnObservation` (identity
    averaging kernel, ``h_k = dz``), whose module docstring states the units.

    Attributes:
        dz: Vertical cell size [m] for the column integral.
        receptor_index: Optional ``(n_obs, 2)`` int array of ``(iy, ix)``
            interior-cell indices to sample. ``None`` flattens the full
            ``(ny, nx)`` column grid.
        receptor_plan: Optional functax plan from the flattened ``(y, x)``
            columns to the receptors (opt-in, e.g. the bilinear one of
            ``ColumnObservation.for_grid(..., bilinear=True)``), used in place
            of ``receptor_index``.
    """

    dz: float
    receptor_index: jax.Array | None = None
    receptor_plan: Plan | None = None

    def __call__(self, concentration: jax.Array) -> jax.Array:
        """Map an interior field ``(nz, ny, nx)`` to observations ``(n_obs,)``."""
        num_levels = concentration.shape[0]
        layer_weights = jnp.full(num_levels, self.dz, dtype=concentration.dtype)
        observation = ColumnObservation(
            layer_weights=layer_weights,
            receptor_index=self.receptor_index,
            receptor_plan=self.receptor_plan,
        )
        return observation.from_field(concentration)


@dataclass(frozen=True, eq=False)
class EulerianForward4DVar:
    """Differentiable map from an emission time series to column observations.

    Bundles the fixed transport configuration (grid, wind, diffusivity, BCs,
    source geometry, save times) so that :meth:`predict` is a pure function of
    the control vector ``q`` — the time-resolved emission rate at the save
    times, or the flat per-cell flux of a :class:`SpatialControl` — and is
    therefore ``jax.grad`` / ``jax.linearize``-able for 4D-Var.

    Build with :func:`build_forward` rather than directly.

    Attributes:
        build_model: ``(q_series, bc_scale=None) -> sesmax_core.TermModel``, the
            :func:`~plumax.les_fvm.dispersion_model` of an emission, closing over
            the static transport configuration; the emission rate (linearly
            interpolated between save times) and the optional per-face boundary
            scaling are its only free inputs.
        observation_op: The column ``H_t``.
        save_times: Observation/integration times [s], shape ``(n_t,)``.
        initial_concentration: Padded initial field ``(Nz, Ny, Nx)``.
        t0: Start of the window [s].
        t1: End of the window [s], the last save time.
        plume_grid: The analysis grid; its T-cells place a spatial prior.
        advection_scheme: Horizontal reconstruction scheme of the transport.
        solver_kwargs: diffrax solve settings (solver, dt0, tolerances).
        control: The spatial control the flat control vector is laid out by;
            ``None`` for the emission time series.
        background: The initial-concentration and boundary-scaling part of the
            flat control; ``None`` pins both.
    """

    build_model: Callable[..., sx.TermModel]
    observation_op: ColumnObservationOperator
    save_times: jax.Array
    initial_concentration: jax.Array
    t0: float
    t1: float
    plume_grid: PlumeGrid3D
    advection_scheme: str
    solver_kwargs: dict = field(default_factory=dict)
    control: SpatialControl | None = None
    background: BackgroundControl | None = None

    def with_background(self, background: BackgroundControl) -> EulerianForward4DVar:
        """This forward over the flat control (S, δc₀, α) of ``background``."""
        return dataclasses.replace(self, background=background)

    def concentration_history(self, q_series: jax.Array) -> jax.Array:
        """Solve the FV transport for ``q_series``; return interior fields.

        Returns the ``(n_t, nz, ny, nx)`` interior concentration history (ghost
        rings stripped). Differentiable in ``q_series`` via the diffrax solve.
        """
        return self._solve(*self._split_control(q_series))

    def _solve(
        self,
        source: jax.Array,
        initial_concentration: jax.Array,
        bc_scale: jax.Array | None,
        **integrate_kwargs: Any,
    ) -> jax.Array:
        """The interior fields at the save times, from the padded initial field."""
        time_step, settings = self._integrate_settings()
        solution = self.build_model(source, bc_scale).integrate(
            initial_concentration,
            t0=self.t0,
            t1=self.t1,
            dt=time_step,
            saveat=diffrax.SaveAt(ts=self.save_times),
            **{**integrate_kwargs, **settings},
        )
        return jax.vmap(_strip_ghosts)(solution.ys)

    def predict(self, q_series: jax.Array) -> jax.Array:
        """Column observations stacked over time, shape ``(n_t, n_obs)``.

        ``sesmax_core.da.WindowOperator`` over the transport model, with
        ``observation_op`` applied to the interior field at each save time.

        Raises:
            ImportError: Without the ``assim`` extra.
        """
        window_operator = require_window_operator("EulerianForward4DVar.predict")
        source, initial_concentration, bc_scale = self._split_control(q_series)
        time_step, integrate_kwargs = self._integrate_settings()
        window = window_operator(
            build_model=lambda emission: self.build_model(emission, bc_scale),
            initial_state=initial_concentration,
            obs_op=lambda state: self.observation_op(_strip_ghosts(state)),
            save_times=self.save_times,
            dt=time_step,
            t0=self.t0,
            integrate_kwargs=integrate_kwargs,
        )
        # vec[H c(t_k)], back to one row per save time
        num_times = self.save_times.shape[0]
        return einx.id("(time obs) -> time obs", window(source), time=num_times)

    def _split_control(
        self, control: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array | None]:
        """The emission, the padded initial field and the boundary scaling."""
        flat = jnp.asarray(control)
        if self.background is None:
            return flat, self.initial_concentration, None
        source, increment, bc_scale = self.background.split(flat)
        # c₀ = c_b + δc₀ on the interior; every term fills its own ghosts
        interior = jnp.asarray(self.background.c_b, flat.dtype) + increment
        return source, self._pad(interior), bc_scale

    def _pad(self, interior: jax.Array) -> jax.Array:
        """An interior field with the ghost rings of the initial field."""
        return self.initial_concentration.at[1:-1, 1:-1, 1:-1].set(interior)

    def _integrate_settings(self) -> tuple[float | None, dict]:
        """The first step and the keywords of ``sesmax_core.Model.integrate``."""
        settings = {
            "solver": diffrax.Heun(),
            "dt0": 1.0,
            "stepsize_controller": diffrax.ConstantStepSize(),
            "max_steps": 100_000,
            **self.solver_kwargs,
        }
        time_step = settings.pop("dt0")
        # StepTo prescribes its own step points and requires dt0=None
        if isinstance(settings["stepsize_controller"], diffrax.StepTo):
            time_step = None
        return time_step, settings


def _strip_ghosts(field_with_ghosts: jax.Array) -> jax.Array:
    """The interior ``(nz, ny, nx)`` of a padded field."""
    return field_with_ghosts[1:-1, 1:-1, 1:-1]


def build_forward(
    *,
    domain_x: tuple[float, float, int],
    domain_y: tuple[float, float, int],
    domain_z: tuple[float, float, int],
    save_times: jax.Array,
    source_location: tuple[float, float, float] | None = None,
    uniform_wind: tuple[float, float, float],
    control: SpatialControl | None = None,
    eddy_diffusivity: float | tuple[float, float] = 1.0,
    source_radius: float | None = None,
    advection_scheme: str = "upwind1",
    receptor_index: jax.Array | None = None,
    solver_kwargs: dict | None = None,
    bc_x: str | tuple = ("dirichlet", "outflow"),
    bc_y: str | tuple = "periodic",
) -> EulerianForward4DVar:
    """Assemble a differentiable :class:`EulerianForward4DVar`.

    The transport configuration mirrors
    :func:`~plumax.les_fvm.simulate_eulerian_dispersion` but is frozen except
    for the emission time series, which becomes the 4D-Var control vector.
    A uniform wind and scalar / anisotropic constant diffusivity keep the v1
    inversion fast and the twin experiment exactly reproducible.

    Args:
        domain_x: ``(min, max, n_interior)`` along x.
        domain_y: ``(min, max, n_interior)`` along y.
        domain_z: ``(min, max, n_interior)`` along z.
        save_times: Observation/integration times [s], shape ``(n_t,)``.
        source_location: ``(x, y, z)`` release point [m] of the emission time
            series. Exactly one of this and ``control`` is given.
        uniform_wind: Constant ``(u, v, w)`` [m/s].
        control: Per-cell surface flux control, injected through
            :func:`~plumax.les_fvm.source.make_surface_flux_source`.
        eddy_diffusivity: Constant scalar ``K`` or ``(K_h, K_z)`` [m²/s].
        source_radius: Gaussian source radius [m] (defaults to half the cell
            along each axis).
        advection_scheme: Reconstruction scheme (``"upwind1"`` is the robust,
            cheap default for inversion; WENO variants are available).
        receptor_index: Optional ``(n_obs, 2)`` ``(iy, ix)`` receptor cells.
        solver_kwargs: Overrides for the diffrax solve.
        bc_x: West and east boundary conditions, as
            :func:`~plumax.les_fvm.boundary.build_default_concentration_bc`
            takes them; ``(("dirichlet", c), "outflow")`` prescribes an inflow
            concentration c on the west face.
        bc_y: South and north boundary conditions, likewise.

    Returns:
        A configured :class:`EulerianForward4DVar`.
    """
    # Validate the time grid up front: t0/t1, SaveAt(ts=...) and SampledPath all
    # assume ≥ 2 strictly-increasing save times. Catching it here gives a clear
    # error instead of an opaque diffrax / interpolation failure later.
    if (source_location is None) == (control is None):
        raise ValueError(
            "build_forward: pass exactly one of `source_location` and `control`."
        )
    times = np.asarray(save_times, dtype=float)
    if times.ndim != 1 or times.size < 2:
        raise ValueError(
            "build_forward: `save_times` must be a 1-D array with ≥ 2 entries "
            f"(got shape {times.shape})."
        )
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("build_forward: `save_times` must be strictly increasing.")

    # Build the grid (and hence the state, save times and control vector) in the
    # canonical float dtype so they all agree: float64 when JAX x64 is enabled,
    # float32 otherwise. A mismatch makes the diffrax checkpoint buffer reject
    # the (promoted) tendency.
    dtype = jnp.result_type(float)
    plume_grid = make_grid(domain_x, domain_y, domain_z, dtype=dtype)
    wind_field = uniform_wind_field(
        plume_grid=plume_grid,
        u=uniform_wind[0],
        v=uniform_wind[1],
        w=uniform_wind[2],
    )
    eddy = make_eddy_diffusivity(eddy_diffusivity)

    from plumax.les_fvm._src.simulate import (
        _check_fixed_step_stability,
        _max_diffusivity,
    )
    from plumax.les_fvm.simulate import stable_step_bound

    # Reject an invalid diffusivity regardless of the solver / controller: a
    # negative (anti-diffusion) or non-finite K is unstable or guard-defeating
    # even on the adaptive path, so validate it before any branch.
    _k_h, _k_z = _max_diffusivity(eddy)

    # Stability guard for the fixed-step 4D-Var solve. The default path is
    # Heun + ConstantStepSize + dt0=1 (see `concentration_history`); an
    # over-large step silently blows up *inside* the optimisation loop, where
    # it is hardest to diagnose. The explicit CFL bound only applies to an
    # explicit solver taking a fixed step, so the guard runs only when: (a) the
    # controller is fixed — ConstantStepSize (largest step = dt0) or StepTo
    # (largest step = widest prescribed interval) — and (b) the solver is
    # explicit. Adaptive controllers are error-controlled and implicit solvers
    # are stable at these steps, so both are skipped.
    _kw = dict(solver_kwargs or {})
    _controller = _kw.get("stepsize_controller", diffrax.ConstantStepSize())
    _max_step: float | None = None
    if isinstance(_controller, diffrax.ConstantStepSize):
        _max_step = float(_kw.get("dt0", 1.0))
    elif isinstance(_controller, diffrax.StepTo):
        _ts = np.asarray(_controller.ts, dtype=float)
        _max_step = float(np.max(np.diff(_ts))) if _ts.size >= 2 else 0.0
    _bound = stable_step_bound(
        dx=plume_grid.dx,
        dy=plume_grid.dy,
        dz=plume_grid.dz,
        max_u=abs(float(uniform_wind[0])),
        max_v=abs(float(uniform_wind[1])),
        max_w=abs(float(uniform_wind[2])),
        k_h=_k_h,
        k_z=_k_z,
    )
    _check_fixed_step_stability(
        _max_step,
        _kw.get("solver", diffrax.Heun()),
        _bound,
        caller="build_forward",
        remedy=(
            "Reduce the step (solver_kwargs 'dt0' or StepTo 'ts'), soften K, or "
            "pass an adaptive stepsize_controller."
        ),
    )

    horizontal_bc, vertical_bc = build_default_concentration_bc(
        bc_x=bc_x, bc_y=bc_y, bc_z=("neumann", "neumann")
    )
    save_times = jnp.asarray(save_times, dtype=plume_grid.x.dtype)

    num_levels, num_rows, num_cols = plume_grid.shape
    if control is not None:
        _, *surface_shape = plume_grid.interior_shape
        _check_control_on_grid(control, tuple(surface_shape), save_times.shape[0])

        def source_factory(q_series: jax.Array) -> sx.Term:
            return make_surface_flux_source(
                plume_grid, control.flux_forcing(q_series, save_times)
            )
    else:
        # Build the source *geometry* once, with a placeholder unit rate. This
        # runs the (eager) source-location bounds check and fixes the static
        # ``density`` profile outside the differentiated path; only the emission
        # rate ``q`` flows through the trace, so the per-call factory just swaps
        # the rate and never re-runs the host-side ``float(...)`` validation.
        base_source = make_gaussian_source(
            plume_grid=plume_grid,
            emission_rate=1.0,
            source_location=source_location,
            source_radius=source_radius,
        )

        def source_factory(q_series: jax.Array) -> sx.Term:
            return with_emission_series(base_source, q_series, save_times)

    def build_model(
        q_series: jax.Array, bc_scale: jax.Array | None = None
    ) -> sx.TermModel:
        source = source_factory(q_series)
        scaled_bc = (
            horizontal_bc
            if bc_scale is None
            else scale_dirichlet_faces(horizontal_bc, bc_scale)
        )
        return dispersion_model(
            plume_grid=plume_grid,
            wind_field=wind_field,
            eddy_diffusivity=eddy,
            source=source,
            horizontal_bc=scaled_bc,
            vertical_bc=vertical_bc,
            advection_scheme=advection_scheme,
        )

    observation_op = ColumnObservationOperator(
        dz=plume_grid.dz, receptor_index=receptor_index
    )
    return EulerianForward4DVar(
        build_model=build_model,
        observation_op=observation_op,
        save_times=save_times,
        initial_concentration=jnp.zeros(
            (num_levels, num_rows, num_cols), dtype=plume_grid.x.dtype
        ),
        t0=float(save_times[0]),
        t1=float(save_times[-1]),
        plume_grid=plume_grid,
        advection_scheme=advection_scheme,
        solver_kwargs=dict(solver_kwargs or {}),
        control=control,
    )


def _check_control_on_grid(
    control: SpatialControl, grid_shape: tuple[int, int], num_times: int
) -> None:
    if np.shape(control.mask) != grid_shape:
        raise ValueError(
            f"build_forward: `control.mask` must be (ny, nx) = {grid_shape}, got "
            f"{np.shape(control.mask)}."
        )
    if control.time_basis is not None and np.shape(control.time_basis)[0] != num_times:
        raise ValueError(
            f"build_forward: `control.time_basis` must have one row per save time "
            f"({num_times}), got {np.shape(control.time_basis)[0]}."
        )


# ── the 4D-Var problem ───────────────────────────────────────────────────────


class EmissionTransport(eqx.Module):
    """The transport as the model of a problem: its unknown parameters are leaves.

    Attributes:
        forward: The fixed transport configuration.
        source: The flat source control S, path ``"source"``.
        bc_scale: The factor of each lateral face, path ``"bc_scale"``, ordered
            (west, east, south, north); ``None`` leaves the inflow as it is.
    """

    forward: EulerianForward4DVar
    source: jax.Array
    bc_scale: jax.Array | None = None


class SaveTimes(eqx.Module):
    """The window of a 4D-Var problem: the save times of its forward.

    It takes the place of ``sesmax_experiment.problem.TimeWindow``, which cannot
    save the state at t₀, an overpass here, and steps the model with its default
    solver, where the forward carries its own solver, controller and step.

    Attributes:
        times: The save times [s], shape ``(n_t,)``.
    """

    times: jax.Array
    single = False

    @property
    def size(self) -> int:
        """``n_t``, the number of save times."""
        return self.times.shape[0]

    def run(
        self, model: EmissionTransport, state: jax.Array, *, adjoint: Any = None
    ) -> jax.Array:
        """The interior fields ``(n_t, nz, ny, nx)`` from the interior field at t₀."""
        forward = model.forward
        settings = {} if adjoint is None else {"adjoint": adjoint}
        return forward._solve(
            model.source, forward._pad(state), model.bc_scale, **settings
        )


class FourDVarProblem(Problem):
    """A strong-constraint 4D-Var problem over a source control, a sesmax ``Problem``.

    The model is an :class:`EmissionTransport`, the state the interior
    concentration at t₀, and the unknowns are ``"source"``, the emission time
    series or the flat flux of a :class:`SpatialControl`, and with a
    :class:`BackgroundControl` also ``"state"`` and ``"bc_scale"``. Every verb of
    ``sesmax_experiment.problem`` takes it: ``estimate``, ``simulate``, ``twin``.

    The properties read the problem in the flat control (S, δc₀, α) that
    :meth:`EulerianForward4DVar.predict` takes. ``n_state`` below is its length.

    Build with :func:`build_problem`.
    """

    @property
    def forward(self) -> EulerianForward4DVar:
        """The transport, over the flat control."""
        return self.model.forward

    @property
    def control(self) -> SpatialControl | None:
        """The spatial control, or ``None`` for the emission time series."""
        return self.forward.control

    @property
    def obs_variance(self) -> jax.Array:
        """The diagonal of R, shape ``(n_t, n_obs)``."""
        return self.observations.std**2

    @property
    def source_prior(self) -> OperatorGaussian:
        """The prior N(S_b, B) of the source."""
        return self.unknowns["source"]

    @property
    def n_source(self) -> int:
        """Length of the source part of the flat control."""
        return self.source_prior.size

    @property
    def prior_mean(self) -> jax.Array:
        """Prior mean of the flat control, shape ``(n_state,)``."""
        source_mean = self.source_prior.mean
        background = self.forward.background
        if background is None:
            return source_mean
        return jnp.concatenate([source_mean, background.flat_prior_mean()])

    @property
    def prior_sqrt(self) -> lx.AbstractLinearOperator:
        """L with B = L Lᵀ over the flat control, block diagonal in the unknowns."""
        scales = [prior.scale for prior in self.unknowns.values()]
        return scales[0] if len(scales) == 1 else gaussx_linalg.BlockDiag(*scales)

    @property
    def prior_chol(self) -> jax.Array:
        """:attr:`prior_sqrt` as a lower-triangular ``(n_state, n_state)`` matrix."""
        return self.prior_sqrt.as_matrix()

    def source_from_whitened(self, chi: jax.Array) -> jax.Array:
        """Map whitened control ``χ`` back to the flat control, ``S_b + L χ``."""
        return self.prior_mean + self.prior_sqrt.mv(chi)

    def value_and_grad(self, chi: jax.Array) -> tuple[jax.Array, jax.Array]:
        """``(J, ∂J/∂χ)`` — the gradient is the exact adjoint via reverse-mode AD."""
        return jax.value_and_grad(self.cost)(chi)


def build_problem(
    *,
    forward: EulerianForward4DVar,
    observations: jax.Array,
    prior_mean: jax.Array | None = None,
    prior_covariance: jax.Array | None = None,
    obs_variance: jax.Array | float,
    control: SpatialControl | TemporalControl | None = None,
    background: BackgroundControl | None = None,
) -> FourDVarProblem:
    """Assemble a :class:`FourDVarProblem`, factorising the prior covariance.

    Args:
        forward: The differentiable transport forward.
        observations: Column observations ``y``, shape ``(n_t, n_obs)``.
        prior_mean: Source prior mean ``S_b``, shape ``(n_t,)``, for the emission
            time series. Give either this and ``prior_covariance``, or ``control``.
        prior_covariance: Source prior covariance ``B``, shape ``(n_t, n_t)``
            (e.g. a Matérn-3/2 temporal prior from
            :func:`plumax.lagrangian.inversion.matern32_covariance`). Cholesky
            -factorised once here.
        obs_variance: Observation-error variance ``R`` (scalar or broadcastable
            to ``observations``); ``R = R_retr + R_repr``.
        control: The control and its prior: the same :class:`SpatialControl`
            that ``forward`` was built with, or a :class:`TemporalControl`.
        background: Adds the initial concentration and the per-face boundary
            scaling to the control, with a block-diagonal prior. ``None`` pins
            both, and leaves the problem as it was without this argument.

    Returns:
        The configured :class:`FourDVarProblem`.
    """
    if isinstance(control, SpatialControl):
        if prior_mean is not None or prior_covariance is not None:
            raise ValueError(
                "build_problem: pass either `control` or `prior_mean` and "
                "`prior_covariance`, not both."
            )
        if forward.control is not control:
            raise ValueError(
                "build_problem: `forward` must be built with this same SpatialControl."
            )
        source_prior = control.prior(forward.plume_grid.y, forward.plume_grid.x)
        num_times = forward.save_times.shape[0]
    else:
        temporal = _temporal_control(forward, prior_mean, prior_covariance, control)
        source_prior = temporal.prior()
        num_times = source_prior.size
    obs = jnp.asarray(observations, dtype=float)
    _check_observations(obs, num_times)
    variance = _resolve_obs_variance(obs_variance, obs)

    # the order of the flat control (S, δc₀, α); a plain dict would be sorted
    # by its keys when the problem passes through a JAX transformation
    unknowns = OrderedDict(source=source_prior)
    initial_field = _strip_ghosts(forward.initial_concentration)
    bc_scale = None
    if background is not None:
        grid = forward.plume_grid
        if np.shape(background.c_b) != grid.interior_shape:
            raise ValueError(
                f"build_problem: `background.c_b` must be {grid.interior_shape}, got "
                f"{np.shape(background.c_b)}."
            )
        forward = forward.with_background(background)
        unknowns.update(background.priors())
        initial_field = unknowns["state"].mean
        bc_scale = unknowns["bc_scale"].mean
    window: Any = SaveTimes(forward.save_times)
    return FourDVarProblem(
        model=EmissionTransport(forward, source_prior.mean, bc_scale),
        state=initial_field,
        window=window,
        observations=Observations(
            values=obs, std=jnp.sqrt(variance), operator=forward.observation_op
        ),
        unknowns=unknowns,
    )


def _temporal_control(
    forward: EulerianForward4DVar,
    prior_mean: jax.Array | None,
    prior_covariance: jax.Array | None,
    control: TemporalControl | None,
) -> TemporalControl:
    """The checked prior of the emission time series, from either spelling."""
    if forward.control is not None:
        raise ValueError(
            "build_problem: `forward` has a spatial control; pass the same "
            "SpatialControl as `control`."
        )
    if isinstance(control, TemporalControl):
        if prior_mean is not None or prior_covariance is not None:
            raise ValueError(
                "build_problem: pass either `control` or `prior_mean` and "
                "`prior_covariance`, not both."
            )
        prior_mean = control.prior_mean
        prior_covariance = control.prior_covariance
    if prior_mean is None or prior_covariance is None:
        raise ValueError(
            "build_problem: pass `control`, or both `prior_mean` and "
            "`prior_covariance`."
        )
    source_prior_mean = jnp.asarray(prior_mean, dtype=float)
    source_prior_covariance = jnp.asarray(prior_covariance, dtype=float)
    if source_prior_mean.ndim != 1:
        raise ValueError("build_problem: `prior_mean` must be 1-D (n_t,).")
    num_times = source_prior_mean.shape[0]
    if source_prior_covariance.shape != (num_times, num_times):
        raise ValueError(
            f"build_problem: `prior_covariance` must be ({num_times}, {num_times}), "
            f"got {source_prior_covariance.shape}."
        )
    # Reject non-finite inputs: a NaN would flow through the cost / posterior as
    # a finite-`source` solve with a NaN objective and covariance (the source-
    # only divergence check in `solve_4dvar` cannot catch that).
    for _name, _arr in (
        ("prior_mean", source_prior_mean),
        ("prior_covariance", source_prior_covariance),
    ):
        if not bool(jnp.all(jnp.isfinite(_arr))):
            raise ValueError(
                f"build_problem: `{_name}` must be finite (contains NaN/inf)."
            )
    return TemporalControl(source_prior_mean, source_prior_covariance)


def _check_observations(obs: jax.Array, num_times: int) -> None:
    """Raise unless ``obs`` is a finite ``(num_times, n_obs)`` array."""
    if obs.ndim != 2 or obs.shape[0] != num_times:
        raise ValueError(
            f"build_problem: `observations` must be (n_t={num_times}, n_obs), "
            f"got {obs.shape}."
        )
    # a NaN would give a NaN cost and posterior behind a finite source
    if not bool(jnp.all(jnp.isfinite(obs))):
        raise ValueError(
            "build_problem: `observations` must be finite (contains NaN/inf)."
        )


def _resolve_obs_variance(obs_variance: jax.Array | float, obs: jax.Array) -> jax.Array:
    """``R``, the ``(n_t, n_obs)`` diagonal, from any accepted ``obs_variance``."""
    num_times, num_receptors = obs.shape
    # Resolve obs_variance to R, the (n_t, n_obs) diagonal. A length-n_t 1-D
    # input is treated as one variance *per overpass* (R_t), so reshape it to a
    # column before broadcasting — otherwise numpy would align it with the
    # trailing n_obs axis. A length-n_obs 1-D input stays per-receptor, and a
    # scalar broadcasts to everything. When n_t == n_obs a bare 1-D vector is
    # genuinely ambiguous between the two, so reject it and require an explicit
    # 2-D shape rather than silently picking one and changing the objective.
    variance_input = np.asarray(obs_variance, dtype=float)
    is_vector = variance_input.ndim == 1
    if is_vector and num_times == num_receptors and len(variance_input) == num_times:
        raise ValueError(
            f"build_problem: `obs_variance` of length {num_times} is ambiguous when "
            f"n_t == n_obs == {num_times} (per-overpass vs per-receptor). Pass an "
            f"explicit ({num_times}, 1) column for per-overpass R_t, a "
            f"(1, {num_receptors}) row for per-receptor, or a full "
            f"({num_times}, {num_receptors}) array."
        )
    if is_vector and variance_input.shape[0] == num_times:
        variance_input = einx.id("time -> time 1", variance_input)
    if not np.all(np.isfinite(variance_input)) or np.any(variance_input <= 0.0):
        # NaN passes ``<= 0`` (every comparison is False), so check finiteness
        # explicitly — a NaN R would give a NaN cost and posterior.
        raise ValueError(
            "build_problem: `obs_variance` entries must be finite and > 0."
        )
    try:
        return jnp.broadcast_to(jnp.asarray(variance_input), obs.shape)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"build_problem: `obs_variance` shape {np.shape(obs_variance)} is not "
            f"broadcastable to observations {obs.shape}."
        ) from exc


@dataclass(frozen=True)
class BackgroundAnalysis:
    """The MAP of the :class:`BackgroundControl` part of a 4D-Var control.

    Attributes:
        initial_concentration: c₀* = c_b + δc₀* on the interior [kg m⁻³], shape
            ``(nz, ny, nx)``.
        bc_scale: Per-face factors α*, ordered (west, east, south, north).
    """

    initial_concentration: jax.Array
    bc_scale: jax.Array


@dataclass(frozen=True)
class FourDVarResult:
    """Outcome of a 4D-Var minimisation.

    Attributes:
        source: MAP emission time series ``S* = S_b + L χ*``, shape ``(n_t,)``.
        whitened: Optimal whitened control ``χ*``, of the whole flat control.
        cost: Final cost value ``J(χ*)``.
        n_steps: Optimiser iterations consumed (``-1`` if not reported).
        posterior: Optional :class:`PosteriorCovariance` around the MAP, attached
            when :func:`solve_4dvar` is called with ``compute_posterior=True``.
        converged: optimistix's strict success flag (``result ==
            successful``), as ``vardax.MinimiseResult.converged`` reports
            it. Appended after ``posterior`` to
            preserve the positional constructor contract. L-BFGS on these
            stiff problems frequently exhausts ``max_steps`` while still
            returning a good, finite MAP, so ``converged is False`` with a
            finite ``source`` is common and not by itself alarming. The
            genuine failure to watch for is a non-finite ``source`` (a
            diverged solve), which :func:`solve_4dvar` warns about loudly.
        prior_mean: Source prior mean ``S_b`` the solve used, shape ``(n_t,)``
            (``None`` when built by hand).
        prior_covariance: Source prior covariance ``B = L Lᵀ``, shape
            ``(n_t, n_t)`` (``None`` when built by hand).
        control: The :class:`SpatialControl` of a per-cell flux solve, whose
            ``source`` is a flat vector of length ``control.size``, mapped by
            :attr:`source_field`. ``None`` for the emission time series.
        background: MAP of the initial concentration and the boundary scaling,
            when the problem has a :class:`BackgroundControl`.

    For an emission time series, the result also carries the Tier V per-event
    payload (``population.PerEventPosterior``) for the event emission rate, the
    time mean Q = wᵀS with w = 1/n_t: its Laplace posterior N(wᵀS*, wᵀP_S w) and
    its prior N(wᵀS_b, wᵀBw) are exact images of the Gaussian source laws. That
    time mean means nothing over cells, so a per-cell result raises
    ``PayloadError`` there.
    """

    source: jax.Array
    whitened: jax.Array
    cost: float
    n_steps: int
    posterior: PosteriorCovariance | None = None
    converged: bool = True
    prior_mean: jax.Array | None = None
    prior_covariance: jax.Array | None = None
    control: SpatialControl | None = None
    background: BackgroundAnalysis | None = None

    @property
    def source_field(self) -> jax.Array:
        """MAP flux coefficient fields [kg m⁻² s⁻¹], shape ``(K, ny, nx)``.

        Raises:
            PayloadError: For an emission time series.
        """
        if self.control is None:
            raise PayloadError(
                "FourDVarResult.source_field needs a SpatialControl solve."
            )
        return self.control.to_field(self.source)

    def _require_time_series(self) -> None:
        if self.control is not None:
            raise PayloadError(
                "FourDVarResult: the Tier V payload is the time mean of an emission "
                "time series; this result is a per-cell flux control."
            )

    @property
    def emission_rate(self) -> jax.Array:
        """Time-mean MAP emission rate Q* = wᵀS*."""
        self._require_time_series()
        return jnp.mean(self.source)

    @property
    def emission_std(self) -> jax.Array:
        """Laplace posterior sd of Q, √(wᵀP_S w); NaN without the posterior."""
        self._require_time_series()
        if self.posterior is None:
            return jnp.full_like(self.emission_rate, jnp.nan)
        return self._mean_law(self.source, self.posterior.source_covariance).std

    def samples(self, key: jax.Array, n: int) -> jax.Array:
        """n draws of Q from the Laplace posterior N(wᵀS*, wᵀP_S w).

        The same law as averaging :func:`laplace_sample` source draws over
        time, without re-solving for the covariance.

        Raises:
            PayloadError: Without the posterior (``compute_posterior=False``), or
                for a per-cell flux control.
        """
        self._require_time_series()
        if self.posterior is None:
            raise PayloadError(
                "FourDVarResult.samples needs the Laplace posterior; solve with "
                "compute_posterior=True."
            )
        law = self._mean_law(self.source, self.posterior.source_covariance)
        return law.sample(key, n)

    def prior_logpdf(self, q: jax.Array) -> jax.Array:
        """log π(Q) of the time-mean source prior, N(wᵀS_b, wᵀBw).

        Raises:
            PayloadError: If the result was built without its prior, or for a
                per-cell flux control.
        """
        self._require_time_series()
        require_prior(
            "FourDVarResult.prior_logpdf",
            built_with="solve_4dvar",
            prior_mean=self.prior_mean,
            prior_covariance=self.prior_covariance,
        )
        return self._mean_law(self.prior_mean, self.prior_covariance).log_prob(q)

    @staticmethod
    def _mean_law(mean: jax.Array, covariance: jax.Array) -> GaussianEmission:
        # w = 1/n_t, so Q = wᵀS is the time mean
        weights = jnp.full_like(mean, 1.0 / mean.shape[0])
        return gaussian_total(mean, covariance, weights)


def solve_4dvar(
    problem: FourDVarProblem,
    *,
    method: Literal["lbfgs", "gauss_newton", "psas"] = "lbfgs",
    initial_source: jax.Array | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_steps: int = 100,
    solver: optx.AbstractMinimiser | None = None,
    compute_posterior: bool = False,
    outer_iters: int = 5,
    inner_iters: int = 50,
) -> FourDVarResult:
    """Minimise the 4D-Var cost in whitened space, by a sesmax estimation method.

    ``method="lbfgs"`` runs ``sesmax_experiment.problem.Minimise``: L-BFGS over
    the whitened control ``χ``, so the prior is the identity Gaussian and the
    gradient is the exact discrete adjoint of the FV solver.

    ``method="gauss_newton"`` runs ``vardax.IncrementalFourDVar``, Gauss–Newton
    outer iterations with CG inner iterations over the same whitened cost. The
    forward is affine in the control, so the linearised cost is the cost itself
    and one outer iteration with a converged CG solve reaches the MAP. Each outer
    iteration forms the whole Jacobian, one VJP per observation, so it costs more
    than L-BFGS when the observations are many and the problem is well
    conditioned.

    ``method="psas"`` runs ``vardax.DualThreeDVar``, the same Gauss–Newton step
    solved by CG over the observations instead of the control, on the
    source–receptor map linearised at the prior mean. That map is exact for a
    linear advection scheme only, so WENO and TVD schemes are refused. It pays
    when there are fewer observations than control entries.

    Args:
        problem: The assembled 4D-Var problem.
        method: The minimiser.
        initial_source: Optional first-guess emission signal ``S₀`` (defaults to
            the prior mean, i.e. ``χ₀ = 0``), for L-BFGS only:
            ``IncrementalFourDVar`` and ``DualThreeDVar`` start from the prior
            mean.
        rtol: Relative tolerance of the optimiser, or of the CG solves.
        atol: Absolute tolerance of the optimiser, or of the CG solves.
        max_steps: Maximum L-BFGS iterations.
        solver: Optional optimistix minimiser (defaults to ``optx.LBFGS``), for
            L-BFGS only.
        compute_posterior: When ``True``, also evaluate the Gauss-Newton Laplace
            :func:`posterior_covariance` at the MAP and attach it to the result.
        outer_iters: Gauss–Newton outer iterations; PSAS runs one.
        inner_iters: CG iterations per Gauss–Newton outer iteration, or of the
            PSAS dual solve.

    Returns:
        The :class:`FourDVarResult` with the MAP source and diagnostics.
        ``n_steps`` counts L-BFGS iterations, Gauss–Newton outer iterations or
        the CG iterations of the PSAS dual solve. ``converged`` is optimistix's
        verdict for L-BFGS, for Gauss–Newton whether
        ‖∇𝒥(χ*)‖ ≤ atol + rtol ‖∇𝒥(0)‖, because vardax reports none, and for
        PSAS whether the dual CG solve succeeded.

    Raises:
        ValueError: For an unknown ``method``, an option the method cannot
            honour, or ``"psas"`` with a WENO or TVD advection scheme.
        ImportError: For ``"gauss_newton"``, ``"psas"`` and the posterior,
            without the ``assim`` extra (``pip install 'plumax[assim]'``).
    """
    if method in ("gauss_newton", "psas") and (
        initial_source is not None or solver is not None
    ):
        raise ValueError(
            "solve_4dvar: `initial_source` and `solver` apply to L-BFGS only; "
            "vardax.IncrementalFourDVar and vardax.DualThreeDVar start from the "
            "prior mean and solve with CG."
        )
    if method == "lbfgs":
        estimator = _lbfgs(problem, initial_source, rtol, atol, max_steps, solver)
    elif method == "gauss_newton":
        estimator = IncrementalGaussNewton(outer_iters, inner_iters, rtol, atol)
    elif method == "psas":
        _check_affine(problem.forward)
        estimator = DualGaussNewton(inner_iters, rtol, atol)
    else:
        raise ValueError(f"solve_4dvar: unknown method {method!r}.")
    result = estimate(problem, method=estimator)
    source = result.estimate["source"]
    finite = bool(jnp.all(jnp.isfinite(result.white)))
    # `throw=False` hides the optimiser outcome, so surface optimistix's own
    # verdict (`result == successful`). L-BFGS on these stiff transport
    # problems often exhausts `max_steps` while still returning a good, finite
    # MAP, so a bare `converged is False` is common and not alarming on its
    # own; a non-finite MAP is the hazard to flag.
    if not finite:
        warnings.warn(
            "solve_4dvar: the optimiser returned a non-finite source; the "
            "solve diverged. The posterior is skipped (it would be NaN). Check "
            "the prior conditioning, `obs_variance`, and `initial_source`.",
            RuntimeWarning,
            stacklevel=2,
        )
    # Skip the posterior on a non-finite MAP: the Gauss-Newton precision at a
    # NaN control would attach a NaN covariance.
    posterior = (
        posterior_covariance(problem, result.white)
        if compute_posterior and finite
        else None
    )
    prior_chol = problem.source_prior.scale.as_matrix()
    background = None
    if "state" in result.estimate:
        background = BackgroundAnalysis(
            result.estimate["state"], result.estimate["bc_scale"]
        )
    return FourDVarResult(
        source=source,
        whitened=result.white,
        cost=float(result.cost_end),
        n_steps=result.n_evaluations,
        converged=bool(result.converged),
        posterior=posterior,
        prior_mean=problem.source_prior.mean,
        # B = L Lᵀ
        prior_covariance=einx.dot(
            "row inner, col inner -> row col", prior_chol, prior_chol
        ),
        control=problem.control,
        background=background,
    )


def _lbfgs(
    problem: FourDVarProblem,
    initial_source: jax.Array | None,
    rtol: float,
    atol: float,
    max_steps: int,
    solver: optx.AbstractMinimiser | None,
) -> Minimise:
    """sesmax's ``Minimise`` with L-BFGS, from the prior mean or a first guess."""
    method = Minimise(
        solver or optx.LBFGS(rtol=rtol, atol=atol),
        max_steps=max_steps,
        posterior=False,
    )
    if initial_source is None:
        return method
    # χ₀ = L⁻¹ (S₀ − S_b), and 0 for the other unknowns
    whitened_guess = problem.source_prior.whiten(jnp.asarray(initial_source, float))
    chi0 = jnp.zeros(problem.size).at[: problem.n_source].set(whitened_guess)
    return dataclasses.replace(method, start=method.initial(problem, chi0))


def _check_affine(forward: EulerianForward4DVar) -> None:
    """Raise unless the forward is affine in the control, as PSAS needs."""
    scheme_name = forward.advection_scheme
    if not isinstance(_scheme(scheme_name), (Upwind, Centred)):
        raise ValueError(
            "solve_4dvar: method='psas' linearises the forward once, which is "
            "exact only for a linear advection scheme ('upwind1' or 'naive'); "
            f"got {scheme_name!r}. Use method='gauss_newton'."
        )
    # an adaptive controller picks its steps from the state, so the forward is
    # affine only up to the controller's tolerance
    controller = forward.solver_kwargs.get(
        "stepsize_controller", diffrax.ConstantStepSize()
    )
    if not isinstance(controller, diffrax.ConstantStepSize | diffrax.StepTo):
        raise ValueError(
            "solve_4dvar: method='psas' linearises the forward once, which is "
            "exact only on fixed steps (ConstantStepSize or StepTo); got "
            f"{type(controller).__name__}. Use method='gauss_newton'."
        )


# ── posterior covariance (Gauss-Newton Laplace approximation) ─────────────────


@dataclass(frozen=True)
class PosteriorCovariance:
    """Laplace (Gauss-Newton) posterior covariance of a 4D-Var solution.

    A Gaussian approximation ``N(S*, P_S)`` to the posterior, built from the
    Gauss-Newton Hessian of the whitened-space cost at the MAP ``χ*``
    (design §posterior-covariance). The whitened-space Hessian is

        H_GN = I + J̃ᵀ R⁻¹ J̃,   J̃ = ∂(predicted_obs)/∂χ,

    so the whitened posterior covariance is ``P_χ = H_GN⁻¹`` and — because
    ``S = S_b + L χ`` — the source-space covariance is ``P_S = L P_χ Lᵀ``. With
    a :class:`BackgroundControl`, ``P_S`` is the source block of the covariance
    of the whole flat control.

    Attributes:
        whitened_covariance: ``P_χ``, shape ``(n_state, n_state)``.
        source_covariance: ``P_S``, shape ``(n_source, n_source)``.
        control: The :class:`SpatialControl` of a per-cell flux problem.
        control_covariance: Covariance of the whole flat control, shape
            ``(n_state, n_state)``, when it has a :class:`BackgroundControl`.
    """

    whitened_covariance: jax.Array  # P_χ, (n_state, n_state)
    source_covariance: jax.Array  # P_S, (n_source, n_source)
    control: SpatialControl | None = None
    control_covariance: jax.Array | None = None

    @property
    def source_std(self) -> jax.Array:
        """Marginal source-space posterior standard deviations ``√diag(P_S)``."""
        return jnp.sqrt(jnp.diagonal(self.source_covariance))

    @property
    def bc_scale_std(self) -> jax.Array:
        """Posterior sd of the per-face factors, ordered (west, east, south, north).

        Raises:
            PayloadError: Without a :class:`BackgroundControl`.
        """
        if self.control_covariance is None:
            raise PayloadError(
                "PosteriorCovariance.bc_scale_std needs a BackgroundControl problem."
            )
        return jnp.sqrt(jnp.diagonal(self.control_covariance)[-_N_FACES:])

    @property
    def std_field(self) -> jax.Array:
        """Marginal posterior sd as fields [kg m⁻² s⁻¹], shape ``(K, ny, nx)``.

        Raises:
            PayloadError: For an emission time series.
        """
        if self.control is None:
            raise PayloadError(
                "PosteriorCovariance.std_field needs a SpatialControl problem."
            )
        return self.control.to_field(self.source_std)


def posterior_covariance(
    problem: FourDVarProblem, whitened_map: jax.Array
) -> PosteriorCovariance:
    """Gauss-Newton Laplace posterior covariance around a 4D-Var MAP.

    argminax's ``Laplace`` of the whitened control at ``whitened_map``: the
    Gauss–Newton precision ``I + J̃ᵀ R⁻¹ J̃`` in ``χ``, mapped to the source as
    ``P_S = L P_χ Lᵀ`` for the prior Cholesky factor ``L``.

    Args:
        problem: The assembled 4D-Var problem.
        whitened_map: The MAP whitened control ``χ*`` (e.g.
            :attr:`FourDVarResult.whitened`), shape ``(n_state,)``.

    Returns:
        The :class:`PosteriorCovariance` holding ``P_χ`` and ``P_S``.

    Raises:
        ImportError: Without the ``assim`` extra.
    """
    laplace = whitened_laplace(problem, jnp.asarray(whitened_map, dtype=float))
    # P_χ = Ĥ_χ⁻¹
    whitened_covariance = gaussx_linalg.symmetrize(laplace.covariance().as_matrix())
    chol = problem.prior_chol
    # L P_χ Lᵀ
    sandwich = einx.dot(
        "row left, left right, col right -> row col",
        chol,
        whitened_covariance,
        chol,
    )
    # P_S = L P_χ Lᵀ
    control_covariance = gaussx_linalg.symmetrize(sandwich)
    source_size = problem.n_source
    has_background = problem.forward.background is not None
    return PosteriorCovariance(
        whitened_covariance=whitened_covariance,
        source_covariance=control_covariance[:source_size, :source_size],
        control=problem.control,
        control_covariance=control_covariance if has_background else None,
    )


def laplace_sample(
    problem: FourDVarProblem,
    whitened_map: jax.Array,
    key: jax.Array,
    n_samples: int,
) -> jax.Array:
    """Draw source-space samples from the Laplace posterior ``N(S*, P_S)``.

    The draws come from argminax's ``Laplace.sample`` on the Gauss–Newton
    Laplace posterior of the whitened control, ``χ = χ* + C⁻ᵀ ξ`` with
    ``Ĥ_χ = C Cᵀ`` and ``ξ ~ N(0, I)``, mapped to the source as ``S = S_b + L χ``; their
    covariance is the ``P_S`` of :func:`posterior_covariance`.

    Args:
        problem: The assembled 4D-Var problem.
        whitened_map: The MAP whitened control ``χ*``, shape ``(n_state,)``.
        key: A ``jax.random`` PRNG key.
        n_samples: Number of posterior draws to return.

    Returns:
        Source-space samples, shape ``(n_samples, n_t)``, or the flux fields
        ``(n_samples, K, ny, nx)`` of a :class:`SpatialControl` problem.
    """
    if not _is_traced(n_samples) and int(n_samples) <= 0:
        raise ValueError("laplace_sample: `n_samples` must be a positive integer.")
    whitened_star = jnp.asarray(whitened_map, dtype=float)
    laplace = whitened_laplace(problem, whitened_star)
    # χ⁽ᵉ⁾ ~ N(χ*, Ĥ_χ⁻¹), then S⁽ᵉ⁾ = S_b + L χ⁽ᵉ⁾
    whitened_draws = laplace.sample(int(n_samples), key=key)
    draws = jax.vmap(problem.source_from_whitened)(whitened_draws)
    source_draws = draws[:, : problem.n_source]
    if problem.control is not None:
        return problem.control.to_field(source_draws)
    return source_draws


__all__ = [
    "BackgroundAnalysis",
    "BackgroundControl",
    "ColumnObservationOperator",
    "EmissionTransport",
    "EulerianForward4DVar",
    "FourDVarProblem",
    "FourDVarResult",
    "PosteriorCovariance",
    "SaveTimes",
    "SpatialControl",
    "TemporalControl",
    "build_forward",
    "build_problem",
    "laplace_sample",
    "posterior_covariance",
    "solve_4dvar",
]
