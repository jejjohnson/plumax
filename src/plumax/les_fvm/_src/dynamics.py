"""The Eulerian dispersion model as a sum of sesmax terms.

The tendency ``∂c/∂t = −∇·(u c) + ∇·(K ∇c) + S`` is one
:class:`sesmax_core.Term` per process, :class:`Advect`, :class:`Diffuse` and
:class:`Emit`, and :func:`dispersion_model` adds the three into a
:class:`sesmax_core.TermModel`. Each term returns its interior tendency with a
zero ghost ring, so terms add and scale freely, and
``sesmax_core.implicit(Diffuse(...))`` hands diffusion to the implicit stage of
an IMEX solver.
"""

from __future__ import annotations

import warnings

import equinox as eqx
import sesmax_core as sx
from gridax import embed, interior
from jax.typing import ArrayLike
from jaxtyping import Array, Float

from plumax.les_fvm.advection import advection_tendency
from plumax.les_fvm.boundary import (
    HorizontalBC,
    VerticalBC,
    apply_boundary_conditions,
    periodic_axes,
)
from plumax.les_fvm.diffusion import EddyDiffusivity, diffusion_tendency
from plumax.les_fvm.grid import PlumeGrid3D
from plumax.les_fvm.source import GaussianSource, SurfaceFluxSource
from plumax.les_fvm.wind import PrescribedWindField


class Advect(sx.Term):
    """Advection by a prescribed wind, ``−∇·(u c)``.

    The ghosts are filled with the cell values advection upwinds: at a Dirichlet
    face the ghost is the prescribed value itself, where :class:`Diffuse` needs
    the reflection about the face. The two fills agree on every other face.

    Attributes:
        plume_grid: The grid the tracer lives on.
        wind_field: The wind, evaluated at the time of each call.
        horizontal_bc: Lateral boundary conditions of the tracer.
        vertical_bc: Bottom and top boundary conditions of the tracer.
        scheme: Horizontal reconstruction scheme, one of the names
            :func:`~plumax.les_fvm.advection.advection_tendency` takes.

    Examples:
        A uniform tracer in a uniform periodic wind does not change:

        >>> import jax.numpy as jnp
        >>> from plumax.les_fvm import (
        ...     build_default_concentration_bc, make_grid, uniform_wind_field
        ... )
        >>> grid = make_grid((0.0, 80.0, 8), (0.0, 80.0, 8), (0.0, 40.0, 4))
        >>> wind = uniform_wind_field(grid, u=2.0, v=1.0)
        >>> conditions = build_default_concentration_bc("periodic", "periodic")
        >>> advect = Advect(grid, wind, *conditions, scheme="upwind1")
        >>> bool(jnp.allclose(advect(0.0, jnp.ones(grid.shape)), 0.0, atol=1e-6))
        True
    """

    plume_grid: PlumeGrid3D
    wind_field: PrescribedWindField
    horizontal_bc: HorizontalBC
    vertical_bc: VerticalBC
    scheme: str = eqx.field(static=True, default="weno5")

    def __call__(
        self,
        t: Float[ArrayLike, ""],
        state: Float[Array, "Nz Ny Nx"],
        args: object = None,
    ) -> Float[Array, "Nz Ny Nx"]:
        """The advective tendency of ``state`` at time ``t``."""
        del args
        concentration = apply_boundary_conditions(
            state,
            horizontal_bc=self.horizontal_bc.advection_variant(),
            vertical_bc=self.vertical_bc.advection_variant(),
            plume_grid=self.plume_grid,
        )
        wind_east, wind_north, wind_up = self.wind_field(t)
        # −∇·(u c)
        tendency = advection_tendency(
            concentration,
            wind_east,
            wind_north,
            wind_up,
            self.plume_grid,
            method=self.scheme,
            horizontal_bc=self.horizontal_bc,
        )
        return _interior_only(tendency, self.plume_grid)


class Diffuse(sx.Term):
    """Eddy diffusion, ``∇·(K ∇c)`` with ``K = diag(K_h, K_h, K_z)``.

    The ghosts are filled so that the centred gradient sees the boundary value
    at the face: at a Dirichlet face the ghost is ``2 · value − interior``. A
    field ``K_h`` wraps on the periodic axes, so the two faces of a seam share
    one diffusivity and their fluxes cancel.

    Attributes:
        plume_grid: The grid the tracer lives on.
        eddy_diffusivity: ``(K_h, K_z)`` [m²/s].
        horizontal_bc: Lateral boundary conditions of the tracer.
        vertical_bc: Bottom and top boundary conditions of the tracer.

    Examples:
        A point of tracer loses mass to its neighbours:

        >>> import jax.numpy as jnp
        >>> from plumax.les_fvm import (
        ...     EddyDiffusivity, build_default_concentration_bc, make_grid
        ... )
        >>> grid = make_grid((0.0, 80.0, 8), (0.0, 80.0, 8), (0.0, 40.0, 4))
        >>> conditions = build_default_concentration_bc()
        >>> diffuse = Diffuse(grid, EddyDiffusivity(1.0, 1.0), *conditions)
        >>> tendency = diffuse(0.0, jnp.zeros(grid.shape).at[2, 4, 4].set(1.0))
        >>> bool(tendency[2, 4, 4] < 0.0), bool(tendency[2, 4, 5] > 0.0)
        (True, True)
    """

    plume_grid: PlumeGrid3D
    eddy_diffusivity: EddyDiffusivity
    horizontal_bc: HorizontalBC
    vertical_bc: VerticalBC

    def __call__(
        self,
        t: Float[ArrayLike, ""],
        state: Float[Array, "Nz Ny Nx"],
        args: object = None,
    ) -> Float[Array, "Nz Ny Nx"]:
        """The diffusive tendency of ``state``; it does not depend on ``t``."""
        del t, args
        concentration = apply_boundary_conditions(
            state,
            horizontal_bc=self.horizontal_bc,
            vertical_bc=self.vertical_bc,
            plume_grid=self.plume_grid,
        )
        # ∇·(K ∇c)
        tendency = diffusion_tendency(
            concentration,
            self.eddy_diffusivity,
            self.plume_grid,
            periodic=periodic_axes(self.horizontal_bc),
        )
        return _interior_only(tendency, self.plume_grid)


class Emit(sx.Term):
    """The tracer source ``S(x, t)``, which does not depend on the state.

    Attributes:
        source: The source; it returns its tendency on the padded grid.

    Examples:
        A surface flux of 2 kg m⁻² s⁻¹ into a layer 4 m thick:

        >>> import jax.numpy as jnp
        >>> from plumax.les_fvm import SurfaceFluxSource
        >>> emit = Emit(SurfaceFluxSource(lambda t: 2.0 * jnp.ones((3, 4)), 4.0, 2))
        >>> float(emit(0.0, jnp.zeros((4, 5, 6)))[1, 1, 1])
        0.5
    """

    source: GaussianSource | SurfaceFluxSource

    def __call__(
        self,
        t: Float[ArrayLike, ""],
        state: Float[Array, "Nz Ny Nx"],
        args: object = None,
    ) -> Float[Array, "Nz Ny Nx"]:
        """The source tendency at time ``t``."""
        del state, args
        return self.source(t)


def dispersion_model(
    plume_grid: PlumeGrid3D,
    wind_field: PrescribedWindField,
    eddy_diffusivity: EddyDiffusivity,
    source: GaussianSource | SurfaceFluxSource,
    horizontal_bc: HorizontalBC,
    vertical_bc: VerticalBC,
    advection_scheme: str = "weno5",
) -> sx.TermModel:
    """The transport model ``∂c/∂t = −∇·(u c) + ∇·(K ∇c) + S``.

    The state is the concentration on the padded grid, ``(Nz, Ny, Nx)``. Its
    ghost ring is never integrated: every term fills its own ghosts from the
    boundary conditions.

    Args:
        plume_grid: The grid.
        wind_field: The prescribed wind.
        eddy_diffusivity: ``(K_h, K_z)`` [m²/s].
        source: The tracer source.
        horizontal_bc: Lateral boundary conditions.
        vertical_bc: Bottom and top boundary conditions.
        advection_scheme: Horizontal reconstruction scheme of :class:`Advect`.

    Returns:
        A model with ``vector_field(t, c)``, ``integrate`` and ``build_terms``.

    Examples:
        The mass in the domain grows at the emission rate, 0.5 kg/s:

        >>> import jax.numpy as jnp
        >>> from plumax.les_fvm import (
        ...     EddyDiffusivity,
        ...     build_default_concentration_bc,
        ...     make_gaussian_source,
        ...     make_grid,
        ...     uniform_wind_field,
        ... )
        >>> grid = make_grid((0.0, 80.0, 8), (0.0, 80.0, 8), (0.0, 40.0, 4))
        >>> model = dispersion_model(
        ...     grid,
        ...     uniform_wind_field(grid, u=2.0, v=0.0),
        ...     EddyDiffusivity(1.0, 1.0),
        ...     make_gaussian_source(grid, 0.5, (40.0, 40.0, 20.0)),
        ...     *build_default_concentration_bc(),
        ... )
        >>> tendency = model.vector_field(0.0, jnp.zeros(grid.shape))
        >>> round(float(tendency.sum()) * grid.dx * grid.dy * grid.dz, 4)
        0.5
    """
    # ∂c/∂t = −∇·(u c) + ∇·(K ∇c) + S
    return sx.TermModel(
        terms=Advect(
            plume_grid, wind_field, horizontal_bc, vertical_bc, advection_scheme
        )
        + Diffuse(plume_grid, eddy_diffusivity, horizontal_bc, vertical_bc)
        + Emit(source)
    )


class EulerianDispersionRHS(eqx.Module):
    """The tendency of :func:`dispersion_model` as a callable, deprecated.

    Use :func:`dispersion_model`, whose ``vector_field`` has this signature.

    Attributes:
        plume_grid: The grid.
        wind_field: The prescribed wind.
        eddy_diffusivity: ``(K_h, K_z)`` [m²/s].
        source: The tracer source.
        horizontal_bc: Lateral boundary conditions.
        vertical_bc: Bottom and top boundary conditions.
        advection_scheme: Horizontal reconstruction scheme.
    """

    plume_grid: PlumeGrid3D
    wind_field: PrescribedWindField
    eddy_diffusivity: EddyDiffusivity
    source: GaussianSource | SurfaceFluxSource
    horizontal_bc: HorizontalBC
    vertical_bc: VerticalBC
    advection_scheme: str = eqx.field(static=True, default="weno5")

    def __check_init__(self) -> None:
        warnings.warn(
            "plumax.les_fvm.EulerianDispersionRHS is deprecated and will be removed "
            "in a later release; use plumax.les_fvm.dispersion_model(...), whose "
            "vector_field(t, c) is this call.",
            DeprecationWarning,
            stacklevel=3,
        )

    def __call__(
        self,
        t: Float[ArrayLike, ""],
        concentration: Float[Array, "Nz Ny Nx"],
        args: object = None,
    ) -> Float[Array, "Nz Ny Nx"]:
        """Return ``dc/dt`` at time ``t`` for tracer field ``concentration``."""
        model = dispersion_model(
            self.plume_grid,
            self.wind_field,
            self.eddy_diffusivity,
            self.source,
            self.horizontal_bc,
            self.vertical_bc,
            self.advection_scheme,
        )
        return model.vector_field(t, concentration, args)


def _interior_only(
    tendency: Float[Array, "Nz Ny Nx"], plume_grid: PlumeGrid3D
) -> Float[Array, "Nz Ny Nx"]:
    """``tendency`` with a zero ghost ring, so the ghosts are never integrated."""
    return embed(interior(tendency, plume_grid.grid), plume_grid.grid)
