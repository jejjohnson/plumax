"""Monin–Obukhov surface-layer similarity in JAX: stability functions, u*, L, w*.

Tier I's Monin–Obukhov dispersion, Tier II's Hanna turbulence and Tier III's
eddy diffusivity all need the friction velocity ``u*``, the Obukhov length
``L`` and the convective velocity ``w*``. The similarity functions and the
coupled ``u*``–``L`` solve are :mod:`geophysix.surface_layer`'s; this module reads
the lowest level of a :class:`~plumax.met.field.MetField` for them.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import equinox as eqx
import jax.numpy as jnp
from geophysix.surface_layer import (
    convective_velocity,
    friction_velocity as friction_velocity,
    heat_correction,
    heat_gradient,
    momentum_correction,
    momentum_gradient,
    surface_layer_scales,
)
from geophysix.thermo import dry_air_density
from gridax import avg_x_bwd_2d, avg_y_bwd_2d
from jaxtyping import Array, Float
from pipekit_array.arrays import check_positive, safe_sqrt

from plumax._src.constants import (
    CP_DRY as CP_DRY,
    GRAVITY as GRAVITY,
    KARMAN as KARMAN,
    P_REFERENCE as P_REFERENCE,
    R_DRY as R_DRY,
)
from plumax._src.errors import ParameterError, PlumaxError
from plumax.met.field import MetField


#: Floor on ``u*`` [m s⁻¹] that geophysix applies where it divides ``1/L``, so calm
#: columns stay finite.
U_STAR_FLOOR = 1.0e-3


def phi_m(zeta: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
    """Dimensionless wind shear φ_m(ζ) = (κ z / u*) ∂U/∂z.

    φ_m = (1 − 16ζ)^{−1/4} for ζ < 0,  1 + 5ζ for ζ ≥ 0  (Businger–Dyer), from
    :func:`geophysix.surface_layer.momentum_gradient`.

    Args:
        zeta: Stability parameter ζ = z / L.

    Returns:
        φ_m at each ζ.
    """
    return momentum_gradient(zeta)


def phi_h(zeta: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
    """Dimensionless temperature gradient φ_h(ζ).

    φ_h = (1 − 16ζ)^{−1/2} for ζ < 0,  1 + 5ζ for ζ ≥ 0  (Businger–Dyer), from
    :func:`geophysix.surface_layer.heat_gradient`.

    Args:
        zeta: Stability parameter ζ = z / L.

    Returns:
        φ_h at each ζ.
    """
    return heat_gradient(zeta)


def psi_m(zeta: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
    """Integrated momentum stability correction ψ_m(ζ), zero at neutral.

    φ_m = 1 − ζ dψ_m/dζ, and ψ_m = −5ζ for ζ ≥ 0, from
    :func:`geophysix.surface_layer.momentum_correction`.

    Args:
        zeta: Stability parameter ζ = z / L.

    Returns:
        ψ_m at each ζ.
    """
    return momentum_correction(zeta)


def psi_h(zeta: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
    """Integrated heat stability correction ψ_h(ζ), zero at neutral.

    ψ_h = 2 ln((1 + (1 − 16ζ)^{1/2})/2) for ζ < 0,  −5ζ for ζ ≥ 0, from
    :func:`geophysix.surface_layer.heat_correction`.

    Args:
        zeta: Stability parameter ζ = z / L.

    Returns:
        ψ_h at each ζ.
    """
    return heat_correction(zeta)


class SurfaceLayer(eqx.Module):
    """Surface-layer scales on the analysis grid's horizontal T-points.

    Attributes:
        u_star: Friction velocity u* [m s⁻¹].
        inverse_obukhov_length: 1/L [m⁻¹]; zero is neutral, negative unstable.
            Stored as 1/L because it is finite at neutral.
        w_star: Convective velocity w* [m s⁻¹]; zero unless H > 0.
    """

    u_star: Float[Array, "time y x"]
    inverse_obukhov_length: Float[Array, "time y x"]
    w_star: Float[Array, "time y x"]

    @property
    def obukhov_length(self) -> Float[Array, "time y x"]:
        """L [m]; ±inf at neutral."""
        # L = 1 / (1/L)
        return 1.0 / self.inverse_obukhov_length


class MoninObukhov(eqx.Module):
    """Diagnose u*, 1/L and w* from a MetField's lowest level (dry air).

    u* = κ U / (ln(z/z₀) − ψ_m(z/L) + ψ_m(z₀/L)),
    1/L = −κ g H / (ρ c_p T u*³),
    w* = (g H h / (ρ c_p T))^{1/3}  for H > 0, else 0.

    The usual forms carry g w'θ'/θ. H/(ρ c_p) is the actual-temperature flux
    w'T' and w'θ' = (θ/T) w'T', so the potential-temperature factor cancels
    and T remains.

    Algorithm:
        1. Take the lowest T-level (height z = Δz/2 above the grid's surface):
           wind speed from the neighbouring U- and V-points, T, p and ρ.
        2. Solve u* and 1/L together from neutral air, ``n_iterations`` times, by
           :func:`geophysix.surface_layer.surface_layer_scales`.
        3. Evaluate w* where H > 0.

    Calm and neutral gives u* = 0, 1/L = 0, w* = 0. In light wind the two equations
    have no solution past a downward heat flux of a few W m⁻²; there the result is
    the state at that limit, u* = κU / (1.5 ln(z/z₀)) and
    1/L = ln(z/z₀) / (10 (z − z₀)).

    Attributes:
        n_iterations: Fixed-point iterations of the u*–L system (≥ 1).

    Call arguments: the ``MetField``; ``z0``, the roughness length z₀ [m]; and
    ``sensible_heat_flux``, H [W m⁻²] positive upward. ``z0`` and H are scalars
    or broadcast against ``(time, y, x)``.

    Raises:
        PlumaxError: If ``n_iterations`` is below 1, or (under ``jit`` too) if
            ``z0`` is not positive.

    Examples:
        Neutral air over 5 m s⁻¹ wind: the log law, and 1/L = 0:

        >>> import jax.numpy as jnp
        >>> from plumax.les_fvm.grid import make_grid
        >>> from plumax.met.field import MetField
        >>> grid = make_grid(
        ...     (0.0, 400.0, 4), (0.0, 400.0, 4), (0.0, 200.0, 4), dtype=jnp.float64
        ... )
        >>> shape = (1, 4, 4, 4)
        >>> field = MetField(
        ...     plume_grid=grid, times=jnp.zeros(1), u=jnp.full(shape, 5.0),
        ...     v=jnp.zeros(shape), w=jnp.zeros(shape),
        ...     temperature=jnp.full(shape, 300.0), pressure=jnp.full(shape, 1.0e5),
        ...     pbl_height=jnp.full((1, 4, 4), 800.0),
        ... )
        >>> layer = MoninObukhov()(field, z0=0.1, sensible_heat_flux=0.0)
        >>> layer.u_star.shape
        (1, 4, 4)
        >>> bool(jnp.allclose(layer.u_star, 0.4 * 5.0 / jnp.log(25.0 / 0.1)))
        True

        Daytime heating makes the column unstable and convective:

        >>> sunny = MoninObukhov()(field, z0=0.1, sensible_heat_flux=200.0)
        >>> bool((sunny.inverse_obukhov_length < 0).all() & (sunny.w_star > 0).all())
        True

        The configuration round-trips:

        >>> MoninObukhov.from_config(MoninObukhov(n_iterations=8).get_config())
        MoninObukhov(n_iterations=8)

    References:
        Monin & Obukhov (1954); Businger et al. (1971), JAS 28, 181–189.
    """

    n_iterations: int = eqx.field(static=True, default=20)

    def __check_init__(self) -> None:
        if self.n_iterations < 1:
            raise PlumaxError(f"n_iterations must be ≥ 1, got {self.n_iterations}")

    def __call__(
        self,
        field: MetField,
        *,
        z0: float | Float[Array, "*#columns"],
        sensible_heat_flux: float | Float[Array, "*#columns"],
    ) -> SurfaceLayer:
        z0 = jnp.asarray(z0, dtype=field.u.dtype)
        z0 = check_positive(z0, "z0", error=ParameterError)

        # --- lowest level ---
        # z = Δz / 2 above the grid's surface
        reference_height = 0.5 * field.plume_grid.dz
        u_lowest = field.u[:, 0]
        v_lowest = field.v[:, 0]
        # U-points sit at x + Δx/2 and V-points at y + Δy/2. The ghost ring
        # repeats the edge, so the first column and row keep their own value
        ring = ((0, 0), (1, 1), (1, 1))
        # u_T = (u_{i−1/2} + u_{i+1/2}) / 2
        u_centre = avg_x_bwd_2d(jnp.pad(u_lowest, ring, mode="edge"))
        # v_T = (v_{j−1/2} + v_{j+1/2}) / 2
        v_centre = avg_y_bwd_2d(jnp.pad(v_lowest, ring, mode="edge"))
        # U² = u_T² + v_T²
        speed_squared = u_centre**2 + v_centre**2
        # U = √(U²), with ∂U/∂u_T = ∂U/∂v_T = 0 at calm
        wind_speed = safe_sqrt(speed_squared, jnp)
        temperature = field.temperature[:, 0]
        pressure = field.pressure[:, 0]
        # ρ = p / (R_d T)
        density = dry_air_density(pressure, temperature)
        heat_flux = jnp.broadcast_to(
            jnp.asarray(sensible_heat_flux, dtype=wind_speed.dtype), wind_speed.shape
        )

        # --- scales ---
        # u* and 1/L together; past the stable limit, the state at the limit
        u_star, inverse_length = surface_layer_scales(
            wind_speed,
            reference_height,
            z0,
            heat_flux,
            temperature,
            density,
            stable_limit="cap",
            n_iterations=self.n_iterations,
        )
        # w* = (g H h / (ρ c_p T))^{1/3} for H > 0
        w_star = convective_velocity(heat_flux, field.pbl_height, temperature, density)
        return SurfaceLayer(
            u_star=u_star, inverse_obukhov_length=inverse_length, w_star=w_star
        )

    def with_n_iterations(self, n_iterations: int) -> MoninObukhov:
        """A copy with another iteration count (re-runs the field check)."""
        return dataclasses.replace(self, n_iterations=n_iterations)

    def get_config(self) -> dict[str, Any]:
        """The hyperparameters, for ``from_config``."""
        return {"n_iterations": self.n_iterations}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> MoninObukhov:
        """The diagnosis described by ``get_config``'s output."""
        return cls(**config)
