"""Gridded meteorology container on the ``les_fvm`` analysis grid.

A :class:`MetField` holds the forcing the transport tiers consume — wind,
temperature, pressure, PBL height — already regridded onto a
:class:`~plumax.les_fvm.grid.PlumeGrid3D` and already on the ``les_fvm``
C-grid stagger (``u`` at U-points, ``v`` at V-points, ``w`` and scalars at
T-points; see ``les_fvm/grid.py``).  Every array carries a leading time
axis; ``times`` is seconds since ``t0``.

The container is an :class:`equinox.Module`, so it is a pytree: a met
ensemble is a stack of ``MetField``s under ``jax.vmap`` and needs no
special axis here.
"""

from __future__ import annotations

import einx
import equinox as eqx
import jax.numpy as jnp
from functax.geometry import Axis, Points
from functax.interp import Linear, Policies
from jax.typing import ArrayLike
from jaxtyping import Array, Float

from plumax.les_fvm.grid import PlumeGrid3D
from plumax.les_fvm.wind import PrescribedWindField


class MetField(eqx.Module):
    """Meteorological forcing on an analysis grid with a time axis.

    Attributes:
        plume_grid: Analysis grid every field lives on.
        times: Seconds since ``t0``, strictly increasing, shape ``(n_time,)``.
        u: Eastward wind [m/s] at U-points (T-point ``x + dx/2``),
            interior shape ``(n_time, nz, ny, nx)``.
        v: Northward wind [m/s] at V-points (T-point ``y + dy/2``).
        w: Vertical wind [m/s] at T-points.
        temperature: Air temperature [K] at T-points.
        pressure: Air pressure [Pa] at T-points.
        pbl_height: Boundary-layer height above ground [m] at horizontal
            T-points, shape ``(n_time, ny, nx)``.
        t0: ISO-8601 timestamp that ``times`` counts from (informational;
            static, so it never enters a trace).
    """

    plume_grid: PlumeGrid3D
    times: Float[Array, " n_time"]
    u: Float[Array, "n_time nz ny nx"]
    v: Float[Array, "n_time nz ny nx"]
    w: Float[Array, "n_time nz ny nx"]
    temperature: Float[Array, "n_time nz ny nx"]
    pressure: Float[Array, "n_time nz ny nx"]
    pbl_height: Float[Array, "n_time ny nx"]
    t0: str = eqx.field(static=True, default="")

    @property
    def n_time(self) -> int:
        """Number of met times."""
        return int(self.times.shape[0])

    def wind_at(
        self, t: Float[ArrayLike, ""]
    ) -> tuple[
        Float[Array, "nz ny nx"],
        Float[Array, "nz ny nx"],
        Float[Array, "nz ny nx"],
    ]:
        """Interior ``(u, v, w)`` at time ``t``, piecewise-linear in time.

        Met is typically hourly while the transport step is seconds, so the
        wind is interpolated linearly between the two bracketing met times
        (policy (b) of the Tier 0 design page).  Outside ``[times[0],
        times[-1]]`` the nearest end value is held constant.
        """
        return (
            interpolate_in_time(self.times, self.u, t),
            interpolate_in_time(self.times, self.v, t),
            interpolate_in_time(self.times, self.w, t),
        )


def interpolate_in_time(
    times: Float[Array, " n_time"],
    values: Float[Array, "n_time ..."],
    t: Float[ArrayLike, ""],
) -> Float[Array, " ..."]:
    """Linear interpolation of a time-stacked array at scalar time ``t``.

    f(t) = (1 − λ) v_k + λ v_{k+1},  λ = (t − t_k) / (t_{k+1} − t_k),

    the two taps of a functax ``Linear`` plan on the time axis under
    ``Policies(outside="clamp")``, so the result holds the end value beyond
    either end. The taps are read on the leading time axis, so the stack is
    never moved. Pure JAX; safe under ``jit`` (the branch on ``n_time`` is on a
    static shape).

    The gradient in ``t`` is the slope of the segment, and one-sided at
    ``times[0]`` and ``times[-1]`` (the end segment's slope or zero), as for
    ``jnp.interp``.

    Args:
        times: Strictly increasing sample times, shape ``(n_time,)``.
        values: Samples with leading axis ``n_time``.
        t: Query time (same units as ``times``).

    Returns:
        ``values`` interpolated at ``t``; shape ``values.shape[1:]``.

    Examples:
        Halfway between two samples, and past the last one:

        >>> times = jnp.array([0.0, 10.0])
        >>> values = jnp.array([[1.0, 2.0], [3.0, 6.0]])
        >>> interpolate_in_time(times, values, 5.0).tolist()
        [2.0, 4.0]
        >>> interpolate_in_time(times, values, 99.0).tolist()
        [3.0, 6.0]
    """
    if int(times.shape[0]) == 1:
        return values[0]
    time = jnp.asarray(t, dtype=times.dtype)
    # H: the row of the Linear plan at t, end values held
    plan = Linear().plan(
        Axis(times),
        Points(einx.id("-> target coordinate", time, target=1, coordinate=1)),
        policies=Policies(outside="clamp"),
    )
    (lower, upper), (weight_lower, weight_upper) = (
        plan.read.indices[0],
        plan.read.weights[0],
    )
    # (1 − λ) v_k + λ v_{k+1}
    return weight_lower * values[lower] + weight_upper * values[upper]


def to_prescribed_wind(field: MetField) -> PrescribedWindField:
    """Expose a :class:`MetField` as the wind object the Eulerian solver takes.

    The returned :class:`~plumax.les_fvm.wind.PrescribedWindField` samples
    :meth:`MetField.wind_at` — so ``simulate_eulerian_dispersion(
    wind_field=to_prescribed_wind(field), ...)`` runs the FV transport on
    loaded meteorology with no other change.  The caller's ``domain_*``
    triples must describe the same grid ``field.plume_grid`` was built on.
    """

    def interior_fn(t):
        return field.wind_at(t)

    return PrescribedWindField(plume_grid=field.plume_grid, interior_fn=interior_fn)
