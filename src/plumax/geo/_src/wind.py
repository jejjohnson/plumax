"""The effective wind speed U_eff that the IME method needs, from the 10 m wind."""

from __future__ import annotations

from typing import ClassVar, Literal

import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float
from pipekit_ops import Operator

from plumax._src.errors import ParameterError


__all__ = ["EffectiveWindSpeed"]


class EffectiveWindSpeed(Operator):
    r"""Effective wind speed U_eff from the 10 m wind, with its calibration as configuration.

    With U₁₀ = √(u² + v²) the 10 m wind speed (m/s), the calibration is one of

    .. math::

        U_\mathrm{eff} = c_1 \ln U_{10} + c_0 \quad (\text{log form}), \qquad
        U_\mathrm{eff} = c_1 U_{10} + c_0 \quad (\text{linear form}),

    with (c₁, c₀) fitted per instrument and pixel size against LES plumes.
    The coefficients and their ``source`` are constructor arguments, so they
    are part of the configuration and of the pipeline hash: a new calibration
    changes the hash, and each estimate can name the calibration it used.

    Two guards keep the output finite and physical:

    - U₁₀ is clipped below at ``min_wind_m_s`` before the log form's logarithm
      (and in the linear form, for the same reported U₁₀).
    - U_eff is clipped below at 0. With the log form, c₁ ln(0.5) + c₀ is
      negative at the 0.5 m/s floor whenever c₀ < 0.69 c₁, so the second clip
      is not redundant.

    ``clipped`` is true wherever either clip acted, so a calm-wind plume is
    visible in the record.

    Args:
        form: ``"log"`` or ``"linear"``.
        slope: c₁ (m/s for the log form, dimensionless for the linear form).
        intercept: c₀ (m/s).
        source: Citation of the calibration, kept in the configuration.
        min_wind_m_s: Floor on U₁₀ (m/s); the default 0.5 is an estimate, not
            a published value.

    Examples:
        >>> op = EffectiveWindSpeed(
        ...     form="linear", slope=0.5, intercept=0.2, source="example"
        ... )
        >>> float(op(3.0, 4.0)["u_eff_m_s"])
        2.7
    """

    backends: ClassVar[tuple[str, ...] | None] = None

    def __init__(
        self,
        *,
        form: Literal["log", "linear"],
        slope: float,
        intercept: float,
        source: str,
        min_wind_m_s: float = 0.5,
    ) -> None:
        if not min_wind_m_s > 0.0:
            raise ParameterError(f"min_wind_m_s must be positive, got {min_wind_m_s}")
        self.form = form
        self.slope = slope
        self.intercept = intercept
        self.source = source
        self.min_wind_m_s = min_wind_m_s

    @classmethod
    def varon2018_ghgsat(cls, *, slope: float) -> EffectiveWindSpeed:
        r"""The log calibration of Varon et al. (2018), Eq. (12), for 50 m pixels.

        Varon, D. J., Jacob, D. J., McKeever, J., Jervis, D., Durak, B. O. A.,
        Xia, Y., and Huang, Y. (2018), Quantifying methane point sources from
        fine-scale satellite observations of atmospheric methane plumes,
        Atmospheric Measurement Techniques 11, 5673-5686,
        doi:10.5194/amt-11-5673-2018. Eq. (12) reads
        "U_eff = α₁ log U₁₀ + α₂", fitted to a 50 x 50 m² LES ensemble, "where
        α₁ = 0.9-1.1, α₂ = 0.6 m s⁻¹, and the range on the first coefficient is
        for the 1 %-5 % range of instrument precision".

        The paper prints α₁ as a range, not a number, so the caller chooses it
        (``slope``, checked to lie in [0.9, 1.1]); α₂ = 0.6 m/s is as printed.
        The paper writes "log" without a base; this preset reads it as the
        natural logarithm, which the paper does not state. The fit is to
        GHGSat-like synthetic observations, not a GHGSat-D-specific fit.

        Args:
            slope: α₁ in [0.9, 1.1] (m/s).
        """
        if not 0.9 <= slope <= 1.1:
            raise ParameterError(
                f"Varon et al. (2018) print alpha_1 = 0.9-1.1, got {slope}"
            )
        return cls(
            form="log",
            slope=slope,
            intercept=0.6,
            source=(
                "Varon et al. (2018), AMT 11, 5673-5686, "
                "doi:10.5194/amt-11-5673-2018, Eq. (12)"
            ),
        )

    def _apply(
        self, u_m_s: Float[ArrayLike, "*n"], v_m_s: Float[ArrayLike, "*n"]
    ) -> dict[str, Array]:
        """Return ``{"u10_m_s", "u_eff_m_s", "clipped"}`` for the wind (u, v)."""
        u = jnp.asarray(u_m_s)
        v = jnp.asarray(v_m_s)
        # U₁₀ = √(u² + v²)
        u10 = jnp.hypot(u, v)
        # U₁₀ floored at the minimum wind
        floored = jnp.maximum(u10, self.min_wind_m_s)
        # U_eff = c₁ ln U₁₀ + c₀, or c₁ U₁₀ + c₀
        x = jnp.log(floored) if self.form == "log" else floored
        raw = self.slope * x + self.intercept
        # U_eff ≥ 0
        u_eff = jnp.maximum(raw, 0.0)
        clipped = (u10 < self.min_wind_m_s) | (raw < 0.0)
        return {"u10_m_s": u10, "u_eff_m_s": u_eff, "clipped": clipped}
