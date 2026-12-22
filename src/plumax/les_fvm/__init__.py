"""Eulerian 3-D advection-diffusion of a methane tracer (Level-2 fidelity).

This sub-package implements a finite-volume solver for the passive-tracer
transport equation

    ∂C/∂t + ∇·(u C) = ∇·(K ∇C) + S(x, t)

on an Arakawa C-grid (via gridax), with a *prescribed* wind field
``u = (u, v, w)`` and K-theory (possibly anisotropic) eddy diffusivity
``K = diag(K_h, K_h, K_z)``.  No turbulence is resolved — this model sits
between the analytic Gaussian puff (L1) and a full resolved-flow LES (L3).

Submodules
----------
- ``grid``          : CartesianCGrid3D wrapper + coordinate helpers.
- ``wind``          : prescribed 3-D wind fields (uniform, sheared, time-varying).
- ``source``        : Gaussian point-source and per-cell surface-flux terms.
- ``advection``     : horizontal WENO advection + vertical upwind (gridax).
- ``diffusion``     : K-theory eddy diffusivity + anisotropic Laplacian.
- ``boundary``      : BC application for 3-D fields (horizontal + vertical).
- ``dynamics``      : the transport model, a ``sesmax_core.TermModel``, and its terms.
- ``simulate``      : high-level xarray-returning runner.
"""

from __future__ import annotations

from plumax.les_fvm import (
    advection,
    boundary,
    diffusion,
    dynamics,
    fourdvar,
    grid,
    simulate,
    source,
    wind,
)
from plumax.les_fvm.advection import advection_tendency
from plumax.les_fvm.boundary import (
    HorizontalBC,
    VerticalBC,
    apply_boundary_conditions,
    build_default_concentration_bc,
)
from plumax.les_fvm.diffusion import (
    EddyDiffusivity,
    diffusion_tendency,
    mo_eddy_diffusivity,
    pg_eddy_diffusivity,
    smagorinsky_k_h,
)
from plumax.les_fvm.dynamics import (
    Advect,
    Diffuse,
    Emit,
    EulerianDispersionRHS,
    dispersion_model,
)
from plumax.les_fvm.fourdvar import (
    BackgroundAnalysis,
    BackgroundControl,
    ColumnObservationOperator,
    EulerianForward4DVar,
    FourDVarProblem,
    FourDVarResult,
    PosteriorCovariance,
    SpatialControl,
    TemporalControl,
    build_forward,
    build_problem,
    laplace_sample,
    posterior_covariance,
    solve_4dvar,
)
from plumax.les_fvm.grid import (
    PlumeGrid3D,
    make_grid,
)
from plumax.les_fvm.simulate import (
    simulate_eulerian_dispersion,
    stable_step_bound,
)
from plumax.les_fvm.source import (
    GaussianSource,
    SurfaceFluxSource,
    make_gaussian_source,
)
from plumax.les_fvm.wind import (
    PrescribedWindField,
    uniform_wind_field,
    wind_field_from_callable,
    wind_field_from_schedule,
)


__all__ = [
    "Advect",
    "BackgroundAnalysis",
    "BackgroundControl",
    "ColumnObservationOperator",
    "Diffuse",
    "EddyDiffusivity",
    "Emit",
    "EulerianDispersionRHS",
    "EulerianForward4DVar",
    "FourDVarProblem",
    "FourDVarResult",
    "GaussianSource",
    "HorizontalBC",
    "PlumeGrid3D",
    "PosteriorCovariance",
    "PrescribedWindField",
    "SpatialControl",
    "SurfaceFluxSource",
    "TemporalControl",
    "VerticalBC",
    "advection",
    "advection_tendency",
    "apply_boundary_conditions",
    "boundary",
    "build_default_concentration_bc",
    "build_forward",
    "build_problem",
    "diffusion",
    "diffusion_tendency",
    "dispersion_model",
    "dynamics",
    "fourdvar",
    "grid",
    "laplace_sample",
    "make_gaussian_source",
    "make_grid",
    "mo_eddy_diffusivity",
    "pg_eddy_diffusivity",
    "posterior_covariance",
    "simulate",
    "simulate_eulerian_dispersion",
    "smagorinsky_k_h",
    "solve_4dvar",
    "source",
    "stable_step_bound",
    "uniform_wind_field",
    "wind",
    "wind_field_from_callable",
    "wind_field_from_schedule",
]
