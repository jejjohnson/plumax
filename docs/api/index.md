# API Reference

Each forward model is its own sub-package, importable directly:

```python
from plumax.gauss_plume import simulate_plume
from plumax.les_fvm import simulate_eulerian_dispersion
```

The pages follow the modelling tiers of the
[roadmap](https://jejjohnson.github.io/plumax/roadmap/). NumPyro inference
submodules are imported lazily, so importing a forward model never pulls in
NumPyro. Radiative transfer, the matched filter and the 3D-Var retrieval are in [radtrax](https://github.com/jejjohnson/radtrax).

## Modules

| Tier | Module | Contents |
|---|---|---|
| 0 | [Meteorology](met.md) | `MetField`, `load_wrf`, `load_era5`, `LocalFrame`, `TimeAxis`, `surface_layer_from_met`, `to_prescribed_wind` |
| 0 | [Observations](obs.md) | `load_tropomi_l2`, `load_emit_l2b`, `load_ghgsat_l2`, `ColumnObservation` |
| 0 | [Priors](priors.md) | `load_inventory`, `per_tile_background` |
| I | [Gaussian plume](gauss_plume.md) | steady-state plume + emission-rate inference |
| I | [Plume rise](gauss_plume_plume_rise.md) | `BriggsPlumeRise`, `briggs_plume_rise`, `effective_height`: Briggs rise of buoyant and momentum sources |
| I | [Column observation](gauss_plume_observation.md) | `ColumnObservation`, the column + averaging-kernel observation shared by every tier |
| I | [Likelihoods](gauss_plume_likelihoods.md) | `GaussianNoise`, `StudentTNoise`, `HeteroscedasticNoise`: the observation noise of the Tier I inference |
| I | [Multi-source](gauss_plume_multi_source.md) | `MaskedSources`, `MultiSourcePosterior`: masked-K source slots and their posterior (`infer_multi_source`) |
| I | [Gaussian puff](gauss_puff.md) | time-resolved puffs, OU turbulence |
| II | [Lagrangian](lagrangian.md) | particle dispersion |
| II | [Gridded wind](lagrangian_wind_interp.md) | `gridded_wind_from_met`, `gridded_wind_from_prescribed`, `wind_from_speed_direction`: the winds that carry the particles |
| II | [Met ensemble](lagrangian_met_ensemble.md) | `ensemble_footprints`, `ensemble_inversion`, `transport_covariance`: footprints per met member and the inversion over them |
| III | [Eulerian FV](les_fvm.md) | advection-diffusion on a C-grid |
| IV | [Coupled](coupled.md) | multi-instrument source inversion |
| V | [Population](population.md) | source populations and forecasting |
| - | [Plume vetting](vetting.md) | `vet_candidate`, `select_seeds`, `background_pool`, `null_masks`, `null_pvalue` on radtrax's absorption-shape test |
| - | [Plume operators (geo)](geo.md) | `PlumeMask`, `PlumeFootprint`, `IMEEstimate`, `CrossSectionalFlux`, `ColumnToMass` and five more, and `PlumeVetting`, on GeoArrays, behind `[geo]` |
| - | [Pipelines](pipelines.md) | `EmitPlumes`: the EMIT methane chain v1, from a gridded radiance scene to the plumes kept, a look per watch area and the chain's hashes, behind `[geo]` |
| - | [Operators](operators.md) · [Adapters](adapters.md) | `pipekit` integration |

## Package overview

::: plumax
    options:
      members: false
      show_root_heading: false
      show_source: false
