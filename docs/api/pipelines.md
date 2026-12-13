# Pipelines

Packaged chains of operators, behind the `[geo]` extra (`pip install 'plumax[geo]'`). A pipeline adds no numerics: it fixes the order of operators that already exist, holds their settings κ, and hashes the computation, so a monitoring flow runs the same chain wherever it runs and records what identifies it.

::: plumax.pipelines
    options:
      members: false

## `emit_plumes`: the EMIT methane chain v1

`EmitPlumes` runs one gridded radiance scene through radtrax's unit absorption target and matched filter on ln L, a threshold at τ σ̂ and its components, [plume vetting](vetting.md), the column-to-mass conversion, the [effective wind speed](geo.md) and the IME flux, and returns the plumes it keeps (GeoJSON outlines and origins in lon and lat, with their marks), a look at every watch area, the evidence arrays, and the recipe: h_chain = SHA-256(h_pre ‖ h_model ‖ h_post ‖ h(κ)). The hashes do not depend on the scene, so every scene a chain runs on shares one recipe.

What v1 leaves out, and where it is tracked (jejjohnson/plumax#503): a quality mask for the L1B swath, the swath-to-grid step before the chain, the detection limit of each look, per-area overrides of κ, and the learned detector of jejjohnson/plumax#143, whose registry hash will become `h_model`.

::: plumax.pipelines.emit_plumes
    options:
      show_root_heading: false
      heading_level: 3
      members:
        - EmitPlumes
        - EmitPlumesResult
        - ChainHashes
