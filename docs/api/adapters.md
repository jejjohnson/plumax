# Adapters

Classes that structurally satisfy the `pipekit_cycle` `ObservationOperator` protocol. `plumax` does not import `pipekit_cycle` at runtime. The `ForwardModel` of the Eulerian transport is `plumax.les_fvm.dispersion_model(...).as_forward_model(dt=dt, dt0=dt, solver=diffrax.Euler())`, as the module docstring below shows.

::: plumax.adapters
