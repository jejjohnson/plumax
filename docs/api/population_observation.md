# Overpass records

The observation model of an on–off source seen at satellite overpasses: `OverpassObservation` turns each overpass's validity, detection, reported rate and scene covariates into the observation terms p(observation | hidden state) that pyrox-xtreme's `OnOffRateSource.log_prob` takes, and `record_obs_probs` does it for a record from several sensors. `log_prob_given_discovery` and `log_prob_given_detected` condition a record's likelihood on how the source was selected: its discovery detection, or at least one detection. `fit_persistence` fits π_on = a / (a + b) of each record by NUTS on the likelihood conditioned on its discovery, with the priors of `PersistencePrior`. The theory is on the [overpass records page](../../overpass-records/). The latent model needs the `population` extra. **Tier V.**

## `observation`: the observation term

::: plumax.population.observation
    options:
      show_root_heading: false
      heading_level: 3

## `selection`: selection-corrected likelihoods

::: plumax.population.selection
    options:
      show_root_heading: false
      heading_level: 3

## `persistence_fit`: π_on from the records

::: plumax.population.persistence_fit
    options:
      show_root_heading: false
      heading_level: 3
