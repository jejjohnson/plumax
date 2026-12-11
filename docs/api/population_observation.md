# Overpass records

The observation model of an on–off source seen at satellite overpasses: `OverpassObservation` turns each overpass's validity, detection, reported rate and scene covariates into the observation terms p(observation | hidden state) that pyrox-xtreme's `OnOffRateSource.log_prob` takes, and `record_obs_probs` does it for a record from several sensors. The theory is on the [overpass records page](../../overpass-records/). The latent model needs the `population` extra. **Tier V.**

## `observation`: the observation term

::: plumax.population.observation
    options:
      show_root_heading: false
      heading_level: 3
