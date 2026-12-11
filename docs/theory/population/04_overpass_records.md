---
title: "Overpass records: an on–off source seen at satellite overpasses"
---

# Overpass records

A monitoring pipeline that follows one known source keeps a row per overpass: its time, whether the scene was valid, whether a confirmed plume was detected, the reported rate when it was, and the scene conditions. This page is the panel counterpart of the event scheme of the [TMTPP pages](01_mttpp_theory.md): the source has a hidden state that each overpass takes a snapshot of, and two overpasses inside one emission episode see the same state.

The latent model is pyrox-xtreme's `OnOffRateSource`. The source switches on at rate $a$ per day into level $s$ with probability $w_s$, holds the rate $Q_s$ (kg/h) for the whole episode, and switches off at rate $b$. Its state $Z(t) \in \{0, 1, \dots, S\}$ (0 off, $s \ge 1$ on at $Q_s$) is a continuous-time Markov chain with stationary distribution $\pi = (b, a w_1, \dots, a w_S)/(a + b)$ and duty cycle $\pi_\mathrm{on} = a/(a + b)$. Given observation vectors $e_k$ with $e_{k,i} = p(\text{observation } k \mid Z(t_k) = i)$, the forward filter gives the exact log-likelihood $\sum_k \log c_k$ of the record.

(overpass-observation-term)=
## The observation term

[`OverpassObservation`](xref:api#plumax.population.observation.OverpassObservation) builds $e_k$ from the overpass rows.

At overpass $k$ the record holds the validity $v_k \in \{0, 1\}$, the detection $d_k \in \{0, 1\}$, the reported rate $\hat Q_k$ in kg/h when $d_k = 1$, and the covariates $u_k$ (wind speed, pixel size, …) that the POD model takes. The total rate in state $i$ is $Q_\mathrm{tot}(0) = 0$ and $Q_\mathrm{tot}(i) = Q_i$ for $i \ge 1$.

The sensor reports a plume that is not there with probability $\alpha$ per valid overpass, and detects a real plume with the probability of detection $p_d(Q, u)$ of a model from `plumax.population.pod`. With no plume there is no real detection, so $p_d = 0$ in the off state, and the probability of a detection is

$$
P(d_k = 1 \mid Z = i) = \alpha + (1 - \alpha)\, p_d(Q_\mathrm{tot}(i), u_k)
$$ (overpass-detection-prob)

A real detection reports the rate with multiplicative log-normal error of log-standard deviation $\sigma_r$ around the true rate. A false positive reports a rate drawn from a density $g(\hat Q)$. The density of the reported rate given a detection is the mixture

$$
f(\hat Q_k \mid Z = i) = \frac{(1 - \alpha)\, p_d(Q_i, u_k)\, \mathrm{LogNormal}(\hat Q_k; \ln Q_i, \sigma_r) + \alpha\, g(\hat Q_k)}{\alpha + (1 - \alpha)\, p_d(Q_i, u_k)}
$$ (overpass-rate-density)

and in the off state only the false-positive term remains, $f(\hat Q_k \mid Z = 0) = g(\hat Q_k)$. Without false positives a single spurious detection forces the source on; without retrieval error two detections at 900 and 2,100 kg/h cannot share a level.

The observation vector is

$$
e_{k,i} = \begin{cases} 1 & v_k = 0 \\ 1 - P(d_k = 1 \mid Z = i) & v_k = 1,\ d_k = 0 \\ P(d_k = 1 \mid Z = i)\, f(\hat Q_k \mid Z = i) & v_k = 1,\ d_k = 1 \end{cases}
$$ (overpass-observation-vector)

where the detected case is the numerator of {eq}`overpass-rate-density`, so it is computed without the division. A non-detection in an on state is $(1 - \alpha)(1 - p_d)$, computed as $\log(1 - \alpha) + \log(1 - p_d)$. The class returns $\log e_k$ (`log_obs_probs`) and $e_k$ (`obs_probs`), both of shape $(N, S + 1)$, the `obs_probs` argument of `OnOffRateSource.log_prob`.

**Numerics.** A POD of exactly 0 or 1, or $\alpha = 0$, would make $e_{k,i} = 0$ in some state and rule it out for good; $\alpha$ and $p_d$ are clipped to $[10^{-12}, 1 - 10^{-12}]$ so that the log-likelihood stays finite and differentiable. The reported rate is read only on valid detections, so a NaN in the other rows does not reach the value or its gradient.

**The false-positive rate density.** $g$ is a required argument (`false_positive_rate_density`) with no default. One choice is the population rate distribution of `plumax.population.marks`, on the view that a false positive's reported rate looks like that of a typical plume:

```python
import jax.numpy as jnp
from plumax.population import LogLogisticPOD, OverpassObservation
from plumax.population.marks import LognormalMark


def population_rate_density(q):
    # g(Q̂) = LN(Q̂; μ, σ²), the population rate density in (kg/h)⁻¹
    return jnp.exp(LognormalMark().log_prob(q, mu=jnp.log(800.0), sigma=1.2))


emit = OverpassObservation(
    pod=LogLogisticPOD(beta_0=-9.7, beta_1=1.6),
    false_positive_rate=0.01,
    retrieval_log_sd=0.55,
    false_positive_rate_density=population_rate_density,
)
obs = emit.obs_probs(source.levels_kg_h, valid, detected, rate_kg_h)
loglik = source.log_prob(times, obs, mask)
```

The persistency proposal's blind tests put the retrieval error near 45 % mean absolute error, so $\sigma_r \approx 0.55$ is a reasonable centre for its prior (an estimate, not a calibration).

**Several sensors.** A record that mixes sensors takes one `OverpassObservation` per sensor; [`record_obs_probs`](xref:api#plumax.population.observation.record_obs_probs) picks each row from the model of the sensor that made it.

**Reference.** The detection term is the abundance–occupancy identity of Royle and Nichols (2003), Ecology 84(3), doi:10.1890/0012-9658(2003)084[0777:EAFRPA]2.0.CO;2.

(overpass-selection)=
## Selection-corrected likelihoods

A source enters a monitoring watchlist because it was detected once, and a retrospective catalogue holds only sources detected at least once. Counting the selecting detection as an ordinary draw biases the duty cycle upward: a source found on its only detection and then seen clear and empty on ten overpasses looks like 1 in 11 if the discovery counts, and like a possible one-off if it does not. Each likelihood below conditions on the selection event. Both run the forward filter of `OnOffRateSource.log_prob`, which starts from the stationary distribution $\pi$.

**Prospective monitoring: condition on the discovery.** Let overpass $d$ be the discovery, a valid detection (a monitoring pipeline records it as the source's discovery plume). The likelihood of the whole record given the discovery observation is

$$
\log p(\text{obs} \mid \text{obs}_d) = \log p(\text{obs}) - \log(\pi e_d)
$$ (overpass-given-discovery)

where $\pi e_d$ is the probability of the discovery observation at one overpass of a stationary source. When the discovery is the first overpass this is the filter started from the discovery state,

$$
\phi_0 = \frac{\pi\, \mathrm{diag}(e_0)}{\pi e_0}, \qquad \log p(\text{obs}_{1:n} \mid \text{obs}_0) = \sum_{k \ge 1} \log c_k
$$ (overpass-discovery-start)

so the discovery sets the starting state and adds no likelihood. {eq}`overpass-given-discovery` also keeps any overpasses before the discovery, as a backfill of the archive gives them, as ordinary data. [`log_prob_given_discovery`](xref:api#plumax.population.selection.log_prob_given_discovery) computes it and refuses a `discovery_index` that is not a valid detected overpass; a record that holds only the discovery has log-likelihood 0.

**Retrospective catalogues: condition on at least one detection.** With $e^0_k$ the observation vector of a non-detection at overpass $k$ (1 where invalid), the probability of no detection over the record is the forward pass on $e^0$, $P(\text{no detection}) = \prod_k c^0_k$, and

$$
\log p(\text{obs} \mid \ge 1 \text{ detection}) = \sum_k \log c_k - \log\left(1 - \prod_k c^0_k\right)
$$ (overpass-given-detected)

[`log_prob_given_detected`](xref:api#plumax.population.selection.log_prob_given_detected) computes the denominator as $\log(1 - e^{x})$ with Mächler's switch at $x = -\ln 2$, accurate both near 0 (persistent, visible sources, where the correction vanishes) and near $-\infty$ (faint sources). `OverpassObservation.obs_probs` with `detected` all `False` gives $e^0$.

**Which to use.** Use the prospective form for a source followed from its discovery on (a watchlist), where the selection is one known look. Use the retrospective form for a catalogue assembled after the fact from every source detected at least once in a window, where the selection is the whole record's having a detection. Neither is needed for a source chosen without looking at its detections, such as a facility list.
