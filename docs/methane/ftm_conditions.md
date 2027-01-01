---
title: "25.2 · Wind, ground, Sun and clouds as covariates"
subtitle: "Follow the methane · probability of detection"
short_title: "25.2 Wind, ground and Sun"
description: "The same leak is easy to see on a calm day over a desert and impossible in a gale over a city. We let the detection curve move with the wind, the ground and the Sun, on real releases and on 5,760 leaks that we put into real pictures, and find that it all comes down to one number."
label: "ftm-conditions"
date: "2027-01-01"
keywords: ["methane", "probability of detection", "covariates", "wind speed", "signal to noise", "solar zenith angle", "controlled release"]
---

+++ {"part": "abstract"}

Fit a detection curve on calm days and use it on windy ones. For a real plane this curve says 40 finds in 52 passes, and it made 33. For a satellite over deserts it says that 500 kg/h is seen 97 % of the time. In a wind of 8 m/s a curve that knows the wind says 55 %, and 16 of 41 such leaks were seen. Nothing is wrong with the curve, it just doesn't know about the wind. So we tell it. For one plane, dividing the leak by the wind cuts the error of the forecasts almost in half, for another by a few percent. Then we put 5,760 leaks into 16 scenes of Tanager-1. Over Senegal the satellite needs 91 kg/h to see one half of the time, and over Thessaloniki 937. Brightness, noise and wind all matter, and in the end one number holds them nearly all: how strong the leak is, next to what the scene demands. And then there are the misses that nobody writes down.

+++

(ftm-conditions-problem)=
## The problem

In [25.1](#ftm-detection-curve) we drew the detection curve of an instrument: the chance to see a leak, which climbs from 0 to 1 as the leak grows. It had two numbers, the half-point (the leak that is seen half of the time) and the slope. And we assumed that, once you know the size of the leak, each pass is a coin of its own.

But think of a leak of 5 kg/h on a still morning. The gas hangs over the pad in a thick cloud. In the afternoon the wind picks up, and the same 5 kg/h is smeared out over half a kilometre. It's the same leak, and it's much harder to see. So a curve for "5 kg/h" doesn't exist, unless you say in what wind.

And the wind isn't alone. Dark ground sends back little light. A city is a mess of roofs that look like gas. A low Sun makes everything dim. Which of these matter, and how much?

### Running example: 173 passes and 5,760 leaks

We use two sets. They're good at different things.

- **Real releases.** The 173 passes of Insight M over Stanford's valve in Arizona [@elabbadi2024], and the 208 of Kairos in 2019. The group had an anemometer next to the valve, so we know the wind in the minute before each pass. It's real, but it's one place on a few days.
- **Our own leaks.** We take 16 real scenes of the satellite Tanager-1, 8 deserts and 8 cities, and put plumes into them, as we learned in [16.1](#ftm-implant). That's 360 leaks for each scene, from 30 to 10,000 kg/h, in winds of 1 to 10 m/s. The ground is real, and the gas is ours. So we can try any wind on any ground.

For each scene we take the matched filter of [chapter 12](#ftm-matched-filter) and the line that leaves ten false finds in the empty scene. A leak is seen if something new rises above the line on it.

(ftm-conditions-idea)=
## The idea

**ELI5: a friend calls you from across the street.** Can you hear them? It depends on how loud they shout. But it also depends on the traffic, on the wind, and on whether you have a cold. If you only test your ears at night, you'll say "I always hear them". Try again at rush hour.

You could write a list: so loud at night, so loud at noon, so loud in the rain. Or you notice that it's always the same thing that counts: how loud the voice is *compared with the noise*. Then one number does it.

In remote sensing that number is the signal-to-noise ratio, and we'll get there. In statistics the list is called *covariates*: things that you know about each pass, apart from the leak itself.

:::{prf:algorithm} A curve that knows the conditions
:label: ftm-conditions-alg

**Input:** passes with a known rate, hit or miss, and the conditions of each.

1. Let the half-point move with the wind ([Step 1](#ftm-conditions-step-1)).
2. Check what happens if you leave the wind out ([Step 2](#ftm-conditions-step-2)).
3. Do the same with the ground ([Step 3](#ftm-conditions-step-3)), and with the Sun ([Step 5](#ftm-conditions-step-5)).
4. See if one number can replace them all, on scenes that the fit hasn't seen ([Step 4](#ftm-conditions-step-4)).
5. Count the passes that gave no answer ([Step 6](#ftm-conditions-step-6)).

**Output:** the chance to see a leak of this size, *today and here*.
:::

(ftm-conditions-wind)=
## The wind

(ftm-conditions-step-1)=
### Step 1: Let the half-point move

Each pass has conditions. Put them into a vector $\mathbf{c}$, such as the logarithm of the wind. Each condition pushes the curve to the left or to the right:

:::{important} A curve with conditions

$$
\begin{aligned}
p_d &= \frac{1}{1 + e^{-\eta}} \\
\eta &= \beta_1 \big( \ln \tfrac{Q}{Q_{50}} - \boldsymbol{\gamma}^\top \mathbf{c} \big)
\end{aligned}
$$ (ftm-conditions-eq-curve)
:::

$\boldsymbol{\gamma}$ says how hard each one pushes. Take the wind alone, $c = \ln (U / 3)$, with $U$ in m/s. Then the half-point becomes $Q_{50} (U/3)^{\gamma}$, a *power* of the wind. With $\gamma = 0$ the wind doesn't matter. With $\gamma = 1$ twice the wind needs twice the leak.

Can we guess $\gamma$ before we fit it? The wind carries the gas away. Twice the wind, and each metre of the plume holds half the gas. So what the instrument sees is $Q / U$, and $\gamma$ should be about 1. That's the physics of [12.4](#ftm-smallest-plume). Let's ask the plane:

::::{figure}
:label: fig-ftm-conditions-wind

:::{anywidget} figures/conditions.mjs
:css: figures/start.css

{
  "figure": "wind",
  "alt": "Passes of Insight M by the wind and the rate of the leak, seen and missed. The misses lie along a line that climbs with the wind. A flat half-point fits with a log-likelihood of minus 23.6, one that follows a free power of the wind with minus 11.7, and rate over wind with minus 12.0"
}
:::

Without the wind the line is flat. Press "free power" and see how it turns into the gap between hits and misses. Kairos is the second tab.
::::

For Insight M the power is **0.82** (0.52 to 1.05 in nine of ten draws), so 1 fits well. And look at the scores. The log-likelihood goes from −23.6 to −11.7, with one more number. If we simply take $Q / U$, with no extra number at all, it's −12.0.

What looked like chance was mostly wind. In [25.1](#ftm-detection-curve) the slope was 4. Now that the wind has its own place, it's 7.4. The curve was flat because it averaged over calm and windy passes.

Is it the same for the other plane? For Kairos the power is 0.58 (0.26 to 1.02). But on passes that it hasn't seen, the free power does slightly *worse* than no wind at all (−0.122 against −0.115), and only $Q / U$ does better (−0.106). The reason is that it had nearly no wind to learn from: only 4 of its 208 passes were in more than 4 m/s. These differences are small. But it's good to know that, when the data are thin, a power from physics can beat one that you fit.

(ftm-conditions-step-2)=
### Step 2: What happens if you leave it out

Let's pretend that the test was on calm days only. We take the 69 passes of Insight M in less than 2.5 m/s, fit a curve without the wind, and use it for the 52 passes in 4 m/s and more:

::::{figure}
:label: fig-ftm-conditions-calm

:::{anywidget} figures/conditions.mjs
:css: figures/start.css

{
  "figure": "calm",
  "alt": "Two curves for leaks over deserts. The one from winds of 1 to 3 metres a second gives a leak of 500 kilograms an hour a chance of 97 percent, and the one for 8 metres a second 55 percent. The second tab has bars for the real releases: the calm curve expects 40 finds, 33 were made, and the curve in rate over wind expects 32"
}
:::

The first tab has our own leaks over deserts, the second one the real passes.
::::

The calm curve expects 40 finds. The plane made 33. The curve in $Q/U$, from the *same* calm passes, expects 32. Its log-score is −0.06 and that of the calm curve −0.69. That's how you'd score if you always said "fifty-fifty".

With the satellite it's worse. Over our deserts a curve from winds of 1 to 3 m/s says that 500 kg/h is seen 97 % of the time. And you'd believe it, since it fits those leaks very well. In 8 m/s the chance is 55 %. We had 41 leaks close to that size and wind. The calm curve expects 40 finds among them, the curve in $Q / U$ 22, and there were 16.

So 16 against 22: even the good curve is a little too hopeful here. A part of that is the ground, since it's one curve for eight different deserts. The rest may be chance.

:::{prf:assumption} The wind you write down is the wind of the plume
:label: ftm-conditions-a1
:enumerator: A1

Here it comes from an anemometer next to the valve, or we chose it ourselves. Over a real field it comes from a weather model and is off by 1 or 2 m/s. Then the curve gets flatter again, because a part of the wind goes back into the chance.
:::

(ftm-conditions-ground)=
## The ground and the Sun

(ftm-conditions-step-3)=
### Step 3: The same leak over sixteen places

Now we use the leaks that we put in. For each of the 16 scenes we fit a curve of its own and ask for the leak that's seen half of the time in 3 m/s:

::::{figure}
:label: fig-ftm-conditions-grounds

:::{anywidget} figures/conditions.mjs
:css: figures/start.css

{
  "figure": "grounds",
  "alt": "The half-point in 3 metres a second over sixteen scenes with its band. Deserts go from 91 kilograms an hour in Senegal to about 200, with dark Egypt at 536. Cities go from 296 to 937 in Thessaloniki"
}
:::

Tap a row to see its brightness and its noise.
::::

It goes from **91 kg/h over Senegal to 937 over Thessaloniki**, for one satellite with one method. That's a factor of ten. Most deserts need 90 to 200 kg/h and most cities 300 to 900. But "desert" isn't the answer either. The scene in Egypt is dark rock, and with 536 kg/h it's as hard as a city.

(The wind's power in these leaks is 1.03. Don't take that as a discovery: we made the gas with $Q/U$, so we got out what we put in. What it does tell us is that the filter and the line don't spoil it.)

(ftm-conditions-step-4)=
### Step 4: How many conditions do you need?

You could now give the curve everything you know: wind, brightness, noise, kind of ground. But more conditions always fit better on the data that they're fitted to. So we leave out one scene, fit the other 15, and forecast the one that's missing. Sixteen times:

::::{figure}
:label: fig-ftm-conditions-one-number

:::{anywidget} figures/conditions.mjs
:css: figures/start.css

{
  "figure": "one_number",
  "alt": "Bars for the error on a scene that wasn't used for the fit, shorter is better. The rate alone 0.354, with wind 0.277, with brightness 0.227, with noise 0.188, with all of them 0.164, and one number, signal over line, 0.164 as well"
}
:::

Shorter is better.
::::

Each condition helps. The wind helps, the brightness too, and the noise of the scene helps more than the brightness. All of them together get to −0.164. And then look at the last bar. It has **one** condition, made by hand, and it's just as good:

:::{important} One number for all conditions

$$
\begin{aligned}
S &= \frac{Q}{U\, \sigma\, \tau} \\
p_d &= \frac{1}{1 + (S / S_{50})^{-\beta_1}}
\end{aligned}
$$ (ftm-conditions-eq-signal)
:::

$\sigma$ is the noise of the map of gas, in ppm m, and $\tau$ is the line, in noises. So $\sigma \tau$ is the amount of gas that a pixel needs before you call it. And $Q / U$ is what the leak puts there. Their ratio is the friend's voice over the traffic.

You don't need to know if it was a desert. You don't need to know how bright it was. The noise and the line have nearly all of that in them, and you can measure both in any scene, *without a single leak*. That's why this is so useful: you get a curve for a new place on the first day, for leaks like ours, and with this sensor and this filter.

`plumax` has both ways. `FullVaryingCoefficientPOD` takes wind, pixel size, brightness, Sun, number of channels and noise, and lets them move the slope as well. `SNRBasedPOD` goes the short way. Do we need a slope that moves? In the three classes of wind the half-points are 137, 262 and 646 kg/h, and the slopes 2.1, 2.0 and 1.9. So the wind *shifts* the curve and doesn't tilt it. The ground does both. In one desert in Arizona the slope is 2.5, in Portland 5.5. We leave that out here, but that's where you'd want it.

(ftm-conditions-step-5)=
### Step 5: A lower Sun

Sunlight that comes in at an angle is spread over more ground, and it has more air to cross. In winter, in the north, that's every day. What does it do to the curve?

We take three other scenes of Tanager-1, a desert, a city and fields, and the same leaks each time, and turn the Sun down. The ground gets less light, and we add the noise that the instrument would have at that light:

::::{figure}
:label: fig-ftm-conditions-suns

:::{anywidget} figures/conditions.mjs
:css: figures/start.css

{
  "figure": "suns",
  "alt": "Half-point in 3 metres a second against the angle of the Sun from overhead, for a desert, a city and fields. The desert goes from 212 kilograms an hour to 469 at 78 degrees, the city from 476 to 590, and the fields from 589 to 1,328"
}
:::

The Sun goes down from left to right.
::::

Over the desert the half-point goes from 212 kg/h to 469 when the Sun is 78° from overhead. Over the fields it goes from 589 to 1,328. But over the city only from 476 to 590, which is less than the error bars. Why? Over the city the trouble isn't the light. It's the roofs, and they stay as they are. In the desert the noise of the instrument counts, and that gets worse in the dark.

One thing even helps: a low Sun sends the light through more gas, so the dip gets deeper. It's just not enough to make up for the dark.

(ftm-conditions-clouds)=
## Clouds, and looks that nobody mentions

(ftm-conditions-step-6)=
### Step 6: A miss that isn't in the table

A cloud isn't a condition like the others. It doesn't push the curve, it takes the look away. So give it a place of its own. The chance to see a leak is the chance that the sky is clear, times the curve. We do that in [25.4](#ftm-at-least-one).

But you can only do it if somebody tells you about the cloud, and often nobody does. Two examples from the real tests:

**The missing wind.** In GHGSat's flights of 2021 the company gave a wind with its answers. All 148 finds have one. Of the 20 misses, none has. That makes sense, since without a plume there's nothing to compute. Now somebody loads the table and drops the rows with missing values, as everybody does. And with them goes every single miss. What's left is a plane that sees everything.

**The missing picture.** In the test of 2022, GHGSat's satellites passed over an open valve on eight days with more than 50 kg/h. Three times there were clouds, and four times no picture was taken. One was left, and it showed the plume. One find in one picture sounds like a perfect record, and it isn't the whole story.

So before you fit, ask for the list of *passes*, not of pictures. For each one you want to know if there was an answer, and if not, why. And if a condition is missing more often for misses than for hits, don't drop the rows. Get the wind from somewhere else, for all of them.

:::{prf:assumption} Answers go missing for reasons that have nothing to do with the leak
:label: ftm-conditions-a2
:enumerator: A2

If a pass isn't in the table, the chance for that doesn't depend on whether the leak would have been seen. A missing wind breaks this badly, a cloud hardly.
:::

(ftm-conditions-code)=
## In code

:::{dropdown} Fit the power of the wind, and use a calm curve in the wind
```python
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from plumax.population import FullVaryingCoefficientPOD

rng = np.random.default_rng(4)
N = 400
Q = np.exp(rng.uniform(np.log(1), np.log(60), N))                     # (N,) kg/h
U = np.exp(rng.uniform(np.log(0.7), np.log(9), N))                    # (N,) m/s
d = rng.random(N) < expit(7.0 * np.log(Q / (5.4 * U / 3)))            # (N,) what counts is Q / U


def fit(keep, wind):
    def loss(w):                                                      # w = (ln Q50, ln slope, γ)
        gamma = w[2] if wind else 0.0
        eta = np.exp(w[1]) * (np.log(Q) - w[0] - gamma * np.log(U / 3))
        return np.logaddexp(0, -np.where(d, eta, -eta))[keep].sum()   # −ln p(d)

    return minimize(loss, [2.0, 1.0, 0.0], method="Nelder-Mead").x


everything = np.ones(N, bool)
for wind in (False, True):
    w = fit(everything, wind)
    print(f"wind {wind!s:5s}  Q50 {np.exp(w[0]):.1f}, slope {np.exp(w[1]):.1f}, power {w[2] * wind:.2f}")

calm, windy = U < 2.5, U > 5
w = fit(calm, False)
expects = expit(np.exp(w[1]) * (np.log(Q[windy]) - w[0])).sum()
print(f"in strong wind the calm curve expects {expects:.0f} finds, there are {d[windy].sum()}")

one = jnp.ones(3)                                                     # the full model of plumax, three winds
pod = FullVaryingCoefficientPOD(-1.0, -1.0, 1.5, 0.5, 0.3, 0.1)
args = dict(p=30 * one, albedo=0.3 * one, cos_theta=0.8 * one, n_bands=60 * one, sigma_noise=0.3 * one)
print(pod(200 * one, jnp.array([2.0, 4.0, 8.0]), **args).round(2))
```
:::

The fit finds the power, 1.07 where the truth is 1, and the slope doubles and more once the wind is in. The calm curve expects 71 finds in strong wind, and there are 43. In the last line the same leak goes from 95 % to 45 % as the wind goes from 2 to 8 m/s. (The numbers we gave `FullVaryingCoefficientPOD` are made up.)

(ftm-conditions-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| we know the wind of the plume | it comes from a weather model | a slope that is too flat | fit with winds of the same kind as you'll use later |
| conditions shift the curve | some also change its shape | bins that the curve misses at one end | `FullVaryingCoefficientPOD`, and test it on a new scene |
| the scene's noise is the same everywhere | half desert, half town in one picture | hits on one side, misses on the other | the noise of each part |
| our leaks look like real ones | torn plumes, other sources of error | a curve that is too good | [25.3](#ftm-metered) |
| sixteen scenes stand for the world | snow, sea, forest | no idea | put leaks into a scene of that kind |
| missing rows are missing by chance | a wind only for the finds | a perfect instrument | ask for the list of passes |

If you remember one thing: **it's not the size of the leak that counts, it's the size over the wind over the noise.** A detection limit without a wind next to it is half a sentence.

Next, in [25.3](#ftm-metered): we've used real releases and our own leaks side by side. Do they agree?

(ftm-conditions-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $Q$ | rate of a leak | scalar | kg/h |
| $U$ | wind speed at 10 m | scalar | m/s |
| $p_d$ | chance to see the leak | scalar | — |
| $Q_{50}$ | rate that is seen half of the time in the usual conditions | scalar | kg/h |
| $\beta_1$ | slope | scalar | — |
| $\mathbf{c}$ | conditions of a pass, as logs over their usual value | $(D_c,)$ | — |
| $\boldsymbol{\gamma}$ | power of each condition | $(D_c,)$ | — |
| $\sigma$ | noise of the map of gas | scalar | ppm m |
| $\tau$ | the line, in noises | scalar | — |
| $S$, $S_{50}$ | signal over line, and the one seen half of the time | scalar | kg/h per m/s and ppm m |

:::

:::{dropdown} Words

- **Covariate**: something you know about each pass, apart from the leak.
- **Power of the wind**: with a power of 1, twice the wind needs twice the leak.
- **Matched filter**: weighs the channels of a picture so that methane stands out, [chapter 12](#ftm-matched-filter).
- **Implanted leak**: a plume that we put into a real picture.
- **Log-score**: the logarithm of the chance that you gave to what happened. 0 is perfect.
- **Missing not at random**: a value is missing *because* of what it would have said.
:::

The code and the figures are in GeoBench, in [`reports/ftm-detection/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-detection). The releases are from El Abbadi et al. (2024, CC BY 4.0) and from Sherwin et al. [-@sherwin2024; -@sherwin2023]. The scenes are Tanager-1 open data, © Planet Labs PBC.
