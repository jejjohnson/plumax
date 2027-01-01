---
title: "19.4 · The effective wind"
subtitle: "Follow the methane · how much?"
short_title: "19.4 Effective wind, errors"
description: "Each length needs a wind of its own, and you find it with simulated plumes. We fit it on 200 plumes, test it on 200 others, see what happens when the pairs get mixed up, and put every error into one budget that we then check."
label: "ftm-effective-wind"
date: "2027-01-01"
keywords: ["methane", "effective wind", "calibration", "error budget", "coverage", "IME", "large-eddy simulation"]
---

+++ {"part": "abstract"}

The wind in the formula isn't the wind at 10 m, and it isn't the same for every length. We simulate 400 leaks and ask each one which wind would have given the right answer. A straight line in the wind at 10 m describes it well, and on plumes that it has never seen the middle answer is then within 5 %. Use the wind of one length with another, and you're off by a factor of 2.8. Widen the mask by two pixels, and the same wind gives 27 % too little. In the budget, the plume and its mask cost about 25 %. With a wind that's off by 30 %, the total is 34 to 39 %. And an error bar needs both parts: with the wind alone, a bar that promises 80 % holds only 54 to 66 %.

+++

(ftm-effective-wind-problem)=
## The problem

Two pages long we've multiplied by "the wind". Which one? At what height? Averaged over how long? For [the square root of the area](#ftm-mass-enhancement-step-2) the wind at 10 m was wrong by a factor of 2.6, and for the longest way across it was nearly right.

Ocean people have this problem with drifters. A buoy with a flag moves with the surface current, plus a bit of wind. A buoy with a deep sail moves with the water at 15 m. If you want the current from a buoy's track, you first need to know what *that* buoy feels. So you calibrate it, buoy type by buoy type. And you never use the correction of one type for the other.

**Which wind does a plume feel, and what does it cost not to know it?**

### Running example: a leak at a compressor station

The 400 simulated leaks of [19.2](#ftm-mass-enhancement): 500 to 8,000 kg/h, winds from 1.5 to 8 m/s at 10 m, mixed layers from 500 to 2,500 m deep, each on a piece of real desert. Every second one is for fitting, the rest for testing.

(ftm-effective-wind-idea)=
## The idea

**ELI5: a crooked ruler.** Your ruler says 26 cm for everything that's 10 cm long. Throw it away? No. Measure ten things that you know, note what the ruler says, and make a small table. From then on the crooked ruler is as good as a straight one. Just never use the table with somebody else's ruler.

:::{prf:algorithm} Calibrate, then budget
:label: ftm-effective-wind-alg

**Input:** simulated plumes with a known leak $Q$ and a known wind $U_{10}$, and your own mask and length.

1. Make the plumes look like your pictures: your pixels, your noise, your ground ([Step 1](#ftm-effective-wind-step-1)).
2. For each, find the wind that gives the right answer, $U_\text{eff} = Q \ell / M$ ([Step 2](#ftm-effective-wind-step-2)).
3. Fit $U_\text{eff} = \alpha_1 U_{10} + \alpha_0$ on half of the plumes, and test it on the others ([Step 2](#ftm-effective-wind-step-2)).
4. The scatter of the test is the plume's share of the error. Add the wind's share ([Step 5](#ftm-effective-wind-step-5)).
5. Check that the error bar holds ([Step 6](#ftm-effective-wind-step-6)).
:::

(ftm-effective-wind-calibrate)=
## Calibrate

(ftm-effective-wind-step-1)=
### Step 1: The wind isn't one number

::::{figure}
:label: fig-ftm-effective-wind-height

:::{anywidget} figures/effective_wind.mjs
:css: figures/start.css

{
  "figure": "height",
  "alt": "The wind against height, over the wind at 10 metres, on a logarithmic height axis. It grows from 0.66 at one metre to 1.25 at about 60 metres and is constant above. ERA5 at 100 metres lies between 1.17 and 1.22"
}
:::

The mean wind in our simulations, and three hours of ERA5 above this desert.
::::

The wind grows with height, quickly near the ground and then more slowly. At 1 m it's two thirds of the wind at 10 m, and from about 60 m on it's 1.25 times. ERA5 had 1.17 to 1.22 at 100 m above this desert, on the morning of the overpass.

The gas is everywhere in this profile at once, and it climbs while it drifts. There's no height where "the" wind blows. So don't look for it. Ask the plumes.

(ftm-effective-wind-step-2)=
### Step 2: Ask each plume which wind it needs

For a simulated leak we know $Q$. The mask gives $M$ and $\ell$. So turn the formula round, and solve it for the wind:

$$
U_\text{eff} = \frac{Q \, \ell}{M} \approx \alpha_1 U_{10} + \alpha_0
$$

::::{figure}
:label: fig-ftm-effective-wind-fit

:::{anywidget} figures/effective_wind.mjs
:css: figures/start.css

{
  "figure": "fit",
  "alt": "The wind that makes the rate right against the wind at 10 metres, a point for each of 400 plumes. For the square root of the area the line is 0.23 times the wind plus 0.52, and for the longest way across it is 0.92 times the wind plus 0.47"
}
:::

One point for each plume. The line is fitted to the orange ones, with the smallest squares of the logarithm, since an error of a factor of two should count the same in both directions.
::::

| Length | Our line | On plumes it hasn't seen: middle | 8 of 10 |
|---|---|---|---|
| square root of the area | $0.23\,U_{10} + 0.52$ | 1.01 | 0.69 to 1.31 |
| longest way across | $0.92\,U_{10} + 0.47$ | 0.96 | 0.81 to 1.28 |
| circle around the leak | $0.90\,U_{10} + 0.27$ | 0.95 | 0.79 to 1.33 |

The factor of 2.6 is gone. All three now give the right answer in the middle, and they scatter by about as much. So the choice of length matters far less than having **the right pair**.

We also drew two published lines for the square root of the area. Varon and others [@varon2018] have $\ln U_{10} + 0.6$, for pixels of 50 m. Guanter and others [@guanter2021] have $0.34\,U_{10} + 0.44$, for the 30 m pixels of PRISMA. The shapes are alike, but at 3 m/s they say 1.70 and 1.46 m/s, and ours says 1.21. Use Varon's line on our masks, and a leak comes out 40 % too high at 3 m/s, and about 15 % at 1.5 or 8 m/s.

Who's right? All of them, for their own pixels, their own masks and their own plumes. They used large-eddy simulations, and ours are simpler. But even two perfect simulations would give two lines, if the masks aren't drawn in the same way. Which brings us to the next step.

(ftm-effective-wind-pairs)=
## Pairs that belong together

(ftm-effective-wind-step-3)=
### Step 3: Mix up the pairs

::::{figure}
:label: fig-ftm-effective-wind-swap

:::{anywidget} figures/effective_wind.mjs
:css: figures/start.css

{
  "figure": "swap",
  "alt": "The estimated leak over the true one. The square root of the area gives 1.01 with its own wind, 2.81 with the wind of the longest way across and 2.57 with that of the circle"
}
:::

Pick a length, and see what it gives with its own wind and with the winds of the other two.
::::

The square root of the area with the wind of the longest way: 2.81 times too much. The other way round: 0.34, so only a third. This happens in practice. One paper says "IME with $U_\text{eff}$", another copies the line and uses a different length, and nobody notices, since 4,000 kg/h is a perfectly normal leak.

The longest way and the circle can trade winds. They're off by 12 % at most.

(ftm-effective-wind-step-4)=
### Step 4: Change the mask

The mask is part of the ruler too:

::::{figure}
:label: fig-ftm-effective-wind-masks

:::{anywidget} figures/effective_wind.mjs
:css: figures/start.css

{
  "figure": "masks",
  "alt": "The estimated leak over the true one when the mask is drawn in another way than in the fit. For the square root of the area, a mask that is two pixels wider gives 0.73, and the other masks between 0.91 and 1.01"
}
:::

The wind was fitted with the mask of 19.1. Here we draw the masks differently and keep the wind.
::::

A line at 1.5 or 3 noises and not at 2 changes almost nothing. That's good to know, because that choice is the one people argue about.

But make the mask **two pixels wider** all round, and the square root of the area drops to 0.73. The area of a thin plume nearly doubles, and there's hardly any more gas in it. The two others lose 6 and 10 %. So a length along the plume is a sturdier choice than an area. If your masks come from somebody else, or from a network that was trained on fat outlines, this is the error to look for.

One more thing hides in the middle value. Sort the test plumes by size. For leaks above 4,000 kg/h, the two long lengths read 13 to 14 % too low. Large leaks can be followed further: to 2.5 km in the middle, and the ones below 1,000 kg/h only to 1 km. Out there the gas moves faster than near the leak ([19.3](#ftm-flux-lines-step-3)), and the line was fitted mostly on shorter plumes. Very dense gas also reads a little low.

(ftm-effective-wind-budget)=
## The budget

(ftm-effective-wind-step-5)=
### Step 5: Which error leads?

So far we knew the wind at 10 m. In real life it comes from a weather model whose cells are 9 to 30 km wide. People assume errors of 15 to 50 %. If the two errors have nothing to do with each other, their squares add up:

$$
\left(\frac{\sigma_Q}{Q}\right)^2 \approx
\left(s \, \frac{\sigma_U}{U_{10}}\right)^2
+ \sigma_\text{plume}^2
$$

$\sigma_\text{plume}$ is the scatter around the line: eddies, mask and ground together. And $s$ is how much of the wind's error gets through. Since $U_\text{eff}$ has the constant $\alpha_0$ in it, which doesn't care about the wind, $s = \alpha_1 U_{10} / U_\text{eff}$ is smaller than one.

::::{figure}
:label: fig-ftm-effective-wind-budget

:::{anywidget} figures/effective_wind.mjs
:css: figures/start.css

{
  "figure": "budget",
  "alt": "The error of the leak against the error of the wind, for the longest way across. The plume's part is 24 percent throughout. The wind's part overtakes it at a wind error of 28 percent, and the sum is 35 percent at a wind error of 30 percent"
}
:::

We add a random error to each wind, work out the leaks, and compare with the sum of squares.
::::

The sum of squares works: what the 200 test plumes do stays close to the dashed line.

With a wind that's 10 % off, it's the plume that leads, and the leak is off by 22 to 27 %. For the two long lengths the wind takes over near 30 %. At 50 % it's the wind that decides with all three, and the leak is off by 44 to 57 %.

The square root of the area suffers least from the wind: of an error of 30 %, 18 % gets through, and with the longest way 26 %. That sounds like a reason to use it. But it only *looks* away from the wind. It trusts the constant 0.52 m/s instead, and that comes from the simulation. So you trade an error that you know for one that you don't.

(ftm-effective-wind-step-6)=
### Step 6: Does the bar hold?

An error bar is a promise, and promises can be checked. Draw the 80 % bar for 200 leaks that you know. Is the true leak inside for 160 of them?

::::{figure}
:label: fig-ftm-effective-wind-holds

:::{anywidget} figures/effective_wind.mjs
:css: figures/start.css

{
  "figure": "holds",
  "alt": "How often the true leak lies inside the error bar against what the bar promises. With both errors the curve follows the promise. With the wind alone or the plume alone, a bar that promises 80 percent holds about 65 percent"
}
:::

The test plumes, with winds that are off by 30 %.
::::

With both parts, the 80 % bar holds for 76, 82 and 78 % of the leaks. That's a good bar. With the wind alone it's 54 to 66 %, and with the plume alone 60 to 68 %. A lot of published leaks have an error bar that's only the spread of the wind. They're surer than they should be.

But see what we've tested here. The test plumes come from the same simulation as the fit. So this tells you that the budget adds up. It doesn't tell you that the simulation is right. For that you need leaks that somebody metered. When Carbon Mapper did that with releases of known size, their rates were on average 4 % above the metered ones [@carbonmapper2026].

(ftm-effective-wind-step-7)=
### Step 7: Four published leaks

Now everything together, on the four plumes of 19.3. The mass is ours, the wind at 10 m is the one that Carbon Mapper used, and the three effective winds are from Step 2:

::::{figure}
:label: fig-ftm-effective-wind-published

:::{anywidget} figures/effective_wind.mjs
:css: figures/start.css

{
  "figure": "published",
  "alt": "The published rate of plume B, 947 kilograms an hour, and ours with three lengths in our own mask: 761 with the square root of the area, 882 with the longest way across and 872 with the circle, all with wide bars that overlap"
}
:::

Carbon Mapper's rate with its error, and ours with three lengths.
::::

With **our own mask**, the one that the winds were fitted with:

| Plume | Carbon Mapper | Square root | Longest way | Circle |
|---|---|---|---|---|
| A | 446 | 390 | 428 | 446 |
| B | 947 | 761 | 882 | 872 |
| D | 3,190 | 2,210 | 2,430 | 2,410 |
| G | 595 | 488 | 460 | 440 |

The three lengths agree with each other, within 16 %. So they're consistent on real plumes too. That doesn't test what they share: the mass, the wind at 10 m and the simulation. For that we'd need a metered leak. Against Carbon Mapper we're lower, mostly by 7 to 30 %. For all but D their rate lies inside our bars with each length. For D only the bars of the two long lengths reach it.

Now press **in their outline**. Same gas, same winds, but Carbon Mapper's outline, which has 16 to 120 % more pixels than our mask. The square root of the area drops to 273, 614, 2,030 and 397 kg/h, so 33 to 39 % below theirs. That's Step 4 on real data: a wider mask with a wind that was fitted on a tight one. **If two lengths disagree on real plumes, check the mask before you blame the wind.**

Which error leads here? In our mask it's the plume's own scatter, about 25 %, for all four. The wind comes next with 5 to 15 %, if the spread that Carbon Mapper gives for it is right. The desert under the mask is worth 3 % for D and 13 % for A. In the wider outline it's 26 % for A, because there's more desert in it. (Our 25 % already has some desert in it, so these bars are a little too long.)

(ftm-effective-wind-code)=
## The code

`EffectiveWindSpeed` in plumax holds the line that you fitted, and hands the wind to `IMEEstimate`. The plumes here are smooth toys whose gas moves 1.25 times as fast as the wind at 10 m, give or take.

:::{dropdown} Fit a wind, and test it on other plumes
```python
import numpy as np
from plumax.geo import EffectiveWindSpeed

SIZE = 39.2                                                         # m
rng = np.random.default_rng(0)
x, y = (np.arange(100) + 0.5) * SIZE, (np.arange(61) - 30)[:, None] * SIZE


def leak(wind, rate):
    """The mass in the mask of a toy plume [kg], and the square root of its area [m]."""
    speed = 1.25 * wind * np.exp(rng.normal(0, 0.2))                # what the gas really does
    width = rng.uniform(30, 60) + rng.uniform(0.05, 0.12) * x
    gas = rate / 3600 / speed * np.exp(-0.5 * (y / width) ** 2) / (np.sqrt(2 * np.pi) * width)
    mask = gas > 2e-5                                               # kg m-2
    return gas[mask].sum() * SIZE**2, np.sqrt(mask.sum()) * SIZE


winds, rates = rng.uniform(1.5, 8, 200), np.exp(rng.uniform(*np.log([1500, 8000]), 200))
mass, long = np.transpose([leak(u, q) for u, q in zip(winds, rates)])
needs = rates / 3600 * long / mass                                  # the wind that makes it right
fit, test = np.arange(200) % 2 == 0, np.arange(200) % 2 == 1
slope, constant = np.polyfit(winds[fit], needs[fit], 1)
effective = EffectiveWindSpeed(form="linear", slope=slope, intercept=constant, source="toy plumes")
print(f"wind in the formula: {slope:.2f} x wind at 10 m {constant:+.2f} m/s")

own = np.std(np.log((slope * winds + constant) / needs)[fit])       # the plume's part
for error in (0.0, 0.3, 0.5):                                       # and that of the wind
    told = winds * np.exp(rng.normal(0, error, 200))
    used = np.array([effective(u, 0.0)["u_eff_m_s"] for u in told]).ravel()
    ratio = (used * mass / long * 3600 / rates)[test]
    bar = np.hypot(own, error * slope * told / used)[test]
    inside = (np.abs(np.log(ratio)) < 1.28 * bar).mean()
    print(f"wind off by {error:3.0%}: middle {np.median(ratio):.2f}, leak off by"
          f" {np.std(np.log(ratio)):3.0%}, the 80 % bar holds {inside:3.0%}")
```
:::

(ftm-effective-wind-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the simulated plumes look like real ones | our eddies are made by hand | nothing, until somebody meters a leak | a large-eddy simulation, [chapter 6](#ftm-ch6) |
| the mask is the one of the fit | outlines from somebody else | lengths that disagree, [Step 7](#ftm-effective-wind-step-7) | draw them again in your own way, or fit the wind again |
| the wind is steady | it changed in the last ten minutes | a plume with a bend | take the wind of the last ten minutes, and not of the hour |
| errors in wind and mass are independent | calm air: weak wind and thick plumes come together | bars that are too short on calm days | simulate the pair |
| the leak is at the ground | flares, stacks, hot gas that rises | the gas is in faster wind, and the leak reads too low | a calibration with the right height |

If you remember one thing: **the mask, the length and the wind are one instrument. Calibrate them together, never swap a part, and put both the wind and the plume into the error bar.**

Next: some plumes don't even fit into the picture. That's [19.5](#ftm-broken-plumes).

(ftm-effective-wind-words)=
## Words and symbols

:::{dropdown} Words

- **$U_{10}$**: the wind at 10 m, from a weather model or a mast.
- **$U_\text{eff}$**: the effective wind, the one that makes $Q = U M / \ell$ true.
- **$\alpha_1$, $\alpha_0$**: the slope of the line, without a unit, and its constant, in m/s.
- **$\sigma$**: a typical error, one standard deviation. Here mostly as a share of the value.
- **$s$**: the part of the wind's error that reaches the leak.
- **Large-eddy simulation**: a model of the air that computes the large eddies and only guesses the small ones.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-mass-balance/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-mass-balance). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The published plumes are by Carbon Mapper and come with Planet's scenes [@duren2025]. The reanalysis is ERA5, by the Copernicus Climate Change Service.
