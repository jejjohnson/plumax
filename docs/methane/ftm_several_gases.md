---
title: "13.7 · Several gases at once"
subtitle: "Follow the methane · find the gas"
short_title: "13.7 Several gases"
description: "A flare sends up carbon dioxide and water vapour with its methane. Does that fool a methane filter? We fit several gases together over a real desert, find that carbon monoxide is the one to watch, and meet a puzzle in twelve real plumes that we can't solve."
label: "ftm-several-gases"
date: "2027-01-01"
keywords: ["methane", "carbon dioxide", "carbon monoxide", "water vapour", "flare", "matched filter", "multi-gas", "Tanager-1", "radtrax"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

Five gases leave marks between 2,045 and 2,390 nm. A filter that knows only methane takes 1,000 ppm·m of carbon monoxide for −103 ppm·m of methane. All the carbon dioxide of a big flare fakes only −43, and its water vapour +2. Fitting five gases together removes all of it, and costs 6 % more noise. That's the good news. The bad news is the noise of the others: 18,000 ppm·m for carbon dioxide, so one pixel can hardly see a flare's. And in the joint fit, all twelve published plumes read *negative* carbon monoxide. Something in them takes light that our gases don't explain.

+++

(ftm-several-gases-problem)=
## The problem

A flare burns methane on purpose. What it doesn't burn goes up as methane, and the rest goes up as carbon dioxide and water vapour. If it burns badly, there's carbon monoxide too. All of them absorb in the short-wave infrared, some in the very channels that we use for methane.

The filter of chapter 12 knows one fingerprint. Everything else is ground to it, and it has learned the ground from places *without* a flare.

**Does a second gas in the plume pass for methane? And can we read both?**

You've met this with sea surface salinity. The satellite sees one brightness temperature, and it depends on salt, on heat and on wind. Solve for salt alone, and every gust looks like rain.

### Running example: a flare over the desert

The scene near Deir ez-Zor again, with its wells and twelve published plumes. We use 69 channels from 2,045 to 2,390 nm, because the bands of carbon dioxide begin below methane's window. We have no published flare with known amounts here. So the flare is ours: 10 t/h of methane go up, and 90 % of it burns. The real plumes come at the end.

(ftm-several-gases-idea)=
## The idea

**ELI5: who is singing?** You know the voice of one friend, and you count how loud they sing. Now a second friend joins in with a similar voice. If you listen for the first one only, you'll count some of the second as the first. Learn both voices, ask "how much of each?", and the mix comes apart. You'll be a little less sure of each, because on some notes you can't tell who it is.

:::{prf:algorithm} Read several gases together
:label: ftm-several-gases-alg

**Input:** ln(light) of a scene, and a fingerprint for each gas.

1. Make the fingerprints with the light model, and look where they overlap ([Step 1](#ftm-several-gases-step-1)).
2. Fit all gases at once, weighted by the ground's covariance ([Step 2](#ftm-several-gases-step-2)).
3. Work out what each gas would have faked, and what the joint fit costs ([Step 3](#ftm-several-gases-step-3)).
4. Test it on real plumes, next to made ones with methane alone ([Step 4](#ftm-several-gases-step-4)).
:::

(ftm-several-gases-fit)=
## Five fingerprints

(ftm-several-gases-step-1)=
### Step 1: Where do they overlap?

::::{figure}
:label: fig-ftm-several-gases-prints

:::{anywidget} figures/several_gases.mjs
:css: figures/start.css

{
  "figure": "prints",
  "alt": "The change of the light by 1,000 ppm m of methane between 2,045 and 2,390 nanometres, up to 2 percent near 2,370, next to the change by a second gas. Carbon monoxide takes up to half a percent between 2,310 and 2,380. Carbon dioxide, at 50,000 ppm m, takes up to 1.2 percent, nearly all below 2,090"
}
:::

Pick the second gas. Note how much of it we took.
::::

Carbon dioxide and water are drawn at **50,000** ppm·m, fifty times more than methane. They're much weaker absorbers per molecule in this window. Carbon dioxide leaves most of its mark below 2,090 nm, far from methane. Carbon monoxide sits at 2,310 to 2,380 nm, right on methane's strongest channels.

(ftm-several-gases-step-2)=
### Step 2: One fit for all

Put the fingerprints side by side in a matrix $\mathbf{M}$, a column for each gas. Then it's the matched filter again, with a small matrix where a number was:

:::{important} Several gases at once

$$
\begin{aligned}
\mathbf{C} &= (\mathbf{M}^\top \boldsymbol{\Sigma}^{-1} \mathbf{M})^{-1}
\\
\hat{\boldsymbol\alpha} &= \mathbf{C} \, \mathbf{M}^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})
\end{aligned}
$$ (ftm-several-gases-eq-joint)

$\mathbf{M}$ has a row for each of the $D_b$ channels and a column for each of the $D_g$ gases, and $\hat{\boldsymbol\alpha}$ holds the gases. $\mathbf{C}$ is the covariance of their errors: the square roots of its diagonal are the noises in the table below. For one gas it's the filter of [12.1](#ftm-matched-filter). If you know optimal interpolation, or least squares with correlated errors, it's that.
:::

What does the *single* filter make of a second gas $g$? It applies its weights to that gas's fingerprint, and $\text{fake}_g$ is the ppm·m of methane that it reads in 1 ppm·m of gas $g$:

$$
\text{fake}_g = \frac{\mathbf{t}_{\text{CH}_4}^\top \boldsymbol{\Sigma}^{-1} \mathbf{t}_g}{\mathbf{t}_{\text{CH}_4}^\top \boldsymbol{\Sigma}^{-1} \mathbf{t}_{\text{CH}_4}}
$$ (ftm-several-gases-eq-fake)

(ftm-several-gases-step-3)=
### Step 3: What's faked, and what does it cost?

| Gas | Noise of one pixel, by itself | In the joint fit | 1,000 ppm·m of it fake |
|:--|--:|--:|--:|
| CH₄ | 196 | 208 | — |
| CO₂ | 17,900 | 18,500 | −1.3 ppm·m of methane |
| H₂O | 338,000 | 346,000 | +0.04 |
| CO | 554 | 596 | **−103** |
| N₂O | 235 | 242 | +23 |

**Check the flare.** At the heart of the plume there are 3,650 ppm·m of methane. Nine molecules burn for each one that's left, so there are nine times as many of CO₂, 32,900, and twice that of water, 65,800. They fake $-0.0013 \times 32{,}900 = -43$ and $+2$ ppm·m. Next to 3,650 that's 1 %. **A flare's exhaust doesn't fool the methane filter.** You can have that worry back.

Why is the fake methane of CO *negative*, when both gases darken the same channels? Because the filter doesn't just add up darkness. To tell methane from ground it *subtracts* some channels from others, and CO lands on those that it subtracts. If the weights were methane's fingerprint and nothing else, CO would fake +134.

::::{figure}
:label: fig-ftm-several-gases-mixed

:::{anywidget} figures/several_gases.mjs
:css: figures/start.css

{
  "figure": "mixed",
  "alt": "Two sliders for carbon dioxide and carbon monoxide in the plume, and what methane reads by itself and in a fit with five gases. By itself it drifts below 1,000 as the other gases grow. In the joint fit it stays at 1,000, with a slightly wider bar"
}
:::

Push CO to 3,000. That would be a fire, not a flare.
::::

The joint fit holds at 1,000, for 6 % more noise. Nearly all of that price is for CO: methane with CO alone costs 5 %, with any other single gas less than 1 %.

**And can we *see* the CO₂?** Its noise is 18,000 ppm·m in one pixel, and the heart of our flare has 33,000. So it takes many pixels. With channels from 2,110 nm on, chapter 12's window, the noise is 600,000, and there's no hope. To see CO₂, go to its strong bands near 2,010 nm.

(ftm-several-gases-real)=
## Twelve real plumes

(ftm-several-gases-step-4)=
### Step 4: A test, and a puzzle

Now read the published plumes with methane, CO₂ and CO together. For comparison we put 35 plumes of *pure methane* into clean places all over the scene and read them in the same way. If our light model is right, real plumes of pure methane should look like the made ones.

::::{figure}
:label: fig-ftm-several-gases-real

:::{anywidget} figures/several_gases.mjs
:css: figures/start.css

{
  "figure": "real",
  "alt": "Carbon monoxide against methane, for 12 published plumes and 35 made ones. The made ones scatter around zero between -364 and 417 ppm m. The published ones all lie below zero, from -149 to -1,284, and most lie below every made one"
}
:::

Point at a plume. Then switch to CO₂.
::::

They don't. All twelve read **less than no** CO, from −149 to −1,280 ppm·m. The made plumes scatter between −364 and +417. Eleven of the twelve real ones lie below every made one.

Negative CO is nonsense, so this is a message about our model: **in the real plumes, something takes light in a pattern that these gases don't make.** Fitting all five gases doesn't help much: one plume, D, comes up to +14, and the other eleven stay between −360 and −1,270. [12.2](#ftm-target) had seen the same from another side, real plumes about 3 % darker beyond 2,230 nm than methane explains.

What is it? We don't know. Here's what we can say:

- It probably isn't the ground. In [12.2](#ftm-target) clean pixels right next to the plumes were off by 0.3 % at most.
- It isn't a smooth slope across the window. With one in the fit, all twelve read even less, −450 to −1,650.
- Gas that comes up with oil holds ethane, propane and heavier molecules, and they absorb here too. That would fit, and it's only a **guess**. We have no fingerprints for them, and testing it needs some.

**The CO₂ is a hint, no more.** Plume D reads +18,000 ppm·m, L +13,000 and J +6,900. The made ones lie between −13,700 and +5,600. D could be a flare. But one in a hundred clean patches of 9 by 9 pixels reads above 13,600, and the highest 37,500, all without a plume. So we wouldn't put it in a report.

**How does this change the methane?** The joint fit reads the methane of eleven of the twelve real plumes lower than the single filter does, for A 1,015 against 1,150 ppm·m. When a model lacks a gas, the joint fit spreads the error over the gases it has. More gases in the fit don't make it safe. They make it *testable*: a gas that reads impossible values tells you that something's missing. That alone is worth 6 %.

(ftm-several-gases-code)=
## The code

The block runs as it is, with two made-up fingerprints that overlap.

:::{dropdown} Two gases, apart and together
```python
import numpy as np

rng = np.random.default_rng(0)
B, N = 40, 20000
nm = np.linspace(0, 1, B)
methane = -2e-5 * (0.3 + np.sin(25 * nm) ** 2) * nm            # (B,), per ppm m
monoxide = -1e-5 * np.exp(-((nm - 0.75) / 0.1) ** 2)
M = np.stack([methane, monoxide], axis=1)                      # (B, gases)

ground = rng.normal(size=(N, 1)) * 0.1 + rng.normal(size=(N, B)) * 0.004
inverse = np.linalg.inv(np.cov(ground.T))
mean = ground.mean(0)

alone = methane @ inverse / (methane @ inverse @ methane)      # (B,)
both = np.linalg.solve(M.T @ inverse @ M, M.T @ inverse)       # (gases, B)
plume = ground + M @ np.array([1000.0, 1500.0])                # ppm m of each
print(f"methane by itself reads {((plume - mean) @ alone).mean():.0f} ± {(ground @ alone).std():.0f}")
for name, w in zip(("methane", "carbon monoxide"), both):
    print(f"together, {name} reads {((plume - mean) @ w).mean():.0f} ± {(ground @ w).std():.0f}")
```
:::

With real fingerprints, `unit_absorption_target(..., gas="CO")` gives a column of $\mathbf{M}$ for each gas that's in the tables.

(ftm-several-gases-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| we have all the gases | ethane, propane, smoke | impossible amounts of a gas that we do have | find the missing one, don't trust the rest |
| the fingerprints differ | two gases with like shapes | both noises explode | fit their sum, or finer channels |
| thin gas, straight lines | a strong flare | too little methane | the curve of [12.2](#ftm-target) |
| gas at the air's temperature | the flame itself glows and is hot | bright pixels at the source | leave them out |
| complete burning makes CO₂ and water | soot, CO | the ratio is off | measure CO as well |

If you remember one thing: **fit the gases together. It costs a little noise, and it tells you when your model is wrong.**

Next, in [13.8](#ftm-many-scenes), we learn a background from scenes that don't fit in memory.

(ftm-several-gases-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{x}$ | the logarithm of a pixel's light | $\mathbb{R}^{D_b}$ | — |
| $D_b$, $D_g$ | how many channels and gases | 69, 5 | — |
| $\mathbf{t}_g$ | the fingerprint of gas $g$ | $\mathbb{R}^{D_b}$ | (ppm·m)⁻¹ |
| $\mathbf{M}$ | the fingerprints side by side | $\mathbb{R}^{D_b \times D_g}$ | (ppm·m)⁻¹ |
| $\hat{\boldsymbol\alpha}$ | the gases that are read | $\mathbb{R}^{D_g}$ | ppm·m |
| $\mathbf{C}$ | the covariance of their errors | $\mathbb{R}^{D_g \times D_g}$ | (ppm·m)² |
| $\boldsymbol{\mu}$, $\boldsymbol{\Sigma}$ | the ground's mean and covariance | $\mathbb{R}^{D_b}$, $\mathbb{R}^{D_b \times D_b}$ | — |

:::

:::{dropdown} Words

- **Flare**: a flame that burns gas nobody collects.
- **Joint fit**: one fit for several unknowns.
- **Associated gas**: the gas that comes up with oil. It's mostly methane, with heavier molecules in it.
:::

`unit_absorption_target` and the light model are in radtrax. The joint fit is in the report and in the block above. The fits and the drawing code are in GeoBench, in [`reports/ftm-advanced-filters/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-advanced-filters). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The twelve plumes come with the scene, from Carbon Mapper.
