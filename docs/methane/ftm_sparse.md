---
title: "13.5 · Sparse, positive and albedo-corrected"
subtitle: "Follow the methane · find the gas"
short_title: "13.5 Sparse and positive"
description: "Hardly any pixel holds gas, and none holds less than nothing. Put both into the filter and its maps look beautifully clean. We check what that does to the leaks you find and to the kilograms you report: nothing for the first, and harm for the second."
label: "ftm-sparse"
date: "2027-01-01"
keywords: ["methane", "matched filter", "sparsity", "L1", "soft threshold", "positivity", "albedo", "MAG1C", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

A matched filter reads negative gas in half of all clean pixels. We know better: gas can't be negative, and nearly all pixels hold none. A price on every ppm·m puts that in, and the error of a pixel falls from 199 to 54 ppm·m. But it's the clean pixels that got better. At the same number of false finds, the map shows exactly the same leaks as before. And the mass is now wrong: a leak of 230 kg/h reads at 38 % of its gas. Without the price, but with a floor at zero, a leak of 100 kg/h reads at 191 %. We also repair the other simplification, that dark and bright ground show gas equally, and find that the logarithm of chapter 12 had done it already.

+++

(ftm-sparse-problem)=
## The problem

The filter of [12.1](#ftm-matched-filter) treats each pixel by itself and believes any number. So a clean desert reads +200 here and −200 there, and half of the map shows negative methane.

We know two things that the filter doesn't. **Gas is never negative. And it's rare:** of the 194,240 pixels in our desert, the twelve published plumes cover a few percent.

There's a third thing. Gas takes a *share* of the light. Over dark ground the same gas takes less light in absolute numbers, so a filter on plain light reads too little there.

**What happens if we tell the filter?**

You know this from compressed sensing, or from any fit with an L1 penalty: most coefficients are zero, so you charge for the ones that aren't.

### Running example: a desert scene

The oil field near Deir ez-Zor from chapter 12: 56 channels, the logarithm of the light, a zero for each detector column. One clean pixel has a noise of 199 ppm·m. We look at four of the published plumes, H to K, and at 40 leaks that we put into clean ground, in a wind of 3 m/s.

(ftm-sparse-idea)=
## The idea

**ELI5: a clerk with a fee.** Everybody who wants to report gas has to pay a fee of 200. People with nothing much to say stay at home, and the office is quiet. But the ones who come have 200 less when they leave. If you only want to know *who came*, that's fine. If you add up what they brought, it isn't.

:::{prf:algorithm} A filter that charges
:label: ftm-sparse-alg

**Input:** the readings $\hat\alpha_i$ of a matched filter, and their noise $\sigma$.

1. Set everything below a price to zero, and take the price off the rest ([Step 1](#ftm-sparse-step-1)).
2. Or set the price anew for each pixel, low where there's a lot of gas ([Step 2](#ftm-sparse-step-2)).
3. Check what that does to finds and to mass, separately ([Step 3](#ftm-sparse-step-3)).
4. Account for the brightness of each pixel, if you filter plain light ([Step 4](#ftm-sparse-step-4)).
:::

(ftm-sparse-price)=
## A price for gas

(ftm-sparse-step-1)=
### Step 1: Few pixels hold gas

Write the matched filter as a fit. Find the gas that explains the pixel best, pay for each ppm·m, and don't go below zero:

:::{important} The fit with a price

$$
\begin{aligned}
J(\alpha_i) &= \tfrac{1}{2} \Vert \mathbf{x}_i - \boldsymbol{\mu} - \alpha_i \mathbf{t} \Vert^2_{\boldsymbol{\Sigma}^{-1}} + \beta \, \alpha_i
\\
\alpha_i^\star &= \max(\hat\alpha_i - \lambda,\, 0)
\\
\lambda &= \beta \sigma^2
\end{aligned}
$$ (ftm-sparse-eq-soft)

$J$ is the cost, and $\alpha_i^\star \geq 0$ is where it's lowest. $\hat\alpha_i$ is the plain reading, $\sigma$ its noise, and $\lambda$ the price in ppm·m.
:::

**Where does the short answer come from?** As a function of $\alpha_i$, the first part is a parabola with its lowest point at $\hat\alpha_i$ and a curvature of $1/\sigma^2$. Add the price, a straight line with the slope $\beta$, and the lowest point moves to $\hat\alpha_i - \beta\sigma^2$.

Read it again, because it's the key to this page. **All the thinking about sparse plumes ends in one subtraction**, done after the plain filter. No pixel learns anything from its neighbours.

::::{figure}
:label: fig-ftm-sparse-rule

:::{anywidget} figures/sparse.mjs
:css: figures/start.css

{
  "figure": "rule",
  "alt": "What is kept against what the filter reads, both in noises. With one price of 1 noise everything below 1 becomes zero and the rest is lowered by 1. With a price that is set again the curve climbs quickly back to the reading, so that 5 noises become 4.8"
}
:::

Move the price.
::::

(ftm-sparse-step-2)=
### Step 2: A price that knows better

One price for all takes the same from a pixel with a lot of gas as from one with a little. So set it anew for each pixel, from what the last round read there:

$$
\lambda_i = \frac{\lambda_0 \, \sigma}{\alpha_i^\star + \sigma}
$$ (ftm-sparse-eq-again)

A pixel with no gas pays the full $\lambda_0$, here 3 noises. One with 10 noises of gas pays about a quarter of a noise. Repeat twenty times. This is *reweighted L1*. Foote and colleagues use it for methane, with positivity and the brightness of Step 4, in a method called MAG1C [@foote2020]. Theirs learns the background again in each round. Ours here keeps it, to see the price alone. [13.4](#ftm-two-passes) did the other half.

::::{figure}
:label: fig-ftm-sparse-maps

:::{anywidget} figures/sparse.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "The plumes H to K. As it is, the map is speckled in orange and blue around the plumes. Above zero, the blue is gone. With a price of 1 noise most of the speckles go too. With a price of 3 noises only the cores of the plumes are left"
}
:::

Which one would you put on a slide? And which one would you measure?
::::

(ftm-sparse-count)=
## Finds and kilograms

(ftm-sparse-step-3)=
### Step 3: What did we gain?

**The error of a pixel.** It falls from 199 ppm·m to 54 with a price of one noise. That sounds like a filter that's four times better. But nearly every pixel is clean, and the best guess for a clean pixel is zero. Guess zero *everywhere*, and you'd have a fine score too.

**The leaks that are found.** Lower the line by the price, so that the clean desert has ten false finds again. The finds are then **the same pixels, every one**. They have to be: subtracting the same number from each reading doesn't change their order. The price that's set again doesn't change the order either. Only when the price is above the line you'd have drawn anyway, here 2.6 noises, does something change. A price of 3 loses pixels that no line can bring back.

**The mass.** This is where it hurts. To get a leak rate you add up the gas in the plume ([chapter 18](#ftm-ch18)). So look at the sum:

::::{figure}
:label: fig-ftm-sparse-mass

:::{anywidget} figures/sparse.mjs
:css: figures/start.css

{
  "figure": "mass",
  "alt": "The share of a leak's gas that is read, against the leak from 100 to 3,000 kilograms an hour. As it is, it stays at 89 to 95 percent. Not below zero starts at 191 percent and falls to 89. A price of 1 noise gives 38 to 77 percent, a price of 3 noises 0 to 56, and the price set again 7 to 81"
}
:::

Pick a rule. The band holds 8 of 10 leaks.
::::

| | Leak of 100 kg/h | 234 | 838 | 3,000 | Clean pixels read, ppm·m | Error of a pixel, 100 kg/h |
|:--|--:|--:|--:|--:|--:|--:|
| **as it is** | 95 % | 93 % | 89 % | 89 % | 0 | 199 |
| not below zero | 191 % | 122 % | 92 % | 89 % | 74 | 133 |
| price of 1 noise | 42 % | 38 % | 56 % | 77 % | 14 | 54 |
| price of 3 noises | 0 % | 4 % | 20 % | 56 % | 0.2 | 21 |
| price set again | 7 % | 17 % | 46 % | 81 % | 2 | 37 |

The middle leak of 40 in each cell. Only the first row is honest at every size. What it lacks, about a tenth, is the plume in its own background ([13.4](#ftm-two-passes)).

**Cutting at zero isn't harmless.** The noise goes up and down, and only the downs are cut. So every clean pixel now reads +74 ppm·m on average. A plume's outline holds many nearly clean pixels, and they all add up. It's like averaging rain forecasts after you've set every negative anomaly to zero.

:::{tip} When to use which
Use the sparse map to **look**. Add up the mass from the plain readings, inside an outline that's drawn generously. Our 89 to 95 % use the true outline of each leak. An outline from the same noisy map adds an error of its own, which we didn't measure here.
:::

(ftm-sparse-bright)=
## Bright and dark ground

(ftm-sparse-step-4)=
### Step 4: Gas takes a share

Methane takes, say, 1 % of the light in a channel. On bright ground that's a lot of light, on dark ground a little. A filter on plain light has one fingerprint, made for the average brightness. So divide by how bright the pixel is:

$$
\begin{aligned}
\hat\alpha_i^{\text{corrected}} &= \frac{\hat\alpha_i}{r_i},
& r_i &= \frac{\mathbf{y}_i^\top \boldsymbol{\mu}_y}{\boldsymbol{\mu}_y^\top \boldsymbol{\mu}_y}
\end{aligned}
$$ (ftm-sparse-eq-albedo)

$\mathbf{y}_i$ is the light of the pixel, $\boldsymbol{\mu}_y$ the average light, and $r_i$ is 1 for average ground.

::::{figure}
:label: fig-ftm-sparse-ground

:::{anywidget} figures/sparse.mjs
:css: figures/start.css

{
  "figure": "ground",
  "alt": "What 1,000 ppm m reads on ground from 82 to 113 percent of the average brightness. With the light it climbs from 797 to 1,113. With the light over its brightness it is 978 to 986, and with the logarithm 993 throughout. The second view shows the noise: on the darkest ground it is 253, 397 and 272"
}
:::

Then look at the noise. The correction isn't free.
::::

Plain light reads 1,000 ppm·m as 797 on the darkest eighth of this desert and as 1,113 on the brightest. Divided by $r_i$ it's 978 to 986. The logarithm gives 993 everywhere, since 1 % less light lowers $\ln y$ by 0.01, however large $y$ is.

On the darkest ground the division also blows up the noise, from 253 to 397. For *finding* leaks that's a step back: 229 kg/h against 192 without the correction. The logarithm gets 195, a tie with the plain light, and it has the right numbers as well. **So filter the logarithm, and forget about $r_i$.** That's [12.2](#ftm-target) again, from another side.

(ftm-sparse-code)=
## The code

The block runs as it is. Three hundred pixels of 20,000 hold gas.

:::{dropdown} Four ways to read the same numbers
```python
import numpy as np

rng = np.random.default_rng(0)
noise = 200.0                                                  # ppm m, of one pixel
gas = np.zeros(20000)
gas[:300] = rng.exponential(500, 300)                          # few pixels hold gas
reading = gas + rng.normal(size=gas.size) * noise


def soft(x, price):
    return np.maximum(x - price, 0)


again = np.maximum(reading, 0)
for _ in range(20):
    again = soft(reading, 3 * noise**2 / (again + noise))      # a low price where there is gas
for name, x in {
    "as it is": reading, "not below zero": np.maximum(reading, 0),
    "price of 1 noise": soft(reading, noise), "price set again": again,
}.items():
    error = np.sqrt(np.mean((x - gas) ** 2))
    print(f"{name:17s} error {error:4.0f} ppm m, clean pixels read {x[300:].mean():6.1f}, "
          f"the plume {x[:300].sum() / gas.sum():4.0%}")
```
:::

(ftm-sparse-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| few pixels hold gas | a landfill, a basin, a broad plume | its thin parts vanish | a low price, or none |
| the price is the same kind of noise everywhere | a city | dark ground pays too little | the noise of each kind, [13.1](#ftm-clusters) |
| pixels don't know each other | always wrong for plumes | speckles that one look would drop | a prior that plumes hang together, [chapter 16](#ftm-ch16) |
| the background stays as it is | strong plumes | a tenth or more is missing | learn it again, [13.4](#ftm-two-passes) |
| no channel is dark | water, shadow | the logarithm explodes | plain light there, or mask it |

If you remember one thing: **a price makes a map easier to look at. It doesn't find more, and it takes from what you weigh.**

Next, in [13.6](#ftm-heavy-tails), we give up the bell curve.

(ftm-sparse-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{x}_i$, $\mathbf{y}_i$ | the logarithm of a pixel's light, and the light | $\mathbb{R}^{D_b}$ | —, mW m⁻² nm⁻¹ sr⁻¹ |
| $\boldsymbol{\mu}$, $\boldsymbol{\Sigma}$ | the ground's mean and covariance | $\mathbb{R}^{D_b}$, $\mathbb{R}^{D_b \times D_b}$ | — |
| $\mathbf{t}$ | methane's fingerprint | $\mathbb{R}^{D_b}$ | (ppm·m)⁻¹ |
| $\hat\alpha_i$, $\alpha_i^\star$ | the plain reading, and the one after the price | $\mathbb{R}$, $\mathbb{R}_{\geq 0}$ | ppm·m |
| $\sigma$ | the noise of a plain reading | 199 | ppm·m |
| $J$ | the cost of an amount of gas | $\mathbb{R}_{\geq 0}$ | — |
| $\beta$ | the price in the fit | $\mathbb{R}_{\geq 0}$ | (ppm·m)⁻¹ |
| $\lambda$, $\lambda_i$, $\lambda_0$ | the price for a reading | $\mathbb{R}_{\geq 0}$ | ppm·m |
| $r_i$ | the brightness of a pixel over the average | $\mathbb{R}_{>0}$ | — |

:::

:::{dropdown} Words

- **Sparse**: nearly all entries are zero.
- **L1 penalty**: a price that grows in proportion to the size.
- **Soft threshold**: cut off what's below the price, and lower the rest by it.
- **Albedo**: the share of the light that the ground sends back.
:::

radtrax has no sparse filter yet, so ours is in the report and in the block above. The fits and the drawing code are in GeoBench, in [`reports/ftm-advanced-filters/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-advanced-filters). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The plumes H to K come with the scene, from Carbon Mapper.
