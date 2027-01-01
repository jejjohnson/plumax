---
title: "10.1 · Spectral response: from a spectrum to bands"
subtitle: "Follow the methane · The instrument"
short_title: "10.1 Spectral response"
description: "Methane cuts thousands of thin dark lines into sunlight, and a satellite sees none of them by itself. It adds up the light in bands. We take the real lines of HITRAN, let the light through the air and a plume, and look at it with the bands of eight satellites. How much of a band's light does a plume take? And what goes wrong if you average first?"
label: "ftm-spectral-response"
date: "2026-12-31"
keywords: ["methane", "spectral response function", "band integration", "HITRAN", "Sentinel-2", "Landsat 8", "EMIT", "PRISMA", "Tanager-1", "TROPOMI", "MethaneSAT", "GHGSat", "radtrax", "plumax"]
abbreviations:
  ppb: parts per billion
  FWHM: full width at half maximum
---

+++ {"part": "abstract"}

A satellite doesn't see a spectrum. It sees a few numbers, and each of them is the light of a whole band of colours added up. So how much does a plume change such a number? We take the real lines of methane, water and CO₂, send sunlight down and up again through the air, and put a plume of 190 ppb in its way. It takes 0.5 % of the light of Sentinel-2's best band, 2.6 % of EMIT's best channel, and 10 % of TROPOMI's. Then we do it in the wrong order, and average the absorption before the light. It looks harmless, and it makes the plume look 1.3 to 1.5 times as strong as it is. In the end we ask what a narrow channel costs, how fine the spectrum has to be, and what happens if a channel sits a bit beside the place where you think it is.

+++

(ftm-spectral-response-problem)=
## The problem

You've computed a spectrum, with a value every 0.01 cm⁻¹. That's 134,000 colours in two windows, and it took a while. Your satellite gives you 13 numbers. **How do you get from the one to the other, and what gets lost on the way?**

If you've worked with sea surface temperature, you've met this before. The radiometer has a channel around 11 µm, not a thermometer. Nobody compares a model's temperature with the channel directly. You compute what the channel would've seen, colour by colour, and only then you add it up.

### Running example: a plume over the desert

The sun stands 36° away from straight up, the satellite looks straight down. In the air is what's always there: methane at 1,900 ppb, CO₂ at 425 ppm, and the water of a standard atmosphere. Near the ground we add a plume that would raise the average over the whole height by 190 ppb, so by a tenth. That's a strong plume, a bit more than half of what the best pixel of the leak in [10.2](#ftm-blur-pixels-noise) got. The lines are the real ones, from the HITRAN database [@hitran2024].

::::{figure}
:label: fig-ftm-spectral-response-windows

:::{anywidget} figures/spectral_response.mjs
:css: figures/start.css

{
  "figure": "windows",
  "alt": "The light that comes back from the ground between 2,060 and 2,388 nanometres, in percent. Hundreds of dark lines of methane, water and CO2 cut into it. Over it lies the response of Sentinel-2's band 12, a broad hill of 160 nanometres. For the narrow channels, such as TROPOMI's, the close-up shows single lines"
}
:::

Choose a satellite. For the narrow ones, take the close-up, or you'll hardly find them.
::::

Look at TROPOMI or GHGSat in the close-up, then go back to Sentinel-2. The one sits on two or three single lines. The other has hundreds of them under its hill, and most of its light goes through between the lines.

(ftm-spectral-response-idea)=
## The idea

**ELI5: a piano behind a wall.** Somebody plays, and on your side of the wall you've only got a few microphones. Each one hears a part of the keyboard, some keys well and some hardly, and it shows you one number: how loud it was. If one string is missing, a microphone for the whole left half of the keyboard won't notice. One for three keys will. But it hears much less sound, so you've to listen for longer.

The microphone's list, which key it hears and how well, is the **spectral response function**.

:::{prf:algorithm} From a spectrum to bands
:label: ftm-spectral-response-alg

**Input:** how strongly the air and the plume absorb at each colour, and the response of each band.

1. Light: work out what comes back, at each colour by itself ([Step 1](#ftm-spectral-response-step-1)).
2. Bands: average the light with the weights of the response ([Step 2](#ftm-spectral-response-step-2)).
3. Signal: divide by the same band without a plume ([Step 3](#ftm-spectral-response-step-3)).

**Output:** the share of the light that the plume takes, for each band.
:::

(ftm-spectral-response-steps)=
## Step by step

(ftm-spectral-response-step-1)=
### Step 1: Light, at each colour by itself

At one colour $\lambda$ there's nothing to average. The light gets weaker by the same factor in each layer, which is Beer and Lambert's law ([Chapter 8](#ftm-one-slab)):

$$
\begin{aligned}
L(\lambda) &= L_0\, \exp\!\big(-\tau_{\text{air}}(\lambda) - \Delta\, \tau_{\text{bg}}(\lambda)\big) \\
L_{\text{air}}(\lambda) &= L_0\, \exp\!\big(-\tau_{\text{air}}(\lambda)\big)
\end{aligned}
$$ (ftm-spectral-response-eq-light)

$\tau_{\text{air}}$ is the depth of all the air on the way down and up again. $\tau_{\text{bg}}$ is what the methane that's always there would absorb if all of it were near the ground, like the plume. And $\Delta$ is the plume, counted in this unit. For us $\Delta = 0.1$.

:::{prf:assumption} The light goes down and up, and the ground has one colour inside a band
:label: ftm-spectral-response-a1
:enumerator: A1

Nothing scatters the light on its way. $L_0$, the sun times the brightness of the ground, is the same for all $\lambda$ in a band.
:::

(ftm-spectral-response-step-2)=
### Step 2: Bands

Uses [Step 1](#ftm-spectral-response-step-1).

The band $b$ has a response $R_b(\lambda) \ge 0$. It reports the light, averaged with this weight:

$$
\begin{aligned}
\bar L_b &= \frac{\int R_b(\lambda)\, L(\lambda)\, \mathrm{d}\lambda}{\int R_b(\lambda)\, \mathrm{d}\lambda}
\approx \sum_g M_{bg}\, L(\lambda_g) \\
\sum_g M_{bg} &= 1
\end{aligned}
$$ (ftm-spectral-response-eq-band)

On a computer the integral is one matrix $M$, with a row for each band. That's all of `SpectralResponseFunction`. It isn't clever, and it's linear, so a fit with gradients gets its derivative for free.

:::{prf:assumption} We know the response
:label: ftm-spectral-response-a2
:enumerator: A2

For Sentinel-2 and Landsat 8 we use the measured curves of ESA and USGS, which radtrax brings along. For the other satellites it's a Gaussian with the published width.
:::

(ftm-spectral-response-step-3)=
### Step 3: Signal

Uses [Step 2](#ftm-spectral-response-step-2).

Nobody knows $L_0$ exactly. So we divide by the same band without a plume, and $L_0$ is gone:

$$
s_b = 1 - \frac{\bar L_b}{\bar L_{b,\text{air}}}
$$ (ftm-spectral-response-eq-signal)

This is the share of the band's light that the plume takes. Here it is for ten bands of eight satellites. For those with hundreds of channels we've taken the best one.

::::{figure}
:label: fig-ftm-spectral-response-signals

:::{anywidget} figures/spectral_response.mjs
:css: figures/start.css

{
  "figure": "signals",
  "alt": "Bars on a log scale: the share of the light that the same plume takes from each band. TROPOMI 10 percent, MethaneSAT 3.1, Tanager-1 and GHGSat 2.9, EMIT and PRISMA 2.6, Landsat 8's band 7 and Sentinel-2's band 12 0.5, Sentinel-2's band 11 0.08 and Landsat 8's band 6 0.07"
}
:::

The same plume of 190 ppb for all of them.
::::

**Between the first and the last bar lies a factor of about 160, for the same gas.** Sentinel-2 has to find half a percent in band 12. Remember the desert of [10.2](#ftm-blur-pixels-noise-problem), which varies by much more than that from one pixel to the next. That's why it needs a second band beside it, one that hardly sees methane, such as band 11.

Don't read the bars as a ranking of satellites, though. A bar says how strong the signal is, and nothing about the noise or the size of a pixel. TROPOMI wins here and has pixels of 5.5 by 7 km, in which the plume of a normal leak is thinned out to almost nothing ([10.3](#ftm-who-sees-what)).

(ftm-spectral-response-order)=
## The wrong order

There's a shortcut, and it's tempting. A band sees methane with an average strength, so average the absorption first, once and for all, and then use Beer and Lambert's law with that one number:

$$
s_b^{\text{wrong}} = 1 - \exp\!\Big(-\Delta \sum_g M_{bg}\, \tau_{\text{bg}}(\lambda_g)\Big)
$$ (ftm-spectral-response-eq-wrong)

::::{figure}
:label: fig-ftm-spectral-response-order

:::{anywidget} figures/spectral_response.mjs
:css: figures/start.css

{
  "figure": "order",
  "alt": "The share of the light that a plume takes against its size, from 6 to 5,700 parts per billion. The dashed curve of the wrong order lies above the right one everywhere. For Sentinel-2's band 12 and 1,800 parts per billion it's 6.0 instead of 4.3 percent, 1.40 times as much"
}
:::

Slide along the size of the plume, then try another satellite.
::::

For our plume the shortcut makes the signal 1.31 times too strong in Sentinel-2's band 12, 1.30 times in EMIT's channel and 1.49 times in Tanager-1's. If you turn a measured signal into methane with it, you report a quarter less gas than there is, and with Tanager-1 a third less. For thick plumes it's more. And nothing in the picture would tell you.

Where does it come from? I'd have said: from the curve of the exponential, so it should go away for a small plume. It doesn't. At 6 ppb it's still 1.30 times. The reason is the methane that's always in the air. **Where a line is strong, the air has already taken most of the light, so there's little left for the plume to take.** The average of the absorption doesn't know that. It counts the strongest lines the most, exactly those that are already dark.

We can test this. Take the same average, but weigh each colour with the light that's left there, $M_{bg}\, L_{\text{air}}(\lambda_g)$. Then the shortcut is right to about 1 % for our plume, in all ten bands. So if you need one number per band to be fast, use this one. It's still wrong for thick plumes, since these make their own dark lines. 1,800 ppb takes 4.3 % of band 12, and three times as much gas takes 11 %, not 13.

:::{dropdown} Code: three channels, and both orders

The lines are made up here, so you can run it without a download. They're about as dark as the real ones near 2,347 nm.

```python
import jax
import jax.numpy as jnp
import numpy as np
from radtrax.instrument import SpectralResponseFunction

jax.config.update("jax_enable_x64", True)
colour = np.arange(2320.0, 2374.0, 0.002)  # nm, fine enough to see each line

# 400 made-up lines, 0.12 nm wide. Averaged over all colours, the air's methane has a depth of 0.35
rng = np.random.default_rng(3)
place, strength = rng.uniform(2320, 2374, 400), rng.lognormal(0.0, 1.0, 400)
depth = sum(s / ((colour - p) ** 2 + 0.06**2) for p, s in zip(place, strength, strict=True))
depth = depth * 0.35 / depth.mean()
plume = 0.1  # 10 % more methane than the air has by itself

# three channels at the same place, from wide to narrow. Each row of `matrix` adds up to one
camera = SpectralResponseFunction(
    wavelengths_hr_nm=colour,
    band_centers_nm=np.array([2347.0, 2347.0, 2347.0]),
    band_widths_nm=np.array([8.8, 2.0, 0.3]),
    band_names=("8.8 nm", "2.0 nm", "0.3 nm"),
    srf_type="gaussian",
)

without = jnp.exp(-depth)  # the light that comes through the air, colour by colour
with_plume = jnp.exp(-depth * (1 + plume))  # and through the plume, too

right = 1 - camera.apply(with_plume) / camera.apply(without)  # the light first, then the band
wrong = 1 - jnp.exp(-plume * camera.apply(jnp.asarray(depth)))  # the band first
for name, r, w in zip(camera.band_names, right, wrong, strict=True):
    print(f"{name}: the plume takes {100 * r:.2f} %, in the wrong order {100 * w:.2f} %, {w / r:.2f} times")
```

It prints 2.74 % against 3.43 % for the channel of 8.8 nm, which is 1.25 times. For the two narrow ones it's 1.20 and 1.08 times, but that depends on which lines happen to be there.
:::

(ftm-spectral-response-width)=
## Wide or narrow?

Now build your own band. Where would you put it, and how wide?

::::{figure}
:label: fig-ftm-spectral-response-tune

:::{anywidget} figures/spectral_response.mjs
:css: figures/start.css

{
  "figure": "tune",
  "alt": "The share of the light that the plume takes, for a band of a chosen width at each place in the window. At 10 nanometres and 2,300 nanometres it's 1.9 percent. The curve has its peaks near 2,347 and 2,370 nanometres. In the other window, near 1.6 micrometres, a band of the same width gets at most 0.36 percent, at 1,666 nanometres"
}
:::

Move the band, and make it narrower. Watch the signal and the light.
::::

A narrow band can sit right on a line, so its signal grows. But it also collects less light, and with less light comes more noise. Which one wins?

Let's keep the light fixed. We take one window, and cut it into channels of the same width. All cuts collect the same light, some of them just sort it more finely. How well do all the channels *together* know the plume?

::::{figure}
:label: fig-ftm-spectral-response-widths

:::{anywidget} figures/spectral_response.mjs
:css: figures/start.css

{
  "figure": "widths",
  "alt": "Signal over noise of a whole window against the width of its channels, from 0.2 to 180 nanometres, relative to the finest channels with a known ground. Near 2.3 micrometres it falls from 100 to 67 percent if the ground's brightness is known, and from 74 percent to zero if it has to come from the same channels. Near 1.6 micrometres it falls to 41 percent, and to zero"
}
:::

Two questions in one picture: you know how bright the ground is, or you don't.
::::

**If you know how bright the ground is, width hardly matters** near 2.3 µm. One huge band of 180 nm would know 67 % of what 0.2 nm knows. But you never know the ground that well. If you've to find it from the same channels, you need some that see methane beside some that don't. Then you pay for width: channels of 9 nm, like EMIT's, know 44 % of what those of 0.2 nm know, and those of 4 nm 52 %. A window in one piece knows nothing at all, since a dark ground and a plume look the same to it.

Near 1.6 µm the methane is weaker and its lines stand apart from each other, so width costs more. That fits with MethaneSAT and GHGSat, which look there and have channels of 0.2 to 0.3 nm.

We've left one thing out: each channel also brings the noise of its electronics. With 0.2 nm you've 900 channels to read in the long window, and with 9 nm only 20. This pushes back towards wide.

(ftm-spectral-response-check)=
## Does it hold?

Two checks that you can do for your own satellite.

**Is the spectrum fine enough?** We leave out more and more colours, and look at how far the signal goes off:

| Step between two colours | Sentinel-2 B12 | EMIT | TROPOMI | GHGSat |
|---|--:|--:|--:|--:|
| 0.05 cm⁻¹ | 0.1 % | 0.3 % | 0.8 % | 0.9 % |
| 0.1 cm⁻¹ | 0.4 % | 1.0 % | 1.8 % | 2.6 % |
| 0.5 cm⁻¹ | 2 % | 4 % | 21 % | 39 % |
| 5 cm⁻¹ | 17 % | 39 % | 54 % | 103 % |

(1 cm⁻¹ is about 0.5 nm at 2.3 µm.) A wide band forgives a lot, since it averages over hundreds of lines, and the errors go up and down. A narrow one doesn't. With 0.05 cm⁻¹ all of them are right to 1 %.

Can't you be clever, and get the band from a few well chosen colours? We've tried that for Landsat's band 7 in [an older notebook of radtrax](https://jejjohnson.github.io/radtrax/band-integral-bq-pilot/), on made-up lines. With 32 colours each rule was off by 0.7 to 0.9 % of the *light*, also Bayesian quadrature, which fits a Gaussian process. That's more than the 0.5 % that our plume takes. There's no smooth curve between two colours that a clever rule could use. There are lines.

**Is the channel where you think?** Launch, heat and age move the channels a bit. We shift them, and look at how big a plume you'd see where there is none:

| Shift, share of the width | EMIT | Tanager | TROPOMI | GHGSat |
|---|--:|--:|--:|--:|
| 0.1 % | 1 | 2 | 1 | 2 |
| 1 % | 13 | 23 | 9 | 17 |
| 10 % | 130 | 230 | 92 | 170 |

(In ppb. Typical values over 21 channels around the best one.) A tenth of a channel is enough to make a false plume between half as strong as our real one and a bit stronger. It has a shape that gives it away, since a shift moves a whole column of the picture and not a streak behind a leak. So people fit the shift along with the methane, for each column of the sensor by itself.

What isn't tested here: we've used the same line database for the truth and for the bands. If HITRAN has a line wrong, both have it wrong. And we've got no real spectrum on this page.

(ftm-spectral-response-traps)=
## Two traps

**Wavelength or wavenumber.** Lines come on an even grid in wavenumbers, $\nu = 10^7 / \lambda$ with $\lambda$ in nm. Responses come in wavelengths. If you turn the grid over with `1e7 / nu[::-1]`, the steps are no longer even, and the colours have to be weighed with their step. `SpectralResponseFunction` does that by itself, as long as the wavelengths *grow*. Don't forget to turn the spectrum over, too. Otherwise you get a perfectly fine number, from the wrong end of the window.

**A band is not its middle.** Sentinel-2's band 12 is often called "the 2,190 nm band", and its width "180 nm". Make a box of these two numbers, and the signal of our plume comes out 19 % too weak. The quoted middle is 12 nm too far from methane's strong lines. Put the same box at 2,202 nm, where the measured band has its middle, and the error is gone. But to know that you need the measured table anyway. So use the measured table, `sentinel2_srf` or `landsat_srf`. It costs one line.

(ftm-spectral-response-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#ftm-spectral-response-a1), no scattering | dust, haze, thin cloud | too little or too much methane over whole areas | a model with scattering, or a second gas such as CO₂ as a ruler |
| [A1](#ftm-spectral-response-a1), one colour of the ground | carbonate, plastic, some roofs | plumes that look like buildings | many channels, and the ground's own spectrum, [Chapter 12](#ftm-ch12) |
| [A2](#ftm-spectral-response-a2), the response is known | the channels move after launch | stripes along the track | fit the shift for each column |
| [A2](#ftm-spectral-response-a2), a Gaussian | the real curve has long tails | dark lines look too shallow | the measured curve, as `custom_srfs` |

(ftm-spectral-response-which)=
## Which one to use

| You want to | Do |
|---|---|
| compare a model with a satellite | light at each colour first, then the bands |
| be fast, with one number per band | average the absorption, weighed with the light that's left. Only for thin plumes |
| use Sentinel-2 or Landsat 8 | the measured tables, not a box |
| use channels below 1 nm | a spectrum with steps of 0.05 cm⁻¹ or finer |

If you remember one thing: **first the light at each colour, then the average.**

(ftm-spectral-response-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\lambda$, $\lambda_g$ | wavelength, and the $g$-th one of the grid | $\mathbb{R}_{>0}$ | nm |
| $\nu$ | wavenumber | $\mathbb{R}_{>0}$ | cm⁻¹ |
| $L$, $L_{\text{air}}$ | light that comes back, with and without the plume | $\mathbb{R}_{\ge 0}^{G}$ | that of $L_0$ |
| $L_0$ | the same if the air were clear of all gas | $\mathbb{R}_{>0}$ | W/m²/sr/nm |
| $\tau_{\text{air}}$ | depth of the air, down and up | $\mathbb{R}_{\ge 0}^{G}$ | — |
| $\tau_{\text{bg}}$ | depth of one more background of methane, near the ground | $\mathbb{R}_{\ge 0}^{G}$ | — |
| $\Delta$ | the plume, in backgrounds of 1,900 ppb | $\mathbb{R}_{\ge 0}$ | — |
| $R_b$, $M$ | response of a band, and all of them as a matrix | $\mathbb{R}_{\ge 0}$, $\mathbb{R}_{\ge 0}^{B \times G}$ | — |
| $s_b$ | share of the band's light that the plume takes | $[0, 1]$ | — |
:::

The bands are [radtrax's](https://jejjohnson.github.io/radtrax/), and the code for the lines, the numbers and the figures is in GeoBench, in [`reports/ftm-instrument/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-instrument).
