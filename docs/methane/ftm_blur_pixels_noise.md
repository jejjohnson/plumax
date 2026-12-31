---
title: "10.2 · Blur, pixels and noise"
subtitle: "Follow the methane · The instrument"
short_title: "10.2 Blur, pixels and noise"
description: "We put a plume of methane over a real piece of desert and take its picture. The lens blurs it, the sensor cuts it into squares, and the light comes with noise. Which of the three loses gas, and which only spreads it? Which pixel size is best, and how small a leak do you see in the end?"
label: "ftm-blur-pixels-noise"
date: "2026-12-31"
keywords: ["methane", "point spread function", "ground sampling distance", "pixel size", "signal-to-noise ratio", "photon noise", "matched filter", "detection limit", "GHGSat", "Sentinel-2", "radtrax", "plumax"]
abbreviations:
  ppb: parts per billion
  FWHM: full width at half maximum
---

+++ {"part": "abstract"}

A camera does three things to a plume, always in the same order. The lens blurs it, the sensor cuts it into squares, and the light brings noise. We do them one after the other to a leak of 1,000 kg/h over a real piece of the Algerian desert. The best pixel drops from 1,690 to 309 ppb, but the picture keeps its 92 to 93 kg all the way. So if you want to know *how much*, blur and pixels hardly hurt you. If you want to know *whether*, they do. Then we keep the telescope and vary the pixel, and find something odd: smaller pixels don't help. With 10 m the best one stands 10 times above the noise, with 60 m 31 times, and the plume as a whole hardly cares. In the end we hide leaks in noise and count how many we find again. Half are seen at 164 kg/h if you search for one bright pixel, and at 28 kg/h if you know the place and the wind.

+++

(ftm-blur-pixels-noise-problem)=
## The problem

You've a plume model. It gives you the column of methane at every point, smooth and exact. And you've a satellite picture, coarse and grainy. Before you compare the two, one of them has to change. **So what would the model's plume look like, if this satellite had taken its picture?**

It's the question you know from ocean altimetry. The sea level under the track is smooth, but the radar averages over a footprint of some kilometres, samples it once a second, and adds noise. Nobody fits a model of eddies to the raw numbers without that step in between. It's called the observation operator, and this page builds the one of a camera.

### Running example: a leak in the desert

The ground is a piece of a Sentinel-2 picture from 27 September 2024, 1.2 by 0.8 km of gravel and dunes near Hassi Messaoud in Algeria, in the infrared light around 2,200 nm where methane absorbs. The leak is ours, and so is the camera: 1,000 kg/h, a wind of 3 m/s, a blur of 30 m, and pixels of 25 m like GHGSat's.

::::{figure}
:label: fig-ftm-blur-pixels-noise-chain

:::{anywidget} figures/blur_pixels_noise.mjs
:css: figures/start.css

{
  "figure": "chain",
  "alt": "Two pictures of the same place. Above, the desert in infrared light, in which no plume can be seen. Below, the extra methane worked out from it: a bright streak from the leak to the right, blurred, in squares of 25 metres, with noise around it. The best pixel gets 309 parts per billion, 15 times the noise"
}
:::

Go through the steps from left to right. Then make the leak smaller, until you can't see it any more.
::::

The upper picture shows what the camera records, and the plume isn't in it. At its darkest it takes 9 % of the light away in the truth, and less than 2 % in a pixel. Between its dark and its bright parts the desert varies by ten times as much. We only see the plume because the camera also records a colour beside it, which methane leaves alone. Divide the one by the other, and the desert is gone. (How much light a band loses is [10.1](#ftm-spectral-response). Here we say that 1 % more methane takes 0.1 % of the light, which is made up. It's between Sentinel-2, with 0.05 %, and GHGSat, with 0.3 %.)

(ftm-blur-pixels-noise-idea)=
## The idea

**ELI5: a photo of a candle through a wet window.** The drops on the glass smear the flame out. It's no longer bright and thin, but wide and dim. No light got lost, though. Then you make a mosaic of it, with tiles in one colour each. Then somebody throws sand on it. From two metres away you still see that there was a candle, and you could even guess how bright it was. But where exactly the wick was, that's gone.

Blur and tiles *move* the gas, noise *hides* it. That's the whole page.

:::{prf:algorithm} From a model to a picture
:label: ftm-blur-pixels-noise-alg

**Input:** light on a fine grid, the width of the blur, the side of a pixel, the noise.

1. Blur: slide a small window over the picture and average with weights ([Step 1](#ftm-blur-pixels-noise-step-1)).
2. Pixels: take the mean over squares ([Step 2](#ftm-blur-pixels-noise-step-2)).
3. Noise: add a random number to each pixel ([Step 3](#ftm-blur-pixels-noise-step-3)).

**Output:** a picture that you may compare with the satellite's.
:::

(ftm-blur-pixels-noise-steps)=
## Step by step

(ftm-blur-pixels-noise-step-1)=
### Step 1: Blur

No lens makes a point out of a point. It makes a small spot, whose shape is the **point spread function** $P$. The picture is the truth $I$, with each point replaced by its spot:

$$
\begin{aligned}
(P * I)(i, j) &= \sum_{k, l} P_{kl}\, I(i - k, j - l) \\
\sum_{k, l} P_{kl} &= 1
\end{aligned}
$$ (ftm-blur-pixels-noise-eq-blur)

:::{prf:assumption} The spot is a round Gaussian, and the same everywhere
:label: ftm-blur-pixels-noise-a1
:enumerator: A1

$P$ depends on the distance alone, and its full width at half of its height is $w_P$.
:::

The second line of [Eq. %s](#ftm-blur-pixels-noise-eq-blur) is the important one. The weights add up to one, so nothing is lost. To see that without the edges we take the same leak in a picture 4.8 km long, with 426 kg in it, and look at it in pixels of 25 m, with the leak in the middle of a pixel:

::::{figure}
:label: fig-ftm-blur-pixels-noise-blurs

:::{anywidget} figures/blur_pixels_noise.mjs
:css: figures/start.css

{
  "figure": "blurs",
  "alt": "Two curves against the width of the blur, from 0 to 120 metres. The sum over all pixels stays at 100 percent. The best pixel falls to 65 percent at 30 metres and to 19 percent at 120 metres"
}
:::

Slide along the blur. The same leak, in a longer picture.
::::

A blur of 30 m takes a third of the best pixel, which was already a mean over 25 m, and one of 120 m takes four fifths. The sum doesn't move. That's why people who estimate rates add up the plume and don't trust its peak ([Chapter 19](#ftm-ch19)).

(ftm-blur-pixels-noise-step-2)=
### Step 2: Pixels

Uses [Step 1](#ftm-blur-pixels-noise-step-1).

A pixel adds up all the light that falls on a square with the side $W$:

$$
Y_{mn} = \frac{1}{W^2} \int_{\text{square } mn} (P * I)\, \mathrm{d}x\, \mathrm{d}y
$$ (ftm-blur-pixels-noise-eq-pixel)

If the whole plume went through one row of pixels, each of them would get $q / (u W)$, as in [10.3](#ftm-who-sees-what-step-1). For our leak that's 675 ppb. And we got 309. Where's the rest?

In the neighbours. The blur has pushed some of it into the rows above and below. And the leak isn't in the middle of its row, it happens to lie right between two of them:

::::{figure}
:label: fig-ftm-blur-pixels-noise-places

:::{anywidget} figures/blur_pixels_noise.mjs
:css: figures/start.css

{
  "figure": "places",
  "alt": "A map of one pixel. The colour at each place is what the best pixel of the picture gets if the leak sits there: 438 parts per billion if it's half way up, 330 at the upper and lower edge. Left or right makes hardly a difference"
}
:::

Move the leak inside its pixel.
::::

So the same leak gives 330 to 438 ppb in the best pixel, and only luck decides. (The running example gets a bit less than that, since its leak sits exactly on the line.) **If the wind blows along the rows, the formula $q / (u W)$ is the most that a pixel can get, not what it gets.**

(ftm-blur-pixels-noise-step-3)=
### Step 3: Noise

Uses [Step 2](#ftm-blur-pixels-noise-step-2).

Light comes in grains. If a pixel collects $N$ of them on average, it gets $N \pm N^{1/2}$. So the relative error is $N^{-1/2}$, and $s / n = N^{1/2}$ is the **signal-to-noise ratio**.

:::{prf:assumption} The noise is Gaussian, and each pixel has its own
:label: ftm-blur-pixels-noise-a2
:enumerator: A2

$$
\hat Y_{mn} = Y_{mn} + \varepsilon_{mn},
\quad \varepsilon_{mn} \sim \mathcal{N}(0, \sigma^2)
$$

$\sigma$ is 7 mmol/m² for a pixel of 25 m, which is 20.5 ppb. That's GHGSat's at its test releases [@ramier2026].
:::

Now look at the sum in the picture with noise. It's still about 92 kg, but only because we've left the noise out when we counted. With 1,536 pixels of noise it would be off by about 3 kg, for a leak that you can hardly miss. For a leak of 50 kg/h it would be off by more than half. That's why you draw a line around a plume before you add it up. And that line has its own problems ([Chapter 17](#ftm-ch17)).

:::{dropdown} Code: a plume through a camera

```python
import jax
import jax.numpy as jnp
from plumax.gauss_plume import power_law_width, unit_column
from radtrax.instrument import GroundSamplingDistance, PointSpreadFunction

jax.config.update("jax_enable_x64", True)
fine, pixel, fwhm = 5.0, 25.0, 30.0  # m
above, ppb = 0.0104, 1900.0  # the methane above every place, in kg/m2 and as a mixing ratio

# the plume: 1,000 kg/h, wind of 3 m/s to the right, on a grid of 5 m
x = (jnp.arange(240) + 0.5) * fine - 200
y = (jnp.arange(160) + 0.5) * fine - 400
along, across = jnp.meshgrid(x, y)
width = power_law_width(along, reference_width=76.0, width_exponent=0.92, reference_distance=1000.0)
extra = 1000 / 3600 / 3.0 * unit_column(along, across, width, pixel_size=fine)  # kg/m2
extra = extra[..., None]  # the camera wants (down, across, colours)

# the camera: continue the picture over its edges, blur, cut the edges off, take pixels, add noise
camera = PointSpreadFunction.gaussian(fwhm / fine, kernel_size=19)
half = 9
wide = jnp.pad(extra, ((half, half), (half, half), (0, 0)), mode="edge")
blurred = camera.apply(wide)[half:-half, half:-half]
seen = GroundSamplingDistance(round(pixel / fine)).apply(blurred)
noise = 7.0e-3 * 0.01604  # 7 mmol/m2 of methane
picture = seen + noise * jax.random.normal(jax.random.key(0), seen.shape)

for name, a, side in [("truth", extra, fine), ("blur", blurred, fine), ("pixels", seen, pixel), ("noise", picture, pixel)]:
    print(f"{name:7s} best pixel {a.max() / above * ppb:5.0f} ppb, all together {a.sum() * side**2:5.1f} kg")
```

It prints 1,692 ppb for the truth, 497 after the blur, 316 in pixels, and 92.6 kg three times. With noise it's a bit more or less. The live picture says 309 and 92, since it goes through the light, and the ground isn't equally bright everywhere ([a trap](#ftm-blur-pixels-noise-traps) below).
:::

(ftm-blur-pixels-noise-sizes)=
## Which pixel size is best?

Smaller, says [Eq. %s](#ftm-blur-pixels-noise-eq-pixel): the signal goes with $1 / W$. But a pixel that's half as wide collects a quarter of the light. So its noise goes with $1 / W$, too. Divide the two, and $W$ is gone. So the size shouldn't matter at all. But there's still the lens, and its spot stays 30 m wide, whatever you put behind it.

::::{figure}
:label: fig-ftm-blur-pixels-noise-sizes

:::{anywidget} figures/blur_pixels_noise.mjs
:css: figures/start.css

{
  "figure": "sizes",
  "alt": "Signal over noise against the side of a pixel from 10 to 200 metres, with the same blur of 30 metres. The curve of the best pixel rises from 10 at 10 metres to 21 at 25 metres and 31 at 60 metres, and then stays near 33. The curve of the whole plume falls slowly from 127 to 102. With noise from the electronics the whole plume rises from 47 to its best value, 113, near 80 metres, and the best pixel rises from 4 to 33"
}
:::

Same telescope, same time to look. Then switch on the noise of the electronics.
::::

This surprised me at first. **With the same telescope, smaller pixels make the best pixel worse, not better.** Pixels much smaller than the spot only cut it into pieces. Each piece has about the same methane in it, but less light. So the best pixel climbs from 10 times the noise at 10 m to 31 times at 60 m, about two spots wide. From there on the two $1 / W$ cancel, and it stays near 33.

If you use all pixels of the plume, the pieces are put together again. Then small pixels even win a bit, 127 against 102, since they know better where the plume is. But that's a factor of 1.2 for 400 times as many pixels.

And each time you read a pixel, the electronics add their own noise, whether there's much light in it or not. A small pixel has little light, so it suffers most. We've set that noise equal to the noise of the light at 25 m, which is made up. Then the whole plume has a best size, near 80 m, and at 10 m almost two thirds of what it knew is lost.

So why does GHGSat have pixels of 25 m, and see so much more than EMIT with 60? In [10.3](#ftm-who-sees-what-step-2) I said that small pixels help, and they do, if the noise of a pixel is *given*. GHGSat's is low because the satellite turns to keep looking at the same 12 km while it flies by, and collects light for much longer [@jacob2022]. It pays with the area that it covers. Nobody gets a small pixel for free.

(ftm-blur-pixels-noise-check)=
## Does it hold?

Now the whole chain, against a test with real gas. We make 400 pictures for each of 25 rates, with the leak at a random place in its pixel. Then we search for it in two ways, and set each way so that it cries wolf in one of 100 empty pictures.

- **One bright pixel.** You know nothing, and take the best of all 1,600 pixels.
- **The whole plume.** You know the place and the wind, and weigh each pixel with what the plume should put there. This is the idea of the matched filter of [Chapter 12](#ftm-ch12), used in space.

::::{figure}
:label: fig-ftm-blur-pixels-noise-releases

:::{anywidget} figures/blur_pixels_noise.mjs
:css: figures/start.css

{
  "figure": "releases",
  "alt": "The share of leaks that are seen against their rate, from 20 to 500 kilograms an hour. Weighing the whole plume sees half of them at 28, GHGSat's own releases say 95, and one bright pixel needs 164"
}
:::

The dashed curve is what GHGSat's team found with real gas.
::::

| | Half are seen at |
|---|--:|
| the whole plume, place and wind known | 28 kg/h |
| GHGSat's releases [@ramier2026] | 95 kg/h |
| one bright pixel, nothing known | 164 kg/h |

**The real satellite lies between the two.** We can't say from this why, but here's my guess. Its analysts knew where the valve was, so they do better than one bright pixel. But they look for a plume by eye and by its outline, not with a filter that knows its exact shape. And real plumes are torn into puffs, over ground that isn't even. So 28 kg/h isn't a promise, it's what noise alone would allow.

Not everything here is a test, though. We took the noise from GHGSat, but the blur is a guess, and the plume's width is a textbook value for open country.

(ftm-blur-pixels-noise-traps)=
## Two traps

**Blur the light, not the methane.** The camera averages light. A bright patch of sand sends more of it than a dark one, so its methane counts more. We did it both ways over our desert. In single pixels of the plume the difference goes up to 7 %, in the sum it's 0.3 %. Over a coast, with dark water next to bright sand, I'd expect much more.

**The edges get dark.** `PointSpreadFunction` thinks that outside of the picture there's nothing, so no light. With a blur of 1.2 pixels the outermost row loses 11 % of its light, and a corner 21 %. If you work out methane from one colour, that looks like a huge plume along the edge. Continue the picture over its edges first, blur, and cut them off again, as the code above does. (There's a reason for the zeros. With them the operator has a simple transpose, which a fit with gradients needs.)

(ftm-blur-pixels-noise-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#ftm-blur-pixels-noise-a1), the same round spot everywhere | the satellite moves while it looks, or shakes | plumes longer along the track | measure the spot on a sharp edge, such as a coast or a runway, and hand it over as `kernel` |
| [A2](#ftm-blur-pixels-noise-a2), each pixel has its own noise | stripes along the track, ground that looks like methane | plumes that follow roads and roofs | noise with neighbours that go together, [Chapter 13](#ftm-ch13) |
| [A2](#ftm-blur-pixels-noise-a2), the same noise everywhere | dark ground or water | everything glitters there | `SNRNoise`, whose noise goes with the signal |
| the plume is smooth | always | puffs and gaps | a mean of many looks, or [Chapter 6](#ftm-ch6) |

(ftm-blur-pixels-noise-which)=
## Which one to use

| You want to | Do |
|---|---|
| compare a model with a picture | blur, pixels, noise, in this order, on the light |
| know the rate | use the sum, not the peak |
| know if there's a leak at all | weigh the whole plume, if you know the wind |
| choose a satellite | don't look at the pixel alone. Ask for the noise of a pixel, and multiply the two. A pixel much smaller than the spot buys nothing |

If you remember one thing: **blur and pixels move the gas, and noise hides it.**

(ftm-blur-pixels-noise-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $I$ | the picture without a camera, light or methane | $\mathbb{R}_{\ge 0}^{H \times L}$ | that of the picture |
| $P$, $w_P$ | the spot of the lens, and its width at half of its height | $\mathbb{R}_{\ge 0}^{K \times K}$, $\mathbb{R}_{\ge 0}$ | —, m |
| $W$ | side of a pixel | $\mathbb{R}_{>0}$ | m |
| $Y$, $\hat Y$ | the picture in pixels, without and with noise | $\mathbb{R}^{M \times N}$ | that of the picture |
| $\varepsilon$, $\sigma$ | noise of a pixel, and its size | $\mathbb{R}$, $\mathbb{R}_{>0}$ | that of the picture |
| $N$ | grains of light in a pixel | $\mathbb{R}_{>0}$ | — |
| $s / n$ | signal-to-noise ratio | $\mathbb{R}_{>0}$ | — |
| $q$, $u$ | rate of the leak, and the wind | $\mathbb{R}_{>0}$ | kg/s, m/s |
:::

The camera is [radtrax's](https://jejjohnson.github.io/radtrax/), and the simulation and the drawing code are in GeoBench, in [`reports/ftm-instrument/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-instrument). The desert contains modified Copernicus Sentinel data of 2024.
