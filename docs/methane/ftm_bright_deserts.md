---
title: "33.5 · Bright deserts, stripes: bias that looks like gas"
subtitle: "Follow the methane · the whole globe"
short_title: "33.5 Bright deserts, stripes"
description: "A satellite that reads 10 ppb too high over deserts makes an inversion invent gas in the Middle East and take it away in China and India. We push real errors of TROPOMI through the gain of an inversion, find a map of the ground in the gas, let the inversion learn that error on its own, and look at what stripes along the flight do to an average."
label: "ftm-bright-deserts"
date: "2027-01-02"
keywords: ["methane", "TROPOMI", "retrieval bias", "albedo", "striping", "atmospheric inversion", "variational bias correction", "GOSAT"]
---

+++ {"part": "abstract"}

Noise gets smaller when you average. Bias doesn't. And an inversion can't tell a wrong reading from gas. We take the gain of our inversion and push errors through it. Paint 10 ppb over North Africa and the Middle East, and 9 Tg of false sources appear, with 10 Tg of false sinks next door, mostly in China and India. The sum hardly moves, so nobody notices. Real errors look like that. TROPOMI's older product follows the brightness of the ground: over the brightest sand it reads 17 ppb lower than over land on average. We let the inversion learn that error along with the sources, and it finds nearly the right curve without ever seeing the corrected data. Then we look at stripes, and at an error that isn't the satellite's at all.

+++

(ftm-bright-deserts-problem)=
## The problem

A satellite measures light and turns it into methane ([chapter 15](#ftm-ch15)). That step makes mistakes, and some of them depend on the ground. Bright sand throws back a lot of light, dark forest little, and snow next to none in the band we use. If the fit doesn't get that quite right, you see a map of the ground in your methane.

In [33.1](#ftm-regions) we said that the readings are off by 8 ppb, with some company. That's a statement about *noise*: sometimes up, sometimes down. With many readings it goes away. An error that follows the ground is the same each day. A million pixels later it's still there.

You know this from altimetry. Waves make the sea surface look lower than it is, by a few per cent of their height. Average for ten years, and you get a beautiful map of where it's windy. It's called sea state bias, and if you forget it, you find currents that don't exist.

**What does an inversion do with an error that has a map?**

### Running example: one satellite, two products

There are two versions of TROPOMI's 2019. The operational product at the time, we'll call it "old", and the one corrected with the help of GOSAT [@balasus2023], which sees less but is steadier. We used the corrected one in [33.1](#ftm-regions). The difference between both shows us what a real satellite error looks like.

(ftm-bright-deserts-idea)=
## The idea

**ELI5: the bathroom scale.** Your scale shows two kilos too much when it stands on the carpet. Step on it a hundred times and take the mean. You're still two kilos too heavy. So you think it's the cake. To find out, you have to put the scale on the tiles as well, or write down for a while which floor you stood on.

```text
   sand  ░░░░░░░   error b, same
   forest ▓▓▓▓▓    every day
        │
        ▼
  ┌───────────┐  the gain G only
  │ δq = G b  │  knows one way to
  └─────┬─────┘  explain a ppb: gas
        ▼
  + false source over the sand
  − false sink next door
    sum: about right
```

The maths is one line. The answer is linear in the readings, so an error $\mathbf{b}$ in the readings moves the answer by

$$
\delta \hat{\mathbf{q}} = \mathbf{G} \, \mathbf{b} .
$$

You don't need the real sources for this, and you don't need the real data. If you have the gain, you can try any error you like.

:::{prf:algorithm} What would this error do to me?
:label: ftm-bright-deserts-alg

**Input:** an inversion with its gain $\mathbf{G}$, and a suspect.

1. Write the suspect as an error for each reading: 10 ppb over bright ground, for example.
2. Multiply by $\mathbf{G}$. That's the false gas ([Step 2](#ftm-bright-deserts-step-2)).
3. Compare it with the error bars of the inversion.
4. If it matters, give the error some knobs of its own, and let the data decide ([Step 4](#ftm-bright-deserts-step-4)).
5. Check that the knobs don't eat real sources.
:::

(ftm-bright-deserts-ground)=
## The ground in the gas

(ftm-bright-deserts-step-1)=
### Step 1: Look for the ground

::::{figure}
:label: fig-ftm-bright-deserts-bias

:::{anywidget} figures/bright_deserts.mjs
:css: figures/start.css

{
  "figure": "bias",
  "alt": "The old product minus the corrected one in 2019: lower than average over the Sahara, Arabia and the middle of Asia by 10 to 17 ppb, and higher over the sea. The map of brightness has the same shapes"
}
:::

Switch between the difference and the brightness of the ground. The mean difference is taken off.
::::

Over the year the old product is 7 ppb higher than the corrected one, as a mean. We took that off. What's left has a map: low over the Sahara and Arabia, high over the oceans. Now press the second button. It's the same map. That's the ground.

::::{figure}
:label: fig-ftm-bright-deserts-curve

:::{anywidget} figures/bright_deserts.mjs
:css: figures/start.css

{
  "figure": "curve",
  "alt": "The old product against the brightness of the ground: flat up to 25 per cent, then falling to 17 ppb below the mean where 57 per cent of the light comes back. The learned curve follows it"
}
:::

Orange is the real difference. We get to blue in Step 4.
::::

Sorted by brightness it's even clearer. Up to a quarter of the light, not much happens. From there it goes down, and for the brightest sand, which throws back more than half, the old product is 17 ppb below the mean over all ground. (The dark sea is left out here.)

So how large is that? A strong source region stands out by some 20 ppb.

(ftm-bright-deserts-step-2)=
### Step 2: Push it through

Before we use the real error, let's play with one. Say the satellite reads 10 ppb too high over North Africa and the Middle East. (Our Middle East is a large box that reaches up to Kazakhstan.)

::::{figure}
:label: fig-ftm-bright-deserts-paint

:::{anywidget} figures/bright_deserts.mjs
:css: figures/start.css

{
  "figure": "paint",
  "alt": "A map with two painted regions and the sources they make: plus 6.1 Tg in the Middle East, plus 1.1 in North Africa and tropical Africa, minus 4.9 in East Asia and minus 3.3 in South Asia"
}
:::

Click on regions to paint them, and pull the slider. The bars show gas that isn't there.
::::

The inversion invents 6 Tg in the Middle East and 1 each in North Africa and tropical Africa. That's no surprise. The air over these places has more, so there has to be a source.

But now it has a problem. The wind carries this false gas on to India and China. There the satellite reads correctly and doesn't see it. So the inversion takes it away again: 5 Tg less from East Asia, 3 less from South Asia. Together that's 9 Tg of false sources and 10 Tg of false sinks. **The sum stays right, and the map is wrong downwind of the error.** If you only check the total of the globe, you'll never find it.

Is that a lot? The error bar for the Middle East is ±6 Tg. So a bias of 10 ppb eats all of it. And it's as large as it is *because* we don't trust a single reading much. An inversion that believes each pixel does far worse. In the contents page of this series we have a small one with 18 bands of latitude, and there the same 10 ppb make 37 Tg.

What if the satellite read 10 ppb too high everywhere, over land and sea? Nearly nothing would happen, and that's on purpose. We gave the inversion an offset for the satellite that may bend with latitude. An error that's the same everywhere goes in there. (In the figure you can only paint land, so the coasts make an edge.)

(ftm-bright-deserts-step-3)=
### Step 3: Who votes for a source?

Each row of the gain belongs to one source. Put on a map, it shows which readings speak for it, and which speak against it.

::::{figure}
:label: fig-ftm-bright-deserts-votes

:::{anywidget} figures/bright_deserts.mjs
:css: figures/start.css

{
  "figure": "votes",
  "alt": "The votes for North Africa: readings over North Africa and the Atlantic west of it speak for more gas, and readings east and south of it speak against it"
}
:::

Move the slider through the sources, and look at which places vote for them.
::::

For North Africa the votes come from North Africa itself and from the sea to the west of it, since the trade winds blow that way. Just around that it's blue. If those places read higher, there has to be *less* gas from North Africa. So an inversion lives on differences. It compares the air over a source with the air next to it, as you did by hand with the plume and its background in [chapter 19](#ftm-ch19).

That tells you which errors are dangerous. An error that's the same on both sides cancels. One with an edge where the source has an edge, like a desert next to a green coast, goes right in.

(ftm-bright-deserts-step-4)=
### Step 4: Let the inversion learn the error

Now the real thing. What does our answer for 2019 look like with the old product?

::::{figure}
:label: fig-ftm-bright-deserts-ways

:::{anywidget} figures/bright_deserts.mjs
:css: figures/start.css

{
  "figure": "ways",
  "alt": "The sources of 2019 with the old product next to the answer with the corrected one: most are inside the range, but the Middle East goes from 40 to 33 Tg or 35"
}
:::

Four ways to do it. The blue dots never change, they're the answer of 33.1.
::::

With the old product and offsets by latitude, the Middle East gets 33 Tg instead of 40, and the wetlands of tropical America get 70 instead of 63. Some sources gain 18 Tg in all, and others lose 22. But the sum only goes from 580 to 575.

Could we have noticed without the corrected product? Yes, and this is the good news. Look at the error again: it follows the brightness of the ground. We know that brightness for each reading. So we give the inversion six more knobs, an offset at six levels of brightness with straight lines in between, and we let it find them along with the sources. Weather centres do this every day with their satellites, and call it variational bias correction.

Now go back to the [curve in Step 1](#fig-ftm-bright-deserts-curve). The blue line is what it learned. It never saw the corrected product. It only saw that when the ground gets brighter, the readings don't fit the model, and that no source could fix that. It finds −16 ppb for the brightest ground, and the corrected product says −17.

Does it help the sources? Some. The Middle East goes from 33 back to 36, and all changes, up and down, fall from 40 Tg to 30. It isn't a cure. The old product has other errors too, ones that don't follow the brightness.

And does it eat real gas? That's the risk. If all sources sat on sand, an offset for sand could swallow them. So we tested it. We put 20 Tg more into the Middle East in a made-up world. The inversion without these knobs finds 15.8 of them, and with the knobs 15.7. Nothing gets lost, since there's bright ground without sources in many places.

(ftm-bright-deserts-more)=
## Two more suspects

(ftm-bright-deserts-step-5)=
### Step 5: Stripes

TROPOMI looks down with a row of a few hundred detectors, side by side, and flies over the land like a broom. If one of them reads a bit high, it paints a stripe along the whole flight.

::::{figure}
:label: fig-ftm-bright-deserts-stripes

:::{anywidget} figures/bright_deserts.mjs
:css: figures/start.css

{
  "figure": "stripes",
  "alt": "Pixels over Algeria on five days in July with thin stripes along the flight. Typical height 5.5 ppb in strips of 5 km, and still 3.0 in strips of 40 km. The corrected product has less than half"
}
:::

The upper part shows single pixels over Algeria and its neighbours. Below: how much is left if you average over wider strips.
::::

On the first day, 2 July, the stripes of the old product are typically 5.5 ppb high, when we cut the scene into strips of 5 km along the flight. Over the five days it's 3.5 to 6.1. In the corrected product it's 2.4 to 2.8.

Does it average away? If stripes knew nothing of each other, strips of 40 km would have 1.7 ppb left on that day, as the dashed line says. They have 3.0. On 8 July it's 3.9 against 1.9. So neighbouring stripes hang together, and they go away more slowly than noise. What's left in the corrected product does go away like noise, or faster. Beyond 40 km we can't tell. To see the stripes at all, we first took off everything that's wider than some 100 km, and a wide stripe went with it.

Should we worry? That depends on what you do with it. Our boxes of 400 km have ten such strips side by side, and a month has many flights. But look for a single plume of 10 or 20 km, as in [chapter 18](#ftm-ch18), and a stripe of 6 ppb is as strong as what you're looking for. Then you take the median along each stripe off first. The same error can be harmless on one scale and a disaster on another.

(ftm-bright-deserts-step-6)=
### Step 6: When it isn't the satellite

Here's the last suspect, and it's us. In [32.5](#ftm-what-it-sees-step-3) we found that our stratosphere holds too much methane near the poles. In [33.1](#ftm-regions) we put the satellite's guess there instead. What if we hadn't known?

Press "our own stratosphere" in [the first figure](#fig-ftm-bright-deserts-bias). Without that repair the satellite seems to have 28 ppb less than we do at 58° N, and next to nothing less at the equator. That's larger than any error of the satellite, and it's a smooth map from equator to pole.

If we feed that to an inversion without offsets, it says 606 Tg instead of 580, where some sources gain 45 Tg and others lose 19. With offsets by latitude it's 587, with 9 up and 2 down. So the same knobs that we gave the satellite catch most of our own mistake. That's nice. It's also a warning. The inversion calls it "offset of the satellite", but it can't know whose fault it is. **A bias is only ever a difference between two things, and either one can be wrong.**

(ftm-bright-deserts-code)=
## The code

Four regions in a row with wind, one of them a desert, and a satellite that reads lower where it's bright.

:::{dropdown} Push an error through the gain, then learn it
```python
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from gaussx_infer import linear_gaussian_update

jax.config.update("jax_enable_x64", True)
BOXES = 60
place = jnp.arange(BOXES, dtype=float)
source = jnp.repeat(jnp.eye(4), BOXES // 4, axis=1)       # four regions of 15 boxes
H = jnp.exp(-jnp.abs(place[:, None] - place - 1.0) / 3.0) @ source.T / 3.0   # ppb for a Tg
bright = jnp.where(source[2] > 0, 0.5, 0.15) + 0.05 * jnp.sin(place)         # a desert
bias = -40.0 * (bright - 0.15)                            # the brighter, the lower   [ppb]
noise = lx.DiagonalLinearOperator(jnp.full(BOXES, 3.0**2))
truth = jnp.array([4.0, -3.0, 0.0, 2.0])                  # Tg, more or less than the maps
seen = H @ truth + bias + 3.0 * np.random.default_rng(0).normal(size=BOXES)


def invert(H, sigma):
    prior = lx.DiagonalLinearOperator(jnp.asarray(sigma) ** 2)
    zero = jnp.zeros(len(sigma))
    return linear_gaussian_update(zero, prior, lx.MatrixLinearOperator(H), noise, seen).mean


# the gain is the slope of the answer with the readings: push the error through it
gain = jax.jacfwd(
    lambda y: linear_gaussian_update(
        jnp.zeros(4), lx.DiagonalLinearOperator(jnp.full(4, 25.0)), lx.MatrixLinearOperator(H), noise, y
    ).mean
)(seen)
plain = invert(H, [5.0] * 4)
learned = invert(jnp.column_stack([H, jnp.ones(BOXES), bright]), [5.0] * 4 + [10.0, 100.0])
print("truth           ", truth)
print("gain times error", (gain @ bias).round(1))
print("taken as it is  ", plain.round(1))
print("error learned   ", learned[:4].round(1))
print(f"its slope: {learned[5]:.0f} ppb, truth -40")
```
:::

It prints:

```text
truth            [ 4. -3.  0.  2.]
gain times error [-0.1  0.3 -8.   0.9]
taken as it is   [ 3.4 -2.8 -7.3  3.3]
error learned    [ 2.9 -3.8  2.1  1.6]
its slope: -50 ppb, truth -40
```

The third region is the desert, with no change in its sources. `jax.jacfwd` gives the gain, and the second line says what the error alone does: −8 Tg for the desert. The fit that takes the readings as they are finds −7.3 there. With two more unknowns, an offset and a slope with brightness, it's 2.1, and the truth is 0. The slope comes out as −50 ppb for a ground that goes from black to white, and the truth is −40. It isn't perfect, since there's only one desert here to learn from.

(ftm-bright-deserts-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the error follows something we know | clouds, dust, thin ice | a map in the misses that you can't name | plot the misses against all you have: angle, water, aerosol |
| knobs for the error don't eat sources | all bright ground has oil fields | a region that goes quiet | put in known gas and see if it comes back |
| a second satellite is right | it has its own errors | both agree, and both are off | ground stations that look at the Sun (TCCON) |
| the offset belongs to the satellite | the model has a wrong stratosphere | a smooth offset from equator to pole | ask a plane or a balloon |

If you remember one thing: **before you believe a new source, push the errors you know through the gain, and see if they draw the same map.**

Next: [33.6](#ftm-late-peak) uses all of this for the largest natural source, and asks when the wetlands breathe out.

(ftm-bright-deserts-words)=
## Words and symbols

:::{dropdown} Words

- **$\mathbf{b}$**: the bias, an error for each reading that doesn't average away, in ppb.
- **$\mathbf{G}$**: the gain of the inversion, in Tg a year for a ppb. $\mathbf{G}\mathbf{b}$ is the false gas.
- **Brightness (albedo)**: the share of sunlight that the ground throws back, here near 2.3 µm.
- **Operational product**: what the ground segment of the satellite made at the time. Newer versions have corrections for bright ground, too.
- **Blended product**: TROPOMI corrected with GOSAT by machine learning.
- **Stripes**: errors that belong to single detectors, and so follow the flight.
- **Variational bias correction**: to learn the error of an instrument in the same fit as everything else.
:::

Both products come with the blended TROPOMI+GOSAT files [@balasus2023] and contain modified Copernicus Sentinel data [2019]. How much bias an inversion can stand is discussed by @qu2021 and @houweling2017. All numbers come from GeoBench, [`reports/ftm-invert-the-planet/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-invert-the-planet).
