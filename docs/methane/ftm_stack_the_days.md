---
title: "34.3 · Faint but steady: stack the days, turn with the wind"
subtitle: "Follow the methane · the planet's plumes"
short_title: "34.3 Stack the days"
description: "A leak of 5 t/h is lost in the noise of TROPOMI on any single day. Turn every day of a year so that the wind blows the same way, average them, and it comes out. We measure how the noise falls at 60 quiet places, why it stops falling, and how to get rid of the ground's own pattern."
label: "ftm-stack-the-days"
date: "2027-01-02"
keywords: ["methane", "TROPOMI", "wind rotation", "oversampling", "cross-sectional flux", "landfill", "fixed pattern"]
---

+++ {"part": "abstract"}

On a single day TROPOMI can't see a leak of 5 t/h. But the leak is there every day, and the noise is a new one each time. So we stack the days. First we turn each picture until its wind blows to the right, or the plume would point somewhere else each time and average away. At quiet places with no known leak, the average of five days shows a false leak of 11 t/h. With 80 days it's 4.3, and then it stops falling: some ground looks like gas every day. We find this pattern by giving each day the wind of another day, and take it away. Then, at places where the wind turns enough, the false leak falls on, to 1.6 t/h with 160 days. A year over Buenos Aires gives 60 ± 6 t/h, where another study found 58. Four landfills in the United States give 3.6 ± 1.6 t/h on average, which is a hint and not a proof. A longer study says 3.3.

+++

(ftm-stack-the-days-problem)=
## The problem

The network of [34.1](#ftm-scan-the-world) looks at one tile of one day. It sees half of the leaks at some 40 t/h, and hardly any at 5. Most of the world's leaks are smaller, and a landfill of 5 t/h may leak like that for thirty years.

**Can we see a leak that no single day shows?**

### Running example: the world

We take every clear picture of TROPOMI in 2021 within 160 km of 68 places. Eight have a leak that others have measured: seven places with landfills and a coal mine. Within 200 km of the other 60 there's no plume in TROPOMI's list of 2021, and none in the catalogue of Carbon Mapper. They tell us what the method sees when there's nothing.

(ftm-stack-the-days-idea)=
## The idea

**ELI5: find a friend who whispers.** Your friend whispers one word, over and over, in a noisy bar. Once, you can't hear it. But if you lay a hundred recordings on top of each other, the noise of the bar blurs and the word stays. It only works if the word starts at the same moment in each recording. With gas, "the same moment" is the direction of the wind.

```
 Monday     Tuesday    Wednesday
   ╱           │          ╲
  ●            ●           ●
 wind ↗      wind ↑      wind ↖

  turn each one until the wind
  blows to the right, then average:

          ●━━━━━━━━━
```

If you have made composites of ocean eddies, you know this. There you shift each eddy to its centre and turn it along the background gradient. Skip the turning, and what's left is a round smudge.

:::{prf:algorithm} Stack the days
:label: ftm-stack-the-days-alg

**Input:** the site $\mathbf{x}_0$, and for each day $d$ the picture $\Delta X_d$ and the wind $\mathbf{U}_d$.

1. Leave out days with less than 2 m/s.
2. Turn each day's readings around the site until the wind blows to the right ([Step 1](#ftm-stack-the-days-step-1)).
3. Average, with more weight for days with a light wind ([Step 2](#ftm-stack-the-days-step-2)).
4. Add up the gas on lines across the wind: that's the leak $\widehat{Q}$.
5. Swap the wind directions between the days and do it again, 60 times. Take the mean away: that's the ground ([Step 4](#ftm-stack-the-days-step-4)).
6. Put a leak of your own into the same days, see what comes back, and divide by that share ([Step 5](#ftm-stack-the-days-step-5)).
:::

(ftm-stack-the-days-turn)=
## Turn, then average

(ftm-stack-the-days-step-1)=
### Step 1: Turn every day with its wind

Let $\mathbf{R}_d$ be the rotation that turns the wind of day $d$ to the right. The plain average is

$$
\overline{\Delta X}(\mathbf{x}) = \frac{1}{N_\text{day}} \sum_d \Delta X_d\!\left(\mathbf{x}_0 + \mathbf{R}_d^\top \mathbf{x}\right)
$$

Here $\mathbf{x}$ is a place on the new map, in km along and across the wind. In practice we don't turn pictures. We turn the middle of each reading, and drop its value into a cell of 7 km.

Here is a quiet place with a leak of 20 t/h that we put there ourselves, in 160 days of real readings:

::::{figure}
:label: fig-ftm-stack-the-days-turning

:::{anywidget} figures/stack_the_days.mjs
:css: figures/start.css

{
  "figure": "turning",
  "alt": "The average of 160 days over a quiet place with a leak of 20 tonnes an hour that we put there. Turned with the wind, a plume runs to the right of the source: 14 parts per billion at the source, 4 after some 30 kilometres and 2 at 60. Not turned, the map shows patches of the ground and no plume. Buttons show the same for eight real sites, among them Norte III near Buenos Aires with the strongest plume"
}
:::

The same days, turned and not turned, at the quiet place where the method works best. The circle marks the source. Try Madrid and Norte III.
::::

Press "not turned". The plume is gone, and now you see the ground.

Skip the turning, and the gas spreads over all directions. In a wind that comes from everywhere, about a tenth of the signal is left at 30 to 60 km. Real winds have favourites, so at our quiet places it's typically a third.

(ftm-stack-the-days-step-2)=
### Step 2: Which days count more?

The gas of a leak $Q$ is thinner in a strong wind. In a line across the wind there is $Q / U_d$. So we don't look for a mean picture, but for the one map $m$ that explains all days best, if day $d$ shows $m / U_d$. Least squares gives

$$
m(\mathbf{x}) = \frac{\sum_d \Delta X_d(\mathbf{x}) / U_d}{\sum_d 1 / U_d^2}
$$

It's a regression with one slope in each cell. A day with 3 m/s counts four times as much as one with 6 m/s, since its plume is twice as thick. Then the leak is the sum of $m$ across the wind:

$$
\widehat{Q} = \kappa \int m(x, y) \,\mathrm{d}y
$$

averaged over the lines from 7 to 56 km downwind. The $\kappa$ turns ppb into kg/m². We add up the seven cells within 21 km of the axis, and take away what's 35 to 63 km beside them.

**One assumption goes straight into the answer.** TROPOMI's files have the wind at 10 m. Gas rides higher up, where the wind is stronger. We let it travel 1.4 times as fast. That's our assumption for sunny middays. With 1.2, every leak on this page is 14 % smaller.

(ftm-stack-the-days-noise)=
## What averaging buys, and what it doesn't

(ftm-stack-the-days-step-3)=
### Step 3: The noise falls, and then it stops

At the 60 quiet places the truth is zero, or close to it. We average 5 days, 10 days and so on, and note the leak that we get. It's false, and this is how large it typically is:

::::{figure}
:label: fig-ftm-stack-the-days-noise

:::{anywidget} figures/stack_the_days.mjs
:css: figures/start.css

{
  "figure": "noise",
  "alt": "The typical false leak at quiet places against the number of days, both axes in powers. As it is, it falls from 10.6 tonnes an hour with 5 days to 4.9 with 40, 4.3 with 80 and 4.4 with 160. Without the ground's own pattern it falls along the line of one over the root of the days, from 10.1 to 3.4 with 40 and 1.6 with 160 days"
}
:::

The false leak at places without one. The dashed line is what random noise should do.
::::

| Days | As it is | Without the ground's pattern |
|---|---|---|
| 5 | 10.6 t/h | 10.1 t/h |
| 20 | 6.5 t/h | 4.8 t/h |
| 40 | 4.9 t/h | 3.4 t/h |
| 80 | 4.3 t/h | 2.7 t/h |
| 160 | 4.4 t/h | 1.6 t/h |

The last column needs a warning. It has only the 41 places where the wind turns enough that at least half of a leak comes back ([Step 5](#ftm-stack-the-days-step-5)), and it's divided by that share. At the other 19 the method doesn't work well. And only 19 places have 160 clear days at all, so the last row rests on few. Most of them are dry and bright. Over green, wet land the noise may be larger, and we haven't measured it.

Random noise falls like $1/\sqrt{N_\text{day}}$: four times the days, half the noise. But the blue line stops at about 4.4 t/h. From then on more days don't help.

That's the ground. A bright salt pan or a valley fools the retrieval a little, and it does so every day at the same place. **Averaging kills what changes. It keeps what stays, and a false pattern stays as well as a leak does.** In sea level maps it's the error of the geoid: you can average altimeter tracks for ten years, and it's still there.

(ftm-stack-the-days-step-4)=
### Step 4: Ask the days in the wrong order

How do you tell a leak from a pattern, if both are there every day? By the wind. The leak's gas turns with the wind, and the ground doesn't.

So give Monday the wind direction of Thursday, Thursday that of Sunday, and so on, and stack again. Each day keeps its own speed. The ground doesn't care. It looks just as before. But the plume is now smeared out. We do this 60 times with new swaps and take the mean. That's the ground's own pattern, and we subtract it. The orange line above is what remains, and it follows the law of random noise all the way.

It's the idea of a permutation test: break the link that you want to test, and see what's left.

(ftm-stack-the-days-step-5)=
### Step 5: Calibrate with a leak of your own

There's no free lunch. If the wind blows mostly from the west, a swapped day looks like the real one, and we take away part of the leak with the ground. How much?

We put a leak of 20 t/h at each quiet place. Its gas goes where the real wind blows, and we only know that wind roughly: we assume errors of 20° and 30 %. Then we stack as before:

| Of a leak of 20 t/h comes back | with the errors of the wind | with the true wind |
|---|---|---|
| as it is | 89 % | 99 % |
| without the ground's pattern | 53 % | 61 % |

So the method itself is right, and wrong winds cost a tenth, since plumes that are turned a bit wrongly leak out of the strip. Taking the ground away costs a good third. At places with a trade wind it costs much more. For each site we put in such a leak, look at what comes back, and divide by it. We do that with the wind as we're told it. How wrong it really is, we only guess, so we leave this tenth out of the numbers below.

(ftm-stack-the-days-real)=
## Eight real places

(ftm-stack-the-days-step-6)=
### Step 6: Landfills that no single day shows

::::{figure}
:label: fig-ftm-stack-the-days-sites

:::{anywidget} figures/stack_the_days.mjs
:css: figures/start.css

{
  "figure": "sites",
  "alt": "The leak from the average of 2021 at eight places, with a range for 9 of 10 cases. Norte III near Buenos Aires 60 tonnes an hour, Madrid 11, Sampson County 6.3, Casablanca 6.2, Hail Creek mine 4.5, Charlotte 3.9, Lee County 3.9 and Springhill 0.2. The ranges of the last six reach zero or nearly"
}
:::

The leak at eight sites, from the clear days of one year. Orange: the range stays above zero.
::::

| Site | Days | This page | Others say |
|---|---|---|---|
| Norte III, Buenos Aires | 115 | 60 ± 6 t/h | 58 for the city, 29 for the landfill [@maasakkers2022] |
| Landfills of Madrid | 62 | 11 ± 3 t/h | 7.1 ± 0.6 [@tu2022] |
| Sampson County | 64 | 6 ± 3 t/h | 3.4 ± 0.3 [@balasus2025] |
| Charlotte | 50 | 4 ± 3 t/h | 3.3 ± 0.2 [@balasus2025] |
| Lee County | 63 | 4 ± 3 t/h | 3.2 ± 0.5 [@balasus2025] |
| Springhill | 55 | 0 ± 3 t/h | 3.3 ± 0.5 [@balasus2025] |
| Casablanca | 124 | 6 ± 4 t/h | |
| Hail Creek, coal | 55 | 5 ± 7 t/h | 26 ± 3 [@sadavarte2021] |

The ± is one standard error. It has the noise and the luck of the days, and not the 1.4 of the wind.

- **Buenos Aires** stands out at once. Our number belongs to the whole city and not to the landfill. The strip is 49 km wide, and everything in it counts.
- **Madrid** is clearly there, 11 ± 3 t/h. It's a bit more than the other study says, which used several years.
- **The four landfills in the United States** are each too faint for a year: none stands out at three times the noise. Their mean is 3.6 ± 1.6 t/h, a little over twice its error. That's a hint and not a proof. It agrees with the 3.3 of the other study, which used five years of the same satellite. Stacking works for places just as it works for days, it only needs more of them.
- **Hail Creek** goes wrong, and you should know it. The published number comes from 32 days with a plume that one could see, two and three years earlier. We take all clear days, also those with a faint plume. Our guess is that this is part of the gap, together with the coast and the hills beside the mine. We haven't tested it.

(ftm-stack-the-days-step-7)=
### Step 7: What should you plan for?

With a false leak of $s$ after $N_0$ days, a leak $Q$ stands out at three times the noise after about

$$
N_\text{day} = N_0 \left(\frac{3\,s}{Q}\right)^2
$$

days, as long as the ground's pattern is gone and the wind turns enough. Take $s = 3.4$ t/h at 40 days. Then 20 t/h needs 10 to 20 days, 10 t/h some 40, and 5 t/h some 170 clear days. That's about three years over Madrid and one over the Sahara. A leak of 1 t/h would need 4,200 clear days, more than TROPOMI has lived. That's a job for a sharp satellite, [34.4](#ftm-tip-and-cue).

(ftm-stack-the-days-code)=
## The code

Everything above fits on one screen. We make 200 days of a leak of 5 t/h, a ground that shows the same false pattern every day, and noise of 12 ppb in each pixel. Then we stack.

:::{dropdown} Turn 200 days and average them
```python
import numpy as np

rng = np.random.default_rng(34)
leak, days = 5.0, 200  # t/h
km = np.arange(-98.0, 99.0, 7.0)
x, y = np.meshgrid(km, km, indexing="ij")  # km to the east and north of the leak
wind = 1.4 * rng.uniform(2, 7, days)  # m/s, as fast as the gas travels
way = rng.uniform(0, 2 * np.pi, days)  # where the wind blows to
ground = 8 * np.sin(x / 15) * np.cos(y / 20)  # ppb that are there every day


def plume(east, north, u, a):
    """ppb of a plume that opens by half a metre a second."""
    along = east * np.cos(a) + north * np.sin(a)
    across = -east * np.sin(a) + north * np.cos(a)
    wide = np.hypot(0.5 / u * np.maximum(along, 0), 3.5)
    line = leak / 3.6 / u / (np.sqrt(2 * np.pi) * wide * 1000)  # kg/m2
    return np.where(along > 0, line * np.exp(-0.5 * (across / wide) ** 2), 0) / 5.72e-6


sky = [plume(x, y, u, a) + ground + rng.normal(0, 12, x.shape) for u, a in zip(wind, way)]


def average(turn):
    """Least squares: what map m explains all days best as m / wind?"""
    top, below = np.zeros_like(x), np.zeros_like(x)
    for picture, u, a in zip(sky, wind, way):
        a = a if turn else 0.0
        i = np.rint((x * np.cos(a) + y * np.sin(a)) / 7).astype(int) + 14
        j = np.rint((-x * np.sin(a) + y * np.cos(a)) / 7).astype(int) + 14
        ok = (i >= 0) & (i < 29) & (j >= 0) & (j < 29)
        np.add.at(top, (i[ok], j[ok]), picture[ok] / u)
        np.add.at(below, (i[ok], j[ok]), 1 / u**2)
    return top / np.maximum(below, 1e-9)


m = average(turn=True)
lines = (km >= 7) & (km <= 56)
plume_side = m[lines][:, np.abs(km) <= 21].mean() - m[lines][:, (np.abs(km) >= 35) & (np.abs(km) <= 63)].mean()
print(f"leak {leak} t/h, from the average {plume_side * 49000 * 5.72e-6 * 3.6:.1f} t/h")
far = (np.hypot(x, y) >= 30) & (np.hypot(x, y) <= 60)
pure = [plume(x, y, u, a) for u, a in zip(wind, way)]
smudge = np.mean(pure, 0)[far].max()
turned = np.mean([plume(x, y, u, 0.0) for u in wind], 0)[far].max()
print(f"30 to 60 km away: {turned:.1f} ppb if turned, {smudge:.1f} ppb if not: {smudge / turned:.0%}")
```
:::

It says 4.9 t/h. With other random numbers you get anything from 4 to 7. Without the turn, 9 % of the plume is left at 30 to 60 km. Here the wind comes from everywhere, so the ground averages out by itself.

(ftm-stack-the-days-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a steady leak | the valve opens twice a year | a mean that no day ever had | find the days, [chapter 26](#ftm-ch26) |
| the wind at 10 m tells the way | hills, sea breeze | a plume that's too wide and too faint | winds from a model at the height of the gas |
| clear days are like all days | a landfill that leaks when it rains | the leak of sunny days | say so |
| the wind turns | trades, a valley | hardly anything comes back | the share of your own leak tells you |
| one source | a city, a gas field | the sum of all | a grid of sources, [chapter 33](#ftm-ch33) |

If you remember one thing: **average after you have turned the days, and it shows a leak that no day shows. But averaging only kills what changes. Swap the winds to see what the ground does on its own.**

Next: when a wide eye has found a place, where should a sharp one look? [34.4](#ftm-tip-and-cue).

(ftm-stack-the-days-words)=
## Words and symbols

:::{dropdown} Words

- **$\Delta X_d$**: the picture of day $d$, methane over the middle of the picture, in ppb.
- **$\mathbf{x}_0$**: the site.
- **$\mathbf{R}_d$**: the rotation that turns the wind of day $d$ to the right, $(2, 2)$.
- **$N_\text{day}$**: the number of days in the average.
- **$U_d$**: the speed at which the gas travels on day $d$, in m/s: 1.4 times the wind at 10 m.
- **$m$**: the map that explains all days best, in ppb m/s.
- **$\kappa$**: $5.72 \times 10^{-6}$ kg/m² for one ppb, at the pressure of sea level.
- **$\widehat{Q}$**: the leak from the average, in t/h.
- **$s$**: the typical false leak at a quiet place.
- **Quiet place**: at least 60 clear days in 2021, and no plume within 200 km in TROPOMI's list of 2021 or in Carbon Mapper's catalogue.
- **The ground's pattern**: what the average shows if each day gets the wind direction of another.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-planet-plumes/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-planet-plumes). It has modified Copernicus Sentinel-5P data of 2021, processed by SRON.
