---
title: "11.2 · Reference day, scale factor, and what fools them"
subtitle: "Follow the methane · find the gas"
short_title: "11.2 The reference day"
description: "The same method that finds a leak in the desert finds 39 tonnes an hour of methane over Spanish fields where there is none. We measure what the choice of the other day costs, what the scale factor listens to, and which surfaces imitate a plume."
label: "ftm-reference-day"
date: "2026-12-31"
keywords: ["methane", "Sentinel-2", "MBMP", "reference image", "scale factor", "false plumes", "irrigated fields", "surface artefacts", "structure function", "radtrax"]
abbreviations:
  MBMP: multi-band multi-pass, two bands on two days
  MBSP: multi-band single-pass, two bands on one day
---

+++ {"part": "abstract"}

In [11.1](#ftm-two-bands) we compared two bands on two days and saw a leak in the desert. It looked easy. Here we take the same method to irrigated fields in the north of Spain, where there's no leak at all. With a reference from five days before, a pixel scatters by 41,000 ppm·m, against 2,400 in the desert, and the map has room for a leak of 39 t/h that doesn't exist, in a wind of 3 m/s. With a reference from two months before it's worse than using no reference. We look at three choices that you make each time: which day to compare with, which pixels set the scale factor, and what to do about ground that changes. Then we look at two traps that the desert has too: a flame, and gas in the reference.

+++

(ftm-reference-day-problem)=
## The problem

The method of 11.1 makes one promise about the ground: *whatever colour a pixel has, it keeps it until the other day*. A desert keeps it. A field doesn't. It's ploughed, sown, watered, it grows, it's cut, and then it all starts again.

It's the same in an ocean analysis. You take yesterday's field as the background, and look at the difference with today's data. In a quiet gyre that's fine. At a front that moves, the difference is full of things that have nothing to do with the error you're looking for.

So: **which day should you compare with, and how wrong can it go?**

### Running example: a farmland scene

- **The fields.** 4 by 4 km of irrigated land near Binéfar, in the north-east of Spain. We picked the 31 days of 2024 that Sentinel-2A or 2B saw without a cloud. We know of no large leak there, so *everything* we find is false.
- **The desert.** The same size of frame around the leak of [11.1](#ftm-two-bands), to compare with.

Here's MBMP on two of these days. You can choose both.

::::{figure}
:label: fig-ftm-reference-day-fields

:::{anywidget} figures/reference_day.mjs
:css: figures/start.css

{
  "figure": "fields",
  "alt": "A map of 1.6 kilometres of fields, with the methane that MBMP reads for 23 July against 18 July 2024. Whole fields are deep orange, others are blue, with sharp straight and round edges. A second view colours the fields by how much greener or browner they got in the same five days, and the same shapes come back"
}
:::

Pick two days. Then press *what happened to the plants*.
::::

Nobody would call these shapes plumes. They have the edges of fields, and one has a round edge, like the ones that turning sprinklers leave. But the numbers are huge. And a computer that looks for orange blobs doesn't know about sprinklers.

(ftm-reference-day-idea)=
## The idea

**ELI5: find the difference.** Two pictures, five differences. It's a fun game when both pictures show the same room. Now somebody moved all the furniture between the two, and you have to find the missing cup. You want the second picture to be taken a minute after the first. And if the room is always busy, you want many pictures, so that you know what usually moves.

:::{prf:algorithm} Choosing what to compare with
:label: ftm-reference-day-alg

**Input:** a day with a suspected leak, and the other passes of the year.

1. Keep the passes that are close in time, have no cloud, and look like the same season ([Choice 1](#ftm-reference-day-lag)).
2. Check that they have no gas and no flame in them ([Traps](#ftm-reference-day-traps)).
3. Fit the scale factors on pixels that are empty and didn't change ([Choice 2](#ftm-reference-day-frame)).
4. Average over the references that are left, or draw a line between the day before and the day after ([Choice 3](#ftm-reference-day-more)).

**Output:** a map of the gas, and the size of the leaks that the ground can fake in it.
:::

(ftm-reference-day-lag)=
## Choice 1: how far apart?

Write the signal of 11.1 for a pixel without gas. All that's left is the change of its colour. With $q = \ln (R_{12} / R_{11})$, the logarithm of the band ratio,

:::{important} What's left without gas
$$
\begin{aligned}
s(t, t') &= q(t') - q(t) + \ln \frac{c'}{c}
\end{aligned}
$$ (ftm-reference-day-eq-left)
:::

Look at it again, and you know this object. The scatter of $q(t') - q(t)$ against the time between the two is a **structure function**, the thing we use for currents and temperatures. It starts small, grows with the lag, and flattens out once the two days have forgotten each other.

So we took all pairs of days, over the fields and over the desert, and measured it.

::::{figure}
:label: fig-ftm-reference-day-lag

:::{anywidget} figures/reference_day.mjs
:css: figures/start.css

{
  "figure": "lag",
  "alt": "The scatter of a pixel in parts per million metre against the days between two pictures, on logarithmic axes. Over the desert it stays near 2,400 to 3,100. Over irrigated fields it climbs from 41,000 within five days to above 300,000 at two or three months, crosses a dashed line at 204,000 for no reference at all, drops below it again at four to seven months, and ends near it"
}
:::

Each dot is a pair of days. Point at a lag, and switch to the leaks that aren't there.
::::

| Days between the two | Scatter over fields | Scatter over the desert | Largest false leak over fields, in a wind of 3 m/s |
|:--|--:|--:|--:|
| up to 5 | 41,000 ppm·m | 2,400 ppm·m | 39 t/h |
| 6 to 10 | 57,000 | 2,500 | 63 t/h |
| 11 to 20 | 93,000 | 2,600 | 79 t/h |
| 21 to 40 | 176,000 | 2,700 | 87 t/h |
| 41 to 70 | 306,000 | 2,900 | 101 t/h |
| 71 to 120 | 319,000 | 3,000 | |
| 121 to 200 | 158,000 | 3,100 | |
| 201 to 320 | 230,000 | 3,000 | |
| *no other day, two bands only* | *204,000* | *10,500* | |

The scatter here is half the width that holds the middle 68 % of the pixels. In [11.1](#ftm-two-bands-leak) it was a standard deviation, and the desert was seen on one day by Sentinel-2A. Here it's the usual one of many days, and some are from 2B, which sees less of the gas. That's why the last number isn't the 7,400 of 11.1.

There's a lot in this table:

- **The desert hardly forgets.** A reference from half a year ago is only a quarter worse than last week's.
- **The fields forget in weeks.** Between about 40 and 120 days apart, a reference is *worse than none*. Then the two days have almost nothing in common, and you've only added the scatter of the second to that of the first.
- **Then they remember a little.** Around half a year it gets better again, and then worse. So it's no plain decay. A yearly cycle of the crops would look like that, but we didn't check what grew there.
- **The best reference over fields is still 17 times worse than in the desert.** No choice of day fixes that.

@varon2021 ran into it at their second site, a compressor station in Turkmenistan. References from a December gave much worse maps than references from July and August, and they blame the ground that changes.

(ftm-reference-day-false)=
**What does "largest false leak" mean?** A scatter in ppm·m is hard to picture, so we asked the map directly. We slid a plume over the middle 2.4 km of it, in eight wind directions, and asked at each place: how big a leak fits best here? The largest answer is the leak that somebody would report. The table has the usual pair of days. In the desert it's 1.3 t/h. All of this is for a wind of 3 m/s, and twice the wind makes it twice the leak. That's why Sentinel-2 works there for big leaks, and not for big leaks between fields.

:::{note} Is 39 t/h a fair number?
It's the worst place of a whole frame, and nobody would report it with the shape of a field around it. A careful person, or a good network, throws most of these out. Take it as what the *numbers* alone can't rule out.
:::

(ftm-reference-day-frame)=
## Choice 2: who sets the scale factor?

The scale factor $c$ makes the two bands agree over the picture ([11.1](#ftm-two-bands-step-2)). So every pixel in the sum has a vote, and a pixel under the plume votes that B12 is dark everywhere. The result: zero moves down into the plume, and the whole leak gets smaller.

How much depends on how much of the picture is plume. We hid a leak of 10 or 50 t/h in the desert and cut the frame smaller and smaller.

::::{figure}
:label: fig-ftm-reference-day-frame

:::{anywidget} figures/reference_day.mjs
:css: figures/start.css

{
  "figure": "frame",
  "alt": "The share of the leak's mass that is read, against the width of the picture from 0.6 to 4 kilometres. With scale factors from every pixel it is 77 percent in the smallest frame and above 90 percent beyond 1.6 kilometres. With empty pixels only it stays between 95 and 100 percent"
}
:::

Point at a width, and change the leak.
::::

In a frame of 600 m, a leak of 10 t/h covers 23 % of the pixels, and we read 77 % of its mass. So look once, take away what looks like gas with a rim around it, and fit again. That gives 97 %. In `radtrax` the first look goes through `background_mask`, and the second fit gets its result as `mask`.

**Over fields there's a second problem.** The fit is a line through the origin, so bright pixels pull harder than dark ones. In a desert of one colour that's fine. Over fields the bright pixels are another kind of ground, and the line follows *them*. We checked where the usual pixel ends up. It should be at zero. In the desert it's within 0.05 %. Over the fields it's typically 3 % off, and up to 7.5 %. A plume of 1,000 ppm·m is 0.3 %.

The cure is one line. Take the middle of all the log ratios, the median, in place of the line:

$$
\begin{aligned}
\ln c &= - \operatorname{median}_i \, \ln \frac{R_{12,i}}{R_{11,i}}
\end{aligned}
$$ (ftm-reference-day-eq-median)

and for two days, the median of the difference between them. Each pixel has one vote, whatever its brightness. That's what all numbers for fields on this page use.

(ftm-reference-day-more)=
## Choice 3: more than one other day

**The day before and the day after.** Draw a straight line in time between the pass before and the pass after, and compare with that. Even if a field changes haphazardly, like a random walk, the day in the middle is closer to the line than to either end. Over the fields we could try that on 17 days:

| Compared with | Scatter over the fields |
|:--|--:|
| the pass before | 41,000 ppm·m |
| the pass after | 41,600 ppm·m |
| a line between the two | **28,300 ppm·m** |

It beat both on 14 of the 17 days. A random walk would leave 71 % of the scatter, and we got 69 %. It's the simplest form of what an oceanographer would call a smoother. The price is that you have to wait for the next clear pass, so it's no use for an alarm.

**The mean of several days.** In the desert the changes from day to day are mostly haphazard, so averaging helps. One reference leaves 2,200 ppm·m, two leave 1,800, five leave 1,600 and nine leave 1,500. It stops there, because the day you look at has its own scatter, and no average takes that away.

(ftm-reference-day-fools)=
## What fools it: plants, water and the plough

Why does a field that changes look like methane, of all things? Because of water. Leaves are full of it, and liquid water absorbs more at 2.2 µm than at 1.6 µm. So when a field turns green, or is watered, B12 drops against B11. That's exactly what methane does.

Look at the first figure once more with that in mind. For pairs of neighbouring clear days, at most ten days apart, the change in greenness and the false gas go up and down together. The usual rank correlation is 0.78.

That's bad news and good news. The good news is that greenness shows up in *other* bands, which methane doesn't touch. So they can tell on the field. We tried two ways, for pairs at most ten days apart:

| What we do | Scatter of the signal | Pixels left |
|:--|--:|--:|
| nothing | 7.5 % | all |
| keep pixels where the greenness and B11 changed by less than 20 % | 4.1 % | 65 % |
| … by less than 10 % | 3.3 % | 34 % |
| … by less than 5 % | 2.8 % | 12 % |
| fit the change in B04, B8A and B11, and take it off | 3.5 % | all |

Throwing pixels away works and costs you most of the map. Predicting the change from the other bands halves the scatter and keeps everything. That's the door to [chapter 14](#ftm-ch14). One warning: B11 sees a little of the gas, so a fit on it takes a little of the plume along.

Even then 3.5 % is left, and the desert has 0.5 %.

(ftm-reference-day-traps)=
## Two traps that the desert has too

(ftm-reference-day-gas)=
### Gas in the reference

A leak that runs for ten months leaks on your reference days as well. What MBMP shows is the *difference* of two plumes.

::::{figure}
:label: fig-ftm-reference-day-ghosts

:::{anywidget} figures/reference_day.mjs
:css: figures/start.css

{
  "figure": "ghosts",
  "alt": "The plume of 20 November 2019 against four references. Against 4 October, before the leak, it stands alone. Against 5 November a blue plume points in another direction. Against 30 November, when the wind blew the same way, more than half of it is gone. Against the middle of ten days it is nearly whole and the ground is calmer"
}
:::

Change the reference. Blue is the plume of the other day.
::::

| 20 November against … | The plume holds |
|:--|--:|
| 4 October, before the leak | 1,090 kg |
| 30 November, the wind blew the same way | 380 kg |
| the middle of 10 days with the leak running | 970 kg |

With another wind the second plume lies somewhere else, as a blue ghost. That's ugly, and on most days nearly harmless. With the same wind it lies on top, and two thirds of the leak vanish without a trace.

The last row is the way out when you have no clean day. The wind turns, so at each pixel most days are clean. Take the **median** over ten of them, pixel by pixel. It loses 11 % of the mass here, and it makes the ground calmer too: 1,600 ppm·m of scatter in place of 2,200.

(ftm-reference-day-flames)=
### A flame

Flames are *bright* at 2.2 µm. On the day itself, a flame is a pixel with less gas than none, like the one at the end of [11.1](#fig-ftm-two-bands-season). But put it in the **reference**, and it turns around: the day you look at is now darker than the reference, and darker means gas.

It happened to us. 26 September 2019 looks like a perfect reference, before the leak and without a cloud. But 1.1 km to the east of our source a small flame was burning on that day. Whoever takes it as a reference finds a leak of about 12 t/h there, 9.6 to 13.5 from day to day. Pairs without that day give 0.7 to 2. The 1.3 t/h above leaves it out.

It's easy to catch if you look. The pixel had a reflectance of 1.46 in B11 and 1.40 in B12, more than a white sheet of paper. In the visible nothing was special.

(ftm-reference-day-code)=
## The code

`scale_factor` fits the line through the origin, and `background_mask` grows a first look into a mask. The median is a line of NumPy.

The block runs as it is. Its made-up picture is mostly dark crops that stay the same, with a plume over them. At the lower edge there's a bright field, which got a little wet since the reference day.

:::{dropdown} Three scale factors, and where they put zero
```python
import numpy as np
from radtrax.retrieval.mbmp import background_mask, mbmp_log_signal, scale_factor

rng = np.random.default_rng(1)
n = 120
noise = lambda size: 1 + size * rng.standard_normal((n, n))
per_1000 = 0.0030                              # signal of 1,000 ppm·m, two bands

# 1. a plume, and a picture of dark crops with one bright field                          (n, n)
y, x = np.mgrid[0:n, 0:n] - np.array([60, 20])[:, None, None]
width = 2 + 0.15 * np.clip(x, 0, None)
plume = np.where(x >= 0, 100 / width * np.exp(-0.5 * (y / width) ** 2), 0.0)
field = np.broadcast_to(np.arange(n)[:, None] >= 105, (n, n))  # the lowest eighth of the rows
B11_ref = np.where(field, 0.55, 0.25) * noise(0.05)
B12_ref = B11_ref * np.where(field, 0.85, 0.50) * noise(0.01)

# 2. later: the field got wet, so its B12 dropped by 2 %, and there is the plume
B11 = B11_ref * noise(0.003)
B12 = B12_ref * np.where(field, 0.98, 1.0) * noise(0.003) * np.exp(-per_1000 * plume)
s = np.asarray(mbmp_log_signal(B11, B12, B11_ref, B12_ref))    # no scale factors yet   (n, n)

# 3. three ways to say where zero is
line = lambda mask: float(np.log(scale_factor(B12, B11, mask) / scale_factor(B12_ref, B11_ref, mask)))
first = s - line(None)
empty = background_mask(first, threshold=14 * per_1000)         # True without a plume   (n, n)
zeros = {
    "a line, every pixel": line(None),
    "a line, empty pixels": line(empty),
    "the median, empty pixels": float(np.median(s[empty])),
}

inside = (plume > 1) & ~field
for name, zero in zeros.items():
    gas = (s - zero) / per_1000
    print(f"{name:25s} the crops read {1000 * np.median(gas[empty & ~field]):6,.0f} ppm·m, "
          f"the field {1000 * np.median(gas[empty & field]):6,.0f}, "
          f"the plume {gas[inside].sum() / plume[inside].sum():.2f} of its mass")
```
:::

The line follows the one bright field and puts zero in the wrong place for everything else, so most of the plume is lost. The median stays with the many. But look at the field: it reads nearly 6,000 ppm·m that aren't there, and no single number can put both kinds of ground at zero. That's what [chapter 13](#ftm-ch13) is for.

(ftm-reference-day-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the ground keeps its colour | sowing, rain, a harvest | gas in the shape of a field | a closer day, or the day before *and* after |
| the same season means the same ground | a reference from the same month last year | another crop on the same field | compare the other bands first |
| the reference has no gas | a leak that doesn't stop | a blue ghost, or a leak that's too small | a median over days with other winds |
| the reference has no flame | flares, small fires | a round, strong "leak" that never moves | look for B12 above 1 |
| one scale factor for all | two kinds of ground in the picture | one of them sits below or above zero | a factor for each kind |
| one curve fits both satellites | Sentinel-2A against 2B | the wrong amount of gas, by about a quarter, if you read the other one's curve | the curve of the satellite that saw the leak |

If you remember one thing: **before you believe a leak, run the method on two days without one.** What you find there is the size of leak that this place can fake.

Next comes [chapter 12](#ftm-ch12), where a satellite with hundreds of bands makes this problem much smaller.

(ftm-reference-day-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t$, $t'$ | the day we look at, and the reference day | | day |
| $R_{11}$, $R_{12}$ | what the satellite reports in B11 and B12, as a reflectance | $\mathbb{R}_{>0}$ | — |
| $q$ | the logarithm of $R_{12} / R_{11}$, the colour of a pixel | $\mathbb{R}$ | — |
| $s$ | the signal, how much darker than expected | $\mathbb{R}$ | — |
| $c$, $c'$ | the scale factors of the day and of the reference | $\mathbb{R}_{>0}$ | — |
| $i$ | a pixel | | — |

:::

:::{dropdown} Words

- **Reference day**: a day without the leak, to compare with.
- **Scatter**: half the width of the range that holds the middle 68 % of the pixels. For a bell curve it's the standard deviation.
- **Structure function**: how different two values are, on average, against how far apart they are.
- **Median**: the value in the middle. Half of the pixels lie above it.
- **Mask**: a map of yes and no that says which pixels count.
- **Flare**: a flame that burns gas on purpose.
:::

The derivations are in GeoStack: [the three signals](https://jejjohnson.github.io/geostack/mbmp/) and [from light to a column](https://jejjohnson.github.io/geostack/column-retrieval/). The fits and the drawing code are in GeoBench, in [`reports/ftm-band-ratios/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-band-ratios). The pictures are modified Copernicus Sentinel data of 2019, 2020 and 2024.
