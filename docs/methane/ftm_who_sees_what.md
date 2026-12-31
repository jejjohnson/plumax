---
title: "10.3 · Who sees what: point, area and global mappers"
subtitle: "Follow the methane · The instrument"
short_title: "10.3 Who sees what"
description: "Eleven satellites that measure methane, side by side. One line of arithmetic says how much gas a leak puts into a pixel, and a second one the smallest leak that a satellite sees. We set the rule on one satellite and test it on eight others. Then come the clouds and the calendar: who would have seen a leak of 500 kg/h that lasts ten days?"
label: "ftm-who-sees-what"
date: "2026-12-31"
keywords: ["methane", "satellites", "TROPOMI", "MethaneSAT", "Sentinel-2", "EMIT", "GHGSat", "Tanager-1", "Carbon Mapper", "point imager", "area mapper", "detection limit", "revisit", "swath", "super-emitter", "plumax"]
abbreviations:
  ppb: parts per billion
---

+++ {"part": "abstract"}

There's no best methane satellite. A sensor gets a certain amount of light and spends it on four things: fine colours, sharp pixels, a wide picture, and coming back soon. This page puts eleven satellites next to each other and works out what each of them can see. A leak of 1,000 kg/h adds 675 ppb to a pixel of GHGSat and 2.7 ppb to one of TROPOMI. From that and the noise of a pixel follows the smallest leak that a satellite sees. We set the rule on GHGSat alone, and for eight other satellites it's right within a factor of about 1.6. Then we add clouds and the days between two looks. A leak of 500 kg/h that lasts ten days is seen by GHGSat with a chance of 94 %, if somebody points it there. No satellite that looks by itself gets above 41 %.

+++

(ftm-who-sees-what-problem)=
## The problem

Somebody calls: there may be a leak at a compressor station. Which satellite do you look at? Or you've a whole basin with a thousand wells, and want its total. Is it the same satellite?

If you've worked with ocean data, you know the situation. An altimeter gives you sea level to the centimetre along a thin line every ten days. A radiometer gives you the temperature of the whole ocean every day, in blurry pixels. Nobody asks which one is better. You ask which one sees the eddy that you're after.

For methane there are three families:

- **Point imagers** have pixels of 20 to 60 m. They see single plumes: GHGSat, Tanager-1, EMIT, PRISMA, EnMAP, Sentinel-2, Landsat.
- **Area mappers** have pixels of some hundred metres to 2 km, and pictures 200 km wide. They see a basin with its large leaks: MethaneSAT, and CO2M when it flies.
- **Global mappers** have pixels of several kilometres. They see everything, every day: TROPOMI. GOSAT belongs here, too, but it samples single spots.

**How large must a leak be, so that a given satellite sees it? And what's the chance that it looks at the right moment?**

### Running example: eleven satellites

::::{figure}
:label: fig-ftm-who-sees-what-currencies

:::{anywidget} figures/who_sees_what.mjs
:css: figures/start.css

{
  "figure": "currencies",
  "alt": "Five vertical scales side by side: pixel, width of the colours, width of the picture, days until it returns, and the smallest leak. The best value is on top of each. Eleven satellites are lines across them. GHGSat is near the top for pixel, colours and leak and at the bottom for the width of its picture. TROPOMI is at the top for width and return and at the bottom for pixel and leak. No line stays on top"
}
:::

Pick a satellite. On each scale, up is better. Watch how the line falls somewhere for every one of them.
::::

| Satellite | Pixel | Colours | Picture | Back after | Noise of a pixel |
|---|--:|--:|--:|--:|--:|
| TROPOMI | 5.5 × 7 km | 0.25 nm | 2,600 km | 1 day | 0.8 % |
| GOSAT | 10 km, round | 0.06 nm | spots | 3 days | 0.7 % |
| MethaneSAT[^gone] | 110 × 400 m | 0.24 nm | 220 km | 3 to 4 days | 1.1 to 1.6 % |
| CO2M[^soon] | 2 km | 0.3 nm | 250 km | 5 days | 0.6 % |
| Sentinel-2 | 20 m | 200 nm | 290 km | 5 days | 30 to 90 % |
| Landsat 8/9 | 30 m | 200 nm | 185 km | 8 days | 30 to 90 % |
| PRISMA, EnMAP | 30 m | 10 nm | 30 km | 4 days | 3 to 9 % |
| EMIT[^iss] | 60 m | 9 nm | 80 km | 3 days | 2 to 6 % |
| GHGSat | 25 m | 0.3 nm | 12 km | 4 days | 1.1 to 1.5 % |
| Tanager-1 | 30 m | 5.5 nm | 19 km | 7 days | 0.9 to 1.9 % |

"Noise" is the error of one pixel, in percent of the methane that's above every place anyway. Most numbers are from the review of Jacob and others [@jacob2022], and the newer ones from the papers on MethaneSAT [@guanter2025; @chanmiller2026], GHGSat [@ramier2026] and Tanager-1 [@duren2025]. "Back after" is for a target that somebody asked for, where the satellite has to be pointed.

[^gone]: MethaneSAT flew from March 2024 to June 2025. Then contact was lost.
[^iss]: EMIT rides on the Space Station, so it never sees anything north of about 52° N. It has a list of regions to look at, mostly dry land, and nobody has to order a picture.
[^soon]: CO2M hasn't been launched yet, as of December 2026. Its numbers are what was planned.

(ftm-who-sees-what-idea)=
## The idea

**ELI5: who sees the smoke?** Somebody in the valley burns leaves. A friend on the church tower with a spyglass sees the thin smoke at once, if the glass points at that garden. You on the hill see the whole valley without a glass, but only the big fires. And the pilot of a plane that crosses once a day sees half the country, and says that it's a bit hazy today. All three have good eyes. They look at different things.

A pixel gives you one number for all the air above it. If the plume fills it, the number jumps. If the plume is a thread in a pixel of 7 km, it's mixed with all the clean air in there, and the number barely moves. **So a small pixel is the cheapest way to make a leak look large.** What you pay is the width of the picture, since the sensor has only so many pixels.

:::{prf:algorithm} Who sees this leak?
:label: ftm-who-sees-what-alg

**Input:** rate and duration of the leak, the wind, and for each satellite pixel, noise and return.

1. How much gas does the leak put into one pixel ([Step 1](#ftm-who-sees-what-step-1))?
2. How does that compare with the noise ([Step 2](#ftm-who-sees-what-step-2))?
3. How many clear looks are there while it leaks ([Step 3](#ftm-who-sees-what-step-3))?

**Output:** the chance that a satellite sees the leak.
:::

(ftm-who-sees-what-steps)=
## Step by step

(ftm-who-sees-what-step-1)=
### Step 1: What a pixel gets

:::{prf:assumption} All of the gas crosses one pixel
:label: ftm-who-sees-what-a1
:enumerator: A1

The leak has a steady rate $q$, the wind a steady speed $u$, and the plume is narrower than the pixel, whose side is $W$.
:::

The gas needs the time $W / u$ to cross the pixel. So the mass in it is $q W / u$, spread over the area $W^2$:

$$
\Delta X = \frac{q}{u\, W}
$$ (ftm-who-sees-what-eq-pixel)

That's all. Check the units: kg/s over m/s times m gives kg/m². And put numbers in. 1,000 kg/h are 0.278 kg/s. With a wind of 3 m/s and GHGSat's 25 m that's 0.0037 kg/m². The methane above every place is 0.0104 kg/m², or 1,900 ppb. So the leak adds 36 %, or 675 ppb. In a TROPOMI pixel it's 0.14 %.

::::{figure}
:label: fig-ftm-who-sees-what-same-leak

:::{anywidget} figures/who_sees_what.mjs
:css: figures/start.css

{
  "figure": "same_leak",
  "alt": "A simulated picture of 24 by 13 pixels with a leak of 1,000 kilograms an hour. With the pixels of GHGSat the plume is a bright streak, 28 times the noise in the best pixel. With TROPOMI's pixels there is only noise"
}
:::

The same leak, seen by six satellites. Switch to TROPOMI, then make the leak larger until you see it. How large does it have to be?
::::

| 1,000 kg/h at 3 m/s | in one pixel | noise of a pixel |
|---|--:|--:|
| Sentinel-2 | 844 ppb | 990 ppb |
| GHGSat | 675 ppb | 24 ppb |
| Tanager-1 | 562 ppb | 25 ppb |
| EMIT | 281 ppb | 66 ppb |
| MethaneSAT | 80 ppb | 25 ppb |
| TROPOMI | 2.7 ppb | 15 ppb |

Look at Sentinel-2. It gets the largest signal of all, and still loses. Its pixels are the sharpest, but its band is almost 200 nm wide, and the narrow dark lines of methane drown in it. That's the subject of [10.1](#ftm-spectral-response).

(ftm-who-sees-what-step-2)=
### Step 2: The smallest leak

Uses [Step 1](#ftm-who-sees-what-step-1).

:::{prf:assumption} Noise is all that hides a plume
:label: ftm-who-sees-what-a2
:enumerator: A2

A satellite sees half of the leaks whose $\Delta X$ is a fixed number $z$ times the noise $\sigma$ of a pixel. The number is the same for all satellites.
:::

Turn [Eq. %s](#ftm-who-sees-what-eq-pixel) round, and you have the leak that's seen half of the time:

$$
q_{50} = z\, \sigma\, u\, W
$$ (ftm-who-sees-what-eq-limit)

You find this argument in a paper of ten years ago [@jacob2016]. What's $z$? For that somebody has to open a valve, let out a known rate, and see what the satellite reports. GHGSat's team did [@ramier2026]: half of the releases were seen at 94.6 kg/h, and nine in ten at 153 kg/h, for a wind of 3 m/s, a noise of 7 mmol/m² (1.1 %) and a width of 27 m. That gives $z = 2.89$. And the chance for any other leak follows from a normal curve on the logarithm of the rate:

$$
p(q) = \Phi\!\left( \frac{\log q - \log q_{50}}{s} \right),
\quad s = 0.37
$$ (ftm-who-sees-what-eq-seen)

(ftm-who-sees-what-step-3)=
### Step 3: The calendar

Uses [Step 2](#ftm-who-sees-what-step-2).

A leak that nobody looks at isn't seen, however large it is.

:::{prf:assumption} Looks come like buses
:label: ftm-who-sees-what-a3
:enumerator: A3

A satellite comes back every $B$ days. The leak starts at any moment in between, and lasts $D$ days at a steady rate. Each look is clear with a chance of $c = 70$ %, whatever the last one was.
:::

There are $n = \lfloor D / B \rfloor$ looks for sure, and one more with a chance of $f = D / B - n$. So the chance that at least one of them sees it is

$$
P = 1 - (1 - c p)^n\, (1 - f c p)
$$ (ftm-who-sees-what-eq-clock)

::::{figure}
:label: fig-ftm-who-sees-what-clock

:::{anywidget} figures/who_sees_what.mjs
:css: figures/start.css

{
  "figure": "clock",
  "alt": "The chance of at least one clear look against how long a leak lasts, from two hours to 100 days, for six satellites. For a leak of a day it is 70 percent for TROPOMI and 18 percent for GHGSat. After a month all are near 100 percent"
}
:::

For a leak that's large enough to see. Slide along it: many leaks last hours, not weeks.
::::

A leak of one day has a clear look from TROPOMI with a chance of 70 %, and from GHGSat with 18 %. For one of three hours it's 9 % and 2 %. In the Permian Basin about three quarters of the sources come on for a few hours and are gone again ([20.4 of the series on extremes](https://jejjohnson.github.io/pyrox/xev-panel-filter/)). Any one of these satellites misses such a visit at least nine times in ten.

(ftm-who-sees-what-who)=
### All together

::::{figure}
:label: fig-ftm-who-sees-what-who

:::{anywidget} figures/who_sees_what.mjs
:css: figures/start.css

{
  "figure": "who",
  "alt": "Eight satellites that fly today, with two bars each: the chance to see the leak in one clear look, and the chance to see it at all while it lasts. For 500 kilograms an hour over ten days GHGSat has 94 percent, Tanager-1 79, PRISMA and EnMAP 64, EMIT 41, and TROPOMI, Sentinel-2 and Landsat 0"
}
:::

Make the leak larger, let it last longer, or turn down the wind. Green bars look by themselves, orange ones have to be pointed there.
::::

:::{dropdown} Code: the three steps

```python
import numpy as np
from scipy.stats import norm

column = 0.650 * 0.01604  # kg/m2 of methane above every place: 0.650 mol, 16 g each
hour = 3600.0

# name: side of a pixel (m), noise of a pixel (% of the column), days until it comes back
satellites = {
    "TROPOMI": (np.sqrt(5500 * 7000), 0.8, 1.0),
    "EMIT": (60.0, np.sqrt(2 * 6), 3.0),
    "GHGSat": (25.0, np.sqrt(1.08 * 1.52), 4.0),
}
spread = np.log(152.7 / 94.6) / norm.ppf(0.9)  # GHGSat's releases: half seen at 94.6 kg/h, nine in ten at 152.7


def half_seen(side, noise, wind):
    """The leak that is seen half of the time, kg/h: its column in one pixel is 2.89 times the noise."""
    return 2.89 * noise / 100 * column * wind * side * hour


def chance(rate, days, side, noise, back, wind=3.0, clear=0.7):
    """The chance that at least one look sees a leak of `rate` kg/h that lasts `days`."""
    look = clear * norm.cdf(np.log(rate / half_seen(side, noise, wind)) / spread)
    sure, more = np.divmod(days / back, 1)  # so many looks for sure, and the chance of one more
    return 1 - (1 - look) ** sure * (1 - more * look)


for name, (side, noise, back) in satellites.items():
    extra = 1000 / hour / (3.0 * side) / column * 1900  # ppb in one pixel, from 1,000 kg/h
    print(f"{name:8s} 1,000 kg/h add {extra:5.1f} ppb, half seen at {half_seen(side, noise, 3.0):6,.0f} kg/h,",
          f"500 kg/h for 10 days: {chance(500, 10, side, noise, back):.0%}")
```

It prints 0 % for TROPOMI, 41 % for EMIT and 94 % for GHGSat.
:::

(ftm-who-sees-what-check)=
## Does it hold?

We've set $z$ on GHGSat alone. The other satellites weren't asked. So compare the rule with what was published for them. Often that's the smallest release that a team found when somebody else held the valve [@sherwin2024]. For TROPOMI it's the size of the plumes that it reports [@schuit2023].

::::{figure}
:label: fig-ftm-who-sees-what-rule

:::{anywidget} figures/who_sees_what.mjs
:css: figures/start.css

{
  "figure": "rule",
  "alt": "The smallest leak by the rule against the published one, for nine satellites on logarithmic scales from 50 to 40,000 kilograms an hour. All points lie near the diagonal, over more than two orders of magnitude. Tanager-1 lies above it, PRISMA, EnMAP, EMIT, Sentinel-2 and GHGSat's survey below"
}
:::

Point at a satellite. The bars are the ranges, from the best case to the worst.
::::

| Satellite | The rule, 3 m/s | Published | Rule over published |
|---|--:|--:|--:|
| Tanager-1 | 92 to 182 kg/h | 64 to 126 kg/h | 1.4 |
| PRISMA | 293 to 879 | 414 to 2,000 | 0.6 |
| EnMAP | 293 to 879 | 1,000 to 1,100 | 0.5 |
| EMIT | 390 to 1,170 | 700 to 2,220 | 0.5 |
| MethaneSAT, at 1.6 m/s | 382 to 582 | 500 | 0.9 |
| Sentinel-2 | 1,950 to 5,860 | 1,050 to 25,000 | 0.7 |
| Landsat 8/9 | 2,930 to 8,790 | 1,390 to 25,000 | 0.9 |
| TROPOMI | 16,200 | 8,000 to 25,000 | 1.1 |

(The last column compares the middles of the two ranges, on a logarithmic scale.)

**One number from one satellite predicts the other eight within a typical factor of 1.6, while the limits themselves span a factor of more than 100.** For a formula with four letters that's a lot. But look at where it's wrong, too:

- For PRISMA, EnMAP and EMIT the rule is too kind, by a factor of about two. My guess is the ground. With colours 10 nm wide, a white roof or a patch of limestone looks a bit like methane, and that isn't in $\sigma$.
- For MethaneSAT the wind decides. The 500 kg/h were published for a wind below 1.6 m/s [@guanter2025], so we've put that wind into the rule. At 3 m/s it says 720 to 1,090.
- The published numbers don't all mean the same thing. "The smallest that was found" isn't "half are found".

And GHGSat itself? In a survey, where nobody knows where to look, half are seen at 460 kg/h [@ramier2026]. Over sites all over the world, with noisier pixels and a bit more wind than at the test, their model says 160 kg/h. The rest isn't in the optics. **They put it down to knowing where to look, which is worth a factor of about three.** That's more than the rule gets wrong anywhere in the table.

(ftm-who-sees-what-basin)=
### One basin, seen by ten satellites

A limit in kg/h doesn't tell you what you miss. For that you need the leaks. We take 1,222 plumes that an aircraft saw over the Permian Basin in spring 2024 [@cusworth2026], and ask each satellite: in one clear look at each, how many would you see?

::::{figure}
:label: fig-ftm-who-sees-what-basin

:::{anywidget} figures/who_sees_what.mjs
:css: figures/start.css

{
  "figure": "basin",
  "alt": "For ten satellites, the share of the methane and of the plumes of the Permian Basin that a clear look would see. GHGSat 94 percent of the methane, Tanager-1 90, PRISMA and EnMAP 45, EMIT 35, MethaneSAT 26, Sentinel-2 2, CO2M 1, Landsat and TROPOMI under 1"
}
:::

Orange is the share of the methane, blue the share of the plumes.
::::

Half of the plumes are smaller than 202 kg/h, but they hold only a fifth of the gas. So EMIT sees 11 % of the plumes and 35 % of the methane. For TROPOMI there's nothing here: not one of these leaks reaches 16 t/h.

One thing to keep in mind. The aircraft misses small leaks as well. In the same wind it sees half of what it can see at about 49 kg/h ([20.1 there](https://jejjohnson.github.io/pyrox/xev-detection/)). So these are shares of what the *aircraft* saw. The true ones are lower.

(ftm-who-sees-what-field)=
## A field without one large leak

So why does anybody build a satellite with pixels of 7 km? Because the smoke of a thousand small fires isn't a plume.

Take a field of 100 by 100 km where each square kilometre gives off 4 kg/h. That's 40 t/h, a lot. But no single leak in it is large enough for anybody. The wind carries the gas along, and by [Eq. %s](#ftm-who-sees-what-eq-pixel), with the whole field as the pixel, the methane slowly rises by 6.7 ppb from one side to the other. Who can see *that*?

You average over many pixels, and the noise shrinks with the square root of their number. If that were all, everybody would see it. A picture of GHGSat has 230,000 pixels, so its mean would be right to 0.05 ppb. But a part of the error is the same all over the picture: stripes, light in the wrong place, the colour of the ground. That part doesn't shrink. How large is it? That differs, and few papers say. So here's a dial.

::::{figure}
:label: fig-ftm-who-sees-what-field

:::{anywidget} figures/who_sees_what.mjs
:css: figures/start.css

{
  "figure": "field",
  "alt": "For six satellites, on a logarithmic scale of ppb: the noise of one pixel, the error of the average over a picture, and how much the methane of the field changes inside one picture. With 10 percent of the noise that never averages out, the change is larger than twice the error for TROPOMI and MethaneSAT, and smaller for Sentinel-2, EMIT, GHGSat and Tanager-1"
}
:::

Move the dial to zero, then to the right. Who's left at the end?
::::

At zero, everybody wins. At 10 %, only TROPOMI and MethaneSAT are left. There are two reasons. TROPOMI has the smallest error to begin with. And a picture of GHGSat is only 12 km wide, so the field changes by just 0.8 ppb in it, a slope that looks like background. **A narrow picture can't see what's wider than itself.** You can't find the Gulf Stream with a microscope either.

And the noise of Sentinel-2 is so large that a tenth of it is still 99 ppb.

(ftm-who-sees-what-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#ftm-who-sees-what-a1), the plume is narrower than the pixel | GHGSat or Sentinel-2, some hundred metres from the leak | the best pixel gets less than $q / (u W)$ | simulate the picture, as in [10.2](#ftm-blur-pixels-noise) |
| [A1](#ftm-who-sees-what-a1), the wind is steady | below about 2 m/s | gas pools at the source, and leaks look larger than they are | don't use the formula. At $u = 0$ it says infinity |
| [A2](#ftm-who-sees-what-a2), only noise hides a plume | towns, fields, dark ground, water | plumes where there are none | a limit for each kind of ground |
| [A3](#ftm-who-sees-what-a3), clouds are independent | a week of bad weather, or the wet season | no look at all for weeks | the real cloud record of the place |
| [A3](#ftm-who-sees-what-a3), a leak is steady | most of them | seen on Monday, gone on Tuesday | [Chapter 27](#ftm-ch27) |

(ftm-who-sees-what-which)=
## Which one to use

| Your question | Take |
|---|---|
| is *this* valve leaking? | GHGSat or Tanager-1, and have it pointed there |
| where in the world are the very large leaks? | TROPOMI, every day, from about 10 t/h |
| which site under that TROPOMI pixel is it? | a point imager, the next day. TROPOMI gives the tip, the imager finds the pipe |
| how much does the whole basin give off? | an area mapper, or TROPOMI over many months |
| what happened here in 2019? | Sentinel-2 and Landsat. They only see large leaks, but they've kept a picture of everywhere, and it's free |
| a leak of three hours | none of them. Take a sensor on the ground |

If you remember one thing: **ask first how wide the thing is that you want to see. Then take the pixel that it fills.**

(ftm-who-sees-what-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $q$, $q_{50}$ | rate of a leak, and the one that's seen half of the time | $\mathbb{R}_{>0}$ | kg/s, shown in kg/h |
| $u$ | wind | $\mathbb{R}_{>0}$ | m/s |
| $W$ | side of a pixel (the root of its area) | $\mathbb{R}_{>0}$ | m |
| $\Delta X$ | methane that a leak adds to a pixel | $\mathbb{R}_{\ge 0}$ | kg/m² |
| $\sigma$ | noise of one pixel | $\mathbb{R}_{>0}$ | kg/m² |
| $z$ | how many times the noise a leak must be | $\mathbb{R}_{>0}$ | — |
| $\Phi$, $s$ | normal distribution function, and its width on $\log q$ | $[0, 1]$, $\mathbb{R}_{>0}$ | — |
| $B$, $D$ | days between two looks, and how long it leaks | $\mathbb{R}_{>0}$ | days |
| $n$, $f$ | looks for sure, and the chance of one more | $\mathbb{N}$, $[0, 1)$ | — |
| $c$, $p$ | chance that a look is clear, and that a clear one sees it | $[0, 1]$ | — |
| $P$ | chance that the leak is seen at all | $[0, 1]$ | — |
:::

The list of satellites with the source of each number, the fits and the drawing code are in GeoBench, in [`reports/ftm-instrument/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-instrument). The plumes are from Cusworth and others [@cusworth2026], [on Zenodo](https://doi.org/10.5281/zenodo.17862304) under CC BY 4.0. The page keeps to published numbers of December 2026, and they'll change.
