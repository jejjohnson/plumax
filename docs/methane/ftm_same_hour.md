---
title: "27.1 · Day and season: satellites that pass at one hour"
subtitle: "Follow the methane · a rate that depends on the past"
short_title: "27.1 Satellites that pass at one hour"
description: "A satellite that always comes at half past ten sees one hour of your site's day. We take a gas site that was watched every minute for 71 days, ask what such a satellite would report, and find out which part of the daily wave is the leak and which part is the air. Then the seasons of 104 landfills."
label: "ftm-same-hour"
date: "2027-01-02"
keywords: ["methane", "persistency", "diurnal cycle", "seasonal cycle", "aliasing", "Sun-synchronous orbit", "landfill", "DiurnalSeasonalIntensity"]
---

+++ {"part": "abstract"}

Most satellites that look for methane come at the same local time on every pass. So whatever a site does during the day, they see one hour of it. We test this on a gas site that sensors watched every minute for 71 days. A leak is seen there 39 % of the time, but 50 % of the time at night and 16 % in the late afternoon. A perfect satellite that comes every day at 10:30 would say 32 %, and no number of passes would correct it. But is it the site that breathes, or the air? At least partly the air: on a calm night the same leak can read four times as high as in the afternoon. Look only at the larger leaks and a different day appears, with a peak at nine in the morning. And at 104 landfills, seen from space, the plumes that were seen are 13 % larger than the mean in winter and 13 % smaller in summer, give or take six. The lesson: one hour of the day can't tell you the mean of a day, and a wave in the data can come from the thing that carries the gas to you.

+++

(ftm-same-hour-problem)=
## The problem

In [26.1](#ftm-seen-k-of-n) we counted looks: a plume on 7 of 10 passes means that the site leaks about 70 % of the time. That works if every look is a fair draw from the site's hours. Is it?

Sentinel-2 crosses the equator at 10:30 local time, on every orbit. That's on purpose. A *Sun-synchronous* orbit always has the same light, so two pictures can be compared. But it also means that the satellite has never seen your site at eight in the evening, and never will.

If you come from altimetry you know this trap. The half-daily tide of the Sun, $S_2$, comes back every 12 hours. An altimeter in a Sun-synchronous orbit always meets it at the same phase, so the tide looks like a constant offset of the sea level. You can average for ten years, and it stays. Here it's the same, with the tank battery instead of the tide.

### Running example: a gas site that was watched every minute

We need a place where we know *all* hours. It's a working gas site in the Appalachian Basin, with five pieces of equipment: a production unit, two groups of wellheads, a separator and tanks. Seven sensors around it measured methane every minute from 21 August to 31 October 2023. The authors of the study found 307 leaks in the readings, each with a begin, an end, a machine and mostly a rate [@daniels2024]. Nobody knows the full truth about a real site, but for this question the record is as close as we get. All of chapter 27 comes back to it.

For the seasons, 71 days are too short. There we take landfills: 1,447 looks of the GHGSat satellites at 151 of them, in 2021 and 2022, *with* the looks that saw nothing [@dogniaux2025].

(ftm-same-hour-idea)=
## The idea

**ELI5: the bakery.** You walk past the bakery at seven every morning. It always smells of bread. So you think that it smells of bread all day. Your friend walks past at four in the afternoon and thinks that bakeries don't smell. You're both careful, you both have hundreds of observations, and you're both wrong. More walks won't help. A walk at *another hour* would.

:::{important} A rate with a daily and a yearly wave

$$
\begin{aligned}
\lambda(t) = \lambda_0 &\left( 1 + a_1 \cos \frac{2 \pi (t - t_1)}{24 \text{ h}} \right) \\
\times &\left( 1 + a_2 \cos \frac{2 \pi (t - t_2)}{365 \text{ d}} \right)
\end{aligned}
$$
:::

$\lambda_0$ is the mean, $a_1$ and $a_2$ say how high the waves are as a part of it, and $t_1$ and $t_2$ say when they peak. The same form works for a share of the time. Now put in a satellite that comes at the hour $t_s$ on each day. The first bracket becomes a *constant*. All that you can learn is the product

$$
\lambda_0 \left( 1 + a_1 \cos \frac{2 \pi (t_s - t_1)}{24 \text{ h}} \right)
$$ (ftm-same-hour-eq-alias)

and three unknowns are in there.

:::{prf:algorithm} Is my share fair?
:label: ftm-same-hour-alg

**Input:** the looks at a site, with the local time of each.

1. Sort the looks by the hour of the Sun. If they all lie within an hour or two, write this next to your number.
2. With two or more hours: fit the mean and the wave together.
3. With one hour: take a height and a peak from elsewhere, and give the mean for several of them.
4. Ask if the wave belongs to the leak or to the *air*, before you call it a rhythm of the site.
:::

(ftm-same-hour-day)=
## One day, over and over

(ftm-same-hour-step-1)=
### Step 1: What would it report?

Lay all 70 full days of the record on top of each other, and count how often a leak is on in each hour. Then choose the hour at which your satellite passes.

::::{figure}
:label: fig-ftm-same-hour-clock

:::{anywidget} figures/same_hour.mjs
:css: figures/start.css

{
  "figure": "clock",
  "alt": "Share of the minutes with a leak by hour of the day, over 70 days. It is near 50 percent from 20:00 to 2:00, falls from 10:00 on and is lowest, 16 percent, from 15:00 to 17:00. The mean of all hours is 39 percent"
}
:::

Move the satellite through the day. The band says how much the share would change with 70 other days like these.
::::

| the satellite comes at | it reports | range |
|---|---|---|
| 10:30 | 32 % | 25 to 40 % |
| 10:30 and 13:30 | 28 % | 22 to 34 % |
| 10:30 and 22:30 | 44 % | 38 to 50 % |
| every minute | **39 %** | 35 to 43 % |

(The hours are those of the site's clock, which has summer time. Sentinel-2's 10:30 is an hour of the *Sun*, and when the Sun says 10:30 at this site, the clock says about 11:50. At that time a leak is on for 24 %. So for this site and this satellite, it's even worse than the first row.)

Look at the second row. We doubled the number of passes, and the answer got *worse*. Both passes are in the daytime. The third row costs just as much, and is twelve hours apart. For a single daily wave, two looks half a day apart cancel it exactly. Here they don't quite, since the real day isn't a clean wave: 44 % is now a bit too high.

(ftm-same-hour-step-2)=
### Step 2: Is it the leak, or the air?

Before we blame the tanks, one question. The sensors don't measure a leak. They measure gas in the air at the fence. What happens to *the same* leak at different hours?

For one week the authors published what their plume model says: the reading that a leak with a fixed rate would give at each sensor and minute. We average it by the hour.

::::{figure}
:label: fig-ftm-same-hour-air

:::{anywidget} figures/same_hour.mjs
:css: figures/start.css

{
  "figure": "air",
  "alt": "What the sensors would read for a leak that never changes, by hour, over the mean of the day, for one week. It is 1.2 to 1.7 at night and 0.4 in the afternoon. The wind is highest in the afternoon"
}
:::

A leak that never changes, seen by sensors at the fence. This is one week, so take the shape and not the details.
::::

At night the air is calm and cold near the ground, and the gas stays together. In the afternoon the Sun stirs it up to a kilometre, and the wind is stronger ([2.1](#ftm-wind-profile)). A steady leak reads about 1.5 times the day's mean at night and 0.4 times in the afternoon. So small leaks drop out of sight every afternoon, and come back in the evening. That's the shape we saw in Step 1, so part of the wave in the record isn't the site's. How large a part? That we can't say. The mean at night comes from a few very strong minutes, and in the other ones a calm wind often carries the gas past all seven sensors. Only for 25 to 40 % of the night could they see a leak of a given machine at all, and for 41 to 70 % of the afternoon.

And a satellite? It has its own version of this. In the afternoon the wind thins the plume out, and the detection limit goes up ([25.2](#ftm-conditions)). The hour of the pass changes *both* numbers: how often the site leaks, and how often you'd see it.

(ftm-same-hour-step-3)=
### Step 3: Only the larger leaks

There's a simple test. A leak of more than 1 kg/h should be seen at all hours, in thin air too. If the wave were only the air, it would vanish for those.

::::{figure}
:label: fig-ftm-same-hour-strong

:::{anywidget} figures/same_hour.mjs
:css: figures/start.css

{
  "figure": "strong",
  "alt": "Share of the minutes with a leak above a limit, by hour. For all rates it follows the night. For leaks from 1 kilogram an hour it is 7 percent over the day and peaks at 17 percent from 9:00 to 10:00"
}
:::

Press the buttons from left to right. First the wave gets lower, and then another one appears.
::::

| leaks of at least | how many | on, over all hours | height of the wave |
|---|---|---|---|
| any known rate | 189 | 34 % | 0.50 (0.41 to 0.60) |
| 0.3 kg/h | 104 | 15 % | 0.24 (0.07 to 0.47) |
| 1 kg/h | 55 | 7 % | 0.47 (0.25 to 0.79) |

At 0.3 kg/h the wave is half as high, as we'd expect if the air did it. At 1 kg/h it comes back, but it's *not the same wave*. These leaks peak between eight and ten in the morning, when the night's calm air is already gone. So that one looks like the site itself. Somebody opens something, or the morning sun warms a tank. We don't know which. It isn't the working week: between eight and ten they're on for 20 % of the time at weekends, and for 14 % on the other days.

Now ask the 10:30 satellite again, about the leaks that it has a chance to care about. If it comes at 10:30 on the site's clock, the large ones are on 14 % of the time. Over the day it's 7 %. So for all leaks this satellite reports too little, and for the large ones **too much**, up to twice. (At 11:50 it's 9 %, so an hour already changes the answer.) There's no single correction factor for an hour. It depends on which leaks you mean.

One word of care: the rates are estimates from the same sensors and the same model, and 118 of the 307 leaks have none. A mistake in the model's night could move a leak from one group to the other.

(ftm-same-hour-step-4)=
### Step 4: Why more passes don't help

Say you only have the 10:30 passes, all 70 of them. What do they say about the site?

::::{figure}
:label: fig-ftm-same-hour-pairs

:::{anywidget} figures/same_hour.mjs
:css: figures/start.css

{
  "figure": "pairs",
  "alt": "All pairs of a mean share and a height of the daily wave that fit one pass a day at 10:30. A flat site would leak 32 percent of the time, and with a higher wave it leaks more, up to 58 percent at a height of 0.69. The truth, 39 percent with a height of 0.39, lies inside the range"
}
:::

Every point on the line gives the same passes. The data can't choose between them.
::::

If the site is flat, it leaks 32 % of the time. If it has a wave that peaks at two in the morning, as ours does, it leaks more. The line ends at 58 %: with a higher wave, the site would have to leak for more than 60 minutes of its best hour. Everything between 32 and 58 % fits equally well. A thousand more passes make the line thinner, and it stays a line. Statisticians call this *not identified*. What helps is another hour: a second satellite, an aircraft in the evening, one night with a sensor in a truck.

(ftm-same-hour-year)=
## One year

(ftm-same-hour-step-5)=
### Step 5: The seasons of 104 landfills

The yearly wave is kinder. A satellite that passes all year sees all seasons, if it isn't cloudy all winter. Landfills are a natural place to look, since bacteria make the gas and bacteria like it warm. So we'd expect more in summer.

We take the 705 plumes at the 104 landfills outside the tropics, and compare each plume with the mean *of its own landfill*. Otherwise we'd compare a large landfill in Spain with a small one in Canada. South of the equator we shift the year by six months. The fit also has the wind, and whether the pass was in the morning or around noon.

::::{figure}
:label: fig-ftm-same-hour-season

:::{anywidget} figures/same_hour.mjs
:css: figures/start.css

{
  "figure": "season",
  "alt": "Plume rates at 104 landfills over each landfill's own mean, by month. The wave that fits best is 13 percent above the mean around 20 December and 13 percent below it in June"
}
:::

Dots are months with their error, the curve is the best wave. Each landfill is compared with itself.
::::

The wave is 0.13 high (0.07 to 0.19), for the plumes that were seen, and it peaks in **December**. It's the wrong way round for bacteria that like it warm. But it's been seen before in other ways: part of the gas is eaten by other bacteria in the soil on top, and those work best in a warm soil. So less gets through in summer. That's a guess for our landfills, as nothing in the table tells us about the soil. A second guess is the air again: a wind that is read a bit too strong in winter would do the same.

And the hour? In this table the looks come from two clock times, about ten in the morning and about one in the afternoon. At noon the plumes are 23 % *smaller* (15 to 30 %). Does a landfill rest at lunch? We can't say. The two times belong to **different satellites** of the fleet. If one of them reads 23 % lower than the other, you'd get exactly this. The hour and the instrument never change separately, so the data can't tell them apart. It's the trap of Step 4 in a new dress.

(ftm-same-hour-code)=
## The code

:::{dropdown} A site with a wave, three satellites, and two sites that look the same
```python
import numpy as np
from plumax.population import DiurnalSeasonalIntensity

# the gas site: on 39 % of the time, a wave of 0.39 of that, peak at 1.8 h. Time is in days
mean, tall, peak = 0.39, 0.39, 1.8
site = DiurnalSeasonalIntensity(lambda_0=mean, amp_diurnal=mean * tall, amp_seasonal=0.0, phase_hours=peak)
days = np.arange(365)


def reported(source, hours):
    """The mean over a year of passes at these hours of the clock."""
    return np.mean([np.asarray(source(days + h / 24)).mean() for h in hours])


for name, hours in {"10:30": [10.5], "10:30 and 13:30": [10.5, 13.5], "10:30 and 22:30": [10.5, 22.5]}.items():
    print(f"{name:>16}: {reported(site, hours):.0%}   (truth {mean:.0%})")

# another site that no 10:30 satellite can tell from this one
flat = DiurnalSeasonalIntensity(lambda_0=reported(site, [10.5]), amp_diurnal=0.0, amp_seasonal=0.0)
print(f"a flat site that leaks {float(flat.lambda_0):.0%} of the time reports {reported(flat, [10.5]):.0%} as well")
```
:::

In this clean world, two passes twelve hours apart give the mean exactly. `DiurnalSeasonalIntensity` is written for a rate of events a day, and it *adds* the two waves instead of multiplying them. For waves of this height that makes little difference, and its heights are in events a day, not in parts of the mean.

(ftm-same-hour-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| one clean wave a day | crews start at seven and stop at five | a step and not a wave | a share for each hour, as in Step 1 |
| the wave is the leak's | the sensor needs calm air | the small leaks follow the night | repeat it with large leaks only, as in Step 3 |
| the same wave on all days | weekends, holidays, a cold spell | a different wave on some days | split the days, if you have enough |
| the hour is the only thing that changes | each satellite has its own hour | an "afternoon effect" | compare two satellites at the same hour |
| every season has looks | clouds and snow in winter | no plumes, and no looks either | count the looks as well, as in [26.2](#ftm-clear-looks) |

If you remember one thing: **a satellite that always comes at the same hour measures that hour. Before you multiply by 24, ask what the site does at night.**

Next, in [27.2](#ftm-recharge): a rate that doesn't look at the clock on the wall, but at how long ago the last leak was.

(ftm-same-hour-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\lambda(t)$ | rate of leaks, or the share of the time with one | function | 1/day, or – |
| $\lambda_0$ | its mean | scalar | 1/day, or – |
| $a_1, a_2$ | height of the daily and the yearly wave, over the mean | scalar | – |
| $t_1, t_2$ | when they peak | scalar | hour, day |
| $t_s$ | the local time of a pass | scalar | hour |

:::

:::{dropdown} Words

- **Sun-synchronous**: an orbit that turns with the Sun, so that every pass is at the same local time.
- **Aliasing**: a fast wave that looks slow, or constant, because you sample it too rarely or always at the same phase.
- **Not identified**: several answers fit the data equally well, and more data of the same kind won't change that.
- **Diurnal**: with a period of one day.
:::

The code, the settings and the figures are in GeoBench, in [`reports/ftm-memory/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-memory). The leaks of the gas site, and the table of when its sensors could have seen one, are from Daniels et al. (2024), under the MIT licence. The looks at the landfills are from Dogniaux et al. (2025), [on Zenodo](https://zenodo.org/records/16641834), under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The figure on landfills is made from them and is shared under the same licence.
