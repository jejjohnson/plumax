---
title: "31.4 · More leaks or less OH? Why the growth is ambiguous"
subtitle: "Follow the methane · the whole globe"
short_title: "31.4 More leaks or less OH?"
description: "Four percent more methane and a drain four percent slower give the same curve to about one ppb. On the real record the two stories tie. Carbon rules out a story with OH alone, and methyl chloroform says that OH didn't fall much."
label: "ftm-leaks-or-oh"
date: "2027-01-02"
keywords: ["methane", "hydroxyl radical", "identifiability", "equifinality", "box model", "methyl chloroform"]
---

+++ {"part": "abstract"}

Methane rises when the tap opens, and it also rises when the drain clogs. We make two worlds, one with 4 % more sources and one with a drain that's 4 % slower. After twenty years they're up by 64.7 and 64.0 ppb, and they're never more than about 1 ppb apart. Then we tell the real record both ways. With the level alone the two stories fit equally well: 72 Tg more from the tap, or 13 % less OH. If both may move, the tap rose by anything from 8 to 103 Tg. Heavy carbon kills the story with OH alone. Methyl chloroform narrows OH to between −5 and +12 %. All together: the taps opened, by 47 to 128 Tg, and OH may even have helped.

+++

(ftm-leaks-or-oh-problem)=
## The problem

On the last three pages we kept the drain fixed. With a lifetime of 9.1 years, every ppb that we couldn't explain went to the tap. That gave us 71 Tg a year more since the pause ([31.1](#ftm-one-box)), mostly from microbes ([31.3](#ftm-isotopes)).

But nobody has measured the drain. OH lives for about a second, and there are about a million of them in a thimble of air. You can measure it at one place for one hour. You can't average it over the planet.

So what if nothing opened the tap, and the drain got weaker instead? Two groups asked this in 2017, in two papers side by side. Both found that the flasks can't rule it out [@turner2017; @rigby2017].

You've met this before, if you've ever modelled the sea surface. It warms because more heat comes in, or because the mixed layer got thinner. From the temperature alone you can't tell.

**Did the tap open, or did the drain clog?**

### Running example: three records of one air

The yearly means of the planet from 2000 to 2025: the level of methane, its heavy carbon, and methyl chloroform. The box is that of 31.3, with one more freedom: OH may change from year to year.

(ftm-leaks-or-oh-idea)=
## The idea

**ELI5: the water in the tub rises.** You're in the next room, and only hear that the tub gets fuller. Did somebody open the tap, or push the plug in? You can't tell. So you throw a handful of confetti into the water. Nobody adds any confetti later. If it disappears as fast as always, the drain is fine, and it's the tap.

Methyl chloroform is our confetti.

:::{prf:algorithm} Two stories for one record
:label: ftm-leaks-or-oh-alg

**Input:** a record, a box, and two things that may have changed.

1. Fit the record with the first thing alone, and then with the second ([Step 2](#ftm-leaks-or-oh-step-2)).
2. Fit it with both, and draw many pairs that fit. Look for a ridge ([Step 3](#ftm-leaks-or-oh-step-3)).
3. Is there a ridge? Then the record can't decide, however good it is.
4. Find a second record on which the two leave different marks, and do it again ([Step 4](#ftm-leaks-or-oh-step-4)).
5. Report the ridge, not one point on it.
:::

(ftm-leaks-or-oh-twins)=
## Twins

(ftm-leaks-or-oh-step-1)=
### Step 1: Two worlds, one curve

The level settles at tap times lifetime. So for small changes

$$
\frac{\delta B}{B} \approx \frac{\delta E}{E} + \frac{\delta \tau}{\tau}
$$

Four percent on one side does the same as four percent on the other. But maybe they get there in a different way? Let's see. Both worlds start at 1,820 ppb.

::::{figure}
:label: fig-ftm-leaks-or-oh-twins

:::{anywidget} figures/leaks_or_oh.mjs
:css: figures/start.css

{
  "figure": "twins",
  "alt": "Two worlds that start at 1,820 ppb, one with 4 percent more sources and one with a drain 4 percent slower. After twenty years they are up by 64.7 and 64.0 ppb, and the curves lie on one another"
}
:::

Press "the gap" for the difference, and "the carbon" for a way out.
::::

After twenty years the first is up by 64.7 ppb and the second by 64.0. In between, the gap grows to 1.05 ppb at most. A yearly mean over the planet has an error of about 2. **More flasks won't help. The two worlds really do look the same.**

Where does that 1 ppb come from? $\tau$ also sets the clock, so with a slower drain the level takes a little longer. But this only shows when the change is large. For small changes around a steady level the two curves are exactly the same, and the code below shows it.

The third button shows a better way. All five worlds there rise alike, but heavy carbon goes its own way in each: down by 0.35 ‰ with microbes, up by 0.23 with fossil gas, and up by 0.94 with fires. With a slower drain it dips by 0.09 at most. Carbon is measured to about 0.03 ‰ a year.

(ftm-leaks-or-oh-real)=
## The real record

(ftm-leaks-or-oh-step-2)=
### Step 2: Tell it both ways

Now with the flasks. We write three stories for 2000 to 2025:

- **Only the taps moved.** Microbes and fossil gas may each walk by 10 Tg from year to year, and OH stays.
- **Only OH moved.** It may walk by 1.5 % from year to year, and the taps stay.
- **Both may move.**

Each story also has the wobble of swamps in warm and wet years, about 8 Tg. And all of them carry every doubt of 31.3: the marks, the lifetime, the taste of the drain and the fires.

::::{figure}
:label: fig-ftm-leaks-or-oh-told

:::{anywidget} figures/leaks_or_oh.mjs
:css: figures/start.css

{
  "figure": "told",
  "alt": "The measured level from 2000 to 2025, with the fit of two stories. In one only the taps moved, and in the other only OH. Both curves go through every dot"
}
:::

Two stories, one curve. Press the other buttons to see what each one claims.
::::

Both go through every dot, and behind them are two different planets. In one the tap opened by 72 Tg a year (67 to 77). In the other it hardly moved, and OH fell by 13 % (11 to 14).

(ftm-leaks-or-oh-step-3)=
### Step 3: The ridge

Now let both move, and draw 400 pairs that fit.

::::{figure}
:label: fig-ftm-leaks-or-oh-cloud

:::{anywidget} figures/leaks_or_oh.mjs
:css: figures/start.css

{
  "figure": "cloud",
  "alt": "The change of the taps against the change of OH in 400 fits to the level. They lie on a narrow ridge, from no change of the taps with 15 percent less OH to 130 Tg more with 10 percent more"
}
:::

Each dot is a history that fits. The buttons add more records.
::::

With the level alone, the taps rose by **8 to 103 Tg**, and OH changed by −12 to +6 %. The two are tied with a correlation of 0.996. One percent less OH does the work of about 5 Tg.

This shape has a name in every field: a ridge, a trade-off, equifinality. What matters is what you do with it. If you fix OH, you slice the ridge at one place and get a neat answer, 71 Tg give or take 5. That error bar is honest about the flasks and silent about the slice. The pages 31.1 to 31.3 did just that.

(ftm-leaks-or-oh-step-4)=
### Step 4: Ask the other gases

Press the buttons of the last figure one by one.

| Records | Change of the taps, Tg | Change of OH | Microbes, Tg | Fossil gas, Tg |
|---|---|---|---|---|
| the level | +8 to +103 | −12 to +6 % | −26 to +83 | −28 to +79 |
| with carbon | +10 to +100 | −12 to +5 % | +28 to +78 | −21 to +22 |
| with methyl chloroform | +48 to +131 | −5 to +12 % | −10 to +95 | −8 to +97 |
| all three | **+47 to +128** | **−5 to +11 %** | **+47 to +93** | **−4 to +36** |

Carbon and methyl chloroform do different jobs. Carbon says *who*: mostly microbes, with fossil gas up by 36 Tg at most. But it can't say how much of the rise was OH, and the ridge stays as long as it was. Methyl chloroform cuts the ridge: OH fell by 5 % at most, if it fell at all. Together they give an answer.

How strongly do they say it? We compare the evidence of the stories: how well each one predicts the record, with a penalty for freedom that it doesn't need. It's counted in nats, and 3 nats are odds of 20 to 1.

::::{figure}
:label: fig-ftm-leaks-or-oh-score

:::{anywidget} figures/leaks_or_oh.mjs
:css: figures/start.css

{
  "figure": "score",
  "alt": "How far each story is behind the best one, in nats, for four sets of records. With the level alone all are within 2.4. With carbon the story with only OH falls 25 behind, and with all three records 32"
}
:::

Zero is the best story. Further left is worse.
::::

With the level alone they're within 2.4 nats, so there's no verdict. With carbon, **the story with only OH is out**: 25 nats behind. Lighter air needs more light gas, and OH can't make it. With all three records it's 32 behind. The story with only taps does better, but it's still 3 nats behind the one where both move.

And what about the direction? Most of our fits have a bit *more* OH in the last years, not less. A chemistry reanalysis, CAMS, goes the same way: in 2020 to 2024 its methane is eaten about 5 % faster than in 2003 to 2006. If that's right, the taps opened by more than 71 Tg, since they also had to feed a faster drain.

(ftm-leaks-or-oh-step-5)=
### Step 5: The confetti runs out

There's bad news in that. Methyl chloroform was banned, so less of it is left each year.

::::{figure}
:label: fig-ftm-leaks-or-oh-fading

:::{anywidget} figures/leaks_or_oh.mjs
:css: figures/start.css

{
  "figure": "fading",
  "alt": "Methyl chloroform in the air since 1998. It falls from 65 parts per trillion to 1.9 in 2018 and 0.8 in 2025"
}
:::

The second button shows what that does to our view of OH.
::::

What fades can be measured less and less well. And a little still leaks out of old foam, perhaps 2 Gg a year. That was nothing in 2000, and now it's a large part of what's there. So the OH of a single year was known to 4 % until 2006, to 8 % in 2014, and to 24 % in 2022. **Just when methane rose fastest, we lost the gas that watched its drain.**

Other gases are being tried, for example the coolants that replaced the old ones. Their taps are still open, and somebody has to know them. Satellites that see methane in several colours may help too, because OH eats most of it in summer, and the sources follow other seasons and places.

(ftm-leaks-or-oh-code)=
## The code

Two worlds that you can't tell apart, and the ridge, in a few lines. This block runs on its own.

:::{dropdown} Twins, and what they're made of
```python
import diffrax as dfx
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

TG, TAU = 2.75, 9.1                            # Tg for a ppb; years
YEARS = jnp.arange(0.0, 41.0)
REST = 1820.0                                  # ppb
TAP = TG * REST / TAU                          # Tg/yr


def level(change):
    """The level   [ppb], after the tap and the lifetime change by these shares."""
    tap, life = TAP * (1 + change[0]), TAU * (1 + change[1])
    box = lambda t, mass, _: tap - mass / life
    return dfx.diffeqsolve(dfx.ODETerm(box), dfx.Tsit5(), 0.0, YEARS[-1], 0.25, TG * REST,
                           saveat=dfx.SaveAt(ts=YEARS), adjoint=dfx.ForwardMode()).ys / TG


more, slower = level(jnp.array([0.04, 0.0])), level(jnp.array([0.0, 0.04]))
print(f"after 20 years: {more[20] - REST:+.1f} and {slower[20] - REST:+.1f} ppb, "
      f"never more than {jnp.abs(more - slower).max():.2f} apart")

# what do flasks learn from small changes? a column of slopes for each cause   [ppb]
slope = jax.jacfwd(level)(jnp.zeros(2))
size = jnp.linalg.svd(slope, compute_uv=False)
print(f"the two columns differ by {jnp.abs(slope[:, 0] - slope[:, 1]).max():.4f} ppb at most,")
print(f"so the flasks see one number and not two: {size[0]:.0f} and {size[1]:.3f}")
```
:::

(ftm-leaks-or-oh-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| OH walks by about 1.5 % a year | a big fire year, a volcano, a lockdown | a jump that we give to the taps | let it jump, and see what the ridge does |
| methyl chloroform leaks as we think | old foam, or somebody breaks the ban | OH that's too low | two halves, which catch a new leak |
| the whole drain follows OH | soils and the stratosphere take a tenth | little | a drain each |
| the marks of the sources don't change | feeds, new gas fields | microbes that aren't there | [31.3](#ftm-isotopes) |
| one box | sources and OH are both strongest in the tropics | a ridge that looks longer than it is | [a globe](#ftm-ch32), with stations where they stand |

If you remember one thing: **one curve, two causes. A better record of the same thing doesn't help. A second thing does.**

Next: whoever opened the tap, somebody can close part of it. What would that buy? That's [31.5](#ftm-what-a-cut-buys).

(ftm-leaks-or-oh-words)=
## Words and symbols

:::{dropdown} Words

- **$E$, $\tau$, $B$**: the tap in Tg a year, the lifetime in years, the mass in Tg.
- **$\delta E / E$**: the change of the tap as a share of it. This $\delta$ means "a small change", and has nothing to do with isotopes.
- **OH**: the radical that takes about nine tenths of the methane.
- **Methyl chloroform**: a banned cleaning fluid. Hardly any comes out, and OH does four fifths of its cleaning, so how fast it fades tells us about OH.
- **Ridge**: pairs of causes that fit equally well.
- **Evidence, nats**: the logarithm of how well a story predicted the record before it was fitted. A gap of 3 means odds of 20 to 1.
- **CAMS**: the Copernicus service that runs a chemistry model with satellite data in it.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-planet-boxes/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-planet-boxes). Methane and methyl chloroform are from [Indicators of Global Climate Change 2025](https://github.com/ClimateIndicator/data) (CC BY 4.0). Heavy carbon is from NOAA GML and the University of Colorado ([doi:10.15138/9p89-1x02](https://doi.org/10.15138/9p89-1x02)), averaged in [S. Pandey's two-box model](https://github.com/sudshu/methane-2-box-model). The loss in CAMS comes from the same place and contains modified Copernicus Atmosphere Monitoring Service information [2026].
