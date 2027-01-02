---
title: "33.4 · Sources and OH together: what data can't separate"
subtitle: "Follow the methane · the whole globe"
short_title: "33.4 Sources and OH together"
description: "Five per cent less OH looks almost like 22 Tg more methane, on every map and in every month. We let an inversion of 2019 change both at once. Its range for the sum of all sources grows from 7 to 18 Tg on either side, and the answer slides along a ridge to a place that is hard to believe. Then we ask how well a second gas must know OH."
label: "ftm-sources-and-oh"
date: "2027-01-02"
keywords: ["methane", "hydroxyl radical", "OH", "null space", "atmospheric inversion", "methyl chloroform", "identifiability"]
---

+++ {"part": "abstract"}

Until now our inversion took the fire as known: so much OH in each place and month, and so much methane burned. Nobody knows it that well. So we give OH sixteen knobs, one for each belt and season, and turn them together with the sources. First we look at twins: the air after 5 % less OH, and the air after the sources that imitate it best. They look nearly the same. What's left between them is 0.5 ppb, and a reading is off by 8. So the range for the sum of all sources grows from 7 to 18 Tg on either side. In the real 2019 the answer even slides to 512 Tg with 15 % less OH, which is hard to believe. We show what pulls it there, and how well another gas would have to know OH to stop it.

+++

(ftm-sources-and-oh-problem)=
## The problem

In [33.1](#ftm-regions) we got 580 Tg for all sources of 2019, with a range of only 7 Tg on either side. That's one per cent. It looks too good, and it is.

The air holds what came out minus what burned. We measured the air. So if we're wrong about the burning, we'll be wrong about the sources by the same amount, and nothing in the fit will complain. In [33.1](#ftm-regions) we told the inversion that we know the fire exactly. It believed us.

In [31.4](#ftm-leaks-or-oh) you saw this for the planet as one box, over the years. More gas or less OH: a tie. Now we have a whole globe with maps and seasons. OH lives in the tropics, and it follows the Sun. Sources sit over land. That should leave different prints in the air, shouldn't it?

Ocean people have a cousin of this problem. The surface layer warms because the Sun heats it more, or because less cold water mixes up from below. You have a thermometer. Which one was it?

**If we let the sources and the fire change at the same time, what do the data still tell us?**

### Running example: 2019, with a fire we don't know

The same year, the same satellite and flasks as in [33.1](#ftm-regions). Our OH burns 486 Tg in 2019, and the sources put out some 590. (The soils, the stratosphere and the growth take the rest.)

(ftm-sources-and-oh-idea)=
## The idea

**ELI5: the cookie jar.** Every evening you count the cookies in the jar. Today there are three more than you expected. Did Grandma bake more? Or did your brother eat fewer? The jar can't tell you. But if you know that your brother was ill, it's easy. So to learn about Grandma, go and ask how your brother is.

```text
   sources q           OH
      │                 │
      ▼                 ▼
  ┌───────┐         ┌───────┐
  │ + gas │         │ − gas │
  └───┬───┘         └───┬───┘
      └───────┬─────────┘
              ▼
       one number in ppb ───► which?
              ▲
  a second gas that only
  OH touches, e.g. CH₃CCl₃
```

In the language of [33.1](#ftm-regions-alg), OH gets columns in $\mathbf{H}$ like any other unknown. If two columns look alike, the data can only tell their sum. That's all. The rest of this page is about *how much* alike they are.

:::{prf:algorithm} Sources and losses in one inversion
:label: ftm-sources-and-oh-alg

**Input:** the problem of [33.1](#ftm-regions-alg), and a loss with knobs.

1. Run the model once more for each knob of the loss, for example with 10 % less OH in one belt and season.
2. Add these runs as columns to $\mathbf{H}$, and say how well you know each knob.
3. Look at the twins: which sources imitate the loss best, and what's left between them ([Step 1](#ftm-sources-and-oh-step-1))?
4. Solve for all at once, and look at the covariance, not just at the error bars ([Step 2](#ftm-sources-and-oh-step-2)).
5. Ask what an outside measurement of the loss would change ([Step 4](#ftm-sources-and-oh-step-4)).
:::

(ftm-sources-and-oh-see)=
## See it

(ftm-sources-and-oh-step-1)=
### Step 1: Meet the twins

We take 5 % off OH, everywhere and all year, and run the model. 24 Tg less burn. By December the columns have 7.8 ppb more, as a mean over the globe.

Then we hand these readings to the inversion and don't tell it about OH. It has to explain them with sources alone.

::::{figure}
:label: fig-ftm-sources-and-oh-twins

:::{anywidget} figures/sources_and_oh.mjs
:css: figures/start.css

{
  "figure": "twins",
  "alt": "Two world maps of the extra methane in December that look nearly the same: 5 per cent less OH gives 7.8 ppb more as a mean, and the best sources 7.0"
}
:::

Switch between the twins, and play the year. "The difference" has a colour scale that is six times finer.
::::

It finds 22 Tg of extra sources, and spreads them mostly over the tropics. The largest parts go to the wetlands of tropical America (4.8 Tg) and to Southeast Asia (3.8). Compare the two maps. They're nearly twins. Methane lives for 9 years and gets around in one, so wherever you take gas away or add some, the trace is soon everywhere.

::::{figure}
:label: fig-ftm-sources-and-oh-belts

:::{anywidget} figures/sources_and_oh.mjs
:css: figures/start.css

{
  "figure": "belts",
  "alt": "The difference between the twins by latitude and month: mostly below 1 ppb, more from less OH in the south in autumn and in December"
}
:::

Here by latitude. Full colour is 1 ppb.
::::

What's left between them, at the places and months where the satellite looked, is typically 0.5 ppb. The signal itself was 4.8. And one of our readings is off by 8 ppb, mostly because of the model. So nine tenths of what OH does can be explained away by sources that don't exist.

Is there *nothing* to hold on to? A little is left. Less OH shows more in the far south, where there are no sources to imitate it, and it has a season. With a perfect model and very many readings you could use that. There are studies that count on it [@zhang2018]. Ours isn't a perfect model.

(ftm-sources-and-oh-step-2)=
### Step 2: The ridge

Now we give OH its knobs, 16 of them: four belts of latitude and four seasons. We say that each may be wrong by 5 %, and all of them together by another 5 % (one sigma). That's about what people take from methyl chloroform. Then we solve for sources and OH at once.

::::{figure}
:label: fig-ftm-sources-and-oh-ridge

:::{anywidget} figures/sources_and_oh.mjs
:css: figures/start.css

{
  "figure": "ridge",
  "alt": "The sum of all sources against the strength of OH: a wide circle before any reading, and a narrow tilted ellipse after them, which sits at 512 Tg and 15 per cent less OH, outside of the circle"
}
:::

Each ellipse holds 90 %. Look at how it's tilted, and then at where it sits.
::::

Look at the shape first. Before any reading it's a wide circle. The readings squeeze it into a thin, tilted ellipse. Across it we know a lot. Along it we know little: 1 % less OH goes with about 4 Tg less gas from the sources. The errors of the two go together with a correlation of −0.90.

And so the range for the sum of all sources grows from 7 Tg on either side to 18. That's the honest number.

Did you notice where it sits? Outside of the circle, at 512 Tg and with 15 % less OH. We'll get to that in [Step 3](#ftm-sources-and-oh-step-3). Let's first check the machine.

::::{figure}
:label: fig-ftm-sources-and-oh-known

:::{anywidget} figures/sources_and_oh.mjs
:css: figures/start.css

{
  "figure": "known",
  "alt": "The made-up world with five per cent less OH, by region: with OH taken as known most tropical sources come out a few Tg too high, and with OH free they are nearer to the truth"
}
:::

The made-up world of 33.1, and now with 5 % less OH. Orange believes the wrong OH, blue may change it.
::::

In the made-up world OH is 5 % weaker than we think, and we know all sources. If we stick to the wrong OH, the sum comes out as 615 Tg. The truth is 590. That's 24 Tg too much, and the claimed range is 607 to 622. 22 of the 24 come from the wrong OH, as with the twins. The other 2 were there before. With OH free we get 587 (569 to 605), and OH 6.6 % weaker. Good. It isn't sure, but it's right.

Now see who got the blame when OH was taken as known. Next to the same world without the change in OH, tropical America gets 6 Tg more, Southeast Asia 4 and tropical Africa 3. So a wrong OH doesn't only move the sum. It writes itself onto the map, where it's warm and sunny. **If a paper finds more gas from the tropics, ask what it did with OH.**

(ftm-sources-and-oh-step-3)=
### Step 3: So why does 2019 slide away?

For the real year the free fit says 512 Tg (494 to 530), and 15 % less OH than in our model. Should we believe it?

Look at what it bought. The misses of the satellite go from 7.9 to 7.5 ppb, and those of the flasks from 11.7 to 11.0. In ppb that's small. But the fit counts 15,000 readings, and for it the gain is large enough to pay for leaving the circle. And the move costs little. Next to the maps, 74 Tg less burn and 80 Tg less come out, and the two nearly cancel. It's a walk along the ridge. On such a walk a tiny flaw of the model can push you very far.

And we know that our model has flaws. Its stratosphere is too young, its storms and winds are daily means, and its boxes are 400 km wide ([chapter 32](#ftm-ch32)). None of that is in the list of unknowns. The sixteen OH knobs are, so they get bent until they help. It's like fitting a tide gauge with a tide that's missing from your list: the others will grow to fill in.

There's a witness against it. Methyl chloroform only burns with OH, and it stopped coming out decades ago. Its decline puts the lifetime of methane near 9.1 years, and people usually allow for about a year on either side. With 15 % less OH our model would have 10.5. Others who did this with TROPOMI's year of 2019 also found that methane alone doesn't separate the two [@yu2023].

So we keep 580 Tg as the answer for OH as we have it, and we add what we just learned: **for each per cent that OH is weaker, take off 4 to 5 Tg.**

(ftm-sources-and-oh-step-4)=
### Step 4: Ask another gas

What would help? Not more methane. We need something that OH touches and our sources don't.

That's methyl chloroform. It was a solvent, it was banned, and since then it has only been going away. How fast it goes tells you how much OH there is. But each year there's 15 to 18 % less of it, and soon there won't be enough to measure. People are looking for a successor among the newer gases in fridges and air conditioners. Those still have sources, but small ones and only on land.

How good does such a witness have to be?

::::{figure}
:label: fig-ftm-sources-and-oh-knob

:::{anywidget} figures/sources_and_oh.mjs
:css: figures/start.css

{
  "figure": "knob",
  "alt": "The ellipse of sources and OH shrinks as OH is known better: with 8 per cent the sources are known to 18 Tg, with 3 per cent to 14, with 2 per cent to 10 and with OH known exactly to 7"
}
:::

Pull the slider to the left: from a vague witness to a perfect one. The cross is the truth.
::::

If OH is known to within 8 % (the 5 % from above, as a 90 % range), we have the case from before: 18 Tg on either side. At 3 % it's 14, and at 2 % it's 10. If we know it exactly we're back at 7, where methane itself is the limit. So a witness that's good to 2 % would nearly halve the range.

But look where the cross is when you pull the slider all the way. In this made-up world the witness is *wrong* by 5 %, and we tell the inversion to trust it. Then we're back at 615 Tg with a tiny range. A bad witness that you trust is worse than no witness.

(ftm-sources-and-oh-step-5)=
### Step 5: What else can't be seen?

OH is one blind spot. Are there more? The covariance of the answer knows all of them. We can ask it for the combination of sources that is known worst, then for the next one, and so on. Mathematically these are its eigenvectors.

::::{figure}
:label: fig-ftm-sources-and-oh-directions

:::{anywidget} figures/sources_and_oh.mjs
:css: figures/start.css

{
  "figure": "directions",
  "alt": "The widest direction that the readings leave open is less burning by OH together with less gas from the sources, mostly tropical ones, known to 19 Tg. The second is more wetlands and fewer other sources in tropical America, known to 10"
}
:::

Orange and blue bars move together, in opposite ways. The data hardly mind.
::::

Number 1 is our ridge: OH leaves 11 Tg more, and the sources let out 10 less, 6 of them in the tropics. Number 2 is tropical America: 5 Tg more from wetlands and 3 less from everything else, such as cattle. Number 3 is the same swap in tropical Africa. Both make sense. A cow next to a swamp makes the same gas in the same box.

To tell cows from swamps you need something else again. The carbon in their methane is a bit different ([31.3](#ftm-isotopes)), and swamps follow the rain. To tell South Asia from Southeast Asia (number 4) you'd need more looks in the rainy season.

It's a good habit. Don't only ask an inversion for its error bars. Ask for its blind spots, because they tell you which measurement to go and make.

(ftm-sources-and-oh-code)=
## The code

You don't need a globe to see the ridge. Two boxes and a few lines do it.

:::{dropdown} Two halves of the globe, and how well OH is known
```python
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from gaussx_infer import linear_gaussian_update

jax.config.update("jax_enable_x64", True)
PPB = 2.75                                                # Tg of methane in a ppb of the globe
MIX = 1.0                                                 # years for north and south to mix


def air(x, start=jnp.array([1900.0, 1800.0]), steps=24):
    """Two halves of the globe for two years. x: sources north and south [Tg/yr], and by
    how many per cent OH is weaker. Gives both halves each month   [ppb]."""
    def month(c, _):
        burned = c * (1 - x[2] / 100) / 9.1
        mixed = (c[::-1] - c) / (2 * MIX)
        c = c + (x[:2] / (PPB / 2) - burned + mixed) / 12
        return c, c

    return jax.lax.scan(month, start, None, steps)[1].ravel()


maps = jnp.array([410.0, 170.0, 0.0])
H = lx.MatrixLinearOperator(jax.jacfwd(air)(maps))        # nearly a straight line
noise = lx.DiagonalLinearOperator(jnp.full(48, 3.0**2))

for known in (0.1, 2.0, 5.0, 10.0):                       # how well we know OH, in %
    before = lx.DiagonalLinearOperator(jnp.array([60.0, 40.0, known]) ** 2)
    zero = jnp.zeros(3)
    cov = linear_gaussian_update(zero, before, H, noise, jnp.zeros(48)).cov.as_matrix()
    both = jnp.array([1.0, 1.0, 0.0])
    total = jnp.sqrt(both @ cov @ both)
    tie = (both @ cov)[2] / total / jnp.sqrt(cov[2, 2])
    # OH known to, sources to, OH afterwards to, and how both errors go together
    print(f"{known:4.1f} % {total:5.1f} Tg {jnp.sqrt(cov[2, 2]):4.1f} % {tie:6.2f}")
```
:::

Each line has how well OH is known before, then how well the sources come out, then OH itself, and the tie between both errors:

```text
 0.1 %   1.2 Tg  0.1 %  -0.46
 2.0 %  11.1 Tg  2.0 %  -1.00
 5.0 %  25.9 Tg  4.6 %  -1.00
10.0 %  43.0 Tg  7.7 %  -1.00
```

`jax.jacfwd` gives the columns of $\mathbf{H}$, also the one for OH. If we know OH to 0.1 %, two years of data pin the sources to about a Tg a year. If we know it to 5 %, it's 26, and OH itself is hardly known better than before. The tie is their correlation, and it goes to −1. In two boxes there's really nothing to hold on to. The globe does a bit better, with its belts and seasons, as you saw.

(ftm-sources-and-oh-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| OH is known | always, to some per cent | a tight sum, and false sources in the tropics | give it knobs, and a witness |
| the witness is right | its own sources are not zero | a tight and wrong answer | give the witness an error, too |
| the model has no flaws | winds, storms, the stratosphere | the fit runs along the ridge | look where the answer sits, not just how wide it is |
| methane doesn't change OH | pulses, or trends over years | a lifetime that is some 30 % longer for a pulse | the feedback of [31.5](#ftm-what-a-cut-buys) |

If you remember one thing: **methane tells you what came out minus what burned, and to split the two you have to ask another gas.**

Next: [33.5](#ftm-bright-deserts) looks at another way to fool an inversion. This time it's the satellite, and the ground under it.

(ftm-sources-and-oh-words)=
## Words and symbols

:::{dropdown} Words

- **OH**: the hydroxyl radical, the molecule that starts the burning of methane in air. We call it the fire.
- **Ridge**: a line in the space of unknowns along which the fit hardly changes.
- **Null direction**: a change of the unknowns that the data can't see at all. In practice: that they see worse than your own guess.
- **Witness**: here, a gas whose sources are known, so that its decline tells us OH.
- **Methyl chloroform**: CH₃CCl₃, a solvent that was banned under the Montreal Protocol.
- **$\mathbf{H}$, $\mathbf{q}$**: the responses and the unknowns, as in [33.1](#ftm-regions-words). Here $\mathbf{q}$ also holds 16 numbers for OH, in per cent.
:::

The satellite data are the blended TROPOMI+GOSAT product [@balasus2023] and contain modified Copernicus Sentinel data [2019]. Flasks are from NOAA GML. All numbers come from GeoBench, [`reports/ftm-invert-the-planet/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-invert-the-planet).
