---
title: "26.5 · False alarms that come back: a rate for each site"
subtitle: "Follow the methane · how often a site leaks"
short_title: "26.5 False alarms that come back"
description: "One well pad in New Mexico looks like a leak on 35 of 46 clear days, and the culprit looks like a pond. We give each site a false alarm rate of its own, measure it with plumes turned inside out, and test on 240 leaks of our own. Of 685 pads without one, 70 were called a leak before. At the end it's none."
label: "ftm-fools-back"
date: "2027-01-02"
keywords: ["methane", "persistency", "false alarms", "impostors", "beta-binomial", "empirical Bayes", "negative control", "gas field", "Sentinel-2"]
---

+++ {"part": "abstract"}

In 26.2 a false alarm was bad luck, with the same small chance everywhere. Over a real gas field it isn't. We run our detector over 925 well pads in New Mexico on 46 clear days of 2026. If all places were alike, none should look like a leak ten times. In fact 42 pads do, and one of them 35 times. It lies beside something that looks like a pond. A model with one rate of false alarms for everybody calls such a site a leak that never stops, and it's quite sure. We repair it in three steps. Each site gets a false alarm rate of its own. We measure this rate with a control: plumes turned inside out, which no gas can make, but noise makes just as often. And we look at directions, since a real plume turns with the wind and a pond stays where it is. To test it we put 240 leaks of our own into the pictures. The first model calls 70 of the other 685 pads a leak; the last one calls none, and finds 133 of our 240. The price is that small and rare leaks now stay hidden, and we show which.

+++

(ftm-fools-back-problem)=
## The problem

In [26.2](#ftm-clear-looks) we corrected a share for false alarms with one number: on 3.5 % of the looks, the detector sees a plume where there is none. We also saw that this is a mean over very different places. One of them was called a plume on 57 of 125 looks.

For the well in Algeria that didn't matter. It leaked nearly always. But now think of a whole field, with hundreds of sites that mostly *don't* leak. You sort them by how often they were called a plume, and send the crew to the top of the list. What's at the top?

### Running example: a gas field in New Mexico

It's the field of [chapter 23](#ftm-one-site): 40 by 15 km in the Permian Basin. From its list of sites we take the 925 that are far enough from the edge, and call them pads. As a comparison we draw 925 empty places at random, at least 300 m from every pad.

We run the detector of [26.2](#ftm-clear-looks) on 51 Sentinel-2 passes of 2026. There are no "clean days before the leak" here, so each day is compared with the middle of the ten days nearest to it. The ground is busier than a desert, so the line is higher: a plume must read *three* times what a typical empty place reads. That leaves 46 looks.

::::{figure}
:label: fig-ftm-fools-back-counts

:::{anywidget} figures/fools_back.mjs
:css: figures/start.css

{
  "figure": "counts",
  "alt": "How many places are called a plume so and so many times in 46 looks. Most pads and empty places have 0 to 3. But 42 pads and 5 empty places have 10 or more, up to 41, where none would if all places were alike"
}
:::

The scale is squeezed, or you wouldn't see the single sites on the right. They're the whole story.
::::

On average an empty place is called a plume on 1.8 % of the looks, and most of them never. If all places had this rate, nobody should reach ten. But 42 pads do, and 5 of the empty places. The worst pad has 35 of 46, and the worst *empty* place has 41.

Do 42 pads leak? Let's look at three of the worst.

::::{figure}
:label: fig-ftm-fools-back-again

:::{anywidget} figures/fools_back.mjs
:css: figures/start.css

{
  "figure": "again",
  "alt": "Maps of 900 metres around three pads on twelve days. Beside each of them is a rectangle full of strong orange and blue speckles that stays in the same place on every day, while the rest of the ground is calm"
}
:::

Move through the days. The rectangles never move, and they are orange and blue at the same time.
::::

Those rectangles look like ponds, where oil companies keep the water that comes up with the oil. Water is nearly black in the short-wave infrared. So the ratio of two bands is one tiny number over another, and it jumps around from day to day. Some days the jumps happen to look like a plume.

(ftm-fools-back-idea)=
## The idea

**ELI5: the dog that always barks.** You have two neighbours with dogs, and you want to know who gets visitors. One dog barks only when somebody comes. The other one barks at everything: cats, leaves, the moon. If you only count barks, the second house is full of guests. So you ask something else: how often does this dog bark at three in the morning, when surely nobody comes? That tells you about the *dog*, and then you can read its barks.

For us, "three in the morning" is a plume turned inside out. Methane makes one band darker than the other, never brighter. So a plume with the wrong sign can't be gas. But noise doesn't care about signs, and the pond makes as many wrong ones as right ones. Count the impossible plumes, and you know the dog.

In other fields this is called a negative control. In satellite gravity or altimetry you'd look at a quiet patch of ground to learn the noise. Here each site gives us its own.

:::{prf:algorithm} Leak or fool?
:label: ftm-fools-back-alg

**Input:** for each site, $k$ plumes in $n$ looks, $m$ mirror images of plumes, and the direction of each plume.

1. Give each site $s$ a false alarm rate $\alpha_s$ of its own. Learn from all sites together how these rates are spread.
2. Work out the chance of $k$, $m$ and the directions if the site *never* leaks, summed over all $\alpha_s$.
3. Do the same if it leaks on a share of the looks, for every share.
4. Learn from all sites which part of them leaks. Then the two chances give the chance that *this* site leaks.
:::

(ftm-fools-back-ways)=
## Three repairs

(ftm-fools-back-step-1)=
### Step 1: A rate for each site

In [26.2](#ftm-clear-looks) a look at a site showed a plume with the chance $\pi_\text{on} \, p_d + (1 - \pi_\text{on} \, p_d) \, \alpha$. We change one letter: $\alpha$ becomes $\alpha_s$, one for each site $s$.

Now we have a problem. If a site has 35 plumes, is that a large $\pi_\text{on}$ or a large $\alpha_s$? From this number alone you can't know. It's a ridge again. But the sites *together* help. We say that their rates come from one law,

:::{important} False alarms that belong to the site

$$
\begin{aligned}
\alpha_s &\sim \text{Beta}(a, b) \\
q_s &= u_s + (1 - u_s) \, \alpha_s \\
k_s &\sim \text{Binomial}(n, q_s)
\end{aligned}
$$ (ftm-fools-back-eq-site)

where $q_s$ is the chance that a look shows a plume, and $u_s$ the share of looks with a leak that we *see*, $\pi_\text{on} \, p_d$. It's zero for a site that never leaks.
:::

and we find $a$ and $b$ from all pads at once. Most sites have a rate near zero, and a few a large one. So a site with 35 plumes *may* be a fool. The model no longer has to call it a leak.

(ftm-fools-back-step-2)=
### Step 2: Turn the plume inside out

We don't need to guess $\alpha_s$. We run the same detector on the same pictures with the sign flipped, and count.

::::{figure}
:label: fig-ftm-fools-back-mirror

:::{anywidget} figures/fools_back.mjs
:css: figures/start.css

{
  "figure": "mirror",
  "alt": "For each pad the number of mirror images against the number of plumes. Without leaks the points scatter around the diagonal, up to 35 plumes and 26 mirror images. With 240 leaks of ours added, these move far to the right and stay low"
}
:::

On the dashed line a site has as many impossible plumes as possible ones. Then press *with leaks of ours*.
::::

It works better than we hoped. Over the pads, the two counts go together with a correlation of 0.83, and over the empty places 0.85. The worst pad has 35 plumes and 26 mirror images. A leak moves a site to the *right*, and much less up.

In the model the mirror images get a law of their own, $m_s \sim \text{Binomial}(n, \alpha_s)$, with a little extra scatter, since the two rates are close but not equal.

(ftm-fools-back-step-3)=
### Step 3: Which way does it point?

A pond lies north-east of the pad today, and it will tomorrow. So its false plumes point the same way. A real plume goes with the wind.

::::{figure}
:label: fig-ftm-fools-back-compass

:::{anywidget} figures/fools_back.mjs
:css: figures/start.css

{
  "figure": "compass",
  "alt": "Roses of the directions of all plumes. The real leak in Algeria points everywhere, with at most 23 percent in one of eight directions. At the three pads one or two directions have most of them"
}
:::

The first one is the real well of 26.2, with its 84 plumes in ten months.
::::

At the real leak no direction out of eight has more than 23 % of the plumes. At site A one has 57 %, at site C 69 %. So we add a law for the directions. At a fool each site has its own favourites. At a leak all sites share the winds. We take the winds from the plumes of the well in Algeria, since we have no other long record of real ones, and check below what that's worth.

(ftm-fools-back-test)=
## Does it work?

(ftm-fools-back-step-4)=
### Step 4: 240 leaks of our own

Nobody knows which pads in this field really leaked in 2026. So we choose 240 of the 925 pads at random and put a leak at each, as in [26.2](#ftm-clear-looks): torn plumes in winds that change from day to day. It's on for 10, 20, 40 or 80 % of the days, with 4, 8 or 16 t/h (as if the wind blew with 3 m/s, as in 26.2). When it's on, a look sees it in 35, 78 or 98 % of the cases. The gas goes in *before* we subtract the days around, so a leak that is nearly always on spoils its own background, as a real one would.

The pads keep their ponds. A model gets all 925, isn't told which are which, and gives each a chance to leak. We call a pad a leak if the chance is above 50 %. The other 685 pads count as "no leak". One of them may well have leaked in 2026, and then a model that finds it is blamed for nothing. That's the same for all models.

::::{figure}
:label: fig-ftm-fools-back-judge

:::{anywidget} figures/fools_back.mjs
:css: figures/start.css

{
  "figure": "judge",
  "alt": "Pads that each model calls a leak. One rate for all: 195 of ours and 70 others. A rate for each site: 91 and 18. With directions 132 and 6, with mirror images 114 and 7, with both 133 and none"
}
:::

Orange is a leak of ours. Purple is, as far as we know, a wasted trip for the crew.
::::

| model | our leaks found, of 240 | other pads called, of 685 | found if 1 % of the others may pass |
|---|---|---|---|
| one rate for all | 195 | 70 | 17 % |
| a rate for each site | 91 | 18 | 17 % |
| … and the directions | 132 | 6 | 57 % |
| … and the mirror images | 114 | 7 | 48 % |
| … and both | 133 | 0 | 76 % |
| *no model:* plumes minus mirror images | – | – | 49 % |

The first row finds the most. It also sends the crew to 70 other pads. And the last column shows something worse: the top of its list is full of ponds. If you may be wrong on only 1 % of the others, you find just 17 % of the leaks.

A rate for each site alone is careful, but it knows no more. It puts the sites in the very same order, and only trusts them less. The mirror images and the directions are two such checks. They know different things, and together they let no other pad through.

Three doubts we had ourselves:

- *Isn't it cheating to use the same winds for our leaks and for the model?* A bit. So we tried the model without any idea of the winds, all directions alike. It finds 132 and calls no other pad. What counts is that the plumes *turn*, and not where to.
- *Can't you just subtract the mirror images from the plumes?* You can, and at the top of the list it does just as well as the model that knows the same: 49 and 48 %. What the model adds is a chance that you can read, and a place to put the directions. With them it's 76 %.
- *How much is luck?* We ran it all a second time with other draws of the 240 leaks. Then the last model found 148 and again called no other pad, and one rate for all found 194 and called 70. So believe the order and not the last digit.

(ftm-fools-back-step-5)=
### Step 5: What did we lose?

::::{figure}
:label: fig-ftm-fools-back-kinds

:::{anywidget} figures/fools_back.mjs
:css: figures/start.css

{
  "figure": "kinds",
  "alt": "Share of our leaks that are found, by size and by the time they are on. With the full model nearly all leaks that are on for 40 percent of the time with 8 tonnes per hour or more, but 0 to 15 percent of those that are on for 10 percent of the time"
}
:::

Press *one rate for all*, and then *+ both*. Look at the left column.
::::

Leaks that are on for 40 % of the days with 8 t/h or more are nearly all found, 95 % and up. But a leak that is on for 10 % of the days is mostly lost now: 0 to 15 % are found, and it was 30 to 70 % with the first model. Of the 107 leaks that we lose, 86 are on for a fifth of the time or less. Four or five plumes in a year aren't enough to say that this dog isn't just a barker.

That's the price, and you can choose how much you pay. Move the line from 50 % down to 20 %, say, and you get some of them back, with a few wrong ones.

(ftm-fools-back-step-6)=
### Step 6: Is a chance a chance?

If a model says 80 %, then 8 of 10 such pads should have a leak.

::::{figure}
:label: fig-ftm-fools-back-honest

:::{anywidget} figures/fools_back.mjs
:css: figures/start.css

{
  "figure": "honest",
  "alt": "Pads with a leak of ours against the chance that the model gives. The first model says 99 percent for 231 pads, of which 75 percent have one. The full model lies above the diagonal: it says 18 percent where 82 percent have one"
}
:::

Above the dashed line a model is too shy, and below it is too bold.
::::

The first model says "99 %" for 231 pads, and one in four of them has no leak of ours. That's the worst kind of wrong. The last model errs on the other side. It's too shy: where it says 18 % on average, 82 % have a leak. It believes that 16 % of the pads leak, and we put a leak at 26 %, many of them too small to be noticed. So *here* its chances mean "at least". In a real field far fewer pads may leak, and then it needn't be so.

And the real field, without our leaks? None of the 685 pads that we left alone gets above 30 %. That doesn't mean that nothing leaked there in 2026. It means that no leak was large and frequent enough for Sentinel-2 to tell it from a fool. The aircraft of [26.1](#ftm-seen-k-of-n) sees leaks that are a hundred times smaller.

(ftm-fools-back-code)=
## The code

plumax doesn't have a false alarm rate for each site yet ([plumax#497](https://github.com/jejjohnson/plumax/issues/497)), so here is the idea with the mirror images, on a field that we make up.

:::{dropdown} Leak or fool, from plumes and mirror images
```python
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import beta, binom

rng = np.random.default_rng(0)
n, sites = 46, 900
alarm = rng.beta(0.6, 9.0, sites)                                     # each site's own false alarms
leak = rng.random(sites) < 0.15
seen = np.where(leak, rng.uniform(0.1, 0.8, sites), 0)                # share of looks with a leak that we see
plumes = rng.binomial(n, seen + (1 - seen) * alarm)
mirror = rng.binomial(n, alarm)

a_grid, u_grid = np.geomspace(2e-4, 0.9, 60), np.linspace(0, 1, 41)
# log P(plumes | seen, alarm) for each site: (sites, seen, alarm)
log_k = binom.logpmf(plumes[:, None, None], n, np.minimum(u_grid[:, None] + (1 - u_grid[:, None]) * a_grid, 1))
log_m = binom.logpmf(mirror[:, None], n, a_grid)


def compare(p, use_mirror):
    """log P(what we know of a site), if it never leaks and if it does."""
    law = beta.logpdf(a_grid, *np.exp(p[:2])) + np.log(a_grid)
    law = law - logsumexp(law) + use_mirror * log_m
    fits = logsumexp(log_k + law[..., None, :], axis=2)
    return fits[:, 0], logsumexp(fits[:, 1:], axis=1) - np.log(len(u_grid) - 1)


def misfit(p, use_mirror):
    never, some = compare(p, use_mirror)
    return -np.logaddexp(np.log1p(-expit(p[2])) + never, np.log(expit(p[2])) + some).sum()


for use_mirror in (0, 1):
    p = minimize(misfit, [-0.5, 2.0, -2.0], args=(use_mirror,), method="Nelder-Mead", options=dict(maxiter=120)).x
    never, some = compare(p, use_mirror)
    chance = expit(p[2] + some - never)
    print(f"{'with' if use_mirror else 'without'} mirror images: {(chance > 0.5)[leak].sum()} of {leak.sum()} leaks found, {(chance > 0.5)[~leak].sum()} fools called a leak")
```
:::

(ftm-fools-back-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a fool makes as many mirror images as plumes | something only ever darkens band 12, like a wet or freshly oiled road | plumes and no mirror images | the directions help, and a picture of the site |
| a leak makes no mirror images | it is nearly always on, so it's in the background too | mirror images on its quiet days | older pictures as background |
| a fool has favourite directions | a flare, whose heat sits in the pad itself | directions all over | look for heat at night, [22.6](#ftm-beyond-colour) |
| a site's rate stays the same | a pond is dug or dries out | quiet, and then many alarms | let the rate change, or split the year |
| the test leaks look like real ones | real leaks are rarer and smaller than ours | fewer finds than here | read our table as a comparison of models |

If you remember one thing: **a site that always looks like a leak is a reason to look at the site, not to send the crew. Ask how often it shows what gas can't do.**

That's the end of chapter 26. We can now say how often a site leaks, when the next leak might come, and who only pretends. We always took one rate for all hours and all seasons, though. Chapter 27 lets it change.

(ftm-fools-back-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $n$ | number of looks | scalar | – |
| $k_s$ | plumes at site $s$ | (sites,) | – |
| $m_s$ | mirror images of plumes at site $s$ | (sites,) | – |
| $\alpha_s$ | rate of false alarms of site $s$ | (sites,) | – |
| $a, b$ | the law of these rates | scalar | – |
| $q_s$ | chance that a look at site $s$ shows a plume | (sites,) | – |
| $u_s$ | share of looks with a leak that we see, $\pi_\text{on} \, p_d$ | (sites,) | – |
| $\pi_\text{on}$, $p_d$ | share of the time on, and chance to see it then | scalar | – |

:::

:::{dropdown} Words

- **Fool** or **impostor**: a site that looks like a leak and isn't one.
- **Mirror image**: a plume with the sign flipped, brighter where gas would make it darker. Gas can't do that.
- **Negative control**: a measurement in which you know that there's nothing, to see what the instrument makes up.
- **Empirical Bayes**: the spread of a quantity over many sites is learned from the same data.
:::

The code, the settings and the figures are in GeoBench, in [`reports/ftm-persistency/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-persistency). The list of pads comes from [chapter 23](#ftm-one-site), partly from © OpenStreetMap contributors through the Overture Maps Foundation. The pictures contain modified Copernicus Sentinel data, 2019 to 2026.
