---
title: "25.1 · Detection curves: logistic, log-logistic, probit"
subtitle: "Follow the methane · probability of detection"
short_title: "25.1 Detection curves"
description: "No instrument has a detection limit. It has a curve: the chance to see a leak, which rises with the size of the leak. We fit that curve to 784 real flights over gas with a meter on it, compare four shapes, and say what happens at the small end, where most leaks are."
label: "ftm-detection-curve"
date: "2027-01-01"
keywords: ["methane", "probability of detection", "detection limit", "logistic regression", "probit", "controlled release"]
---

+++ {"part": "abstract"}

"Our aircraft sees leaks above 10 kg/h." You find a sentence like this in every brochure, and it can't be true. At a test site in Arizona a plane missed a leak of 10.5 kg/h and saw another one of 3.4. So there's no limit, there's a slope: the chance to see a leak climbs from zero to one as the leak grows. We draw this curve through 784 passes over real gas with a meter on it, in five tests. It takes two numbers, where the curve is at one half and how steep it is. Three common shapes fit equally well. But for a leak of 1 kg/h they say one chance in 800, none at all, or one in 140, and nobody has tested it. And when an instrument sees everything above 9 kg/h and nothing below 7, the steepness can't be found at all, unless you bring a prior.

+++

(ftm-detection-curve-problem)=
## The problem

In the last chapters we found plumes, measured them, and gave each one an address. All of that was about leaks that we *saw*. From here on we ask about the others. If you fly over a field and see ten plumes, how many leaks are down there?

You can't answer this from the ten plumes. You need to know how good the instrument is at seeing, for a leak of any size. So first we have to measure the instrument.

There's only one honest way to do that. Somebody opens a valve, writes down how much gas comes out, and doesn't tell the pilot.

### Running example: a valve in the desert

A group at Stanford did this three times, in California in 2019 [@sherwin2021], and in Arizona in 2021 and, the largest one, in 2022 [@elabbadi2024]. They let gas go at a rate that only they knew, or they let none go. Planes flew over, and the companies said what they had seen. This is called a **controlled release**. We use five of these tests:

| Test | Passes over open gas | seen | Passes over a shut valve | "seen" |
|---|--:|--:|--:|--:|
| Insight M, 2022 | 173 | 124 | 18 | 0 |
| Kairos, 2019 | 208 | 190 | 21 | 0 |
| GHGSat, 2021 | 168 | 148 | 17 | 2 |
| GHGSat, 2022 | 130 | 122 | 4 | 0 |
| Carbon Mapper, 2022 | 105 | 102 | 8 | 0 |

(Insight M is the newer name of Kairos. In 2019 the rate is that of natural gas, of which methane is only the larger part, so that row comes out a little too high.) Before the count, some passes were thrown out. Insight M dropped 39 of its own, most of them over large leaks, for things like a steep turn, a plume cut off at the edge, or glare. That's its right, but remember it: the curve is for passes *that it trusts*.

Most of this page uses the first row, because Stanford let small leaks go for it, and it missed some of them. That's what makes it useful.

(ftm-detection-curve-idea)=
## The idea

**ELI5: a fishing net.** You go fishing with a net. Whales never get through it. Tiny fish always do. And for the ones in between it depends: how they swim, how the net hangs, if they're lucky. Now you count your catch and say "there are only big fish in this sea". You didn't measure the sea. You measured your net.

So before you say anything about the sea, throw some fish of a known size at the net, and count how many get through.

If you've worked with altimeter maps, you know this question as *effective resolution*. Nobody believes that the map shows every eddy above 100 km and none below. Large ones always come through, small ones only if a track happens to cross them, and in between there's a slope. And if you come from machine learning: this is logistic regression with one feature, the logarithm of the leak. There's nothing more to it. But we'll look hard at the places where it goes wrong.

:::{prf:algorithm} The curve of an instrument
:label: ftm-detection-curve-alg

**Input:** passes over gas of a known rate, and for each of them if it was seen.

1. Look at the hits and the misses, and where they overlap ([Step 1](#ftm-detection-curve-step-1)).
2. Write down a curve with a half-point and a slope, and the chance of what happened ([Step 2](#ftm-detection-curve-step-2)).
3. Find the curves that explain it well, all of them ([Step 3](#ftm-detection-curve-step-3)).
4. Try another shape, and see where the answer changes ([Step 4](#ftm-detection-curve-step-4)).
5. Say which limit you mean, with its error ([Step 5](#ftm-detection-curve-step-5)).

**Output:** the chance to see a leak of any size, and how well you know it.
:::

(ftm-detection-curve-model)=
## The curve

(ftm-detection-curve-step-1)=
### Step 1: Hits, misses, and no limit

Here's Insight M, all 173 passes. The smallest leak it saw was 3.4 kg/h, and the largest one it missed was 10.5. Between these two it's sometimes yes and sometimes no, at the same rate.

What if you still want a limit? Then the best place for it is 5.9 kg/h, and there it's wrong 9 times in 173. That sounds good. But think of who uses it: "We saw nothing, so there's no leak above 5.9 kg/h." And there was.

So let's give up the limit and ask for a chance. Write $Q$ for the rate of the leak in kg/h and $p_d(Q)$ for the chance that the instrument sees it.

(ftm-detection-curve-step-2)=
### Step 2: Two numbers, one likelihood

The curve has to go from 0 to 1. And what counts is the *ratio* of two leaks, not their difference: from 2 to 4 kg/h is a big step, from 1,002 to 1,004 is none. So the curve lives on the logarithm of $Q$:

:::{important} The detection curve

$$
\begin{aligned}
p_d(Q) &= \frac{1}{1 + e^{-\eta}} \\
\eta &= \beta_1 \ln \frac{Q}{Q_{50}}
\end{aligned}
$$ (ftm-detection-curve-eq-curve)
:::

It's called **log-logistic**. $Q_{50}$ is the leak that is seen half of the time, the *half-point*. $\beta_1$ is the slope. With a slope of 4, a leak twice as large as $Q_{50}$ is seen 94 % of the time, and one half as large 6 %. In `plumax` this is `LogLogisticPOD` (POD is short for *probability of detection*).

Now the data. Say pass $i$ flew over a leak $Q_i$, and $d_i$ is 1 if it was seen and 0 if not. Each pass is a coin with its own chance, so the chance of everything that happened is a product, and its logarithm is a sum:

:::{important} Hits and misses

$$
\begin{aligned}
\ln p(\mathbf{d}) = \sum_i \big[\, & d_i \ln p_d(Q_i) \\
+\; & (1 - d_i) \ln (1 - p_d(Q_i)) \,\big]
\end{aligned}
$$ (ftm-detection-curve-eq-loglik)
:::

Look at the second line. **The misses are data too.** Without them, the best curve would say "always seen". ([25.3](#ftm-metered) shows how badly that ends.)

Try it yourself before the computer does:

::::{figure}
:label: fig-ftm-detection-curve-by-hand

:::{anywidget} figures/detection_curve.mjs
:css: figures/start.css

{
  "figure": "by_hand",
  "alt": "173 passes of Insight M as dots, seen ones at the top and missed ones at the bottom, against the rate of the leak. Two sliders move a curve through them, and the log-likelihood says how well it fits. The best has its half-point at 5.3 kilograms an hour and a slope of 4"
}
:::

Pull the two sliders until the log-likelihood is as high as you can get it. Then press the button.
::::

Did you notice that the slope hardly matters as long as the half-point is right? Keep that in mind.

(ftm-detection-curve-step-3)=
### Step 3: Not one curve, many

The best curve for Insight M has $Q_{50}$ = 5.3 kg/h and $\beta_1$ = 4.0. But other curves are nearly as good, so we want all of them, each with its weight. That's Bayes' rule, and it needs a prior for the two numbers. Ours are wide. The half-point is somewhere around 20 kg/h, give or take a factor of 7, and the slope around 4, give or take a factor of 2.

Then we draw 2,000 curves from the posterior. Here's what nine out of ten of them cover:

::::{figure}
:label: fig-ftm-detection-curve-curve

:::{anywidget} figures/detection_curve.mjs
:css: figures/start.css

{
  "figure": "curve",
  "alt": "The fitted curve of each of five tests with a band, over the passes as dots and the share that was seen in bins of the rate. Insight M reaches one half at 5.3 kilograms an hour, Kairos at 26, GHGSat in 2021 at 21 and in 2022 at 5, Carbon Mapper at 8"
}
:::

Each dot is a pass. The black dots with a line are the share that was seen in a bin of sizes.
::::

For Insight M the half-point is known within 4.5 to 6.1 kg/h, and the slope only within 2.8 to 5.3. That's always so, and the reason is simple. The half-point comes from the middle of the curve, where yes and no are mixed. The slope comes from its two ends, where there's the odd surprise, and surprises are rare.

Have a look at GHGSat in both years. In 2021 the plane needed 21 kg/h to see a leak half of the time. In 2022 it was 5, somewhere between 2.4 and 7.1, since only a handful of leaks were that small. But in 2022 it also missed three leaks of 17 to 29 kg/h, and its slope is only 2.2. These three misses fell within ten minutes on one day. So was it bad luck three times, or *one* cause, such as a gust or a wrong setting? Our likelihood counts them as three separate coins. That's an assumption:

:::{prf:assumption} Each pass is its own coin
:label: ftm-detection-curve-a1
:enumerator: A1

If you know the rate, then whether one pass saw the leak says nothing about the next pass. In [25.2](#ftm-conditions) we find a big thing they share, the wind, and in [25.4](#ftm-at-least-one) we test the rest.
:::

(ftm-detection-curve-shapes)=
## Which shape?

(ftm-detection-curve-step-4)=
### Step 4: Three links that agree, until they don't

Why this S and not another one? There are at least three you'll meet, and each comes with a story:

| Shape | $p_d$ | Its story |
|---|---|---|
| log-logistic | $1/(1+e^{-\eta})$ | the odds grow by the same factor each time the leak doubles |
| probit | $\Phi(\eta)$ | the logarithm of the signal has normal scatter, and you see it above a line |
| cloglog | $1 - 2^{-e^{\eta}}$ | many small chances, and one is enough |

$\Phi$ is the normal distribution function. ("cloglog" is short for *complementary log-log*.) And there's a fourth one that you should know to avoid: a logistic curve in $Q$ itself and not in its logarithm, `LogisticPOD` in `plumax`. We'll see why.

How do you choose? Let each one forecast passes that it hasn't seen. We take out all passes at one rate, fit the rest, and ask for the chance of what happened. The score is the mean logarithm of that chance, so 0 is perfect:

| | Log-score for a pass it hasn't seen |
|---|--:|
| probit | −0.150 |
| log-logistic | −0.152 |
| cloglog | −0.155 |
| logistic in the rate | −0.160 |
| a hard limit that admits its mistakes | −0.314 |
| always the same chance | −0.596 |

The curves beat the hard limit by far. Among themselves you can't tell them apart. So does it matter which one you take? In the middle it doesn't:

::::{figure}
:label: fig-ftm-detection-curve-shapes

:::{anywidget} figures/detection_curve.mjs
:css: figures/start.css

{
  "figure": "shapes",
  "alt": "Four shapes fitted to the same passes lie on top of each other between 3 and 10 kilograms an hour. In the view that zooms into small leaks they part: at 1 kilogram an hour the log-logistic curve has 0.1 percent, the cloglog 0.7, the logistic curve in the rate 2.8, and the probit practically nothing"
}
:::

Look at both views. They agree where the passes are, and they part where there are none.
::::

Now zoom into the small leaks. Why care about a leak of 1 kg/h, which nobody can see anyway? Because there are so many of them. Say a field has 10,000. How many will the plane find?

- probit: **0**
- log-logistic: **12**
- cloglog: **70**
- logistic in the rate: **276**

**Same data, same quality of fit, and an answer between zero and 276.** So if you report 50 finds near 1 kg/h and divide them by the chance, you can get any number of leaks you like. In the test, all 35 passes over leaks below 3 kg/h were misses. That only tells you that the chance is below 8 %, and all four curves agree with it.

And don't think that one shape is safe if you only stick to it. The log-logistic curve alone gives anything from 1 to 98 finds, if you go through its draws.

The logistic curve in the rate has one more oddity. At $Q = 0$ it still has a chance of 1.35 %. False alarms do exist, but how many there are is for the passes over a shut valve to say, and not for the shape of a curve. That's why we don't use it.

What's the way out? Don't ask the curve about sizes that weren't tested. Stop your list at a size where the chance is, say, above 10 %, and say so. [The chapter on sizes](https://jejjohnson.github.io/pyrox/xev-detection/) in the extremes series does this with real plumes.

(ftm-detection-curve-step-5)=
### Step 5: Which limit do you mean?

People still want one number. That's fine, as long as you say which one, since the curve has many:

::::{figure}
:label: fig-ftm-detection-curve-reaches

:::{anywidget} figures/detection_curve.mjs
:css: figures/start.css

{
  "figure": "reaches",
  "alt": "For each test the rate that is seen half of the time, nine times of ten, and 99 times of 100, each with its band. For Insight M these are 5.3, 9.1 and 16.5 kilograms an hour. The bands grow from the first to the last"
}
:::

Switch from "half" to "99 of 100" and watch the bars grow.
::::

| Insight M | Leak | nine of ten draws |
|---|--:|--:|
| seen 1 time in 10 | 3.1 kg/h | |
| seen half of the time | 5.3 kg/h | 4.5 to 6.1 |
| seen 9 times in 10 | 9.1 kg/h | 7.6 to 11.8 |
| seen 99 times in 100 | 16.5 kg/h | 12.3 to 26.6 |

"The detection limit" of this one instrument is 3 or 16 kg/h, depending on what you mean. A company can quote the first line ("we've seen leaks of 3 kg/h!"), and a regulator needs the third.

For Kairos in 2019 the 90 % point is 43 kg/h (35 to 61), and for GHGSat in 2021 it is 31 (26 to 41). But please don't read the table as a ranking. The tests were in other years and other winds, with other leaks. It's a list of what was tested.

(ftm-detection-curve-separated)=
## When nothing overlaps

Carbon Mapper had the best-looking result of all. It saw every leak above 8.6 kg/h and missed every one below 6.7. No surprise anywhere. So how steep is its curve?

::::{figure}
:label: fig-ftm-detection-curve-separated

:::{anywidget} figures/detection_curve.mjs
:css: figures/start.css

{
  "figure": "separated",
  "alt": "105 passes of Carbon Mapper, with a gap between the largest miss at 6.6 and the smallest hit at 8.6 kilograms an hour. A slider makes the curve steeper, and the log-likelihood goes up and up towards zero without a best value"
}
:::

Make it steeper. And steeper.
::::

The steeper, the better, without an end. Our optimiser gave up at a slope of 53,000. In statistics this is called *separation*, and it's a classic trap: the program prints a number, often without a warning, and that number is nonsense. It happens when the test was too easy, and here it nearly was. Only 3 passes were misses.

With our prior the answer stays sane: a half-point of 7.9 kg/h (5.5 to 10.1) and 90 % at 10.5 (7.9 to 17.4). The data say where the curve is, and the prior says that no instrument is a switch. **So a perfect test is a badly designed test.** In [25.3](#ftm-metered) we ask where the releases should go.

(ftm-detection-curve-code)=
## In code

:::{dropdown} Fit a curve, and compare shapes at the small end
```python
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr, ndtr

from plumax.population import LogLogisticPOD

rng = np.random.default_rng(0)
Q = np.exp(rng.uniform(np.log(1), np.log(300), 600))                  # (N,) kg/h, known to us only
d = rng.random(600) < expit(4.0 * np.log(Q / 5.3))                    # (N,) seen or not

shapes = {
    "log-logistic": (expit, lambda e: -np.logaddexp(0, -e)),
    "probit": (ndtr, log_ndtr),
}
for name, (chance, log_chance) in shapes.items():

    def loss(w):                                                      # w = (ln Q50, ln slope)
        eta = np.exp(w[1]) * (np.log(Q) - w[0])                       # η = β₁ ln(Q / Q₅₀)
        return -np.where(d, log_chance(eta), log_chance(-eta)).sum()  # −ln p(d)

    w = minimize(loss, [3.0, 1.0], method="Nelder-Mead").x
    small = chance(np.exp(w[1]) * (0 - w[0]))                         # at 1 kg/h, ln Q = 0
    print(f"{name:12s} Q50 {np.exp(w[0]):.1f}, log-lik {-loss(w):.1f}, 1 of {1 / small:,.0f} at 1 kg/h")
    if name == "log-logistic":
        best = w

slope = np.exp(best[1])
pod = LogLogisticPOD(beta_0=-slope * best[0], beta_1=slope)           # β₀ = −β₁ ln Q₅₀
print(pod(jnp.array([3.0, 5.0, 10.0, 20.0])).round(2))
```
:::

Both shapes find the same half-point and fit equally well. But at 1 kg/h the first says one chance in 256, where the truth of this little world is one in 800, and the second says one in 1,139.

(ftm-detection-curve-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| passes are separate coins | many passes in one gust | misses in a row, a slope that is too flat | put the cause into the curve, [25.2](#ftm-conditions) |
| the chance goes to 1 for huge leaks | a sensor is off, the plane is off track | a miss at 142 kg/h, as we'll meet in [25.4](#ftm-at-least-one) | a ceiling just below 1 |
| the chance goes to 0 for tiny ones | false alarms | finds over a shut valve: 2 of 17 for GHGSat in 2021 | test with no gas, and count these apart |
| the shape holds outside the test | most leaks are smaller than any tested | counts that depend on the link | cut the list where the chance is small |
| yes and no overlap | an easy test | a slope without an end | a prior, and more leaks near the half-point |
| the test is like real life | real sites have pipes, heat, other leaks | a curve that is too good | [25.3](#ftm-metered) |

If you remember one thing: **an instrument doesn't have a detection limit, it has a slope.** And where you have no tests, the curve is only a guess with a nice shape.

Next, in [25.2](#ftm-conditions): the same leak in a stronger wind is harder to see. So the curve has to move.

(ftm-detection-curve-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $Q$, $Q_i$ | rate of a leak, and of the one under pass $i$ | scalar | kg/h |
| $d_i$, $\mathbf{d}$ | 1 if pass $i$ saw it, 0 if not, and all of them | scalar, $(N,)$ | — |
| $p_d(Q)$ | chance to see a leak of this rate | scalar | — |
| $Q_{50}$ | rate that is seen half of the time | scalar | kg/h |
| $\beta_1$ | slope of the curve | scalar | — |
| $\eta$ | what goes into the S | scalar | — |
| $\Phi$ | normal distribution function | scalar | — |

:::

:::{dropdown} Words

- **Probability of detection (POD)**: the chance to see a leak of a given size.
- **Controlled release**: gas let go on purpose, with a meter on it.
- **Half-point**: the size that is seen half of the time.
- **Link**: the function that turns $\eta$ into a chance.
- **Separation**: hits and misses don't overlap, so the slope has no best value.
- **Log-score**: the logarithm of the chance that you gave to what happened. 0 is perfect.
- **Prior, posterior**: what you think of the unknowns before and after the data.
:::

The code and the figures are in GeoBench, in [`reports/ftm-detection/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-detection). The releases are from the data that El Abbadi et al. published with their paper (2024, CC BY 4.0), in the repository [`SU-Controlled-Releases-2022`](https://github.com/sahar-elabbadi/SU-Controlled-Releases-2022). It also holds the tests of 2019 and 2021.
