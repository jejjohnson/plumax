---
title: "25.4 · Several satellites: seen by at least one"
subtitle: "Follow the methane · probability of detection"
short_title: "25.4 Seen by at least one"
description: "One look at a leak is often a miss. So take more looks. The formula for the chance that at least one sees it is short, and it assumes that each look has luck of its own. We test that on two sensors on one plane, on teams reading the same picture, on clouds and on repeated passes."
label: "ftm-at-least-one"
date: "2027-01-01"
keywords: ["methane", "probability of detection", "satellite constellation", "independence", "correlated misses", "clouds", "coverage", "Sentinel-2", "Landsat"]
---

+++ {"part": "abstract"}

Our compressor station leaks 1,500 kg/h. One clear look of Sentinel-2 sees it with a chance of 8 %. How many looks do you need? If each has luck of its own, one line of algebra says: after twelve passes, clouds included, the chance is 51 %. But looks often share their luck. Two sensors on one plane disagreed 3 times in 35 passes over small leaks, where independent luck would give 17. Almost all of that is the size of the leak and the wind, which are the same for both. Once the curve knows them, independent luck fits. Clouds are shared too: when Sentinel-2 and Landsat pass on the same day, they're blind together. And the curve itself isn't known exactly, and no number of looks repairs that. With all of it, twelve passes give 44 %.

+++

(ftm-at-least-one-problem)=
## The problem

In [25.3](#ftm-metered) we found the detection curve of Sentinel-2 with our own detector: in a wind of 3 m/s it sees a leak of 4,300 kg/h half of the time, give or take a factor of two. That's a lot of gas. Most leaks are smaller, and one look is often a miss.

But it isn't alone up there. Sentinel-2 is two or three satellites. There are Landsat, EMIT and Tanager-1, and planes. And they all come back. So what we really want to know is: what's the chance that *at least one of them* sees the leak?

It's the number behind every map of emissions that's made from several satellites. A leak is on the map if anybody saw it. To know how many are missing, you need the chance that nobody did.

### Running example: a compressor station

Our compressor station has been with us since the first chapters. It leaks 1,500 kg/h, without a break, in a wind of 3 m/s. For Sentinel-2 that's about a third of its half-point. What does a month of passes give us?

For the real side we go back to the tests with a meter on the gas, and to a year of real overpasses with their clouds over the Permian Basin in Texas.

(ftm-at-least-one-idea)=
## The idea

**ELI5: where are my keys?** You've lost your keys, and you ask three friends to look for them in the same room. Each finds them half of the time. So all three miss them with a chance of ½ · ½ · ½, one in eight, and you get them back 7 times of 8.

But that's only true if each friend looks in their own way. What if the light is broken? Then they all miss the keys, for the *same reason*. Three friends in a dark room are one friend. And what if the keys aren't in the room? Then a hundred friends won't help.

So the question isn't only "how many looks?", it's "how much do they have in common?". If you make ensemble forecasts, you know this well. Fifty members of one model aren't fifty opinions. And in machine learning a forest of trees works only as long as the trees make different mistakes.

:::{prf:algorithm} The chance that somebody sees it
:label: ftm-at-least-one-alg

**Input:** a detection curve for each instrument, and the looks each one had.

1. Give each look its own chance, from the size, the wind and the ground ([Step 1](#ftm-at-least-one-step-1)).
2. Check if the looks still agree more than they should ([Step 2](#ftm-at-least-one-step-2), [Step 3](#ftm-at-least-one-step-3)).
3. Take out the looks that didn't happen: clouds, and no picture taken ([Step 4](#ftm-at-least-one-step-4)).
4. Multiply the chances of a miss, and average over what you don't know *last* ([Step 5](#ftm-at-least-one-step-5)).

**Output:** the chance that at least one look sees the leak.
:::

(ftm-at-least-one-step-1)=
### Step 1: Multiply the misses

It's easier to ask the opposite. Nobody sees the leak if the first look misses it, *and* the second one, *and* the third. For chances that don't depend on each other, "and" means multiply:

:::{important} Seen by at least one

$$
p_d^{\cup} = 1 - \prod_{s=1}^{N_s} (1 - p_{d,s})
$$ (ftm-at-least-one-eq-union)
:::

$p_{d,s}$ is the chance of look $s$, and $N_s$ is how many looks there are. A satellite that didn't come has $p_{d,s} = 0$, so its factor is 1, and it drops out. In `plumax` this is `pod_union`, and the argument `coverage` says who came.

When do chances not depend on each other? Play with it:

::::{figure}
:label: fig-ftm-at-least-one-two-looks

:::{anywidget} figures/at_least_one.mjs
:css: figures/start.css

{
  "figure": "two_looks",
  "alt": "A bar cut into four parts: both looks see the leak, only the first, only the second, neither. With two chances of one half and luck of their own, each part is a quarter, so 75 percent are seen by at least one. When all luck is shared, both see it or neither does, and it is 50 percent"
}
:::

Move the third slider and see the two parts in the middle shrink.
::::

Two looks with a chance of ½ each. If each has its own luck, at least one of them sees the leak 75 % of the time. If they share all their luck, it's 50 %, and the second look was for nothing. Each look by itself is as good as before. Only the *agreement* has changed. So that's what we have to measure.

(ftm-at-least-one-luck)=
## Whose luck is it?

(ftm-at-least-one-step-2)=
### Step 2: Two eyes on one plane

For this you need two instruments that look at the same leak at the same moment. Insight M has that: its plane carries two sensors, and the data give the answer of each [@elabbadi2024]. In 173 passes both saw the leak 116 times and neither 49 times. They disagreed 8 times. Do they share their luck?

Most of these passes were over large leaks that nobody misses. So take the 35 passes over leaks of 3 to 10 kg/h, where it can go either way. How often would two independent sensors disagree there? It depends on what you know:

::::{figure}
:label: fig-ftm-at-least-one-eyes

:::{anywidget} figures/at_least_one.mjs
:css: figures/start.css

{
  "figure": "eyes",
  "alt": "How often the two sensors should disagree in 35 passes if their luck is their own. If each has the same chance on every pass, 17 times. If the chance goes with the rate, 13 times. With the rate and the wind, 3.8 times. In fact they disagreed 3 times"
}
:::

Each bar knows a bit more about the pass than the one above it.
::::

If you only know that each sees six in ten of these leaks, you'd expect 17 disagreements. There were 3. So their luck is shared, and the formula is badly wrong!

But now give each pass its own chance from the curve of [25.1](#ftm-detection-curve), which knows the size of the leak. Then you expect 13. And with the wind of [25.2](#ftm-conditions), 3.8. **There were 3, so we see nothing left to explain.** What looked like shared luck was mostly the size and the wind. They're the same for both sensors, and they decide almost everything.

That's the most useful thing on this page. Looks aren't independent. But they're nearly independent *once you know what they have in common*. So don't put one average chance into the formula. Put in the chance of this leak, in this wind, over this ground.

Is a bit of shared luck left? We also fitted a number for it, which is 0 if they're independent and 1 if they always agree. It's 0.39, and nine draws of ten lie between −0.22 and 0.80. So 173 passes could still hide a good deal of it.

:::{prf:assumption} Given the leak, the wind and the ground, the looks are independent
:label: ftm-at-least-one-a1
:enumerator: A1

Whatever makes two looks miss the same leak is in their curves. What isn't, such as a plane that flew past the pad or a wrong wind, makes the real chance lower than the formula.
:::

One pass deserves a closer look. One of the sensors missed a leak of 142 kg/h, more than 20 times its half-point, and in a light wind. Its curve calls that impossible. The other sensor saw it. Something else went wrong, and we give each sensor a 1 % chance for that, whatever the leak. This is where a second look really helps: against the silly mistakes.

(ftm-at-least-one-step-3)=
### Step 3: Nine pictures, four or five readers

A second way to get more looks: give the same picture to more people. In the tests with Sentinel-2, four or five teams read each of the nine pictures that we used in [25.3](#ftm-metered):

::::{figure}
:label: fig-ftm-at-least-one-readers

:::{anywidget} figures/at_least_one.mjs
:css: figures/start.css

{
  "figure": "readers",
  "alt": "A row of dots for each of nine pictures, sorted by the rate over the wind, one dot for each team. All teams see the plume in two of the three strongest pictures. In the others it is between one and four of four or five teams"
}
:::

Sorted by rate over wind, from the weakest to the strongest.
::::

One team alone found 27 of 40. But each of the nine plumes was found by *at least one* team. So just ask five teams and you'll see everything?

Be careful. In a real search you don't have a meter that says which team was right. If you count a plume as soon as one of five says "gas", you also collect the false finds of all five. Here they made none, in 8 answers over a valve that was shut or nearly shut. That's 8 answers, and the teams knew where the pad was. "At least one" makes misses rarer and false finds more common, always both. So write down the chance of a false find of each, and use the same formula on that.

And all five read the same picture. If a cloud was there, or the gas was blown apart at that moment, it was for all of them.

(ftm-at-least-one-sky)=
## More satellites, more days

(ftm-at-least-one-step-4)=
### Step 4: One sky for two satellites

So let's take two satellites. In 2024 Sentinel-2 and Landsat passed over the same piece of the Permian Basin on nine shared days:

::::{figure}
:label: fig-ftm-at-least-one-clouds

:::{anywidget} figures/at_least_one.mjs
:css: figures/start.css

{
  "figure": "clouds",
  "alt": "Two bars for each of nine days of 2024, the share of the picture in cloud for Sentinel-2 and for Landsat. They rise and fall together: on a cloudy day both are cloudy"
}
:::

Blue and purple go up and down together.
::::

It's the same sky, a few minutes apart. We only know how much of each picture is in cloud, and not where. If the same cloud covers both, they're blind together over 31 % of the ground. If the clouds of a day lie anyhow in each picture, it's 24 %. And if the cloudy days of one had nothing to do with those of the other, it would be 12 %. It's only nine days, but the message is clear: on a shared day the second satellite does little against clouds. (It still helps against noise, since its picture is another one.)

On *different* days it's another matter. The clouds of this week hardly know about those of last week. So what you want from a second satellite is a different day, not the same one. [Tutorial 20.3](https://jejjohnson.github.io/pyrox/xev-overpasses/) of the extremes series takes this further, with the whole year of passes, and leaks that switch on and off.

And some looks never happen. A satellite such as Tanager-1 doesn't take a picture at each pass. Somebody has to ask for it, and others ask too. In the test of 2022 we saw in [25.2](#ftm-conditions-step-6) how many of the passes gave no picture. So the chance of one pass has three parts:

:::{important} One pass, from the order to the find

$$
p_{d,s} = c_s\, (1 - f_s)\, p_s(Q, U)
$$ (ftm-at-least-one-eq-pass)
:::

$c_s$ is the chance that a picture is taken, $f_s$ that it's in cloud, and $p_s$ is the curve.

(ftm-at-least-one-step-5)=
### Step 5: Look again, and average last

Now the station. Sentinel-2 comes by, and 72 % of the sky is clear on average. In a clear picture, the curve of [25.3](#ftm-metered) gives a leak of 1,500 kg/h a chance of 8 %. So after $n$ passes:

::::{figure}
:label: fig-ftm-at-least-one-looks

:::{anywidget} figures/at_least_one.mjs
:css: figures/start.css

{
  "figure": "looks",
  "alt": "The chance that the station is seen at least once against the number of passes, in two curves. With the average chance it is 30 percent after 6 passes and 51 after 12. With the uncertainty of the detection curve it is 27 and 44 percent"
}
:::

Same average chance for one look, and two answers for twelve.
::::

Why two curves? We don't *know* that the chance is 8 %. In [25.3](#ftm-metered) the real half-point could be 2,400 or 8,500 kg/h. So for this station one look could have a chance of 1 %, or of 22 %. And whatever it is, it's the same in all twelve passes. If it's 1 %, then you can look until summer.

So there are two ways to average, and only one is right:

- Average the chance first (8 %), then multiply the misses: 51 % after twelve passes.
- For each possible curve, multiply the misses. Then average: **44 %**.

The second one is always lower. (A mathematician would say: $(1 - p)^n$ bends upwards in $p$, so this is Jensen's inequality.) The rule is easy to remember. **What's new at each look goes inside the product. What stays the same goes outside.**

| What is it? | New at each look? | Where it goes |
|---|---|---|
| noise in the picture | yes | inside |
| cloud, on another day | nearly | inside |
| cloud, minutes later | no | outside |
| wind, on another day | yes | inside |
| wind, same day | no | outside |
| how good the detector is | no | outside |
| how big the leak is | no, if it's steady | outside |

The wind shows it well. We took the 24 winds measured at Casa Grande at the hour of the satellite. Averaged over them, one clear look sees the station 24 % of the time. (That's more than the 8 %, since many of these days were calm.) Two looks in the same wind make that 34 %, and two on different days 40 %.

(ftm-at-least-one-step-6)=
### Step 6: A month over the station

Put it all together. Pick a leak and a wind, and say who comes how often:

::::{figure}
:label: fig-ftm-at-least-one-fleet

:::{anywidget} figures/at_least_one.mjs
:css: figures/start.css

{
  "figure": "fleet",
  "alt": "Sliders for the leak, the wind, and the number of passes of Sentinel-2, Tanager-1 and a plane. Bars show the chance that each sees the leak at least once, and that any of them does"
}
:::

Start with six passes of Sentinel-2 and one of Tanager-1. Then give up three Sentinels for one more Tanager.
::::

In 3 m/s the half-points are 4,280 kg/h for Sentinel-2 with our detector, 177 for Tanager-1 over an average desert, and 5.4 for the plane. So for 1,500 kg/h *one* picture of Tanager-1 is worth more than a month of Sentinel-2, if it's taken and the sky is clear. Turn the leak down to 100 kg/h, and it's nearly all up to the plane. **More of the same doesn't find what's too small for all of them.** For that you need one that is better, not more.

Three warnings about this figure. We say that half of the pictures that you ask of Tanager-1 are taken, and that's a guess. Its curve comes from our own leaks only, and no metered pass has checked it, which is what [25.3](#ftm-metered) warns about. And the figure uses the best curve of each instrument, without the doubts of Step 5. So take it as the friendly version. (The curve of the plane is a union already: a leak counts if one of its two sensors saw it.)

:::{prf:assumption} The leak is there at every pass
:label: ftm-at-least-one-a2
:enumerator: A2

The station leaks all the time, at the same rate. Most real leaks don't. Then a miss may mean "off", and that's the subject of the next chapter.
:::

(ftm-at-least-one-code)=
## In code

:::{dropdown} A union with coverage, and with a curve that isn't known exactly
```python
import jax.numpy as jnp
import numpy as np

from plumax.population import InstrumentPOD, pod_union

rng = np.random.default_rng(0)
Q = jnp.array([100.0, 500.0, 1500.0, 5000.0])                         # (Q,) kg/h, as if in 3 m/s
# name, curve, half-point, its error in logs, slope
sentinel = InstrumentPOD("sentinel", "log_logistic", 4280.0, 0.38, 2.6)
tanager = InstrumentPOD("tanager", "log_logistic", 177.0, 0.30, 3.6)

print("both look   ", pod_union([sentinel, tanager], Q).round(2))
no_tanager = jnp.array([[True, False]])                               # (1, S) who came
print("one is away ", pod_union([sentinel, tanager], Q, coverage=no_tanager).round(2))

month = 12                                                            # clear passes of Sentinel-2
rate = jnp.array(1500.0)
once = pod_union([sentinel], rate)
print(f"one look {once:.2f}, twelve by the best curve {1 - (1 - once) ** month:.2f}")

half = 4280 * np.exp(0.38 * rng.standard_normal(4_000))               # (M,) half-points that could be true
p = 1 / (1 + (1500 / half) ** -2.6)                                   # (M,) the chance of one look
print(f"average first {1 - (1 - p.mean()) ** month:.2f}, average last {(1 - (1 - p) ** month).mean():.2f}")
```
:::

Tanager-1 does all the work in the first line, and without it little is left. Twelve *clear* looks by the best curve give 53 %. If you average the chance first you get 67 %, and the right way gives 55 %.

(ftm-at-least-one-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| looks are independent, given the conditions | one wind for all, one plane, one reader | they agree more than they should | put what they share into the curve |
| the curve is known | it comes from nine passes | too much hope after many looks | average over the curves last |
| the leak is always on | it switches on and off | some misses over a large leak | the next chapter |
| a find is a find | five readers, five chances for a false one | plumes that only one of them saw | use the formula on the false finds too |
| we know who looked | pictures that weren't taken | a low rate of finds without a reason | the list of passes, with the reason for each gap |
| one average cloud | a rainy season | no looks for weeks | the real list of pictures |

If you remember one thing: **before you multiply, ask what the looks have in common.** Put that into the curve if you can, and average over it last if you can't.

That's the end of this chapter. We now know how likely it is to see a leak. In the next one we turn it around: we looked ten times and saw it twice. How often does it leak?

(ftm-at-least-one-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $p_d^{\cup}$ | chance that at least one look sees the leak | scalar | — |
| $p_{d,s}$ | chance of look $s$, clouds and all | scalar | — |
| $p_s(Q, U)$ | detection curve of the instrument of look $s$ | scalar | — |
| $N_s$ | how many looks | scalar | — |
| $c_s$ | chance that a picture is taken | scalar | — |
| $f_s$ | chance that it's in cloud | scalar | — |
| $Q$, $U$ | rate of the leak, and wind speed | scalar | kg/h, m/s |
| $n$ | passes of the same satellite | scalar | — |

:::

:::{dropdown} Words

- **Union**: at least one of several things happens.
- **Independent, given something**: once you know that thing, one look says nothing more about the other.
- **Coverage**: who looked, and when.
- **Overpass**: a satellite flies over the place, whether it takes a picture or not.
- **Jensen's inequality**: for a curve that bends upwards, the average of the curve is above the curve of the average.
:::

The code and the figures are in GeoBench, in [`reports/ftm-detection/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-detection). The answers of the two sensors are from El Abbadi et al. (2024, CC BY 4.0) and those of the teams from Sherwin et al. [-@sherwin2023; -@sherwin2024]. The list of passes and clouds is the one of [tutorial 20.3](https://jejjohnson.github.io/pyrox/xev-overpasses/), from the metadata of Sentinel-2 and Landsat.
