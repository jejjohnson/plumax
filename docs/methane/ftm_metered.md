---
title: "25.3 · Fit it from releases and implanted plumes"
subtitle: "Follow the methane · probability of detection"
short_title: "25.3 Releases and implants"
description: "A detection curve needs misses, and a satellite gives you one metered pass every few days. So we put 1,200 leaks of our own into Sentinel-2 pictures of two test sites, fit the curve, and check it with the nine real passes. They agree, and we can say how well."
label: "ftm-metered"
date: "2027-01-01"
keywords: ["methane", "controlled release", "implanted plumes", "simulation to reality", "probability of detection", "experimental design", "Sentinel-2"]
---

+++ {"part": "abstract"}

How do you get the detection curve of a satellite that comes by every few days? Two tests in Arizona gave Sentinel-2 nine clear looks at an open valve. That's far too few for a curve: the half-point could be anywhere between 2,300 and 9,300 kg/h. So we put 1,200 leaks of our own into its pictures of the same two places, on days when the valve was shut. They say 3,500 kg/h in a wind of 3 m/s, and the two places differ by a factor of two. But our leaks are made up. The nine real ones can tell us if the made-up ones are right, and they say: the real half-point is 1.2 times ours, give or take a factor of two. That's how honest you can be with nine looks. On the way we lose the misses on purpose, and see a curve that claims to see nearly everything. We find out where to let the gas go if you only have forty tries. And we learn to ask the meter, and not the calendar, which days were empty.

+++

(ftm-metered-problem)=
## The problem

In [25.1](#ftm-detection-curve) we fitted the chance to see a leak from 173 passes of a plane. It climbs with the size of the leak, and it has two numbers, a half-point and a slope. In [25.2](#ftm-conditions) we let it move with the wind and the ground. We had it easy. A plane can circle over a valve all day long.

A satellite can't. Sentinel-2 comes by every two or three days there, always at the same hour. If there are clouds, that's it. You rent the gas, the trucks and the crew for a month, and you get a handful of looks. Nobody can draw a curve through that.

So people make their own leaks on the computer and put them into real pictures, as we did in [16.1](#ftm-implant) to train a network. You can have thousands. But how do you know that your leaks look like real ones? If they're too smooth or too thick, you'll get a beautiful curve, and it'll be wrong.

Each one has what the other lacks. So let's use both.

### Running example: two pads in Arizona

Stanford let gas go at two places while satellites passed, near Ehrenberg in autumn 2021 [@sherwin2023] and near Casa Grande in autumn 2022 [@sherwin2024]. We take all pictures of Sentinel-2 over both places in these autumns:

- **Nine clear pictures with the valve open**, with 1,000 to 7,200 kg/h. One more was all cloud.
- **38 clear pictures without gas.** Here we put our own leaks.

Several teams also looked at these nine pictures, without knowing the rate. They'll show up as well.

(ftm-metered-idea)=
## The idea

**ELI5: a scale in the kitchen.** You want to know if your kitchen scale is right. You have one real weight from the post office, and it says exactly 500 grams. That's one point. And you have a bag of rice that you can weigh in any amount, but you only know it by cup. With the rice you learn how the scale behaves, from a spoon to the whole bag. With the one real weight you learn if it's off. Neither is enough, and together they are.

Our implanted leaks are the rice. They give the *shape* of the curve. The metered leaks are the real weight. They say if the whole thing sits in the right place.

You've seen this if you work with ocean models or with soil moisture from space: thousands of values from the model, a few buoys or probes, and then a correction of the one with the other. In machine learning it's called *sim-to-real*. And as always there, the first question isn't "how good is the simulation?" but "how wrong may it be?"

:::{prf:algorithm} A curve from made-up and real leaks
:label: ftm-metered-alg

**Input:** pictures without gas, and a few with a known leak.

1. Keep every miss ([Step 1](#ftm-metered-step-1)).
2. Choose the sizes near the half-point, but not too near ([Step 2](#ftm-metered-step-2)).
3. Fix the detector and its line on the empty pictures ([Step 3](#ftm-metered-step-3)).
4. Put in leaks, run the *whole* detector on them, and fit the curve ([Step 4](#ftm-metered-step-4)).
5. Let the metered leaks move this curve to the left or to the right ([Step 5](#ftm-metered-step-5)).

**Output:** the curve for real leaks, with the doubt about your own leaks in it.
:::

(ftm-metered-data)=
## Good data for a curve

(ftm-metered-step-1)=
### Step 1: Keep the misses

You write to a company and ask for their test results. They send you a table with all leaks that they found. Nice of them. Can you fit a curve to it?

Let's try with the plane from [25.1](#ftm-detection-curve). It missed 49 of 173 passes. We throw away a part of these misses and fit again:

::::{figure}
:label: fig-ftm-metered-finds-only

:::{anywidget} figures/metered.mjs
:css: figures/start.css

{
  "figure": "finds_only",
  "alt": "Four curves for the same plane. With all misses the half-point is 5.3 kilograms an hour, with half of them 4.5, with a quarter 3.8 and with none 1.9. At 3 kilograms an hour the chance goes from 9 percent to 92"
}
:::

The fewer misses get through to you, the better the plane looks.
::::

| Misses that reached us | Half-point | Chance at 3 kg/h |
|---|--:|--:|
| all 49 | 5.3 kg/h | 9 % |
| half of them | 4.5 kg/h | 17 % |
| a quarter | 3.8 kg/h | 28 % |
| none | 1.9 kg/h | 92 % |

Without misses the data only say "always seen", and what stops the curve is our prior. A leak of 3 kg/h is seen one time in eleven, and the table says it's nearly certain.

And it doesn't need a dishonest company. A picture where nothing was found is easily filed as "no data". In [25.2](#ftm-conditions-step-6) a missing wind did it. So the first thing to ask for isn't the finds, it's the list of passes.

(ftm-metered-step-2)=
### Step 2: Where should the releases go?

Say you have money for 40 passes. How large should the leaks be? We make up tests with the known curve of the plane, 400 for each plan, fit each one, and see how far off it lands:

::::{figure}
:label: fig-ftm-metered-design

:::{anywidget} figures/metered.mjs
:css: figures/start.css

{
  "figure": "design",
  "alt": "Bars for the typical error of the half-point with 40 passes. Rates spread over a factor of 100 on each side give 28 percent, within 3 times of the half-point 12 percent, within 1.3 times 8 percent, and close together but aimed three times too high 30 percent. The second tab is the leak that's seen nine times of ten, with 34, 19, 22 and 33 percent"
}
:::

The first tab is the half-point, the second the leak that's seen nine times of ten.
::::

If you spread the rates from 0.05 to 530 kg/h, most of them are wasted. You knew before that 500 is seen and 0.1 isn't. If you put all of them right at the half-point, you learn the half-point well (8 %), but the slope badly, so the 90 % point gets worse again. Of the three widths we tried, **a factor of 3 on each side is the best compromise.** (Our prior for the slope helps the narrow plan here, since it happens to be right for this plane. With a wrong one it would do worse.)

But to aim at the half-point you have to know it, and that's what you want to find out. If you put all leaks close together and aim 3 times too high, you see nearly everything, and the error is as large as for the wide spread. Something like that happened to Carbon Mapper in [25.1](#ftm-detection-curve-separated). So start wide, fit after the first few, and then move in. Or take your first guess from leaks that you put in yourself, and that's what we do next.

(ftm-metered-ours)=
## Leaks of our own

(ftm-metered-step-3)=
### Step 3: Fix the detector first

A curve belongs to a detector, and not to a satellite. Ours is simple, a close relative of the one in [11.2](#ftm-reference-day). Methane makes band 12 of Sentinel-2 darker and leaves band 11 nearly alone. So for each day:

1. take the logarithm of band 12 over band 11;
2. subtract the same from the six nearest clear days without gas;
3. divide by how much each pixel changes from day to day, and blur a little.

That gives a map in units of noise. We look at the pad only, within 300 m. A leak is seen if five touching pixels are above a line. Where's the line? We ask the empty pictures: it's where only 1 of 20 places without gas would give a find. That's 4.1 noises at Ehrenberg and 4.3 at Casa Grande. On the 38 days without gas the pad itself never got there.

But which days are empty? We got this wrong at first. The satellite teams' table lists no release for 11 October 2022, for example, so we took it as an empty day. Then we looked at the meter itself, which writes down the rate every second. On six of our "empty" days at Casa Grande it shows gas in the hour before the satellite, on 10 November even 1,300 kg/h. The teams just weren't asked about that picture. With these days as the background you subtract gas from gas, and with them in the line you measure the wrong noise. One more of the nine passes counted as seen, and we looked better than we are. **"Nobody told me about a leak" isn't the same as "there was no leak".**

Here are the twelve days that the teams were asked about:

::::{figure}
:label: fig-ftm-metered-pictures

:::{anywidget} figures/metered.mjs
:css: figures/start.css

{
  "figure": "pictures",
  "alt": "Maps of 1.2 kilometres around the pad on twelve days, in units of noise, with a circle around the pad. On 19 October 2021 a strong plume with 7,200 kilograms an hour leaves the pad. On most other days there is little to see. A second view shows the ground"
}
:::

Pick a day. The circle is where we look.
::::

On 19 October 2021 you can't miss it: 7,200 kg/h in a light wind, 16 noises. But try 29 October. There were 5,000 kg/h in 4.9 m/s, the map gets to 4.07, and the line is at 4.08. **Not seen, by a hair.** Seeing and not seeing is often as close as that.

Notice what we did *not* do: we didn't move the line down a bit to catch that one. The line was fixed before, on pictures without gas. If you tune your detector on the nine leaks and then measure it on the same nine, you measure yourself.

(ftm-metered-step-4)=
### Step 4: Put in 1,200 leaks

We take plumes that a wandering wind tears apart, as in [19.1](#ftm-mask-cost), with 200 to 20,000 kg/h in winds of 1 to 8 m/s. Each goes to a random spot within 800 m of the pad, on a random empty day. We darken band 12 (and band 11 a little) by as much as the gas would. And then the *whole* detector runs, with the subtraction of the other days, the noise, the blur and the line. That's important. If you only put the gas into the last map, you skip all the steps where it can get lost.

In 58 cases the bare ground was above the line already, so we leave them out. To draw all winds into one picture we count each leak as if the wind were 3 m/s, so $Q \cdot 3 / U$:

::::{figure}
:label: fig-ftm-metered-implants

:::{anywidget} figures/metered.mjs
:css: figures/start.css

{
  "figure": "implants",
  "alt": "The curve of our own leaks climbs from nearly nothing at 800 kilograms an hour to one half at 3,540 and 94 percent at 10,000. The nine metered passes are dots, two seen and seven not. The curve of the teams who looked at the same pictures by eye lies further left, with one half at 1,120"
}
:::

Blue is our own curve, and the dots at the top and the bottom are the nine real passes.
::::

The half-point is **3,540 kg/h** (3,320 to 3,780) and the slope 2.6. But that's a mix of two places that aren't alike. At Ehrenberg it's 2,560, and at Casa Grande 5,100, twice as much. We didn't test why. Our guess is that in Casa Grande so many days had gas that the "nearest" empty ones are often weeks away, and the ground changes.

The power of the wind is 0.91 (0.80 to 1.02) for both together. At Ehrenberg it's 1.01, as it should be, and at Casa Grande only 0.71 (0.54 to 0.88). So $Q / U$ isn't the whole story there, and we use it anyway to keep one axis.

Below 800 kg/h we see none of our 334 leaks. And look how wide the slope is: between 1,000 and 10,000 kg/h everything can happen.

(ftm-metered-both)=
## Do they agree?

(ftm-metered-step-5)=
### Step 5: Let the real leaks move the curve

Now the nine real passes. Our curve expects 2.4 finds, and there were 2. (With a curve for each place it expects 2.8.) That sounds like a good match. But with nine passes, how surprised would we be if our leaks were too easy by a factor of 2?

Let's not guess. We say that the real half-point is ours times a factor, and we give that factor a wide prior:

:::{important} A bridge from our leaks to real ones

$$
\begin{aligned}
Q_{50}^{\text{real}} &= Q_{50}^{\text{ours}}\, e^{\delta} \\
\delta &\sim \mathcal{N}(0, 1)
\end{aligned}
$$ (ftm-metered-eq-bridge)
:::

Before we look at the real passes, we'd believe a factor between a fifth and five. The slope we take from our leaks as it is. Then the nine hits and misses go into the likelihood of [25.1](#ftm-detection-curve-eq-loglik), and out comes what we know about the factor:

::::{figure}
:label: fig-ftm-metered-shift

:::{anywidget} figures/metered.mjs
:css: figures/start.css

{
  "figure": "shift",
  "alt": "A hill for the factor between the half-point of real leaks and of ours. Its middle is at 1.2, and nine tenths of it lie between 0.67 and 2.4"
}
:::

Left of the dashed line, real leaks are easier to see than ours. Right of it they're harder.
::::

**1.2, and nine times of ten between 0.67 and 2.4.** So real leaks may be easier to see than ours by a third, or harder by a factor of more than two, and we couldn't tell. A factor of four we'd have noticed. That's what nine looks can do.

And it hangs on single passes. On 29 October the map was 0.3 % below the line. With that one seen, it would be 3 of 9, and everything would look a bit better. One of the nine winds isn't from an anemometer either: on 8 November 2022 we had to take the middle of what the teams said.

Here's what each source gives you:

| From | Half-point in 3 m/s | nine of ten draws |
|---|--:|--:|
| our 1,142 leaks alone | 3,540 kg/h | 3,320 to 3,780 |
| nine real passes alone | 3,590 kg/h | 2,280 to 9,300 |
| both | 4,280 kg/h | 2,430 to 8,530 |

The first row is precise, and it answers the wrong question. It says how well we see *our* leaks. The second is about real leaks and doesn't know the slope. The third takes the slope from ours and the place from the real ones, and it's the one to hand on, since it has both doubts in it. It's hardly narrower than the second. So our 1,142 leaks gave us the *shape* of the curve, and nine real looks can't pin down much more than where it roughly sits.

:::{prf:assumption} Real leaks differ from ours by one factor
:label: ftm-metered-a1
:enumerator: A1

The real curve has the same slope, and the factor is the same on every day and at both places. We saw above that the two places differ, and with two finds and seven misses we can't test the rest.
:::

There's one more curve in the figure. The teams who read the same pictures found the plume in 27 of 40 answers. Their half-point is 1,120 kg/h (580 to 1,640), three times better than our detector's. But it isn't a fair race. We set our line so that 5 % of the empty places give a find. We don't know theirs: they made no false call in 8 answers over a valve that was shut or nearly shut, and that still allows a rate of one in four. They knew that it was a test, and where the valve was. And their band is too narrow, since five answers about one picture aren't five separate looks. ([25.4](#ftm-at-least-one) is about that.) So if somebody asks for "the curve of Sentinel-2", ask back: whose, and with how many false finds?

(ftm-metered-code)=
## In code

:::{dropdown} A curve from made-up leaks, moved by nine real ones
```python
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

rng = np.random.default_rng(4)


def loss(w, x, d):                                                    # w = (ln Q50, ln slope)
    eta = np.exp(w[1]) * (x - w[0])
    return np.logaddexp(0, -np.where(d, eta, -eta)).sum()             # −ln p(d)


ours = rng.uniform(np.log(200), np.log(20_000), 1_140)                # (N,) ln kg/h, leaks that we put in
seen = rng.random(1_140) < expit(2.6 * (ours - np.log(3_500)))
best = minimize(loss, [8.0, 1.0], (ours, seen), method="Nelder-Mead").x
print(f"our leaks: half at {np.exp(best[0]):,.0f} kg/h, slope {np.exp(best[1]):.1f}")

only = minimize(loss, [8.0, 0.0], (ours[seen], seen[seen]), method="Nelder-Mead", options=dict(maxiter=300)).x
print(f"without the misses: 1,000 kg/h is seen {expit(np.exp(only[1]) * (np.log(1_000) - only[0])):.0%} of the time")

Q = np.array([7178, 1677, 3498, 5015, 1387, 1047, 1190, 1496, 1428])  # (9,) kg/h, by the meter
U = np.array([1.97, 2.34, 3.80, 4.91, 3.69, 2.25, 3.70, 2.35, 2.46])  # (9,) m/s
d = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0], bool)                       # (9,) seen by our detector
delta = np.linspace(-4, 4, 801)                                       # the real half-point over ours, in logs
log_post = np.array([-loss([best[0] + s, best[1]], np.log(Q * 3 / U), d) for s in delta]) - delta**2 / 2
post = np.exp(log_post - log_post.max())
low, mid, high = np.exp(np.interp([0.05, 0.5, 0.95], np.cumsum(post) / post.sum(), delta))
print(f"real over ours: {mid:.2f} ({low:.2f} to {high:.2f})")
```
:::

With nine real looks the answer is 1.15, give or take a factor of two. The errors of our own leaks aren't in this short version, so it comes out a little different from the page. And look at the line in the middle: without the misses, a leak of 1,000 kg/h is seen "100 %" of the time.

(ftm-metered-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| every miss is in the table | "no data" for an empty picture | a curve that's far too good | ask for the list of passes |
| the detector was fixed before the test | the line was tuned on the releases | a perfect score, once | set it on pictures without gas |
| our leaks went through the whole chain | gas put in at the last step | a half-point that's too low | put it into the light, at the start |
| one factor for all days | other ground, other wind | real passes on both sides of the curve | a factor for each site, if you have the looks |
| empty days are empty | gas that nobody asked you about | a detector that looks better than it is | the meter's own record, not the list of tests |
| nine passes stand for real life | a clean gravel pad, one steady leak | a curve that real sites don't reach | releases on a working site |
| we know where to look | a search over a whole scene | many false finds, so a higher line | a curve for that line, as in [25.2](#ftm-conditions-step-3) |

If you remember one thing: **your own leaks give the shape of the curve, and a few real ones say how far you can trust it.** Nine looks are too few to draw a curve. They're enough to check one.

Next, in [25.4](#ftm-at-least-one): one clear look sees a leak of 1,500 kg/h about one time in twelve. What if three satellites look, and a plane?

(ftm-metered-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $Q$ | rate of a leak | scalar | kg/h |
| $U$ | wind speed at 10 m | scalar | m/s |
| $Q_{50}^{\text{ours}}$ | half-point of the leaks that we put in, in 3 m/s | scalar | kg/h |
| $Q_{50}^{\text{real}}$ | half-point of real leaks, in 3 m/s | scalar | kg/h |
| $\delta$ | logarithm of the second over the first | scalar | — |
| $\mathcal{N}(0, 1)$ | normal distribution with mean 0 and standard deviation 1 | — | — |

:::

:::{dropdown} Words

- **Controlled release, metered leak**: gas let go on purpose, with a meter on it.
- **Implanted leak**: a plume that we put into a real picture.
- **Reference day**: a picture of the same place without gas, [11.2](#ftm-reference-day).
- **Sim-to-real**: from what works on simulated data to what works on real data.
- **Prior, posterior**: what you think of an unknown before and after the data.
- **False find**: the detector says gas where there is none.
:::

The code and the figures are in GeoBench, in [`reports/ftm-detection/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-detection). The metered rates, the winds and the teams' answers are from Sherwin et al. (2023, CC BY 4.0) and (2024), in the repository [`SatelliteTesting`](https://github.com/esherwin/SatelliteTesting). The pictures contain modified Copernicus Sentinel data, 2021 and 2022.
