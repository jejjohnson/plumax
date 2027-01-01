---
title: "16.1 · Implant a plume, and see if you find it"
subtitle: "Follow the methane · find the gas"
short_title: "16.1 Implant a plume"
description: "How do you know what a detector misses? Put leaks of your own into a real picture, run everything again, and count how many come back. It's the cheapest honest test there is, as long as the leaks look like real ones."
label: "ftm-implant"
date: "2027-01-01"
keywords: ["methane", "injection and recovery", "implanted plumes", "probability of detection", "matched filter", "Tanager-1"]
abbreviations:
  ppm m: parts per million times metres, the gas in the plume's column
---

+++ {"part": "abstract"}

A satellite tells you about the plumes it found. It says nothing about the ones it missed. So we put leaks of our own into a real picture of the Syrian desert, run the whole filter again, and count how many come back. With ten false finds allowed in 282 km², the filter finds half of the leaks of 210 kg/h if the plume is smooth, 230 if the wind wanders, and 406 if the plume has the shape of a real, published one. The instrument and the filter didn't change, only our idea of a plume did. Of the 12 published plumes in this scene, the filter finds 11.

+++

(ftm-implant-problem)=
## The problem

Suppose that you want to know how good a tide gauge is. You compare it with a better one. But nobody has a better map of the methane leaks in a desert: the satellite's map is the best there is. What's missing from it is missing without a trace.

Astronomers have the same problem with planets, and oceanographers with eddies. They solve it the same way. Put a fake one in, run the search, and see if it comes back.

**How small a leak does our detector find, and how do we know?**

### Running example: the Syrian desert

It's the scene of [12.1](#ftm-matched-filter), from Tanager-1, near Deir ez-Zor: 183,140 clean pixels of 39 m. There are 12 published plumes in it, and we keep away from those. The detector is the filter that [chapter 13](#ftm-ch13) starts from: on the logarithm of the light, with a zero for each detector column. A find is five touching pixels above a line.

(ftm-implant-idea)=
## The idea

**ELI5: the coins on the beach.** You have a metal detector and you want to know what it misses. So you bury 100 coins yourself, some deep and some shallow, and write down where. Then you search the beach as you always do. If you find 50 of the coins at 20 cm, you know something about *all* coins at 20 cm, also the ones that nobody buried for you.

There are two catches. You have to search the whole beach again from the start. And your coins have to be like the lost ones.

:::{prf:algorithm} Implant and recover
:label: ftm-implant-alg

**Input:** a real scene, a detector, and a way to make plumes.

1. Make a plume, and put its gas into the **light** ([Step 1](#ftm-implant-step-1)).
2. Run the whole detector again, from the light on ([Step 2](#ftm-implant-step-2)).
3. Repeat with many leaks of many sizes, and draw the share that's found ([Step 3](#ftm-implant-step-3)).
4. Ask if your plumes look like real ones ([Step 4](#ftm-implant-step-4)).
5. Hold the curve against plumes that somebody else found ([Step 5](#ftm-implant-step-5)).
:::

(ftm-implant-do)=
## Put one in

(ftm-implant-step-1)=
### Step 1: Gas goes into the light

Gas takes a share of the light, and the share is different in each channel. So we multiply:

:::{important} Putting a plume in

$$
\mathbf{y}'_i = \mathbf{y}_i \odot \mathbf{n}(\Delta X_i)
$$ (ftm-implant-eq-put)

$$
n_b(\Delta X) = \frac{\langle e^{-A k (X_0 + \Delta X)} \rangle_b}{\langle e^{-A k X_0} \rangle_b}
$$ (ftm-implant-eq-share)

$\mathbf{y}_i$ is the real light of pixel $i$, $\Delta X_i$ is the gas we add, and $\langle \cdot \rangle_b$ is the average over channel $b$. $X_0$ is the methane that was there anyway.
:::

Why the fraction? The light in the picture has *already* crossed the air's own methane. The strongest lines are dark before our gas arrives, so the first ppm·m of a plume takes less than it would in clean air. We know this from [12.2](#ftm-target).

Everything else in the pixel stays real: the ground, the shadow, the stripes of the detector, the noise. That's the charm of this test. We simulate the part that we understand, which is the gas, and nothing else. `inject_plume` in radtrax does the multiplication, from a table of $n_b$.

::::{figure}
:label: fig-ftm-implant-put

:::{anywidget} figures/implant.mjs
:css: figures/start.css

{
  "figure": "put",
  "alt": "A piece of the desert, 70 by 90 pixels, as the filter's map or as light in the best methane channel. A ragged plume in the middle appears as the leak grows. At 100 to 300 kilograms an hour it isn't found, from 500 on it is"
}
:::

Start with no leak, then go up. Then do the same with the light.
::::

In the light you see nothing at all, even at 1,000 kg/h. The gas takes 8 % of one channel in the densest pixel, and the ground varies more than that from place to place. In the filter's map, a leak of 500 kg/h stands out.

(ftm-implant-step-2)=
### Step 2: Run everything again

It's tempting to take a short cut: leave the filter's map as it is, and add the gas to the map. It saves a lot of time.

For small leaks the short cut does no harm: half of the leaks are found at 229 kg/h with it, and at 238 if we do it properly with the same leaks. That's within the error. But look at how much of the gas is read. With 24 leaks of 100 kg/h in the scene, the filter reads 93 % of their gas. With 24 of 3,000 kg/h, it reads **37 %**. The plumes are now part of the background that the filter learns, and the filter learns to ignore them. That's the self-nulling of [13.4](#ftm-two-passes), and in the short cut it doesn't exist. A little of the loss is something else: in a dense plume the lines are already dark, so more gas takes less light. A single leak of 3,000 kg/h reads 90 % for that reason and its own nulling.

So the rule is: **the detector must never know that the gas is ours.** Put it into the light, and let the detector learn its averages, its covariance and its zeros from the picture with the gas in it.

(ftm-implant-curve)=
## Put many in

(ftm-implant-step-3)=
### Step 3: The recovery curve

One leak says little. So we put in 24 at a time, in places that don't touch, and repeat that with 16 sets of places and 12 sizes from 100 to 3,000 kg/h. That's 384 leaks of each size, all in a wind of 3 m/s.

Before that, we need a line. We draw it in the ground *without* our leaks, at the height where ten false finds are left. That's 2.6 noises here. Without a promise like this the share of leaks found means nothing, because anybody finds all leaks by calling everything a leak.

::::{figure}
:label: fig-ftm-implant-found

:::{anywidget} figures/implant.mjs
:css: figures/start.css

{
  "figure": "found",
  "alt": "The share of leaks that are found against their size, for three kinds of plume. Smooth plumes go from nothing to everything between 150 and 350 kilograms an hour. Ragged ones cross one half at 230 and climb more slowly. Plumes with the shape of published ones cross one half at 406"
}
:::

Look at blue and orange first. We come to green in Step 4. Then allow more false finds.
::::

There's no single "smallest plume". There's a slope. Between 180 and 350 kg/h it depends on the ground under the leak and on luck. So when somebody tells you a detection limit, ask two questions: **found how often, and with how many false finds?**

**How many leaks do you need?** Draw a few of the 384 at random, as if they were all you had, and see how much the answer moves:

::::{figure}
:label: fig-ftm-implant-counts

:::{anywidget} figures/implant.mjs
:css: figures/start.css

{
  "figure": "counts",
  "alt": "The leak found half of the time, against the number of leaks of each size that were put in. The middle stays at 230 kilograms an hour. The range of 8 of 10 tries shrinks from 186 to 280 with 6 leaks, to 217 to 244 with 96 and 223 to 237 with 384"
}
:::

Each size gets this many leaks.
::::

With 24 leaks of each size you know the number to about 12 %, with 96 to about 6 %. It shrinks like one over the square root, as always. If you want to compare two detectors that differ by 10 %, 24 leaks won't tell you which one is better. Keep this in mind for [16.4](#ftm-fair).

(ftm-implant-step-4)=
### Step 4: Do your coins look like lost coins?

Until now we haven't said what a plume looks like. Here are our three answers:

- **Smooth.** The average plume of chapters 12 and 13: a narrow cone that widens downwind. It's what you'd see if you left the shutter open for an hour.
- **Ragged.** Puffs of gas, one every four seconds, in a wind that wanders. Slow gusts bend the plume, fast ones shake it. The satellite takes a snapshot, so this is closer.
- **Published.** 15 shapes from plumes that Carbon Mapper found in real Tanager-1 scenes: seven in Syria, three in Pakistan, three in Siberia and two off Brazil. We read their gas inside the published outline, scale it, turn it and put it somewhere else.

On average, all three have the same mass of gas for each metre downwind. That's what a leak of a given size makes in a given wind. They differ in where it is, and a bit in how far we follow them: the smooth ones for 40 pixels, the ragged ones for 30.

::::{figure}
:label: fig-ftm-implant-quiz

:::{anywidget} figures/implant.mjs
:css: figures/start.css

{
  "figure": "quiz",
  "alt": "Three pairs of small maps. In each pair one holds a published plume and the other a ragged plume that was put in, with the same mass of gas for each metre"
}
:::

In each pair one plume is real and one is ours.
::::

If you got them all right, you've probably noticed how: **the real ones are wider and patchier.** Ours are neat.

Go back to @fig-ftm-implant-found and look at green. With real shapes the filter finds half of the leaks at 406 kg/h, against 230 for the ragged ones. The same gas, spread over more pixels, is a weaker signal in each of them.

This is the largest effect on this page, and it isn't about the detector at all. A limit from smooth plumes would have been too good by a factor of two.

:::{warning} The published shapes aren't perfect either
They come with the noise of the map they were read from, and their outline stops where the gas gets faint. They're also the plumes that somebody *found*, so the widest and faintest ones may be missing. If we only use the seven from this desert, half of the leaks are found at 393 kg/h.
:::

(ftm-implant-step-5)=
### Step 5: Hold the curve against real plumes

Now the other way round. The 12 published plumes of this scene have an emission and a wind. Do our curves know which of them the filter finds?

The wind matters, because a stronger wind spreads the same leak thinner. The gas in the picture depends on $Q / U$, the leak over the wind. So we turn each plume into the leak that would look the same at 3 m/s.

::::{figure}
:label: fig-ftm-implant-checks

:::{anywidget} figures/implant.mjs
:css: figures/start.css

{
  "figure": "checks",
  "alt": "The recovery curves of the ragged leaks and of the published shapes, and the twelve published plumes at their size. Eleven were found. Plume L, the smallest, was missed, and the curves give it 29 and 6 percent"
}
:::

The lone dot at the bottom is plume L.
::::

The filter finds 11 of 12. Ten of them are large enough that both curves give them a good chance, so they tell us little. That leaves the two smallest. It misses L, with a chance of 29 % by the ragged curve and 6 % by the published one. It finds C, with 57 % and 14 %. Two plumes can't tell us which curve is right. And there's a catch: a plume that the filter can't see is rarely published, so this list flatters every detector.

(ftm-implant-where)=
## Where do leaks get lost?

Once you have 384 leaks with known places, you can sort them by anything. By the brightness of the ground, for example: half are found at 210 kg/h on the darkest third, 259 on the middle one and 223 on the brightest. We had expected dark ground to be the worst, because it sends the least light. In this desert it isn't, and we don't know why. In a city the filter has one noise on bright roofs and six times as much in the dark, as [13.1](#ftm-clusters) showed.

This is what the test is really good for. **An average tells you how good a detector is. The sorted leaks tell you where to improve it.**

(ftm-implant-code)=
## The code

The block runs as it is, on a made-up scene with one channel group and the detector of chapter 12.

:::{dropdown} Implant, run again, count
```python
import numpy as np
from scipy.ndimage import label

rng = np.random.default_rng(0)
R, C, B = 120, 160, 12
k = np.abs(np.sin(np.linspace(0, 6, B))) * 1e-4                # (B,), what 1 ppm m takes
texture = rng.normal(size=(R, C, 3)) @ rng.normal(size=(3, B)) * 0.02
light = np.exp(texture + 0.01 * rng.normal(size=(R, C, B)))    # (R, C, B), the "real" scene


def detector(light):
    """Learns everything from the scene it gets: a map in noises, (R, C)."""
    x = np.log(light).reshape(-1, B)
    x = x - x.mean(0)
    w = np.linalg.solve(np.cov(x.T), -k)
    return (x @ w / np.sqrt(w @ -k)).reshape(R, C)


def finds(m, line, touch=5):
    """Groups of at least `touch` touching pixels above the line."""
    names, _ = label(m > line)
    return np.isin(names, np.flatnonzero(np.bincount(names.ravel()) >= touch)[1:])


def put(light, gas):
    """Step 1: the gas multiplies the light, channel by channel."""
    return light * np.exp(-gas[..., None] * k)


shape = np.exp(-0.5 * (np.arange(-4, 5)[:, None] / np.linspace(0.6, 2, 20)) ** 2)
shape /= shape.sum(0)                                          # the same gas in every column
empty = detector(light)
line = next(z for z in np.arange(1, 6, 0.05) if label(finds(empty, z))[1] <= 1)
for rate in (60, 90, 130, 190, 280):
    found = 0
    for _ in range(40):                                        # Step 3: many places
        r, c = rng.integers(0, R - 9), rng.integers(0, C - 20)
        gas = np.zeros((R, C))
        gas[r : r + 9, c : c + 20] = rate * shape              # ppm m
        new = finds(detector(put(light, gas)), line) & ~finds(empty, line)   # Step 2
        found += (new & (gas > 0.02 * gas.max())).any()
    print(f"{rate:5d} ppm m across the plume: {found / 40:4.0%} found")
```
:::

(ftm-implant-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| your plumes look like real ones | always, a little | a limit that's too good | use real shapes, and say which plumes you used |
| clean ground has no leaks in it | oil fields, landfills | a real leak counts as a false find | look at every false find by eye |
| one leak doesn't disturb another | many large leaks in a small scene | large leaks are found *less* often | fewer leaks at a time |
| the places are like the places of real leaks | leaks sit on roads, tanks and roofs, not on open sand | real leaks are missed more often than the curve says | put the leaks where the wells are |
| the wind is 3 m/s | it isn't | everything shifts with $Q/U$ | give the limit per m/s of wind |

If you remember one thing: **you can only measure what you miss if you know what was there. So put it there yourself.**

Next, in [16.2](#ftm-unet), we have pictures in which we know every pixel of gas. That's just what a network needs to learn from.

(ftm-implant-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{y}_i$, $\mathbf{y}'_i$ | the light of pixel $i$, before and after | $\mathbb{R}^{D_b}$ | mW m⁻² nm⁻¹ sr⁻¹ |
| $\Delta X_i$ | the gas that's put into pixel $i$ | $\mathbb{R}$ | ppm·m |
| $X_0$ | the methane of the air itself | $\mathbb{R}$ | ppm·m |
| $n_b$ | the share of the light that channel $b$ keeps | $(0, 1]$ | — |
| $k$ | how much methane absorbs at a wavelength | $\mathbb{R}$ | (ppm·m)⁻¹ |
| $A$ | the way through the air, over the height | $\mathbb{R}$ | — |
| $Q$, $U$ | the leak and the wind | $\mathbb{R}$ | kg/h, m/s |

:::

:::{dropdown} Words

- **Implant** (or injection): a made-up plume in a real picture.
- **Recovery curve**: the share of implanted plumes that come back, against their size.
- **False find**: five touching pixels above the line in ground where nobody knows of a leak.
- **Self-nulling**: a plume that's part of its own background, and hides itself.
:::

`inject_plume` is in radtrax. The fits and the drawing code are in GeoBench, in [`reports/ftm-learned-detectors/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-learned-detectors). The scenes are © Planet Labs PBC, CC BY 4.0, and we cut them. The published plumes and their outlines are by Carbon Mapper and come with Planet's scenes.
