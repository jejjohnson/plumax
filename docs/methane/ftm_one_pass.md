---
title: "1.1 · From a valve to kilograms an hour, in one pass"
subtitle: "Follow the methane · the whole chain"
short_title: "1.1 One pass"
description: "We open a valve at 1,000 kg/h, let the wind make a plume, take its light away from a real desert, and work backwards to a rate. Each step is the simplest there is. Then we add the real world one link at a time, and compare with five teams whose leaks went through a meter."
label: "ftm-one-pass"
date: "2027-01-02"
keywords: ["methane", "emission rate", "Gaussian plume", "Beer-Lambert", "band ratio", "mass balance", "controlled release", "satellite"]
---

+++ {"part": "abstract"}

How does a picture from space become a number in kilograms an hour? On this page we walk the whole way once, with the simplest tool for each step. A valve lets out 1,000 kg/h. The wind makes a plume, the plume takes up to 4.6 % of the light of a real desert, and we work backwards: gas, outline, mass, length, rate. In this one picture we get 644 kg/h. Over 400 places in the desert, 8 of 10 answers are 0.68 to 1.63 times the truth. Gusts and a wind from a weather model stretch that to 0.61 to 2.45. For a leak of 5,000 kg/h most of what's left is the wind. At the end we look at five teams who did this with real satellites over a real meter. Their middle answer was only 6 % low. But their wind was 24 % too low in the middle, so something else was probably too high, and the two hid each other.

+++

(ftm-one-pass-problem)=
## The problem

Somewhere in a desert a compressor station pushes gas through a pipe, and one of its valves doesn't shut. Nobody there knows. A satellite passes and takes a picture. A few days later somebody writes down "1,000 kg/h".

**How did they get from a picture to that number? And what got lost on the way?**

Here's what a satellite doesn't see. It doesn't see the valve. It doesn't see the gas, since methane has no colour for our eyes. It doesn't see the wind. All that it has is light from the ground, in some hundred colours.

It's the same kind of job as getting the transport of a current from a picture of sea surface height. The picture shows a slope. You want sverdrups. In between is physics, and a few numbers that you had to get from somewhere else.

### Running example: one leak and one desert

Our leak is made up, so we know the answer: 1,000 kg/h, out of a valve 5 m above the ground, in a steady wind of 3 m/s, in air that's neither very lively nor very still (stability class D, [2.2](#ftm-six-letters)). The ground is real. It's a desert that the satellite Tanager-1 saw on 4 October 2024, in pixels of 39 m, and it has all that a real picture has: pale sand, dark rock, tracks and noise. We know where the real plumes in it are, and stay away from them.

```text
 what nature does     what we do

 valve 1,000 kg/h     rate Q = M U / ℓ
   │ wind               ▲ wind, from
   ▼                    │ elsewhere
 plume, kg/m²         mass M, length ℓ
   │ light goes         ▲ an outline
   ▼ through            │
 picture ───────────▶ gas in each pixel
```

(ftm-one-pass-idea)=
## The idea

**ELI5: a tap in a garden.** Somebody left a tap running. You have one photo of the garden from a plane, and you see a wet stripe in the grass. How far is the tap open? Guess how much water is in the stripe, say 100 litres. See how long it is, say 20 m, and how fast the water runs, say 1 m each second. Then it took 20 s to get to the end of the stripe. So the 100 litres came out in 20 s, and the tap gives 5 litres a second.

That's the whole method. **A rate is a mass, divided by the time that the wind needed to carry it away.**

:::{prf:algorithm} One pass
:label: ftm-one-pass-alg

**Input:** two pictures of the same place, one in colours that methane darkens and one right beside them, and the wind $U$.

1. Divide one picture by the other, and take away the middle of each column of the detector. Most of the ground drops out, and the gas stays ([Step 3](#ftm-one-pass-step-3)).
2. Turn the lost light into kg of gas above each square metre, with a straight line ([Step 4](#ftm-one-pass-step-4)).
3. Draw an outline around the plume ([Step 5](#ftm-one-pass-step-5)).
4. Add up the gas inside: the mass $M$. Measure how far it reaches: the length $\ell$.
5. The rate is $Q = M U / \ell$ ([Step 6](#ftm-one-pass-step-6)).
:::

(ftm-one-pass-forward)=
## Forward: from the valve to a picture

(ftm-one-pass-step-1)=
### Step 1: The valve and the wind

The gas leaves, and the wind takes it along and stirs it. The simplest plume that there is, a smooth cone of gas, comes from plumax's `simulate_plume`. Then we look straight down and add up all the gas above each pixel. We call this the column, $\Delta X$, in kg/m².

One thing about it holds for any plume of a steady leak, and the whole method rests on it. The wind moves the gas 3 m each second, and in a second 0.28 kg come out. So on average each metre of the plume holds

$$
\frac{Q}{U} = \frac{0.28\ \text{kg/s}}{3\ \text{m/s}} = 0.093\ \text{kg}
$$

It doesn't matter how wide the plume is. But $U$ has to be the wind where the gas is, and not the one at the top of a mast ([19.4](#ftm-effective-wind)). In the first 5.5 km there are 510 kg of gas, spread thin: over 28 million square metres, next to 300 t of methane that's there anyway.

(ftm-one-pass-step-2)=
### Step 2: The light

Light comes down from the Sun, bounces off the sand and goes up to the satellite. On the way it crosses the plume twice. Methane takes a bit of it, but only in certain colours, in the infrared near 2.3 µm. How much is left is a falling curve, the law of Beer and Lambert ([8.1](#ftm-one-slab)). We take one layer of air, with the lines of methane from HITRAN.

1,000 ppm·m of gas (that's 0.68 g/m², [1.2](#ftm-units-and-sizes) explains the unit) takes 1.4 % of the light in the two channels that we use. In the thickest pixel of our plume it's 4.6 %.

::::{figure}
:label: fig-ftm-one-pass-steps

:::{anywidget} figures/one_pass.mjs
:css: figures/start.css

{
  "figure": "steps",
  "alt": "Four views of the same place, 5.9 by 2.4 kilometres. The gas is a smooth cone that fans out to the right of the leak. In the light with methane you see only pale sand and dark rock, and no plume. In the light beside it, the ground looks the same. The gas read back is a noisy map with a thin orange streak near the leak, and some false streaks from the rock"
}
:::

The same place after each step. Try to find the plume in the second picture. Then go to the last one.
::::

You can't see the plume in the light, and neither can anybody else. Sand and rock differ much more than a few percent. If you read every dark pixel as gas, the ground would look like noise of about 9,100 ppm·m. Our plume has 3,500 ppm·m where it's thickest.

(ftm-one-pass-backward)=
## Backward: from the picture to a rate

(ftm-one-pass-step-3)=
### Step 3: Divide the ground away

Right beside our two channels there's one in which a little methane takes 3.6 times less light. Sand that's pale in one is pale in the other. So divide:

$$
r = -\ln \frac{I_\text{methane}}{I_\text{beside}}
$$

The brightness of the ground is in both, and it's gone. What's left are small differences in its colour, and the noise of the camera.

One more thing helps. This camera sweeps over the ground like a broom, and each column of the picture has its own small piece of detector, with its own small error. So we also take away the middle of each column, without the pixels where we know of a real plume.

It works very well. The division takes the noise from 9,100 down to 710 ppm·m, and the columns to 460. The camera alone would give 380. What remains of the ground isn't random, though: look at the false streaks where the dark rock is. They have a shape, like a plume has one. That's what chapters [11](#ftm-two-bands) to [18](#ftm-fools) are about.

(ftm-one-pass-step-4)=
### Step 4: From light to gas

For small amounts of gas, twice the gas takes twice the light. So we divide $r$ by one number, the slope, and have the gas in kg/m²:

$$
\Delta X = r / s
$$

The real curve bends, because there's less and less light left to take. With the straight line, 1,000 ppm·m come out as 990, 5,000 as 4,700 and 20,000 as 16,200. For our leak that costs 1 % of the gas. ([8.2](#ftm-where-it-bends) is about the leaks for which it costs more.)

(ftm-one-pass-step-5)=
### Step 5: Draw an outline

Now we have to say which pixels are plume. We need a rule, and here's a simple one: smooth the map a little, keep the pixels that are above two noises, and of those keep the groups of at least five that come near the leak, the rule of [chapter 19](#ftm-mask-cost).

::::{figure}
:label: fig-ftm-one-pass-outlined

:::{anywidget} figures/one_pass.mjs
:css: figures/start.css

{
  "figure": "outlined",
  "alt": "The map of gas with an outline around the streak near the leak. With the line at 2 noises, the outline holds 50 kilograms, reaches 0.8 kilometres and gives 640 kilograms an hour. With the line at half a noise it gives 1,250, and with the line at four noises there is no outline at all"
}
:::

Move the line. What's the right place for it, if you don't know the answer?
::::

This is the step with the most freedom, and you can feel it in the slider. A low line takes in the ground. A high line cuts the plume short. Between half a noise and three noises the rate goes from 1,250 down to 530 kg/h, in the same picture, with the same wind. Nobody can tell you from this one picture which line is right. You have to fix the rule beforehand, on leaks that you know, and then leave it alone.

(ftm-one-pass-step-6)=
### Step 6: Mass, length, wind, rate

Inside the outline there are $M = 50$ kg. The outline reaches $\ell = 844$ m from the leak. And the wind blows at 3 m/s. So

$$
Q = \frac{M\,U}{\ell} = \frac{50.3 \times 3}{844}\ \text{kg/s} = 644\ \text{kg/h}
$$

The valve lets out 1,000. So we're a third too low. That was our first pass.

**And where did the wind come from?** Not from the picture. We knew it, because we made the plume. Everybody else has to get it from somewhere, and this is where most of the trouble begins.

(ftm-one-pass-lost)=
### What each step throws away

| Step | You keep | You lose | Where it comes back |
|---|---|---|---|
| look from above | the gas above each pixel | how high it is, and the wind up there | [19.4](#ftm-effective-wind) |
| light in two bands | how dark it got | which gas did it, and how warm it was | [9](#ftm-layers), [11](#ftm-two-bands) |
| divide the bands | the gas and some noise | rock with the colour of methane now looks like gas | [12](#ftm-matched-filter), [18](#ftm-fools) |
| a straight line | the gas, if it's thin | some of the gas, if it's thick | [8.2](#ftm-where-it-bends) |
| an outline | the thick part | the thin edge, and the far end | [17](#ftm-one-threshold), [19.1](#ftm-mask-cost) |
| one number | the rate at that moment | whether it leaked yesterday | [26](#ftm-clear-looks) |

(ftm-one-pass-links)=
## Testing 1: one link at a time

One picture is one throw of the dice. So we put the same plume in 400 other places of the same desert and did the whole pass again. (The scene is only as large as eight such pieces, so the places overlap. What follows is true for this desert, not for every one.) And we let the real world in one link at a time:

- **real ground, no outline**: add up the whole picture, 5.5 km of it.
- **with an outline**: the pass of this page.
- **and a plume torn by gusts**: no smooth cone any more, but one of 194 plumes with eddies in them, from [chapter 19](#ftm-mask-cost). Those eddies are made by a recipe, not by a model of the air. Their wind grows with height, as a real one does, and we still know it at 10 m.
- **and the wind of a weather model**: in place of the true wind we take one that's wrong by as much as ERA5 was wrong at ten airports in Texas and New Mexico, at hours around noon when the airport had about 3 m/s ([2.3](#ftm-which-wind)).

::::{figure}
:label: fig-ftm-one-pass-links

:::{anywidget} figures/one_pass.mjs
:css: figures/start.css

{
  "figure": "links",
  "alt": "Four rows for a leak of 1,000 kilograms an hour: the rate at the end over the true one. Without an outline 8 of 10 answers lie between minus 1.9 and 4.8. With an outline 0.68 to 1.63, with a torn plume 0.88 to 2.11, and with the wind of a weather model 0.61 to 2.45"
}
:::

Dots are the middle, bars hold 8 of 10 answers. Change the size of the leak: which link matters most for a large one?
::::

| 8 of 10 answers, over the truth | 1,000 kg/h | 5,000 kg/h |
|---|--:|--:|
| real ground, no outline | −1.9 to 4.8 | 0.42 to 1.56 |
| with an outline | 0.68 to 1.63 | 0.77 to 1.09 |
| and a plume torn by gusts | 0.88 to 2.11 | 0.76 to 1.18 |
| and the wind of a weather model | 0.61 to 2.45 | 0.48 to 1.58 |

Three things to take from this.

**The outline isn't a detail.** Without it, the small errors of 18,000 pixels add up, and the answer can be below zero. It costs you gas, but it saves the day.

**For a small leak everything matters, for a large one it's the wind.** At 5,000 kg/h the picture alone is good to about 25 %. Then comes the wind, and the range is more than twice as wide. The wind alone, with all else perfect, gives 0.51 to 1.56. No better camera will help with that.

**At 500 kg/h it breaks down.** In a quarter of the pictures there's no group of pixels near the leak that passes the line, and no answer. The torn plumes that are found come out 1.5 times too high in the middle. Part of that isn't about being found: at 1,000 kg/h, where almost none is lost, they're still 1.2 times too high. But if you only write down what you found, be careful with what you say about small leaks ([27.7](#ftm-found-leaking)).

(ftm-one-pass-multiply)=
## Errors multiply

Look at the formula again: $M$ is the gas per pixel times the pixels in the outline, and $Q = M U / \ell$. It's all products. So errors don't add, they multiply.

::::{figure}
:label: fig-ftm-one-pass-mistakes

:::{anywidget} figures/one_pass.mjs
:css: figures/start.css

{
  "figure": "mistakes",
  "alt": "Four sliders, for the gas per pixel, the outline, the length and the wind, all 20 percent too high. The bars show how the error grows: 1.20, 1.44, back to 1.20 by the length, and 1.44 at the end. If all four push up, it is 2.07 times"
}
:::

Four errors of 20 %. In which direction does each one push?
::::

If each of four steps pushes the rate up by 20 %, the end isn't 20 % too high, and not 80 either. It's $1.2^4 = 2.07$ times the truth. If each goes up or down by chance, they partly cancel, and a typical answer is off by a factor of about 1.4. Chance errors are kind to us in this way. What hurts is a habit that always pushes the same way.

(ftm-one-pass-teams)=
## Testing 2: five teams and a meter

Does any of this happen to professionals, with real satellites? In autumn 2021 a group from Stanford let gas out of a pipe in Ehrenberg, Arizona, on purpose. It went through a meter. Five teams got pictures from GHGSat, PRISMA, Sentinel-2, Landsat 8 and WorldView-3, and had to say if there was a leak and how large it was. They knew the place, but not if any gas came out [@sherwin2023]. Then they were told what the wind had been at the site, and could answer again. We have 31 leaks that a team found and gave both answers for, from 14 passes.

::::{figure}
:label: fig-ftm-one-pass-teams

:::{anywidget} figures/one_pass.mjs
:css: figures/start.css

{
  "figure": "teams",
  "alt": "31 answers of five teams against the true rate through the meter, from 200 to 7,200 kilograms an hour. The points scatter around the line of perfect answers, by a typical factor of 1.55"
}
:::

What the teams said, and what the meter said. Each dot is one team on one pass.
::::

On the face of it, it's a great result. Half of the first answers were below 0.94 times the truth and half above. A single answer was off by a typical factor of 1.55, and 8 of 10 lie between 0.52 and 1.60. Our simple chain had 0.48 to 1.58 for a leak of 5,000 kg/h. Don't make too much of that match: their leaks were of all sizes, and their satellites weren't ours.

But now look at the wind that they used. In the middle it was 0.76 times what the mast at the site measured. A wind that's 24 % too low makes a rate 24 % too low. So why were the rates about right?

::::{figure}
:label: fig-ftm-one-pass-hidden

:::{anywidget} figures/one_pass.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "Four rows, each the middle of 31 answers over the truth. Their wind 0.76, the rest of their chain 1.19, both together 0.94, and their rate after they were told the wind 1.19"
}
:::

The middle of all answers. Bars hold 8 of 10 redraws of the passes.
::::

Because something else was too high. Put the mast's wind in place of theirs, and the same answers are 1.19 times the truth in the middle. And that's also what happened when they were told the wind: the middle went from 0.94 to 1.19. A single answer got better. It was off from the truth by a typical factor of 1.56 before and 1.44 after. But the middle moved away from one. **It looks as if two errors had been hiding each other.**

It's 14 passes, so this is a hint and not a proof: 8 of 10 redraws of the passes give 0.97 to 1.28 for the told answers. The teams also differ. The rest of the chain is 0.69 for one of them and 1.53 for another. And we can't say from here what was too high. It could be the gas, the outline, the length, or how each team turns a wind at 10 m into the speed of the plume. It could also be that these 31 are only the leaks that were found, and a leak is easier to find in a picture that reads too high. But the lesson holds for every chain of steps that you'll ever build: **a good answer at the end doesn't mean that the steps are good.** Test each one by itself. That's why this series has 35 chapters and not one.

(ftm-one-pass-code)=
## The code

:::{dropdown} The whole pass in 50 lines
```python
import numpy as np
from plumax.gauss_plume import simulate_plume
from plumax.geo import plume_mask
from plumax.obs import ppm_m_to_column_mass
from scipy.ndimage import gaussian_filter

LEAK, WIND, SIZE = 1000 / 3600, 3.0, 39.2        # kg/s, m/s, m: a pixel
UNIT = float(ppm_m_to_column_mass(               # kg/m2 in one ppm m
    1.0, pressure_pa=101_325.0, temperature_k=288.15))

# 1. the valve and the wind: gas above each pixel, kg/m2. Near the leak the plume
# is narrower than a pixel, so take 4 by 4 places in each and their mean
step = SIZE / 4
made = simulate_plume(
    LEAK, (0.0, 0.0, 5.0), WIND, 270.0, "D",
    (step / 2, 142 * SIZE - step / 2, 568),
    (-60.5 * SIZE + step / 2, 60.5 * SIZE - step / 2, 484), (0.0, 600.0, 76))
fine = made.column_concentration.transpose("y", "x").to_numpy()
gas = fine.reshape(121, 4, 142, 4).mean(axis=(1, 3))

# 2. the light that two bands lose per kg/m2 (from the desert scene of this page)
LOSS = np.array([0.0140, 0.0039]) / (1000 * UNIT)
kept = np.exp(-LOSS[:, None, None] * gas)

# 3. the camera and the ground: noise, made up here, as large as in the real scene
rng = np.random.default_rng(0)
picture = kept[0] / kept[1] * np.exp(rng.normal(0, 460 * UNIT * (LOSS[0] - LOSS[1]), gas.shape))

# 4. back to gas, by a straight line
read = -np.log(picture) / (LOSS[0] - LOSS[1])

# 5. draw an outline: two noises of the blurred map
soft = gaussian_filter(read, 1.0)
noise = gaussian_filter(rng.normal(0, 460 * UNIT, gas.shape), 1.0).std()
mask = plume_mask(soft, threshold=2 * noise, min_area_px=20)

# 6. the mass, how far it reaches, and the rate
mass = read[mask].sum() * SIZE**2
length = (np.nonzero(mask)[1].max() + 1) * SIZE
print(f"gas in the picture   {gas.sum() * SIZE**2:5.0f} kg")
print(f"gas in the outline   {mass:5.0f} kg, reaching {length:4.0f} m")
print(f"the rate             {3600 * mass * WIND / length:5.0f} kg/h, from a valve of 1000")
```

The ground is replaced by random noise of the same size here, so that the code runs without the scene. It's kinder than a real ground, whose errors come in patches, and the outline reaches much further.
:::

(ftm-one-pass-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| we know where the leak is | you search a whole scene | hundreds of false plumes | [chapter 18](#ftm-fools) |
| the leak and the wind are steady for $\ell / U$ | a valve opened five minutes ago | a plume with a sharp far end | [4.1](#ftm-one-puff) |
| the plume moves with the wind at 10 m | the gas rises, or the day is windy higher up | rates that are too low | [19.4](#ftm-effective-wind) |
| the ground has the same brightness in both bands | fields, roofs, some rocks | "gas" in the shape of a field | [11.2](#ftm-reference-day), [18.1](#ftm-fools) |
| little gas | huge leaks, low Sun | rates that are too low | [8.2](#ftm-where-it-bends) |
| one source | a site with two leaks | one plume with two beginnings | [20.4](#ftm-two-leaks) |

If you remember one thing: **a rate is a mass, divided by the time that the wind needed to carry it away. The picture gives you the mass and the length. The wind comes from somewhere else, and for a large leak it's most of your error.**

Next: we've used ppm·m, kg/m² and kg/h as if it was clear what they are. [1.2](#ftm-units-and-sizes) puts them side by side.

(ftm-one-pass-words)=
## Words and symbols

:::{dropdown} Words

- **$Q$**: the leak rate, in kg/h (or kg/s in the formulas). Also emission rate, or source rate.
- **$U$**: the speed of the wind, in m/s.
- **Column, $\Delta X$**: the extra gas above one square metre of ground, in kg/m². Also enhancement.
- **ppm·m**: another unit for a column. 1,000 ppm·m of methane are 0.68 g/m² near sea level.
- **$M$**: the mass of gas inside the outline, in kg. Also integrated mass enhancement, IME.
- **$\ell$**: how far the outline reaches from the leak, in m.
- **Outline**: the pixels that we count as plume. Also mask.
- **$r$, $s$**: how much darker the methane band is than its neighbour, and how much that is for each kg/m².
- **Blind test**: the people who answer don't know the truth, and somebody else does.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-once-through/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-once-through). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it. The metered leaks and the teams' answers are in the repository [`SatelliteTesting`](https://github.com/esherwin/SatelliteTesting) of Sherwin and others.
