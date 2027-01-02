---
title: "32.5 · What the model should see: stations, satellite columns"
subtitle: "Follow the methane · the whole globe"
short_title: "32.5 What the model should see"
description: "How to hold a global model of methane next to a satellite, to flasks and to a plane. Leaving out the satellite's averaging kernel costs our model 7 ppb on average and 14 at 70 degrees north, because its stratosphere is wrong. Mountain stations belong up in the air. And at least half of what looks like too much methane in the Arctic sits at the top of the model."
label: "ftm-what-it-sees"
date: "2027-01-02"
keywords: ["methane", "averaging kernel", "TROPOMI", "observation operator", "sampling", "surface flasks", "HIPPO"]
---

+++ {"part": "abstract"}

A flask holds a litre of air. A satellite reads a whole column, but not each height equally well, and only under clear skies. Our model gives boxes of 400 km. In this tutorial we bring the model to what each instrument sees, and only then compare. Leave out the satellite's averaging kernel, and our model is off by 7 ppb on average and by 14 at 70° N, with the same sign all year. Put a mountain station on the ground, and it's missed by 18 ppb instead of 14. Then we use all three together. The satellite says that we have too much methane over the Arctic. The plane says where: above 10 km. So at least half of it has nothing to do with sources. It's our stratosphere.

+++

(ftm-what-it-sees-problem)=
## The problem

We have a model of methane for the whole planet, with winds ([32.1](#ftm-globe)), storms ([32.2](#ftm-up-and-over)), a fire ([32.3](#ftm-burn)) and sources ([32.4](#ftm-emission-maps)). It gives a number for 96,000 boxes of air, every day. And we have measurements. So let's subtract one from the other.

Not so fast. A flask on Mauna Loa holds a litre of air from 3,400 m. Our box there is 400 km wide and made of sea. A satellite reads the whole column of air at once, but it doesn't see every height equally well, and it only looks when the sky is clear, and never at night. None of the three numbers is wrong. They're answers to different questions.

If you've compared an ocean model with satellite sea surface temperature, you've been here. The satellite sees the skin, the model has the top metre, and the float reads at 5 m. You first bring the model to what the instrument sees, and only then you subtract.

**What exactly does each instrument measure, and how much does it cost to get that wrong?**

### Running example: 2019, three times

For the model's 2019 we have three sets of eyes: TROPOMI's columns from space [@balasus2023], NOAA's flasks at the ground, and a plane that flew from pole to pole with flasks on board [@wofsy2011].

(ftm-what-it-sees-idea)=
## The idea

**ELI5: a photo through a tinted window.** You want to know if your painting of a garden is right, and all you have is a photo that was taken through a yellow window, with one corner hidden by the frame. Don't compare the painting with the photo. First hold your painting behind the same window and the same frame. Then compare.

```text
  model air          instrument
 ┌─────────┐    ┌──────────────────┐
 │ 29      │    │ where? when?     │
 │ layers, │───►│ which heights,   │──► y
 │ each day│    │ with what weight?│
 └─────────┘    └──────────────────┘
                         │ compare
   what was measured ────┘
```

People call the thing in the middle the observation operator. It's the same $\mathcal{H}$ as in any data assimilation.

:::{prf:algorithm} See the model as the instrument does
:label: ftm-what-it-sees-alg

**Input:** the model's air for each day, and for each measurement its place, its time and its kernel.

1. Take the box and the day of the measurement. Drop everything else ([Step 3](#ftm-what-it-sees-step-3)).
2. For a satellite: put the model's layers on the satellite's layers, and weigh them with its kernel ([Step 1](#ftm-what-it-sees-step-1)).
3. For a station: find the layer at its real height ([Step 4](#ftm-what-it-sees-step-4)).
4. Only now subtract.
:::

(ftm-what-it-sees-satellite)=
## From space

(ftm-what-it-sees-step-1)=
### Step 1: The kernel

TROPOMI gets methane from sunlight that went down through the air and came back up, as in [chapter 9](#ftm-ch9). The fit has to assume a profile, $\boldsymbol{\chi}_a$, because the light can't tell each height apart. What it reports is a blend of the air and of that assumption:

$$
y = \sum_l h_l \left( \chi_{a,l} + a_l \, (\chi_l - \chi_{a,l}) \right) .
$$

Here $h_l$ is the weight of layer $l$, its share of the air. And $a_l$ is the averaging kernel: how much of a real change in that layer shows up in the answer. At $a_l = 1$ the satellite is fair. Below 1, it partly tells you its own guess.

::::{figure}
:label: fig-ftm-what-it-sees-kernel

:::{anywidget} figures/what_it_sees.mjs
:css: figures/start.css

{
  "figure": "kernel",
  "alt": "The averaging kernel by height: 1.05 to 1.09 in the lower half of the column, falling to 0.69 in the top layer"
}
:::

The second row of buttons shows the model's gas next to what the satellite assumed.
::::

The kernel is close to 1 nearly all the way, which is why this kind of light is so good for methane. It's 1.05 to 1.09 in the lower half of the column and falls to 0.69 in the top layer. So near the top, nearly a third of the answer is the satellite's guess, and lower down it overstates a change by some percent.

The top is exactly where models do worst. In the north the satellite assumes 40 % less methane up there than at the ground, and how fast it falls off depends on all the slow air of [32.2](#ftm-up-and-over-step-4). Press "the gas" to see how our model and the satellite's assumption differ.

(ftm-what-it-sees-step-2)=
### Step 2: What if I leave it out?

::::{figure}
:label: fig-ftm-what-it-sees-cost

:::{anywidget} figures/what_it_sees.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "What leaving the kernel out does, by month and latitude: near nothing at the equator, 10 ppb at 50 degrees, 15 and more near the poles, in every month"
}
:::

The plain column of the model, minus the same column through the kernel.
::::

In the tropics you'd hardly notice: 1 to 3 ppb. But it grows toward the poles, to 10 ppb at 50° N and 14 at 70° N. The mean is 7 ppb. Compare that with what we're after. A whole year of the world's growth is 10 ppb, and the gas over a strong region stands out by some 20.

And it isn't noise. It's the same sign every month, with a pattern from equator to pole. The plain column is too high in the north. So if you leave the kernel out and then look for sources, you'll take some away in the Arctic that are really there. **An error that looks like a map gets read as a source.**

Where do the 7 ppb come from? Not from the satellite. The formula says that the kernel only changes something where two things happen in the same layer: $a_l$ isn't 1, and the model differs from the guess. For us that's the top of the column. Put the satellite's guess into its top two layers, and the cost falls from 7 ppb to 0.2. So these numbers belong to *our* model. The more your profile is off, the more the kernel matters.

(ftm-what-it-sees-step-3)=
### Step 3: When does it look?

::::{figure}
:label: fig-ftm-what-it-sees-looks

:::{anywidget} figures/what_it_sees.mjs
:css: figures/start.css

{
  "figure": "looks",
  "alt": "How many days each box was seen in January: many over the Sahara, southern Africa, Australia and Antarctica, none in the far north, hardly any over the Amazon"
}
:::

Press play. Look at the Amazon and the Congo, and at Siberia in winter.
::::

In all of 2019 we have 127 million good pixels. That sounds as if everything was covered. But on a map it's very uneven. Over the Sahara there's a look on 18 to 30 days of each month. Over the western Amazon it's less than one day a month from January to April, and up to 11 in the dry season. Over Siberia there's next to nothing in November, December and January, because the Sun is too low. (A look means at least 20 good pixels in a box and a day.)

So the satellite sees the swamps of the Amazon when they're dry, and not when they're full. And if you compare its yearly mean with the yearly mean of a model, you compare a dry season with a whole year. In our model, the mean over the days with a look is typically 4 ppb off the mean of the whole month, and in one case of twenty by more than 7. Take the model at the same days, always.

Now everything together: the same places, the same days, the same kernel.

::::{figure}
:label: fig-ftm-what-it-sees-against

:::{anywidget} figures/what_it_sees.mjs
:css: figures/start.css

{
  "figure": "against",
  "alt": "The yearly mean by satellite: more than 1,850 ppb over the north of Africa, India and China, less than 1,800 south of 30 degrees south"
}
:::

The satellite has 9 ppb less than the model as a mean over the globe. We took that off the model everywhere, to see the pattern.
::::

Over 203,997 boxes and days, model and satellite go up and down together with a correlation of 0.87. But we're typically 26 ppb apart, and look at the pattern. Next to the mean of the globe, the model has too little between 30° S and 30° N, by some 10 to 15 ppb. It has too much over the Arctic and Antarctica, by 40 and more.

Should we now add sources in the tropics and take them away in the north? Press "the gas" in the first figure again, for 40 to 80° N. In the top twelfth of the column our model has 1,557 ppb, and the satellite assumed 1,184. So we made a test. We put the satellite's guess into the top two of its twelve layers, everything above 165 hPa, and left our model below that as it was. The typical gap fell from 26 to 17 ppb, and at 70° N from 41 to 19.

That guess isn't a measurement. But two witnesses agree with it, the age of the air in [32.2](#ftm-up-and-over-step-4) and the plane in [Step 5](#ftm-what-it-sees-step-5). Our stratosphere near the poles holds too much young air. So a good part of this map isn't about sources at all. It's about the top of our model.

And what about the cows? In [32.4](#ftm-emission-maps-step-1) we found single pixels with millions of tonnes of methane a year, in India, in Brazil, and for coal on Sumatra. If they were real, the satellite would see them as well as the model does. So how far does that box stand out of the eight around it?

| That box minus its neighbours, ppb | model | satellite |
|---|---|---|
| South of India, cattle | +16 | +5 |
| Minas Gerais, cattle | +12 | +1 |
| Sumatra, coal | +17 | −5 |

The model sticks out in all three. The satellite sees a third of it in India, and nothing to speak of in the other two. Our box is 400 km wide, so we can't say what sits in one pixel. But the gas is much weaker there than the map says. Here the comparison did its job.

(ftm-what-it-sees-ground)=
## From the ground and from a plane

(ftm-what-it-sees-step-4)=
### Step 4: Put the station on its floor

::::{figure}
:label: fig-ftm-what-it-sees-stations

:::{anywidget} figures/what_it_sees.mjs
:css: figures/start.css

{
  "figure": "stations",
  "alt": "The mean of 2019 at 50 stations by latitude: both flasks and model go from about 90 ppb below the mean in the south to 50 above in the north"
}
:::

The second button puts every station into the lowest layer.
::::

Our ground is smoother than the real one. Mauna Loa stands 3,397 m high in an ocean, and in our box the ground is at sea level. So its flasks belong into the eighth layer and not into the first. Of our 50 stations, 14 don't belong in the lowest layer.

For those 14, the model misses the yearly mean by 14 ppb at the right height, and by 18 if we leave them on the ground. In Taiwan, on Lulin mountain at 2,862 m, it's 1,902 ppb by flask, 1,888 in the model at that height, and 1,936 at its ground.

Over all 50, model and flasks agree with a correlation of 0.94, from the clean south to the full north. Typical miss: 23 ppb (22 in the pattern alone, as in [32.4](#ftm-emission-maps), since the model is also 6 ppb too low as a whole). Most of that comes from four stations next to big sources. Two are on the west coast of Korea, in the same box, and one is on the island of Dongsha, southwest of Taiwan. There the model has some 70 ppb too much, since our box is full of air from China, and the people who take the flasks wait for wind from the sea. The fourth is in Oklahoma, among the gas wells, and there it has 70 too little.

(ftm-what-it-sees-step-5)=
### Step 5: A plane from pole to pole

Columns and flasks leave a hole: what's in between? From 2009 to 2011 a research plane flew from the Arctic almost to Antarctica five times, going up and down all the way. The project is called HIPPO. Our winds are of 2019, so we can't ask for the same day. We can ask for the same month, and for the shape.

::::{figure}
:label: fig-ftm-what-it-sees-planes

:::{anywidget} figures/what_it_sees.mjs
:css: figures/start.css

{
  "figure": "planes",
  "alt": "Methane by latitude and height from a plane: 80 ppb above the mean near the ground in the Arctic, 50 below in the south, and 93 below above 10 km in the Arctic"
}
:::

Each box is a mean over all five flights.
::::

The model has the large picture right: much in the Arctic, little in the south, and a smooth way in between. The correlation over 1,385 flasks is 0.86.

Now look at the top right corner, north of 50° and above 10 km. There the plane found 93 ppb less than in the mean of its flight, and the model only 11 less. The plane was in the stratosphere there, in old air from which methane had burned away. Our model has far too much fresh air in that place.

It's the same error that the satellite showed us, but now we know at which height it is. That's what a profile is good for. **A column tells you that something's wrong. A profile tells you where.**

(ftm-what-it-sees-code)=
## The code

The kernel is one line. And JAX will tell you what it does to a change in any layer.

:::{dropdown} A column through an averaging kernel
```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

wall = jnp.linspace(0, 1000, 13)                          # hPa, twelve layers, the top first
h = jnp.diff(wall) / 1000                                 # the weight of each layer
mid = (wall[1:] + wall[:-1]) / 2
a = 0.75 + 0.4 * (mid / 1000) ** 0.5                      # a kernel that fades with height
guess = jnp.where(mid < 200, 1300 + 2.5 * mid, 1800.0)    # ppb, what the satellite assumes


def seen(x):
    """y = sum h (x_a + a (x - x_a))   [ppb]."""
    return (h * (guess + a * (x - guess))).sum()


real = jnp.where(mid < 250, 1100 + 3.0 * mid, 1850.0)     # ppb, a lower lid, more gas below
print(f"the column holds {(h * real).sum():.1f} ppb, the satellite says {seen(real):.1f}")
print("what 100 ppb more in one layer do to the reading, over its fair share:")
print((jax.grad(seen)(real) / h).round(2))
```
:::

The air in this column holds 1,756 ppb, and the satellite says 1,763. Nothing is broken. It assumed more gas near the top than there is, and a part of that guess stays in the answer. The last line says how much 100 ppb more in one layer do to the reading: 83 to 114 % of their fair share.

(ftm-what-it-sees-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a box of 400 km stands for a flask | a city, a coast or a cow is next to it | single stations that are far off | leave them out, or give them a larger error |
| the day's mean stands for 13:30 | the stirred layer is deep in the afternoon | a small shift in the column over sources | winds and gas by the hour |
| the satellite's remaining error is random | bright sand, dark forest, snow | a map of the ground in the difference | the corrected data, and [33.5](#ftm-bright-deserts) |
| the year of the winds doesn't matter for a shape | El Niño years | a rain belt in the wrong place | winds of the day of the flight |

If you remember one thing: **before you blame a source, let the model look through the instrument, and then ask which part of the model the instrument was looking at.**

Next: we have a model, and we know how to hold it next to the data. [Chapter 33](#ftm-ch33) turns the question round: which sources fit what we see?

(ftm-what-it-sees-words)=
## Words and symbols

:::{dropdown} Words

- **$y$**: what the satellite reports, the mean mixing ratio of a column, in ppb.
- **$\chi_l$, $\chi_{a,l}$**: the methane in layer $l$, real (or the model's) and assumed.
- **$h_l$**: the share of the column's dry air in layer $l$.
- **$a_l$**: the averaging kernel. It's 1 where the satellite sees a change in full.
- **Observation operator**: the recipe that turns a model into what an instrument would read.
- **Sampling**: which places and times were measured at all.
- **TROPOMI, GOSAT**: two satellites. The first sees much, the second is steadier, so the first was corrected with the second.
:::

The satellite data are the blended TROPOMI+GOSAT product [@balasus2023] and contain modified Copernicus Sentinel data [2019]. Flasks and the plane's samples are from NOAA GML, the plane's from the HIPPO project. The model and the drawing code are in GeoBench, in [`reports/ftm-around-the-planet/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-around-the-planet).
