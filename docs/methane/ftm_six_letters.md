---
title: "2.2 · Six letters and a lid"
subtitle: "Follow the methane · the gas in the wind"
short_title: "2.2 Six letters and a lid"
description: "Old plume models boil the weather down to a letter from A to F. We work it out in two ways for every hour of a year, see them agree half of the time, and ask measured winds which one knows more. Then we find the height where the mixing stops, from balloons and from ERA5."
label: "ftm-six-letters"
date: "2027-01-02"
keywords: ["methane", "stability class", "Pasquill", "Golder", "boundary layer height", "bulk Richardson number", "mixing height"]
---

+++ {"part": "abstract"}

The same leak in the same wind smells of 1 ppm a kilometre away in the best-mixed air, and of 95 ppm in the stillest. What differs is how well the air mixes. Since 1961 people have written that down as a letter, from A (soup) to F (syrup). There are two ways to find the letter: from the Sun and the wind, or from the heat flux. Over 8,639 hours at a plain in Oklahoma they give the same one in 47 % of the hours, and one that's at most a step away in 86 %. Measured winds say that both know something real. The mixing also has a ceiling. In ERA5 it lies within a factor of two of the balloons on 86 % of the afternoons and on 66 % of the mornings. For a plume of 3 km at noon, the ceiling matters in one hour out of four.

+++

(ftm-six-letters-problem)=
## The problem

In [2.1](#ftm-wind-profile) heat bent the wind. But it does something that matters much more for a plume: it decides how fast the gas spreads.

In the ocean you'd ask how deep the mixed layer is, and how strong the mixing in it. On a winter night the surface cools, water sinks, and dye that you pour in goes down a hundred metres within hours. On a calm summer day the Sun warms the top, and the dye stays in a thin sheet. Same dye, same current.

In the air it's upside down, since the stove is at the bottom. Warm ground mixes, cold ground keeps still.

A full answer would be a profile of turbulence. Nobody has that at a well in the desert. So in 1961 Frank Pasquill made a table that needs a wind, the Sun and a look at the clouds [@pasquill1961]. Out comes a letter. Plume models for permits have used these letters for decades, and a lot of leak rates still do.

**Which letter is it, how sure can I be, and how high does the mixing go?**

### Running example: the plain again

Stillwater in Oklahoma, all of 2024 by the hour: wind and clouds from the airport, sunlight from a mast 5 km away, heat flux and mixing height from ERA5 [@hersbach2020]. And the balloons from Norman, twice a day.

(ftm-six-letters-idea)=
## The idea

**ELI5: milk in your tea.** Pour milk into hot tea that you've just stirred, and it's gone at once. Pour it into cold tea that stands still, and you get a white ribbon. You don't need a thermometer to know which of the two you'll get. You look: is it steaming, is somebody stirring? That's the table of letters. And the cup has a rim: once the milk has reached it, it can't spread any further. That's the lid.

:::{prf:algorithm} A letter and a lid
:label: ftm-six-letters-alg

**Input:** wind at 10 m and sunlight, or the heat flux; the roughness $z_0$; and a profile of temperature and wind, if there is one.

1. With the heat flux: work out $1/L$ as in [2.1](#ftm-wind-profile-step-3), and read the letter off Golder's lines ([Step 3](#ftm-six-letters-step-3)).
2. Without it: read the letter off the table of Sun and wind ([Step 2](#ftm-six-letters-step-2)).
3. Go up the profile until $Ri$ passes 0.25. That's the mixing height $h$ ([Step 5](#ftm-six-letters-step-5)).
4. Is the plume taller than about half of $h$ at your distance? Then the lid belongs into your model ([Step 7](#ftm-six-letters-step-7)).
5. Do it all again with the letters next to yours. If the answer changes a lot, say so.
:::

(ftm-six-letters-letters)=
## The letters

(ftm-six-letters-step-1)=
### Step 1: What a letter is worth

Before we look for the letter, let's see what hangs on it. A leak of 1,000 kg/h on the ground, a wind of 3 m/s, and your nose 1.5 m above the ground, right in the middle of the plume:

::::{figure}
:label: fig-ftm-six-letters-smell

:::{anywidget} figures/six_letters.mjs
:css: figures/start.css

{
  "figure": "smell",
  "alt": "Methane above the background against the distance from a leak of 1,000 kilograms an hour, a curve for each letter. At one kilometre it is 1.1 parts per million with A, 16 with D and 95 with F"
}
:::

Six letters, one leak, one wind. The widths are Briggs' curves for open country, as plumax has them, and [chapter 3](#ftm-ch3) explains the formula.
::::

At 1 km the nose smells 1.1 ppm with A and 95 ppm with F. That's a **factor of 89** for the same leak in the same wind. Each step in the alphabet costs a factor of 2.2 to 2.8. (A and F are the ends of the scale, and you'd mostly meet them in less wind. At 3 m/s the table in Step 2 goes from B to E, and between those two it's still a factor of 14.)

Turn that around. You drive past a well with a sensor, read 10 ppm, and want the leak. If you take the letter one step off, your leak is off by more than a factor of two. That's far more than the error of a decent methane sensor.

The second button shows why: at 1 km the plume is 200 m tall with A and 12 m with F. Same gas, spread over a lot more air.

Now the good news. A satellite doesn't smell at 1.5 m. It looks down through everything, and how the gas is spread upwards makes no difference to it. For a picture the letter is only worth the width of the plume and the wind that it feels. So letters matter for cars, towers and noses, and a lot less for pictures.

(ftm-six-letters-step-2)=
### Step 2: The letter from Sun and wind

The table that EPA recommends [@epa2000], with Turner's rule for the night:

| Wind at 10 m | Sun above 925 W/m² | 675 to 925 | 175 to 675 | below 175 | Night, cloudy | Night, clear |
|---|---|---|---|---|---|---|
| below 2 m/s | A | A | B | D | E | F |
| 2 to 3 | A | B | C | D | E | F |
| 3 to 5 | B | B | C | D | D | E |
| 5 to 6 | C | C | D | D | D | D |
| above 6 | C | D | D | D | D | D |

Strong Sun and little wind is A. No Sun, no clouds and no wind is F. And as soon as there's a real wind, it's D, day and night.

::::{figure}
:label: fig-ftm-six-letters-hours

:::{anywidget} figures/six_letters.mjs
:css: figures/start.css

{
  "figure": "hours",
  "alt": "The share of the days with each letter, hour by hour. From sun and wind, noon has D on 49 percent of the days, C on 31, B on 18 and A on 3. At midnight F has 37 percent, E 33 and D 30"
}
:::

How often each letter comes up, hour by hour. The second button uses the heat flux, which is Step 3.
::::

It's a windy plain, so D is the most common letter even at noon: on 49 % of the days. A is rare, on 3 %. If you come from a textbook, where the sunny afternoon is always A, that's a surprise.

(ftm-six-letters-step-3)=
### Step 3: The letter from the heat flux

In 1972 Golder compared the letters with the Obukhov length, and drew lines between them [@golder1972]. Over ground with $z_0 = 0.1$ m the letters change at

$$
L = -10.5,\ -30,\ -104,\ 112,\ 27 \ \text{m}
$$

from A to F. Careful with the order: the heat matters most when $L$ is *short*. So $L = -20$ m is B, and $L = 50$ m is E. D is what's left when $L$ is longer than about 100 m on either side: there's wind, and the heat doesn't matter much. (That's why the code sorts by $1/L$, which is zero without heat.) The lines shift with the roughness, since rough ground stirs more.

So now every hour has two letters. Do they agree?

::::{figure}
:label: fig-ftm-six-letters-table

:::{anywidget} figures/six_letters.mjs
:css: figures/start.css

{
  "figure": "table",
  "alt": "A table of hours with the letter from sun and wind against the letter from the Obukhov length, for a roughness of 0.1 metres. 1,941 hours have D from both. Many hours that are D from sun and wind are C, E or F from the Obukhov length"
}
:::

8,639 hours. On the framed diagonal both ways give the same letter.
::::

**In 47 % of the hours they give the same letter, and in 86 % one that's at most a step away.** So half of the time the two are at odds, over flat land, with a good airport next door.

Look at the row of D. The table of Sun and wind says D for 4,063 hours, and for only half of those the heat flux agrees. The Sun's table calls everything D that isn't extreme. Golder's letters go to the ends more often: A for 473 hours, where the Sun has 43.

The buttons change the roughness, and the agreement goes from 40 to 51 %. We don't know $z_0$ to better than that. (In 2.1 we found 0.18 m from two winds.)

What does it cost? Take the nose from Step 1, and swap one letter for the other, hour by hour. On average the answer changes by a factor of 1.9. In 14 % of the hours it's more than a factor of 3.

(ftm-six-letters-step-4)=
### Step 4: Which one knows more?

Two opinions, and no truth, since nobody can measure a letter. But we can measure something that the letter should know about: how much the wind grows from 1.5 to 10 m. In [2.1](#ftm-wind-profile-step-4) that ratio went from 1.4 over warm ground to 2.7 over cold ground.

So sort the hours by letter, and take the measured ratio. To keep it fair, both letters get ERA5's wind here, and not the one from the airport that goes into the ratio.

::::{figure}
:label: fig-ftm-six-letters-felt

:::{anywidget} figures/six_letters.mjs
:css: figures/start.css

{
  "figure": "felt",
  "alt": "The measured wind at 10 metres over the one at 1.5 metres for each letter. Both ways rise from about 1.4 with A to 2.2 with E. For F it is 3.4 with the letter from sun and wind and 2.6 with the letter from the Obukhov length"
}
:::

The measured ratio of two winds in the hours of each letter, with the range of 8 of 10 redraws of the days.
::::

Both curves climb from A to F. So a letter is more than a habit. It knows something about the air that neither way was told. From A to E the two curves lie on top of each other.

Then comes F. The hours that the old table calls F have a ratio of 3.4, and those of the heat flux only 2.6. Careful, though: the table is pickier. It has 1,629 hours of F, and the heat flux 2,647. So take the 1,629 hours in which ERA5's ground is coldest for its wind. That gives 2.8, still below 3.4.

What does the table know? The clouds. Take the nights when ERA5 has less than 3 m/s. Under a clear sky, which is F, the ratio is 3.4. With clouds, seen by the airport itself, it's 1.8. And ERA5's heat flux is the mean of a cell of 30 km, in a model.

So don't throw out the simple table because it's from 1961. **One fact from the right place can beat a better formula with a worse input.** If you've ever tuned a neural network on reanalysis and lost to a regression on local data, you know the feeling.

(ftm-six-letters-lid)=
## The lid

(ftm-six-letters-step-5)=
### Step 5: Where the mixing stops

By day the air is stirred from below, up to some height, and above it lies warmer air that won't be stirred. That's the **mixing height** $h$, or the height of the boundary layer. To find it in a profile, ask at each height: has the wind enough energy to pull up the heavier air from below? The answer is the **bulk Richardson number**:

$$
Ri(z) = \frac{g \, z \, \big(\theta_v(z) - \theta_v(0)\big)}{\theta_v(0) \; \big|\vect{u}(z) - \vect{u}(0)\big|^2}
$$

On top is what it costs to lift the air, and below what the wind can pay. $\theta_v$ is the virtual potential temperature: the temperature that the air would have if you brought it down to the pressure at sea level, with a bit added for the water vapour in it. When $Ri$ passes about 0.25, the wind can't pay any more [@vogelezang1996].

::::{figure}
:label: fig-ftm-six-letters-balloon

:::{anywidget} figures/six_letters.mjs
:css: figures/start.css

{
  "figure": "balloon",
  "alt": "The potential temperature from a balloon before sunset on 15 July. It is constant up to about 1,200 metres and then rises. The mixing stops at 1,440 metres by the balloon and at 1,556 metres in ERA5"
}
:::

One balloon at a time. A straight line upwards means well mixed, a line that leans to the right means layers.
::::

On 15 July, before sunset, it's a picture from a textbook. The potential temperature hardly changes up to 1,200 m, then it climbs. The lid is at 1,440 m by the balloon and 1,556 m in ERA5.

Press **sunrise**. Now it leans right from the grass upwards. There are layers everywhere and no clear edge. The number still gives you a height, 340 m, but there's nothing to see there. If you've ever had to choose a threshold for a mixed-layer depth from a CTD cast in summer, that's the same trouble.

(ftm-six-letters-step-6)=
### Step 6: Can I use ERA5's height?

Nobody lets a balloon go at your well. So how good is the height from ERA5?

::::{figure}
:label: fig-ftm-six-letters-heights

:::{anywidget} figures/six_letters.mjs
:css: figures/start.css

{
  "figure": "heights",
  "alt": "The mixing height from balloons against ERA5's, a point for each balloon before sunset. Most lie close to the diagonal between 500 and 2,000 metres, and 86 percent lie within a factor of two"
}
:::

310 balloons before sunset and 308 at sunrise, against ERA5 in the hour when the balloon was let go.
::::

| | Before sunset | Sunrise |
|---|---|---|
| middle height, balloons | 1,081 m | 200 m |
| middle height, ERA5 | 1,038 m | 331 m |
| within a factor of two | 86 % | 66 % |
| the critical number at 0.1 or at 0.5 instead of 0.25 | 974 or 1,171 m | 61 or 361 m |

Before sunset it's a good height. At sunrise ERA5 is mostly too high, and a third of the mornings are off by more than a factor of two. But look at the last row. Go from 0.1 to 0.5, and the afternoon moves by 20 %, and the morning by a **factor of six**. So on a typical morning there's no "true" height to be wrong about. The definition makes the height.

Two warnings. ERA5 reads balloons like these when it's made, so this is a friendly test. And satellites pass around noon. We have no balloons at that time.

(ftm-six-letters-step-7)=
### Step 7: When does the lid matter?

Gas that reaches the lid turns back. From then on the plume can only get wider, and a model without a lid thins the gas out too much. The old rule is that you notice it where the plume's height $\sigma_z$ is 0.47 times $h$, because there the gas at the height of the lid is already a tenth as thick as at the ground.

For each hour from 10 to 14 we have a letter and a height from ERA5. So how far does the plume get?

::::{figure}
:label: fig-ftm-six-letters-lid

:::{anywidget} figures/six_letters.mjs
:css: figures/start.css

{
  "figure": "lid",
  "alt": "The share of the hours around noon in which the plume has reached the lid, against the distance from the leak. It is about 4 percent at one kilometre, 27 percent at three and 66 percent at ten"
}
:::

All hours from 10 to 14 by the Sun in 2024, with the letter from the Obukhov length.
::::

In the middle hour it takes 5.6 km. At 1 km the lid matters in 4 % of the hours, and at 3 km in 27 %. So for most of the plumes that we've seen in this series, a kilometre or two long, you can leave the lid out. For a tower or a car 5 km away you can't: there it matters in nearly half of the hours.

And again: a picture from above doesn't care how the gas is spread upwards. For pictures the lid is only worth the wind that the gas feels.

(ftm-six-letters-code)=
## The code

`golder_stability_class` in plumax turns $1/L$ into a letter, and `pbl_height_bulk_richardson` finds the lid in a `MetField`. The afternoon here is a toy: well mixed up to 900 m, and warmer above.

:::{dropdown} Two letters and a lid
```python
import jax.numpy as jnp
from plumax.gauss_plume import STABILITY_CLASSES, golder_class_boundaries, golder_stability_class
from plumax.les_fvm.grid import make_grid
from plumax.met import MetField, MoninObukhov, pbl_height_bulk_richardson

Z0 = 0.1                                                         # m
grid = make_grid((0.0, 400.0, 4), (0.0, 400.0, 4), (0.0, 3000.0, 150))
z = grid.z                                                       # m, the first level is at 10 m
column = lambda v: jnp.broadcast_to(v[None, :, None, None], (1, 150, 4, 4))


def weather(wind, theta):
    """A MetField with a wind at 10 m and a profile of potential temperature."""
    speed = wind * (1 + 0.15 * jnp.log(z / z[0]))
    pressure = 1e5 * jnp.exp(-z / 8500)
    return MetField(
        plume_grid=grid, times=jnp.zeros(1), u=column(speed), v=column(0 * z), w=column(0 * z),
        temperature=column(theta * (pressure / 1e5) ** 0.286), pressure=column(pressure),
        pbl_height=jnp.full((1, 4, 4), 1000.0),
    )


def by_the_sun(wind, sun):
    """The letter by day from the wind at 10 m [m/s] and the sunlight [W/m2]."""
    row = sum(wind >= w for w in (2, 3, 5, 6))
    return ["AABD", "ABCD", "BBCD", "CCDD", "CDDD"][row][sum(sun < s for s in (925, 675, 175))]


print("L at Golder's lines:", [f"{1 / b:.0f} m" for b in golder_class_boundaries(Z0)])
theta = 300.0 + 0.006 * jnp.maximum(z - 900.0, 0.0)              # K, mixed up to 900 m
for wind in (2.0, 4.0, 7.0):
    field = weather(wind, theta)
    layer = MoninObukhov()(field, z0=Z0, sensible_heat_flux=200.0)
    inverse = layer.inverse_obukhov_length[0, 0, 0]
    letter = STABILITY_CLASSES[int(golder_stability_class(inverse, Z0))]
    lid = pbl_height_bulk_richardson(field)[0, 0, 0]
    print(f"wind {wind:.0f} m/s, sun 800 W/m2: L {1 / inverse:5.0f} m, letter {letter},"
          f" by the Sun {by_the_sun(wind, 800.0)}, lid at {lid:.0f} m")
```
:::

(ftm-six-letters-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| six kinds of air are enough | always, a little | jumps at the borders between letters | use $L$ itself, as in [chapter 4](#ftm-ch4) and later |
| the letter of an airport holds at the leak | hills, water, 50 km in between | two sources that disagree | show the answer for the letter above and below |
| the widths belong to open country | a town, a plant with tanks | plumes that are wider than they should be | Briggs' curves for towns |
| there's a lid with a sharp edge | sunrise, clear nights | a height that jumps with the critical number | say "below 400 m" and no more |
| the air was mixed from below today | the hour before sunset | ERA5 or the balloon already has the night, and yesterday's gas is still up there | take the height of the early afternoon |

If you remember one thing: **a letter is a guess with a width. Two honest ways agree half of the time, and one step costs more than a factor of two at your nose. So always run the neighbours too.**

Next: where do we get a wind that nobody measured, and how wrong is it? That's [2.3](#ftm-which-wind).

(ftm-six-letters-words)=
## Words and symbols

:::{dropdown} Words

- **Stability class**: a letter from A (strong mixing) over D (wind only) to F (still and layered). Also Pasquill class.
- **$L$**: the Obukhov length from [2.1](#ftm-wind-profile-step-3), in m.
- **$z_0$**: the roughness length, in m.
- **$\theta_v$**: the virtual potential temperature, in K.
- **$Ri$**: the bulk Richardson number, no unit. What it costs to lift the air over what the wind can pay.
- **$h$**: the mixing height, or boundary-layer height, in m.
- **$\sigma_z$**: how tall a plume is, one standard deviation, in m.
- **ppm**: parts per million. Clean air has about 1.9 ppm of methane, and our numbers come on top.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-near-ground/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-near-ground). The airport is from NOAA's Global Hourly archive, the sunlight from the US Climate Reference Network, the balloons from NOAA's IGRA, and ERA5 is by the Copernicus Climate Change Service, read from NCAR's open copy.
