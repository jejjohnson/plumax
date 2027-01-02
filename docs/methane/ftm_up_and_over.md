---
title: "32.2 · Up and over: mixing, storms and the stratosphere"
subtitle: "Follow the methane · the whole globe"
short_title: "32.2 Up and over"
description: "How gas gets up, over the equator and into the stratosphere in a small global model. With storms, 43 percent of a puff from Texas in July is above 6 km after five days, and 1 percent without them. Measured near the ground, the two halves of the globe mix in 1.4 years, with or without storms. But the model's stratosphere holds air that is more than three times too young."
label: "ftm-up-and-over"
date: "2027-01-02"
keywords: ["methane", "convection", "boundary layer mixing", "stratosphere", "age of air", "sulphur hexafluoride"]
---

+++ {"part": "abstract"}

The winds in a weather file don't show thunderstorms, and they don't show the stirring of a sunny day. Both lift gas. We add them to our model of the globe and let out a puff in Texas in July. With storms, 43 % of it is above 6 km after five days. Without them it's 1 %. Then we check the model on two clocks. Measured near the ground, the gas of the power grid needs 1.4 years from north to south, much like in the two boxes of chapter 31, and the storms hardly change that. The air of the stratosphere is the other clock, and there we fail: ours is more than three times too young. We'll meet that error again when a satellite looks at our model.

+++

(ftm-up-and-over-problem)=
## The problem

In [32.1](#ftm-globe) we let out a million tonnes of methane in Texas and followed it around the globe. One question stayed open: what takes the gas up? It comes out at the ground, and the winds there are slow. The jet that carried it over the Atlantic in a week blows at 10 km.

The wind in our files does go up and down. But it's the mean over a box of 400 by 500 km, and over a day, and that's millimetres to a centimetre a second. A thunderstorm lifts air at 10 metres a second, in a tower that is a few kilometres wide. Our boxes can't see it. They can't see the swirls that stir the lowest kilometre every sunny day either.

It's the same in the ocean. The mean current of a one-degree box hardly goes down anywhere. The sinking happens in narrow plumes in the Labrador Sea, and in the stirring of the mixed layer, and a coarse model has to be told about both.

**How does gas get from the ground to the jet, over the equator, and into the stratosphere?**

### Running example: the same year, and two clocks

We keep the model and the winds of 2019. To check it we use two things that nature marked for us. The first is sulphur hexafluoride, the gas of the power grid that also timed the two boxes of [31.2](#ftm-two-boxes-step-2). The second is the age of the air: balloons and planes brought down air from up to 33 km, and the gases in it say how long ago it left the ground [@garny2024age].

(ftm-up-and-over-idea)=
## The idea

**ELI5: a tall building.** Gas comes in on the ground floor. There's a crowd in the lobby that pushes it around, so it's soon everywhere on the lowest floors. That's the mixing. In some corners there's a lift that goes to the tenth floor in an hour. Those are the storms. And at the very top there's an attic with a tiny hatch in the ceiling of the middle of the building. What goes through the hatch wanders around up there for years, and comes down the stairs at the two ends. That's the stratosphere.

```text
 30 km ┌──────────────────────────┐
       │  ◄─── slow, years ───►   │
 16 km ├────────┐ ▲▲ ┌────────────┤
       │ ↓ 8 km │ ║║ │  ↓ sinks   │
  jet ═══►      │ ║║ │      ═══►  │
       │        │storm│           │
  1 km ├~~ stirred by the Sun ~~~~┤
       └──────────────────────────┘
        pole    equator        pole
```

:::{prf:algorithm} What the wind in the files can't do
:label: ftm-up-and-over-alg

**Input:** the gas in a column, and from the weather files of each day the air that storms lift through each height and the depth of the stirred layer.

1. Start at the ground. Let the tower take in the air that joins it at each height, and mix that into what it carries.
2. Where the tower loses air, put its gas into that layer. Let the air around it sink by as much as the tower lifts ([Step 2](#ftm-up-and-over-step-2)).
3. Mix neighbours below the top of the stirred layer ([Step 1](#ftm-up-and-over-step-1)).
4. Check how long the air needs to cross the equator ([Step 3](#ftm-up-and-over-step-3)) and to reach the stratosphere ([Step 4](#ftm-up-and-over-step-4)).
:::

(ftm-up-and-over-up)=
## Up

(ftm-up-and-over-step-1)=
### Step 1: The lobby

On a sunny day the ground heats the air, and it boils like water in a pan. By the afternoon the lowest one or two kilometres are one well-mixed layer. We met it in [chapter 2](#ftm-six-letters), where it decided how wide a plume gets. Here we only need its depth, which the files give for every hour.

We treat the stirring as an exchange between neighbours. Each second a mass of air $b$ goes up through a ceiling, and the same mass comes down:

$$
m_l \frac{\mathrm{d}\chi_l}{\mathrm{d}t} = b_l (\chi_{l+1} - \chi_l) - b_{l-1} (\chi_l - \chi_{l-1}) .
$$

Here $m_l$ is the air in layer $l$ and $\chi_l$ its mixing ratio. The stirring is so fast that a step forward in time would overshoot. So we ask the question the other way round: which gas at the *end* of the step fits this exchange? That gives a small system with three numbers in each row, and it can't blow up however long the step is.

(ftm-up-and-over-step-2)=
### Step 2: The lift

Storms are different. They don't hand gas from one layer to the next. They take it past eight layers and drop it at the top. The files give us $M_l$, the air that goes up in towers through each height. Where $M$ grows with height, air joins the tower and brings its gas. Where it shrinks, the tower lets go. And because the weight of each layer can't change, the same mass of air sinks slowly everywhere around the tower.

::::{figure}
:label: fig-ftm-up-and-over-towers

:::{anywidget} figures/up_and_over.mjs
:css: figures/start.css

{
  "figure": "towers",
  "alt": "A map of the air that storms lift through 5 km in July 2019. The strongest are over the Asian monsoon, the western Pacific, central Africa, Central America and the east of the United States"
}
:::

Press January to see the belt of storms move south with the Sun.
::::

Over the year, storms lift 121 kg of air through 5 km each day, above every square metre. The whole column weighs about 10,000 kg. So it takes some 80 days to lift all of the air once. But look at the map: there's very little over half of the globe, and in the strongest box in July it's 1,250 kg a day. There the lift carries the weight of the whole column in eight days.

So what do the stirring and the storms do for our puff? We let it out four times. Once with everything on, then without the storms, then without the stirring, and at last with nothing but the winds.

::::{figure}
:label: fig-ftm-up-and-over-climb

:::{anywidget} figures/up_and_over.mjs
:css: figures/start.css

{
  "figure": "climb",
  "alt": "The share of a Texan puff in July that is above 6 km. With storms 43 percent is there after five days. Without storms it's 1 percent, and 22 percent after thirty days"
}
:::

Four cases: two places, two seasons.
::::

| Above 6 km after five days | everything | no storms | no stirring | winds only |
|---|---|---|---|---|
| Texas, January | 3 % | 2 % | 1 % | 0 % |
| Texas, July | 43 % | 1 % | 36 % | 0 % |
| Congo, January | 61 % | 4 % | 11 % | 0 % |
| Congo, July | 23 % | 1 % | 9 % | 0 % |

In July 43 % of the Texan gas is above 6 km after five days. Without storms it's 1 %. In January there are hardly any storms over Texas, and the gas stays low either way. Over the Congo it's the other way round, because in January the belt of storms is right above it.

Now look at the column without stirring. Over the Congo in January only 11 % gets up instead of 61. The storms are all there, but they can only lift what reaches them. So the lift needs the crowd in the lobby, too.

But look at the far end of the curves. After a month, the Congolese puff of January has 43 % of its gas above 6 km with storms and 52 % without. In three of the four cases it hardly matters any more, or it even turns round. The winds got there too, only later. Texas in July is the one that remembers: 37 % with storms and 22 % without. **Storms decide how high the gas is this week. After a month they matter much less.**

Here's the whole column.

::::{figure}
:label: fig-ftm-up-and-over-column

:::{anywidget} figures/up_and_over.mjs
:css: figures/start.css

{
  "figure": "column",
  "alt": "The gas of a Texan puff by height in July, on day 3. It has two heaps: one below 2 km and one between 6 and 12 km, with less in between"
}
:::

Press play, then switch the storms off.
::::

From day 3 to day 5 the Texan gas has two heaps, near the ground and high up, and less in between. Later the winds fill the gap. That's the mark of a lift: it doesn't stop on the way. It's also why a flask on the ground can miss a good part of the gas that came out right next to it. We'll need that in [32.5](#ftm-what-it-sees).

(ftm-up-and-over-over)=
## Over

(ftm-up-and-over-step-3)=
### Step 3: Across the equator

Methane is a bad clock for this, since it comes out on both sides of the equator. Sulphur hexafluoride is a good one. We let out 9,000 tonnes a year at the places where people make it, 97 % in the north, and nothing ever takes it away. After three years of the same winds the pattern hardly changes any more, and only the level goes up. How much higher is the north?

::::{figure}
:label: fig-ftm-up-and-over-crossing

:::{anywidget} figures/up_and_over.mjs
:css: figures/start.css

{
  "figure": "crossing",
  "alt": "Sulphur hexafluoride near the ground by latitude. It's flat in the south, climbs between 15 degrees south and 40 degrees north, and is highest at 40 degrees north. The five stations show the same step, but the one in Alaska is lower than the model"
}
:::

Two stations are on Hawaii, one on the beach and one on the mountain.
::::

Near the ground, the north has 0.44 ppt more than the south. Turn that into a time, the way the two boxes of [31.2](#ftm-two-boxes-step-2) do. If $s$ is the share of the source in the north and $g$ the yearly growth, then

$$
\tau = \frac{\chi_N - \chi_S}{(2 s - 1) \, g} = 1.36 \text{ years.}
$$

Chapter 31 got 1.29 years from the flasks. There we had to fit that number. Here it came out of a wind file.

And the storms? Without them it's 1.45 years, so they hardly matter for this. But take the stirring away, and the same formula says 3.7 years. Does the gas cross more slowly then? No. It piles up in the lowest layer next to its sources, and the ground is all that our formula sees. Put the mean of the whole air into it, and you get about 0.8 years in all three cases. **A clock at the ground also times how the gas gets off the ground.** That holds for the two boxes of chapter 31 as well.

One thing doesn't fit. Between Alaska and the South Pole the flasks differ by 0.43 ppt, and the model says 0.61. Too much of our gas stays near the ground in the high north. Part of it may be our map of the sources, which is from 2008, before most of the production moved to China. We can't tell which part.

(ftm-up-and-over-step-4)=
### Step 4: Into the attic

Now the slow part. Above the weather there are no storms. Air gets in over the equator, drifts up and toward the poles for years, and sinks there. How long has it been up there?

We ask the model with a clock. Every box of air gets older by a year each year, and at the ground we set it back to zero all the time. Do that for twelve years, and each box holds the mean time since its air left the ground.

::::{figure}
:label: fig-ftm-up-and-over-ages

:::{anywidget} figures/up_and_over.mjs
:css: figures/start.css

{
  "figure": "ages",
  "alt": "The age of the air in the model by latitude and height. Below 10 km it's some weeks to months. Above, it grows to one year at 20 km and nearly two at 35, and up to about 22 km it's younger over the equator than at the poles at the same height"
}
:::

Point anywhere.
::::

Up to about 25 km the picture has the right shape. At each height the air is youngest over the equator, where it comes in, and older on both sides. Above that it turns round, and the youngest air is at the North Pole, which is a first bad sign. Now the numbers. Balloons and planes measured gases up there whose history at the ground we know, and that gives an age as well.

::::{figure}
:label: fig-ftm-up-and-over-balloons

:::{anywidget} figures/up_and_over.mjs
:css: figures/start.css

{
  "figure": "balloons",
  "alt": "The age of the air at 20 km by latitude. Planes and balloons find 1.5 years at the equator and nearly 5 in the Arctic. Our model has about 1 year everywhere"
}
:::

Three heights, and the same verdict each time.
::::

That's bad. At 20 km north of 50° N the planes find air that's 4.5 years old, and ours is 1.0. Over all 200 samples our model has the pattern (the correlation is 0.83), but it has only 28 % of the age. Our stratosphere is flushed more than three times too fast.

Why? I see three suspects, and haven't tested them. Our layers up there are 1 to 2.5 km thick up to 28 km, and much thicker above, so the slow rise of some hundred metres a week gets smeared. Our boxes are 400 km wide and smear as well. And we use the mean wind of a day, which doesn't know that the same air goes up and comes back down.

Does it matter? Less for what's near the ground, where the time over the equator came out about right. But methane is burned up there, and a satellite looks right through it. In [32.5](#ftm-what-it-sees) this same error will show up as methane over the Arctic that isn't there. So remember this figure.

(ftm-up-and-over-code)=
## The code

One column, with the stirring and the tower next to each other. The global model has the same two functions, with the numbers of each day.

:::{dropdown} A kilogram of gas in a column, for two days
```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

G, HOUR = 9.81, 3600.0
wall = jnp.linspace(1000, 100, 19) * 100                  # Pa, 18 layers of 50 hPa
mass = -jnp.diff(wall) / G                                # kg/m2 in each layer
height = -7.5 * jnp.log((wall[1:] + wall[:-1]) / 2e5)     # km, roughly


def stir(x, rate):
    """Mix neighbours at the end of the step: (m + dt L) x' = m x. `rate` is the air
    that goes to and fro through each ceiling   [kg/m2/s]."""
    lap = jnp.zeros((18, 18))
    k = jnp.arange(17)
    lap = lap.at[k, k].add(rate).at[k + 1, k + 1].add(rate)
    lap = lap.at[k, k + 1].add(-rate).at[k + 1, k].add(-rate)
    return jnp.linalg.solve(jnp.diag(mass) + HOUR * lap, mass * x)


def storm(x, up):
    """Air from below rises in a tower, `up` through each ceiling [kg/m2/s]. It takes in
    what joins on the way, comes out where the tower ends, and the rest sinks."""
    flux = jnp.concatenate([jnp.zeros(1), up, jnp.zeros(1)])

    def level(tower, at):
        below, above, here = at
        joins = jnp.maximum(above - below, 0)
        tower = (below * tower + joins * here) / jnp.maximum(below + joins, 1e-30)
        return tower, tower

    _, tower = jax.lax.scan(level, 0.0, (flux[:-1], flux[1:], x))
    net = jnp.concatenate([jnp.zeros(1), up * (tower[:-1] - x[1:]), jnp.zeros(1)])
    return x + HOUR * (net[:-1] - net[1:]) / mass


low = jnp.where(height[:-1] < 1.5, 1.0, 0.0)              # strong mixing below 1.5 km
tower = jnp.where(height[:-1] < 12, 0.01, 0.0)            # a tower up to 12 km
tower = tower * jnp.minimum(1, height[:-1] / 0.8)
start = jnp.zeros(18).at[0].set(1 / mass[0])              # 1 kg in the lowest layer
for name, mix, rise in (("mixing", low, 0 * tower), ("storms", 0 * low, tower),
                        ("both", low, tower)):
    x = start
    for hour in range(48):
        x = storm(stir(x, mix), rise)
    gas = x * mass
    print(f"{name:7s} after two days: below 2 km {gas[height < 2].sum():.0%}, "
          f"above 6 km {gas[height > 6].sum():.0%}, in all {gas.sum():.6f} kg")
```
:::

After two days the stirring alone has left everything below 2 km. The tower alone has put half of it above 6. And nothing is lost in either.

(ftm-up-and-over-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| a mean tower for each day | storms come in the afternoon, when the sources may be at work too | too much or too little is lifted from a source that has hours | winds and storms every three hours |
| the same stirring everywhere below the top | the night, when the ground goes quiet | too little gas near the ground before dawn | a mixing scheme that knows the hour |
| the towers of the reanalysis | always somewhat: no one measures them | sources that look too small where towers are too strong | two reanalyses, and see what moves |
| 29 layers, thick ones on top | you care about the stratosphere itself | air that's three times too young above 16 km | all 72 layers |

If you remember one thing: **storms decide how high the gas is this week, the large winds where it is next year, and the stratosphere is where a small model goes wrong first.**

Next: our gas still lives forever. Time to burn it. That's [32.3](#ftm-burn).

(ftm-up-and-over-words)=
## Words and symbols

:::{dropdown} Words

- **$m_l$, $\chi_l$**: the air in layer $l$, and the mixing ratio of the gas in it.
- **$b_l$**: the air that is swapped through the ceiling of layer $l$ by stirring, in kg/s.
- **$M_l$**: the air that storms lift through the ceiling of layer $l$, in kg/s.
- **Convection**: what we call storms here, all rising towers from small clouds to thunderstorms.
- **Stirred layer**: the boundary layer, the lowest kilometre or two that the Sun and the wind keep mixed.
- **Stratosphere**: the quiet air above the weather, from about 16 km at the equator and 8 km at the poles.
- **Age of the air**: the mean time since a parcel of air was last near the ground.
- **SF₆**: sulphur hexafluoride, a gas that only people make and that lasts for about a thousand years.
:::

The model and the drawing code are in GeoBench, in [`reports/ftm-around-the-planet/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-around-the-planet). Winds, storms and stirring are from MERRA-2 [@gelaro2017], on the grid of the [GEOS-Chem project](https://geos-chem.org). Sulphur hexafluoride is from NOAA GML's flasks. The age of the air is the collection of Garny and others, CC BY 4.0 [@garny2024age].
