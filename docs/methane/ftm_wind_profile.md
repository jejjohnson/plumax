---
title: "2.1 · The wind with height"
subtitle: "Follow the methane · the gas in the wind"
short_title: "2.1 The wind with height"
description: "The wind is slow at the grass and faster above, and heat from the ground bends the curve. We take a year of wind at a plain in Oklahoma, fit the logarithmic law with one number, add the heat with Monin and Obukhov, and see where the law stops: at about 100 m, and sooner on a still night."
label: "ftm-wind-profile"
date: "2027-01-02"
keywords: ["methane", "wind profile", "friction velocity", "Obukhov length", "Monin-Obukhov", "low-level jet", "roughness"]
---

+++ {"part": "abstract"}

Every leak rate in this series has a wind in it, and nobody measures the wind inside the plume. We have a wind at 10 m, from an airport or from a weather model, and need it at 2 m or at 60. Near the ground there's a law for that. It has the roughness of the ground in it, and the heat that the ground gives to the air. We test it on a year of wind from a plain in Oklahoma. At 10 m the wind is 1.7 times that at 1.5 m by day and 2.3 times at night, and the law gets both right within 0.3, with one number fitted. At a second mast, 2 km further, it's off in strong sun and, much more, at night. At 100 m it agrees with ERA5 as long as the ground is warm. In the coldest quarter of the hours it says 4.4 times the wind at 10 m, and ERA5 has 2.2.

+++

(ftm-wind-profile-problem)=
## The problem

A satellite sees a plume, and you want the leak in kg/h. At some point you multiply by a wind speed. [19.4](#ftm-effective-wind) showed that a plume has a wind of its own, and that the wind at 10 m only stands in for it. But how do you get from one height to another?

If you've worked with currents near the sea floor, you know this one. The water sticks to the bottom, and the current grows with the distance from it, quickly at first and then more and more slowly. Plot the speed against the logarithm of the height, and you get a straight line. Its slope tells you how hard the water rubs the sand. Oceanographers fit that line to get the stress at the bottom, and then work out whether the sand moves.

The air does the same over grass. With one complication, and it's a big one: on a sunny day the ground is a stove, and on a clear night it's a fridge.

**If I know the wind at 10 m, what is it at the height of my plume?**

### Running example: a plain near Stillwater, Oklahoma

Flat land, fields and grass, all of 2024, by the hour:

- the **airport** of Stillwater, wind at 10 m;
- two **masts** of the US Climate Reference Network [@diamond2013], wind at 1.5 m, five and three and a half kilometres from the airport;
- **ERA5** [@hersbach2020], the wind at 10 and at 100 m and the heat from the ground;
- **balloons** from Norman, 110 km to the south, twice a day, for the wind above.

(ftm-wind-profile-idea)=
## The idea

**ELI5: a deck of cards.** Put a deck of cards on the table and push the top card. The lowest card stays, the one above it moves a little, the next a bit more. Each card drags its neighbour. That's the wind over grass: every layer is held back by the one below. Now put the table on a stove, so that the cards jump and change places all the time. They share their speed, and the whole deck moves almost as one. And in a freezer they get stiff and flat, and slide over each other easily. The top races away, and the bottom hardly moves.

:::{prf:algorithm} A wind at another height
:label: ftm-wind-profile-alg

**Input:** the wind $U_{10}$ at 10 m, the roughness $z_0$ of the ground, the heat $H$ that the ground gives to the air, and a height $z$.

1. Find the friction velocity $u_*$ and the Obukhov length $L$ that fit $U_{10}$ and $H$ together ([Step 3](#ftm-wind-profile-step-3)).
2. Is $z$ below about 100 m, and on a cold night below $L$? If not, stop and look for a better source ([Step 5](#ftm-wind-profile-step-5)).
3. Work out $U(z)$ with the law ([Step 3](#ftm-wind-profile-step-3)).
4. For a plume that's spread over many heights, take the mean of $U(z)$, weighted by the gas ([Step 6](#ftm-wind-profile-step-6)).
:::

(ftm-wind-profile-law)=
## The law

(ftm-wind-profile-step-1)=
### Step 1: Look at a day

::::{figure}
:label: fig-ftm-wind-profile-day

:::{anywidget} figures/wind_profile.mjs
:css: figures/start.css

{
  "figure": "day",
  "alt": "The mean wind by the hour at three heights. At 1.5 metres it goes from 1.5 metres per second at night to 3.2 in the afternoon, at 10 metres from 3.3 to 5.4. At 100 metres it goes the other way, from 6.9 at night to 5.5 by day"
}
:::

The mean wind of 2024 at each hour, and the heat that the ground gives to the air.
::::

Near the ground the day is windy and the night is calm. Everybody knows that from a camping trip.

But look at 100 m. There it's the **other way round**: 5.5 m/s by day and nearly 7 at night. So the night doesn't take the wind away. It cuts the ground off from it. By day the three curves come close together, and at night they drift apart. (A warning: the 100 m are from ERA5, whose own wind at 10 m is too slow here at noon, 4.0 m/s against 5.2 at the airport. So by day the real gap between 10 and 100 m is probably larger than it looks.)

The second button shows why. At noon the ground gives the air 160 W/m² on average, and at night it takes 30 back.

(ftm-wind-profile-step-2)=
### Step 2: Rubbing alone gives a straight line

Forget the heat for a moment. On a windy, cloudy day it doesn't matter much. Then the law is

$$
U(z) = \frac{u_*}{\kappa} \ln \frac{z}{z_0}
$$

$u_*$ is the **friction velocity**. It says how hard the wind rubs the ground, and it has the unit of a speed: the stress is $\rho u_*^2$, with the density $\rho$ of the air. $\kappa = 0.4$ is a constant that people have measured many times. And $z_0$ is the **roughness length**, the height at which the line reaches zero. It's much smaller than the things that stand around: a few centimetres for grass, half a metre and more for a town.

So how rough is our plain? Divide the winds at two heights, and $u_*$ drops out:

$$
\frac{U(10)}{U(1.5)} = \frac{\ln(10 / z_0)}{\ln(1.5 / z_0)}
$$

In 2024 there were 474 hours with enough wind and hardly any heat. In those the ratio was 1.88, and that gives $z_0 = 0.18$ m. That's rough for grass. It fits a plain with trees, hedges and a town on it. But it's also where everything ends up that we got wrong, such as the five kilometres between the airport and the mast.

(ftm-wind-profile-step-3)=
### Step 3: Heat bends the line

Warm air at the ground rises and mixes. Cold air at the ground stays where it is and keeps the layers apart. Monin and Obukhov asked at which height the heat matters as much as the rubbing. That height is the **Obukhov length**:

$$
L = - \frac{\rho c_p T \, u_*^3}{\kappa g H}
$$

$H$ is the heat from the ground in W/m², $T$ the temperature in K, $c_p$ the heat that a kilogram of air takes up per degree, and $g$ gravity. $L$ is negative when the ground is warm and positive when it's cold. Far below $|L|$ you don't notice the heat. Above it, heat is in charge.

The law gets a correction $\psi$ that depends only on $z / L$:

$$
U(z) = \frac{u_*}{\kappa} \left( \ln \frac{z}{z_0} - \psi\!\left(\frac{z}{L}\right) + \psi\!\left(\frac{z_0}{L}\right) \right)
$$

What's $\psi$? People put up masts on flat fields, measured, and drew a curve through the points [@businger1971; @dyer1974]. On the cold side it's a straight line, $\psi = -5 z / L$.

There's a small knot in it: $L$ needs $u_*$, and $u_*$ needs $L$. So you start with no heat, work out both in turn, and after some rounds they stop changing.

::::{figure}
:label: fig-ftm-wind-profile-law

:::{anywidget} figures/wind_profile.mjs
:css: figures/start.css

{
  "figure": "law",
  "alt": "The wind against height from 1 to 100 metres with a wind of 3 metres per second at 10 metres. With 150 watts per square metre from the ground the wind at 46 metres is 3.6 metres per second, and without heat it is 4.0"
}
:::

Set the wind at 10 m, the heat and the ground. The height has a logarithmic axis, so without heat the line is straight.
::::

Pull the heat to −15 W/m², so a clear night. The line bends to the right: at 46 m it's now 5.4 m/s, where the sunny side had 3.6. Same 3 m/s at 10 m. Pull it further and the curve ends, because we stop it at $z = L$. Above that, the layers hardly touch each other any more, and the law has no business there.

Now set the wind to 10 m/s and play with the heat. Almost nothing happens. $L$ grows with the **third** power of $u_*$, so wind beats heat quickly.

(ftm-wind-profile-check)=
## Does it hold?

(ftm-wind-profile-step-4)=
### Step 4: Ask the masts

The law has one number that we fitted, $z_0$, on hours without heat. Does it get the other hours right? We sort all 8,659 hours by $1/L$, which we work out from ERA5's wind and heat. Then we compare the measured ratio of the winds with the one that the law gives:

::::{figure}
:label: fig-ftm-wind-profile-check

:::{anywidget} figures/wind_profile.mjs
:css: figures/start.css

{
  "figure": "check",
  "alt": "The wind at 10 metres over the wind at 1.5 metres in twelve groups of hours, from the warmest to the coldest ground. The measured ratio rises from 1.38 to 2.71, and the law from 1.60 to 2.51"
}
:::

Twelve groups of hours, from the warmest ground to the coldest. The band holds 8 of 10 redraws of the days.
::::

For mast 1 the law has the right shape. The ratio goes from 1.4 in the sun to 2.7 in the coldest quarter of the hours, and the law says 1.6 to 2.5. It's a bit too tame on both sides. That's not bad for one fitted number, and for an $L$ that comes from a weather model with cells of 30 km.

Now press **mast 2**. It stands 2 km from the first one. We give it its own roughness, 0.51 m, and around "no heat" it fits. In strong sun the law says 2.3, and we measure 1.7. In the coldest hours it's much worse: the airport has 6.7 times the wind of the mast, and the law says 3.8. Why? We don't know this site well enough to say. Cold air that collects in a hollow would look like this, and so would trees around the mast. The law assumes a flat field that's the same in every direction, and no single roughness can turn another place into one.

**Two masts, 2 km apart, same law, same weather. One fits roughly and the other doesn't.** Remember that when somebody hands you "the" wind of a site.

(ftm-wind-profile-step-5)=
### Step 5: Where the law stops

Press **up to 100 m**. We have no mast that tall, so here it's the law against ERA5. As long as the ground is warm they agree within 4 %: about 1.3 to 1.5 times the wind at 10 m. ERA5 uses such a law itself near the ground, so that's less of a test than it looks.

On cold nights the law runs away, to 4.4 times. ERA5 says 2.2. Who's right? By its own rule the law has no say there: in those hours $L$ is about 24 m, and 100 m is four times that. For the real wind up there we need the balloons:

::::{figure}
:label: fig-ftm-wind-profile-balloons

:::{anywidget} figures/wind_profile.mjs
:css: figures/start.css

{
  "figure": "balloons",
  "alt": "The wind against height up to 1,500 metres from balloons, before sunset and at sunrise. Before sunset the middle wind grows slowly from 3.6 to 6.3 metres per second at 300 metres. At sunrise it grows from 2.1 to 11 at 300 metres and then falls"
}
:::

Balloons from Norman, let go at about 5:15 and 17:00 by the Sun. First the middle wind of the year, then single days.
::::

Before sunset the air is well mixed, and from 10 to 300 m the wind doesn't even double. At sunrise there's a **stream at 300 to 500 m**, 11 m/s in the middle, over 2 m/s at the ground. On 93 % of the mornings the wind at 300 m was more than twice that at 10 m, and before sunset on 42 % of the days.

The Great Plains are famous for it. After sunset the air above loses its brake, which was the mixing with the slow air near the ground. So it speeds up, and turns with the Earth's rotation. Oceanographers know that one too: switch off the wind, and a current goes round in inertial circles. That's half of the usual explanation. The other half is the slope of the plains, which warms by day and cools by night. We haven't tested either one here.

The dashed line is the law at sunrise, drawn up to 100 m. Its middle value is 0.7 to 1.2 m/s below the balloons: 5.5 against 6.7 at 100 m. That's all mornings together, the windy ones too. Before sunset, which we didn't draw, it's too high: 7.2 m/s against 5.1. Our guess is that ERA5's ground is already cooling in that hour, while the air above is still well mixed from the afternoon. So at 100 m the law is good to a metre or two per second. And it knows nothing about the stream: above 100 m nothing tells it to stop growing.

(ftm-wind-profile-plume)=
## The wind of a plume

(ftm-wind-profile-step-6)=
### Step 6: What does the plume feel?

Gas leaks at the ground and climbs while it drifts. A plume has no single height. So take the mean of the wind over all heights, weighted by where the gas is. We let the gas thin out like half a bell curve upwards, with a height $\sigma_z$:

$$
U_\text{plume} = \frac{\int U(z) \, e^{-z^2 / 2 \sigma_z^2} \, \mathrm{d}z}{\int e^{-z^2 / 2 \sigma_z^2} \, \mathrm{d}z}
$$

::::{figure}
:label: fig-ftm-wind-profile-plume

:::{anywidget} figures/wind_profile.mjs
:css: figures/start.css

{
  "figure": "plume",
  "alt": "The wind that a plume feels over the wind at 10 metres, against the height of the plume. It is 0.5 to 0.6 for a plume of 2 metres, about 1 at 15 to 20 metres, and 1.2 to 1.4 at 100 metres. The curve for the clear night ends at 30 metres"
}
:::

With 3 m/s at 10 m over shrubs ($z_0$ = 0.1 m), for three kinds of air.
::::

Close to the leak the plume is 2 m tall, and it feels half to 60 % of the wind at 10 m. At 15 to 20 m it feels just about the wind at 10 m. Later, at 100 m, 1.2 to 1.4 times as much. That's the shape we met in [19.3](#ftm-flux-lines-step-3), where the gas was too slow near the leak and too fast further out.

Two things are nice here. Up to 20 m the heat makes less of a difference than you'd fear, because all three curves start from the same wind at 10 m. (Our night is a mild one, with $L$ near 95 m, and its curve ends at 30 m, where it's already 18 % above the sunny one. In the coldest hours, trust none of this.) And a plume that's 15 to 20 m tall is one where you can use the wind at 10 m as it is. But how soon a plume gets that tall depends on the heat, and a lot. That's [2.2](#ftm-six-letters).

What does a mistake cost? The leak goes with the wind, so the error goes straight through. Over rough ground ($z_0$ = 0.5 m), 3 m/s at 10 m is 4.6 m/s at 50 m. If the gas is up there and you multiply by 3, your leak comes out 35 % too small.

(ftm-wind-profile-code)=
## The code

`MoninObukhov` in plumax takes a `MetField`, which holds the weather on a grid, and gives you a `SurfaceLayer` with $u_*$ and $1/L$. Here the lowest level of the grid is at 10 m, and the three cells in time are a sunny, a cloudy and a clear night hour.

:::{dropdown} From 10 m to the height of the plume
```python
import jax.numpy as jnp
from plumax.les_fvm.grid import make_grid
from plumax.met import MetField, MoninObukhov
from plumax.met.surface_layer import psi_m

grid = make_grid((0.0, 400.0, 4), (0.0, 400.0, 4), (0.0, 80.0, 4))    # the lowest level is at 10 m
shape = (3, 4, 4, 4)                                                  # time, height, y, x
field = MetField(
    plume_grid=grid, times=jnp.arange(3) * 3600.0,
    u=jnp.full(shape, 3.0), v=jnp.zeros(shape), w=jnp.zeros(shape),   # 3 m/s
    temperature=jnp.full(shape, 295.0), pressure=jnp.full(shape, 1e5),
    pbl_height=jnp.full((3, 4, 4), 1000.0),
)
z0 = 0.1                                                              # m, shrubs
heat = jnp.array([250.0, 0.0, -12.0])[:, None, None]                  # W/m2: sun, clouds, night
layer = MoninObukhov(n_iterations=40)(field, z0=z0, sensible_heat_flux=heat)


def wind(z, star, inverse):
    """The wind at height z [m s-1], from the friction velocity and 1/L."""
    return star / 0.4 * (jnp.log(z / z0) - psi_m(z * inverse) + psi_m(z0 * inverse))


def felt(tall, star, inverse):
    """The mean wind of a plume that stands on the ground and is `tall` metres tall."""
    z = jnp.linspace(z0, 4 * tall, 4000)
    gas = jnp.exp(-0.5 * (z / tall) ** 2)
    return (gas * wind(z, star, inverse)).sum() / gas.sum()


for k, name in enumerate(["sun", "clouds", "night"]):
    star, inverse = layer.u_star[k, 0, 0], layer.inverse_obukhov_length[k, 0, 0]
    length = f"{1 / inverse:5.0f} m" if inverse else "   none"
    print(f"{name:6}  u* {star:.2f} m/s, L {length}, wind at 50 m {wind(50.0, star, inverse):.1f} m/s,"
          f" a plume of 5 m feels {felt(5.0, star, inverse):.1f}, one of 30 m {felt(30.0, star, inverse):.1f}")
```
:::

(ftm-wind-profile-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the ground is flat and the same all round | a forest edge, a valley, a pad with tanks | a mast that's off in the sun and far off at night, like our second one | measure there, or don't trust the third digit |
| we're in the lowest 100 m | tall stacks, plumes far downwind | the law goes on growing | ERA5 at 100 m, or the levels of the model above it |
| some wind | calm nights | $L$ of a few metres, and no answer above it | don't use one number for the wind at all |
| the heat is known | no model and no station | – | the letters of [2.2](#ftm-six-letters), from the Sun and the clouds |
| things change slowly | sunrise and sunset | a law that's right on average and wrong in this hour | avoid those hours if you can |

If you remember one thing: **the wind at 10 m is a handle and not the wind of your plume. The law takes you from 2 to 100 m on a sunny day. On a still night, don't go higher than $L$.**

Next: the same heat, boiled down to six letters. That's [2.2](#ftm-six-letters).

(ftm-wind-profile-words)=
## Words and symbols

:::{dropdown} Words

- **$U(z)$**: the wind speed at the height $z$; $U_{10}$ is the one at 10 m, in m/s.
- **$u_*$**: the friction velocity, in m/s. The stress on the ground is $\rho u_*^2$.
- **$z_0$**: the roughness length, in m. The height at which the logarithmic line reaches zero.
- **$\kappa$**: von Kármán's constant, 0.4.
- **$H$**: the sensible heat flux, the heat that the ground gives to the air, in W/m². Below zero at night.
- **$L$**: the Obukhov length, in m. Negative over warm ground, positive over cold ground.
- **$\psi$**: the correction for the heat. Zero without heat.
- **$\sigma_z$**: how tall a plume is, one standard deviation, in m.
- **Low-level jet**: a stream of fast air some hundred metres up, mostly at night.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-near-ground/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-near-ground). The airports are from NOAA's Global Hourly archive, the masts from the US Climate Reference Network, the balloons from NOAA's IGRA, and ERA5 is by the Copernicus Climate Change Service, read from NCAR's open copy.
