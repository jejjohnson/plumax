---
title: "31.1 · One box: sources, sinks and a nine-year lifetime"
subtitle: "Follow the methane · the whole globe"
short_title: "31.1 One box"
description: "One number for all the methane in the air, a tap and a drain. It gives the world's emissions within one percent of the Global Methane Budget, it foresaw the pause of 2000 to 2006, and it missed the rise after it by 149 ppb."
label: "ftm-one-box"
date: "2027-01-02"
keywords: ["methane", "box model", "lifetime", "steady state", "atmospheric budget", "perturbation lifetime"]
---

+++ {"part": "abstract"}

We put all the methane of the planet into one box, with a tap and a drain. The drain takes a share of what is there, about one ninth a year. From the measured level we then read the tap: 538 Tg a year in 2000 to 2006, and 609 Tg in 2020 to 2024. Next we test the box as a forecaster. Shown only the years until 1997, it says that methane will settle, and it's 1 ppb off in 2006. Then the tap opens, and by 2025 the box is 149 ppb too low. So the box knows how the air answers, but not what we'll do. Last, methane wears out its own drain. That turns nine years into almost twelve.

+++

(ftm-one-box-problem)=
## The problem

So far we have looked at one leak at a time. A station in the desert lets out 1,500 kg/h, and a satellite sees a stain of gas downwind. But the wind takes that gas away, mixes it, and after a year or so it's spread over the whole planet. What we measure then is a single number that goes up a little every year.

In 2025 that number was 1,936 ppb: nearly two molecules of methane in a million molecules of air. In 1750 it was 729. And it hasn't climbed steadily. It rose fast until the 1990s, stood still from 2000 to 2006, and then rose again, faster and faster until 2021.

If you come from the ocean, you know this kind of problem. It's a tracer with a source and a residence time, like the silicate in a basin. You don't need a circulation model to ask how much must come in.

**How much methane comes out each year, and what will the level do next?**

### Running example: the whole air

We use the yearly mean over the planet, from 1750 to 2025 [@igcc2025]. Ice cores give the first part, and NOAA's flasks the part since 1984. That's all. One number a year.

(ftm-one-box-idea)=
## The idea

**ELI5: a bathtub with the plug half out.** Water runs in from the tap and out through the drain. The higher the water, the faster it drains. So if you leave the tap alone, the water finds its own height and stays there. Open the tap a bit more, and it climbs to a new height. It doesn't jump, and it doesn't climb forever either.

```text
  tap E, about 600 Tg a year
  (swamps, cows, gas fields, fires)
          │
          ▼
 ┌──────────────────────────┐
 │ all the air              │
 │ level C = 1,936 ppb      │
 │ mass  B = 2.75 C         │
 │         = 5,300 Tg       │
 └────────┬─────────────────┘
          ▼
  drain B / τ,  τ ≈ 9 years
  (OH, some soil, the stratosphere)
```

:::{prf:algorithm} Read the tap from the level
:label: ftm-one-box-alg

**Input:** the yearly level $C$ in ppb, and a lifetime $\tau$.

1. Turn ppb into mass: $B = 2.75\,C$ ([Step 1](#ftm-one-box-step-1)).
2. Take how much $B$ grew in a year.
3. Add what the drain took, $B / \tau$. The sum is the tap ([Step 2](#ftm-one-box-step-2)).
4. Repeat with other lifetimes that are allowed. That's your error bar.
5. To look ahead, keep the tap, or its trend, and let the box run ([Step 3](#ftm-one-box-step-3)).
:::

(ftm-one-box-tub)=
## The tub

(ftm-one-box-step-1)=
### Step 1: One equation

Let $B$ be the mass of methane in the air, in Tg (one Tg is a million tonnes). Let $E$ be what comes in each year. Then

$$
\frac{\mathrm{d}B}{\mathrm{d}t} = E - \frac{B}{\tau}
$$

The lifetime $\tau$ is how long a molecule stays on average. Most of them end when they meet OH, a short-lived radical that sunlight makes. The IPCC gives 9.1 years, with an error of 0.9 [@szopa2021].

If $E$ stays as it is, the level stops moving when as much runs out as comes in, so at $B = E\,\tau$. And from any other start it closes the gap like this:

$$
B(t) = E\,\tau + \big(B_0 - E\,\tau\big)\, e^{-t/\tau}
$$

To get from mass to ppb you need one number: 2.75 Tg for each ppb in the whole air.

::::{figure}
:label: fig-ftm-one-box-tub

:::{anywidget} figures/one_box.mjs
:css: figures/start.css

{
  "figure": "tub",
  "alt": "A level that starts at 1,936 ppb and runs to where it settles, tap times lifetime. With a tap of 610 Tg a year and a lifetime of 9.1 years it settles near 2,019 ppb, and is halfway there after 6.3 years"
}
:::

Move the tap, then the lifetime. The dashed line is where the level settles.
::::

Two things to take from this. First, the level you end up with depends on tap times lifetime, so you can't tell one from the other by looking at it. We'll come back to that in [31.4](#ftm-leaks-or-oh). Second, the speed depends only on the lifetime. Half of any change is done after $\tau \ln 2$, about six years.

(ftm-one-box-step-2)=
### Step 2: Read the tap

Turn the equation around, and the record gives the tap of every year:

$$
E = 2.75 \left( \frac{\mathrm{d}C}{\mathrm{d}t} + \frac{C}{\tau} \right)
$$

::::{figure}
:label: fig-ftm-one-box-taps

:::{anywidget} figures/one_box.mjs
:css: figures/start.css

{
  "figure": "taps",
  "alt": "The tap and the drain of each year from 1984 to 2024, in Tg a year. The drain climbs slowly from 497 to 583. The tap is above it, touches it between 2000 and 2006, and runs away from it to 618 in 2021"
}
:::

The space between the lines is what stayed in the air.
::::

Look at 2000 to 2006: the two lines touch. Nothing had been fixed in those years. As much ran out as came in, because the level had caught up with the tap.

| Years | Tap, Tg a year | 9 in 10 |
|---|---|---|
| 2000–2006 | 538 | 490 to 598 |
| 2010–2019 | 574 | 524 to 635 |
| 2020–2024 | 609 | 557 to 673 |
| change, first to last | **+71** | 68 to 76 |

The Global Methane Budget gets 575 Tg a year for 2010 to 2019, from many models with real winds, flask stations and satellites [@saunois2025]. We got 574 with a line of algebra. That isn't luck: the total only depends on the level and the lifetime, and they use nearly the same ones. What the big models add is *where*.

See also how different the two error bars are. The tap itself is uncertain by about 10 %, because the lifetime is. But the change is known to 6 %. If the lifetime is wrong, it's wrong in both periods in the same way, and most of the error drops out. It's like an altimeter with a bias: the mean sea level is off, and the trend is still good.

(ftm-one-box-ahead)=
## Looking ahead

(ftm-one-box-step-3)=
### Step 3: The pause of 2000

Here's a real test. Go back to the end of 1997. Methane has climbed for as long as anyone has measured it. We learn from 1984 to 1997, and say the rest. Three rivals:

- a straight line from the last value, as steep as those 14 years;
- the last value, kept;
- our box, with the mean tap of those years and $\tau$ = 9.1.

::::{figure}
:label: fig-ftm-one-box-forecast

:::{anywidget} figures/one_box.mjs
:css: figures/start.css

{
  "figure": "forecast",
  "alt": "Methane from 1984 to 2025, and forecasts made in 1997. The straight line climbs to 1,994 ppb. The box bends over and settles near 1,789. The measured level follows the box until 2006 and then climbs to 1,936"
}
:::

Nobody saw the black dots after 1997 when the lines were drawn.
::::

The box says that methane will bend over and settle at 1,789 ppb. And that's what happened. In 2006 it says 1,776 and the flasks say 1,774. Over these nine years it's off by 6 ppb, and the straight line by 31. (A ruler that sees only the last five years sees the bend too. It's off by 8.)

This isn't hindsight, by the way. Ed Dlugokencky and his colleagues published this forecast in 1998, from the same flasks [@dlugokencky1998].

We even get the lifetime for free. If you fit each year on the year before, the box tells you how fast it forgets: 9.5 years, with 6.7 to 15.7 in nine fits out of ten. So with no chemistry at all, just from how the curve bends, you land on the same nine years. (The shaded band has all of these fits.)

Then the story turns. After 2006 the level climbs again, and by 2025 the box is **149 ppb too low**. The box isn't wrong about the air. It's wrong about us: it was told that the tap stays as it is.

(ftm-one-box-step-4)=
### Step 4: The same from every year

One good forecast can be luck. So we do it again from every year since 1997, always with the 14 years before. And we add one more rival: a box whose tap keeps rising as it did.

::::{figure}
:label: fig-ftm-one-box-backtest

:::{anywidget} figures/one_box.mjs
:css: figures/start.css

{
  "figure": "backtest",
  "alt": "Forecasts five years ahead from every year since 1997, as said minus measured. The box with a fixed tap falls from near zero to 60 ppb too low. The box whose tap keeps rising stays within about 30 ppb"
}
:::

How far off each rival is, by the year of the forecast.
::::

| Usual miss, ppb | 3 years | 5 years | 10 years |
|---|---|---|---|
| box, tap keeps rising | **10** | **15** | **41** |
| straight line | 14 | 23 | 49 |
| box, fixed tap | 21 | 34 | 64 |
| last value | 23 | 37 | 69 |

So the famous box with a fixed tap loses to a ruler on average. It won in 1997 because the tap did stay. The box with a rising tap is the best one at each distance, but ten years ahead it isn't much better than the ruler. At that distance you're no longer forecasting chemistry. You're forecasting people.

(ftm-one-box-tired)=
## A tired drain

(ftm-one-box-step-5)=
### Step 5: Methane uses up its cleaner

One thing in our box is too simple. OH doesn't only clean away methane, it's used up by it. More methane, less OH, and everything stays a little longer. So the lifetime grows with the level:

$$
\tau(B) = \tau_0 \left( \frac{B}{B_0} \right)^{0.23}
$$

The power comes from the IPCC's two lifetimes: 9.1 years for the whole lot, and 11.8 years for a puff that you add on top. They don't contradict each other. The puff lives longer because it also protects the methane around it.

::::{figure}
:label: fig-ftm-one-box-puff

:::{anywidget} figures/one_box.mjs
:css: figures/start.css

{
  "figure": "puff",
  "alt": "How much is left of a puff of methane over 60 years. With a drain that never tires 27 percent is left after 12 years. When methane uses up its own cleaner it is 36 percent"
}
:::

One puff, added to today's air.
::::

After 20 years there's still 18 % of a leak in the air. Keep that number for [31.5](#ftm-what-a-cut-buys), where we ask what it costs.

(ftm-one-box-step-6)=
### Step 6: Turn off our tap

Now the thought experiment. Tomorrow people stop letting out methane, all of it. Only nature goes on, with about 206 Tg a year.

::::{figure}
:label: fig-ftm-one-box-stop

:::{anywidget} figures/one_box.mjs
:css: figures/start.css

{
  "figure": "stop",
  "alt": "Methane after people stop all of their emissions. It falls from 1,936 to 1,384 ppb after five years, 1,032 after ten and 685 after twenty, which is below the 729 of 1750"
}
:::

Press the second button for the other direction: from 1750 to now, fed with lists of what people let out.
::::

**In ten years the level is almost halved, and in twenty it's back at that of 1750.** Carbon dioxide would hardly have moved. That's what makes methane special: of the big greenhouse gases, it's the only one whose *level* falls back within a career. Some of the warming stays longer, as you'll see in [31.5](#ftm-what-a-cut-buys).

(In our box it even falls below 1750. Don't read much into it. Our natural tap is what's left when you take the human part off the budget's total, and it may be too small.)

The second button shows a weak spot. We feed the box with lists of who lets out what, from 1750 on [@igcc2025]. It ends at 1,813 ppb with a tired drain, or 1,670 without. Measured are 1,929. So either the lists miss some of the rise, or nature gives more than it did, or the drain got weaker. One box can't say which.

(ftm-one-box-code)=
## The code

Three lines of physics, solved with diffrax. This block runs on its own.

:::{dropdown} The box, its tap, and the forecast of 1997
```python
import diffrax as dfx
import jax.numpy as jnp
import numpy as np

TG, TAU = 2.75, 9.1                            # Tg for a ppb; years
level = np.array([1644.7, 1657.3, 1670.1, 1680.1, 1692.9, 1706.7, 1714.4, 1728.3, 1735.8,
                  1737.3, 1742.9, 1747.9, 1749.6, 1753.7])  # ppb, 1984 to 1997


def box(t, mass, tap):
    """What comes in, less what the drain takes   [Tg/yr]."""
    return tap - mass / TAU


def run(mass, tap, years):
    """The mass at the end of each year   [Tg]."""
    at = jnp.arange(1.0, years + 1)
    return dfx.diffeqsolve(dfx.ODETerm(box), dfx.Tsit5(), 0.0, years, 0.25, mass, tap,
                           saveat=dfx.SaveAt(ts=at)).ys


growth = np.gradient(level)
tap = (TG * (growth + level / TAU)).mean()     # Tg/yr
ahead = run(TG * level[-1], tap, 28.0) / TG    # ppb, 1998 to 2025
print(f"tap {tap:.0f} Tg/yr, settles at {tap * TAU / TG:.0f} ppb")
print(f"2006: {ahead[8]:.0f} ppb (measured 1774), 2025: {ahead[-1]:.0f} (measured 1936)")
```
:::

(ftm-one-box-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the air is mixed | always, a bit: 100 ppb more in the north | the same total, and no idea where | [two boxes](#ftm-two-boxes) |
| the lifetime is known | it has an error of 10 % | a tap that's off by 50 Tg, every year alike | compare periods, not levels |
| the lifetime doesn't change | OH moves | a tap that moves for no reason | [31.4](#ftm-leaks-or-oh) |
| one tap | you want to know who | nothing: the box can't see it | [isotopes](#ftm-isotopes) |
| tomorrow's tap is today's | since 2006 | a forecast that's too low | a trend, and humility |

If you remember one thing: **the level is the tap times the lifetime, about nine years late. A box gets the total right and tells you nothing about who or where.**

Next: cut the planet in two. That's [31.2](#ftm-two-boxes).

(ftm-one-box-words)=
## Words and symbols

:::{dropdown} Words

- **$B$**: the mass of methane in the whole air, in Tg. One Tg is a million tonnes.
- **$C$**: the level, in ppb: molecules of methane in a billion molecules of dry air. $B = 2.75\,C$.
- **$E$**: the tap, all emissions, in Tg a year.
- **$\tau$**: the lifetime, 9.1 years: the mass divided by what the drain takes in a year.
- **Puff lifetime**: how fast a little extra methane goes, 11.8 years. It's longer, because methane uses up OH. Also called the perturbation lifetime.
- **OH**: the hydroxyl radical, made by sunlight from ozone and water. It lives for about a second and starts the burning of most gases in the air.
- **Steady state**: as much comes in as goes out.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-planet-boxes/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-planet-boxes). The levels and the inventories are from [Indicators of Global Climate Change 2025](https://github.com/ClimateIndicator/data) (CC BY 4.0), which builds on NOAA GML, ice cores, PRIMAP-hist and GFED.
