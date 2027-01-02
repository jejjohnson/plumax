---
title: "31.2 · Two boxes: north, south, and the OH between them"
subtitle: "Follow the methane · the whole globe"
short_title: "31.2 Two boxes"
description: "A box for each hemisphere. Sulphur hexafluoride says that they mix in 1.3 years. Then the gap in methane says that the north has 71 percent of the sources, or 76 percent if it also has more OH. The growth of each half hardly depends on that."
label: "ftm-two-boxes"
date: "2027-01-02"
keywords: ["methane", "two-box model", "interhemispheric exchange", "sulphur hexafluoride", "methyl chloroform", "hydroxyl radical"]
---

+++ {"part": "abstract"}

The north has about 100 ppb more methane than the south. We cut the planet at the equator and ask what that gap says. First we need to know how fast air crosses. A gas that only people make, and nothing cleans away, tells us: 1.3 years. Then the gap gives the taps. If OH is the same on both sides, the north has 71 % of the sources. If the north has 26 % more OH, as chemistry models say, it has 76 %, and almost 30 Tg a year move across the equator. A second gas, methyl chloroform, can weigh OH. It finds 0.92 times as much in the north, with a range of 0.75 to 1.25. The growth since 2000 is safer: about 47 Tg in the north and 25 in the south, whatever you believe about OH.

+++

(ftm-two-boxes-problem)=
## The problem

In [31.1](#ftm-one-box) we had one number for the whole air, and we found how much methane comes in: about 609 Tg a year now. But the box has no map. It can't tell a gas field in Texas from a swamp in the Congo.

There's a first hint in the flasks. Stations in the north always read more than stations in the south. Most land is in the north, and so are most people, cows and gas wells. The gas they let out needs a while to cross the equator, because the trade winds of both halves meet there and rise, and only a little slips through. If you work with the ocean, think of two basins with a sill between them.

So the gap between the halves holds some news about where the sources are. But there's a catch. The drain may also be different on each side.

**Who lets out more, the north or the south, and how sure can I be?**

### Running example: flasks from 18 stations

We take NOAA's flask stations, 13 in the north and 5 in the south, as means for each half and year from 2000 to 2025. For the clock we use sulphur hexafluoride, and for OH methyl chloroform, in both halves too.

(ftm-two-boxes-idea)=
## The idea

**ELI5: two tubs and a pipe.** Put two bathtubs next to each other, each with its own tap and drain, and join them with a pipe. Open one tap more than the other. The water in that tub stands higher, and some runs through the pipe. How much higher depends on the taps, and on how wide the pipe is. If you know the pipe, the two heights give you the two taps. Unless somebody has made one of the drains wider.

```text
   E_N (big)         E_S (small)
     ▼                 ▼
 ┌──────────┐ 1.3  ┌──────────┐
 │  NORTH   │years │  SOUTH   │
 │ 1,997 ppb│◄────►│ 1,889 ppb│
 └────┬─────┘      └────┬─────┘
      ▼ OH_N            ▼ OH_S
```

:::{prf:algorithm} Two taps from two levels
:label: ftm-two-boxes-alg

**Input:** yearly levels of methane in both halves, and of a gas with a known source and no drain.

1. Find the mixing time $\tau_x$ from the second gas ([Step 2](#ftm-two-boxes-step-2)).
2. Say how OH is shared between the halves.
3. Find the two taps of each year that give the two levels ([Step 3](#ftm-two-boxes-step-3)).
4. Do it again with another share of OH. What moves isn't known ([Step 4](#ftm-two-boxes-step-4)).
:::

(ftm-two-boxes-pipe)=
## The pipe

(ftm-two-boxes-step-1)=
### Step 1: Two equations

The north gets its tap, loses to its drain, and loses to the south as long as it stands higher:

$$
\begin{aligned}
\frac{\mathrm{d}B_N}{\mathrm{d}t} &= E_N - \frac{B_N}{\tau_N} - \frac{B_N - B_S}{\tau_x} \\
\frac{\mathrm{d}B_S}{\mathrm{d}t} &= E_S - \frac{B_S}{\tau_S} + \frac{B_N - B_S}{\tau_x}
\end{aligned}
$$

Here's the record.

::::{figure}
:label: fig-ftm-two-boxes-halves

:::{anywidget} figures/two_boxes.mjs
:css: figures/start.css

{
  "figure": "halves",
  "alt": "Methane in the north and in the south from 2000 to 2025. Both stand still until 2006 and then climb together. The north goes from 1,829 to 1,997 ppb and the south from 1,732 to 1,889"
}
:::

The second button shows the gap.
::::

The gap is 98 ppb in 2000 and about 110 in the last years. That's only 6 % of the level. Everything on this page hangs on those six percent.

(ftm-two-boxes-step-2)=
### Step 2: How wide is the pipe?

We need a gas that is let out almost only in the north, and that nothing cleans away. There is one. Sulphur hexafluoride fills the switches of the power grid, and it stays in the air for centuries. In the south it's always late.

::::{figure}
:label: fig-ftm-two-boxes-clock

:::{anywidget} figures/two_boxes.mjs
:css: figures/start.css

{
  "figure": "clock",
  "alt": "Sulphur hexafluoride in both halves from 1995 to 2020, dots and the fit of two boxes. Both rise from about 3.5 to above 10 parts per trillion, and the south runs a little more than a year behind the north"
}
:::

The dots are measured, and the lines are two boxes with one mixing time.
::::

The south is where the north was a bit more than a year before. We say that 94 % of this gas comes out in the north, give or take 1.5 %, and let the boxes find the rest. They fit with **a mixing time of 1.29 years** (1.20 to 1.37).

What does that do to a puff of methane?

::::{figure}
:label: fig-ftm-two-boxes-puff

:::{anywidget} figures/two_boxes.mjs
:css: figures/start.css

{
  "figure": "puff",
  "alt": "A puff of methane that is let out in the north. After one year 54 percent is still in the north and 35 percent in the south. After about three years the halves are alike, and then both fade slowly"
}
:::

One puff, let out in the north.
::::

There are two clocks in that curve. The gap between the halves closes with a time of 0.6 years. The sum fades with 9.1. So after two or three years the air has forgotten on which side the gas came out. It remembers that it came out for a decade. **That's the limit of any map of emissions made from far away: where is a short memory, how much is a long one.**

(ftm-two-boxes-taps)=
## The taps

(ftm-two-boxes-step-3)=
### Step 3: A tap for each half

Now we run the boxes the other way, as in 31.1, with 52 taps (two a year) fitted to 52 levels. We let each tap walk by about 10 Tg from one year to the next, so that it doesn't chase the noise. We also redo it 200 times with other mixing times and lifetimes.

::::{figure}
:label: fig-ftm-two-boxes-taps

:::{anywidget} figures/two_boxes.mjs
:css: figures/start.css

{
  "figure": "taps",
  "alt": "The taps of both halves from 2000 to 2025, with ranges. The north is near 390 Tg a year at first and near 430 at the end, and the south goes from about 155 to 180."
}
:::

Press the second button to give the north more OH.
::::

If OH is the same on both sides, the north has **71 % of the taps** (69 to 73). Since 2000–2006 its tap has grown by 46 Tg, and the south's by 26.

Did you expect the south to grow that much? Be careful with the name. "South" starts at the equator, so it has the Amazon south of the river, half of Africa's wetlands and herds, and Indonesia's other half. And with only five stations, a small change in the winds that reach them looks like a change of a tap.

(ftm-two-boxes-step-4)=
### Step 4: The catch

The second button gives the north 26 % more OH, which is in the middle of what chemistry models have [@patra2014]. OH does nine tenths of the cleaning, and we leave the rest alike. Then the north must let out more to keep its level, and the south less:

| | OH the same | 26 % more OH in the north |
|---|---|---|
| north, 2000–2006 | 389 Tg | 415 Tg |
| south, 2000–2006 | 154 Tg | 124 Tg |
| share of the north | 71 % | 76 % |
| growth of the north until 2020–2024 | +46 Tg | +47 Tg |
| growth of the south | +26 Tg | +24 Tg |

Both columns fit the flasks equally well. **One belief about OH moves almost 30 Tg a year across the equator.** That's about as much as all the world's fires. But look at the last two rows: the growth hardly moves. As in 31.1, an error that stays the same every year drops out of a change.

Try it yourself. This planet doesn't change with time, and has one gap to match.

::::{figure}
:label: fig-ftm-two-boxes-guess

:::{anywidget} figures/two_boxes.mjs
:css: figures/start.css

{
  "figure": "guess",
  "alt": "Two sliders, for the north's share of the taps and for its OH. A curve shows all pairs that give the measured gap of 106 ppb, from 63 percent of the taps with 0.7 times the OH to 80 percent with 1.5 times"
}
:::

Every point on the line has the measured gap.
::::

(ftm-two-boxes-step-5)=
### Step 5: Weigh the OH

How can we find out which column is right? We need a gas whose tap we know, and that mostly OH cleans away. Then its gap is all about the drain.

That gas is methyl chloroform. It was a cleaning fluid, it harmed the ozone layer, and the world banned it. Since the late 1990s hardly any comes out. What's left fades by almost a fifth a year, and OH eats four fifths of that. If the north had more OH, the gas would fade faster there.

::::{figure}
:label: fig-ftm-two-boxes-parity

:::{anywidget} figures/two_boxes.mjs
:css: figures/start.css

{
  "figure": "parity",
  "alt": "How well each ratio of OH fits methyl chloroform from 1998 to 2014. The best ratio is about 0.9, and the 1.26 of chemistry models fits only 10 percent as well as the best"
}
:::

The second button has the gap that this is made from.
::::

We get **0.92 times as much OH in the north as in the south, with 0.75 to 1.25 in nine out of ten**. A much more careful study with a full transport model found 0.97, give or take 0.12 [@patra2014]. The models' 1.26 is just past the edge of our range. So it isn't impossible. But the fit then needs 3.8 parts per trillion a year of methyl chloroform still leaking out in the north in 1998, instead of 0.9.

And look at the second button before you bet on it. The whole signal is a gap of one or two percent, from a few stations. We allowed a shared error of 1 % for that, and it's our guess. That's why the answer comes with a wide bar. For the rest of the chapter we use equal OH.

(ftm-two-boxes-code)=
## The code

Two boxes in a steady state are two lines of algebra, and diffrax does the rest.

:::{dropdown} The gap, and the taps that fit it
```python
import diffrax as dfx
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

HALF, TAU, MIX = 2.75 / 2, 9.1, 1.29          # Tg for a ppb in one half; years; years


def boxes(t, level, args):
    """North and south   [ppb/yr]: tap, drain, and what crosses the equator."""
    tap, drain = args
    return tap / HALF - drain * level - (level - level[::-1]) / MIX


def drains(ratio, share=0.89):
    """Two rates with a mean of 1/TAU   [1/yr]. OH does a `share` of it, and the north
    has `ratio` times the OH of the south."""
    south = 2 * share / TAU / (1 + ratio)
    return jnp.array([south * ratio, south]) + (1 - share) / TAU


def taps(level, growth, ratio):
    """The equations the other way round: what must come in   [Tg/yr]."""
    return HALF * (growth + drains(ratio) * level + (level - level[::-1]) / MIX)


level = jnp.array([1973.0, 1864.0])           # ppb, 2022
growth = jnp.array([10.0, 10.0])              # ppb a year
for ratio in (1.0, 1.26):
    tap = taps(level, growth, ratio)
    print(f"OH {ratio:.2f}: north {tap[0]:.0f}, south {tap[1]:.0f} Tg/yr, "
          f"north has {100 * tap[0] / tap.sum():.0f} %")

# a puff of 1 ppb in the north
out = dfx.diffeqsolve(dfx.ODETerm(boxes), dfx.Tsit5(), 0.0, 3.0, 0.05, jnp.array([1.0, 0.0]),
                      (jnp.zeros(2), drains(1.0)), saveat=dfx.SaveAt(ts=jnp.array([1.0, 2.0, 3.0])))
print("left in the north and the south after 1, 2 and 3 years:\n", out.ys.round(2))
```
:::

(ftm-two-boxes-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| one mixing time | El Niño years move the rain belt and the winds | a tap that jumps north and back south | real winds, [chapter 32](#ftm-ch32) |
| a few stations stand for a half | always, and worst in the south with five | the same kind of jump | a model that reads each station where it stands |
| sulphur hexafluoride and methane cross alike | methane comes from the tropics too, close to the equator | a mixing time that's too slow for methane | more boxes, or a globe |
| OH is shared as we said | nobody knows it to better than 10 or 20 % | 30 Tg on the wrong side | say both, or report the growth |

If you remember one thing: **the gap between the halves is a balance of taps, drains and mixing. You can trust its change much more than its size.**

Next: we know how much and roughly where. Now, what was it? Microbes, gas fields and fires sign their methane with different carbon. That's [31.3](#ftm-isotopes).

(ftm-two-boxes-words)=
## Words and symbols

:::{dropdown} Words

- **$B_N, B_S$**: the mass of methane in each half, in Tg. One ppb in one half is 1.375 Tg.
- **$E_N, E_S$**: the tap of each half, in Tg a year.
- **$\tau_x$**: the mixing time across the equator, 1.29 years here.
- **$\tau_N, \tau_S$**: the lifetime in each half. Their rates have a mean of $1/9.1$ a year.
- **Sulphur hexafluoride, SF₆**: a gas of power grids, with no drain to speak of.
- **Methyl chloroform, CH₃CCl₃**: a banned cleaning fluid that OH takes away.
- **Parity**: as much OH in the north as in the south.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-planet-boxes/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-planet-boxes). Methane by hemisphere is from NOAA GML's flasks, as averaged in [S. Pandey's two-box model](https://github.com/sudshu/methane-2-box-model). Sulphur hexafluoride is the combined record of NOAA's Global Monitoring Division. Methyl chloroform is from NOAA's stations, as gathered by Turner and others [@turner2017].
