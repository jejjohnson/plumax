---
title: "7.3 · From the methane back to the lines"
subtitle: "Follow the methane · the light through the gas"
short_title: "7.3 Line by line, differentiable"
description: "One backward pass through the sum of 2,453 lines tells us how the methane of a satellite depends on 9,812 numbers in HITRAN. Within its error bars the list moves the methane by 2.7 %, six times the noise of the light. A cell of gas in the laboratory brings that to 0.17 %. And between the lines of water some light goes missing too."
label: "ftm-line-by-line"
date: "2026-12-31"
keywords: ["methane", "line by line", "automatic differentiation", "adjoint", "HITRAN", "uncertainty", "water vapour continuum", "MT_CKD", "JAX", "systematic error"]
abbreviations:
  HITRAN: a public database of the lines of gases
  MT_CKD: the Mlawer-Tobin-Clough-Kneizys-Davies model of continuum absorption
  AFGL: Air Force Geophysics Laboratory, which published the standard atmospheres we use
---

+++ {"part": "abstract"}

In [7.2](#ftm-voigt-tables) we stored the sum of the lines in a table, because it's slow. A table is fast, but it has forgotten the lines: you can't ask it what would happen if one of them were wrong. So here we write the sum in JAX and let a gradient run all the way back, from the methane that a satellite reports to every number in HITRAN's list. It takes one pass for 9,812 numbers. If the list errs as much as its own error bars allow, the methane is off by 2.7 %, six times more than the noise of the light does, and averaging many pixels doesn't help. We fix it with a cell of gas in a made-up laboratory. Then we add what no list of lines has: the weak absorption of water *between* its lines.

+++

(ftm-line-by-line-problem)=
## The problem

At the end of [7.1](#ftm-lines) we saw the error bars of the list. HITRAN promises the strength of each strong line of methane to 10 to 20 %. Methane satellites should be right to about 1 %. Does that fit together?

It could. There are thousands of lines, and errors that have nothing to do with each other cancel. It could also be a disaster, if they all err to the same side. To find out we need to know how much each line matters for the methane that comes out at the end. That's a derivative, and we need one for every number in the list.

You know this question from data assimilation. A cost function depends on the whole initial state of an ocean model, millions of numbers, and you want its gradient. Nobody perturbs the grid cells one at a time. You run the **adjoint** once, backwards. Here the line list plays the part of the initial state, and JAX writes the adjoint for us.

### Running example: the column of air

- **The air and the light.** The US standard atmosphere [@afgl1986] in 39 layers, 1.9 ppm of methane, the Sun at 45° and a satellite straight above.
- **The instrument.** We make one up. It sees 2310 to 2325 nm in 150 channels, each 0.25 nm wide at half its height, like TROPOMI's. Its noise is 0.5 % of the light.
- **The fit.** It looks for the methane, the water, and the brightness of the ground, a curve with four numbers.
- **The lines.** The 2,453 strongest of methane in HITRAN2024 [@hitran2024], in and around this window. We leave out the weakest ones, which hold 0.6 % of the strength.

With a perfect list, the noise makes an error of **0.45 %** in the methane of one pixel. That's what we compare everything with.

(ftm-line-by-line-idea)=
## The idea

**ELI5: a wrong recipe.** You taste a soup, and you want to know which of the 50 ingredients made it too salty. You could cook it 50 times and change one ingredient each time. Or you had written down every step of the cooking, and you go back through your notes *once*, asking at each step "how much of the salt came from here?". The second way costs about as much as cooking the soup a few times, no matter how many ingredients there are.

:::{prf:algorithm} From the methane back to the list
:label: ftm-line-by-line-alg

**Input:** a list of lines, a column of air, an instrument.

1. Write the light as a function of the list, in JAX ([Step 1](#ftm-line-by-line-step-1)).
2. Write the methane that a fit would read from that light, and take its gradient ([Step 2](#ftm-line-by-line-step-2)).
3. Multiply the gradient by the error bars of the list ([Step 3](#ftm-line-by-line-step-3)).
4. If that's too much, measure the lines better ([Step 4](#ftm-line-by-line-step-4)).

**Output:** the error of the methane that comes from the list, line by line.
:::

(ftm-line-by-line-steps)=
## Step by step

(ftm-line-by-line-step-1)=
### Step 1: The light, as a function of the list

Call $\boldsymbol{\theta}$ all the numbers of the list that we doubt: for each line its strength, its width, its heat exponent and its shift. The laws of [7.1](#ftm-lines) and the Voigt shape of [7.2](#ftm-voigt-tables) turn them into a cross-section in each layer $j$, and then into light:

$$
\begin{aligned}
\tau(\nu; \boldsymbol{\theta}) &= \sum_{j=1}^{39} N_j \; k(\nu; T_j, p_j, \boldsymbol{\theta}) \\
y_i(\boldsymbol{\theta}) &= \int B_i(\nu) \; e^{-A \, \tau(\nu; \boldsymbol{\theta})} \, \mathrm{d}\nu
\end{aligned}
$$ (ftm-line-by-line-eq-light)

$N_j$ is the methane of the layer in molecules per cm², $A = 2.41$ is the length of the path of the light, and $B_i$ is what channel $i$ sees, with area one.

Everything here is a sum, a product, an exponential or the function $w(z)$, and JAX knows the derivative of each. The one difficulty is memory. A backward pass has to remember what happened on the way forward, and with 39 layers, 2,453 lines and 3,166 colours that would be 300 million numbers for every step of the sum. So we do the sum in blocks and tell JAX to forget each block and do it again on the way back (`jax.checkpoint`). It costs time and saves the memory.

(ftm-line-by-line-step-2)=
### Step 2: One gradient

A small change of the light changes the methane that the fit reads. For small changes that's a straight line, with one weight $g_i$ for each channel:

$$
\begin{aligned}
\hat{x} - 1 &= \sum_{i=1}^{150} g_i \left( y_i^{\text{true}} - y_i^{\text{list}} \right)
\end{aligned}
$$ (ftm-line-by-line-eq-gain)

$\hat{x}$ is the methane as a multiple of the truth. The weights come from the least-squares fit: they're the first row of $(\mathbf{H}^\top \mathbf{H})^{-1} \mathbf{H}^\top$, where the columns of $\mathbf{H}$ say how the light changes with the methane, the water and the ground.

Now suppose that the real lines are $\boldsymbol{\theta}$ and the fit uses the list. Put [](#ftm-line-by-line-eq-light) into [](#ftm-line-by-line-eq-gain), and the methane is one number that depends on 9,812 others. Its gradient is one call of `jax.grad`:

::::{figure}
:label: fig-ftm-line-by-line-pull

:::{anywidget} figures/line_by_line.mjs
:css: figures/start.css

{
  "figure": "pull",
  "alt": "Above, the light that comes back between 2310 and 2325 nanometres, with a deep dip near 2317. Below, a bar for each line: how much more methane you'd read if the line were 1 percent stronger than listed. The largest is 0.072 percent, near 2317. Between 2320 and 2324 the bars point down"
}
:::

Choose which number of the list is wrong, and point at a line.
::::

Read a blue bar like this: if this line is really 1 % stronger than the list says, the satellite reports that much more methane.

**Check the sum.** Make *all* lines 1 % stronger. Nobody could tell that from 1 % more methane, because the two only appear as a product. So the bars of the strengths must add up to exactly 1:

$$
\begin{aligned}
\sum_l \frac{\partial \hat{x}}{\partial \ln S_l} &= 1
\end{aligned}
$$ (ftm-line-by-line-eq-sum)

They do, to 15 digits. We also moved 24 of the numbers by hand, and those derivatives agree with the gradient to 6 digits or better.

**Why do some bars point down?** Around 2322 nm a *stronger* line gives you *less* methane. If methane were the only thing in the fit, that couldn't happen. But the fit also bends the ground, with a curve of order three. Extra absorption near 2322 nm looks partly like such a bend. The bend then also darkens or brightens the ground under the deep dip near 2317, and the methane has to make up for it. We tried it with less freedom: with a straight slope for the ground the longest orange bar is less than half as long, and with a ground that is known they almost disappear.

**What did it cost?** The light alone takes about 7 s on our machine, and the gradient about 25 s. With finite differences you'd need two runs for each of the 9,812 numbers, or a day and a half.

(ftm-line-by-line-step-3)=
### Step 3: The error bars of the list

Multiply each bar by how wrong its number can be. HITRAN gives classes, not standard deviations, so we take the middle of each class: 15 % for the strengths, 7.5 % for the widths, 15 % for the heat exponents and 0.0005 cm⁻¹ atm⁻¹ for the shifts. If each line errs by itself, the errors add up like the sides of a right triangle. If they all err the same way, they simply add up:

$$
\begin{aligned}
\text{by itself:} \quad \epsilon &= \sqrt{\sum_l \left( \frac{\partial \hat{x}}{\partial \theta_l} \, \delta\theta_l \right)^2} \\
\text{the same way:} \quad \epsilon &= \left| \sum_l \frac{\partial \hat{x}}{\partial \theta_l} \, \delta\theta_l \right|
\end{aligned}
$$ (ftm-line-by-line-eq-budget)

::::{figure}
:label: fig-ftm-line-by-line-budget

:::{anywidget} figures/line_by_line.mjs
:css: figures/start.css

{
  "figure": "budget",
  "alt": "The error in the methane from each kind of number, on a log scale. If each line errs by itself: strength 2.6 percent, width 0.53, heat exponent 0.14, shift 0.013. The noise gives 0.45 percent"
}
:::

Now let all lines err the same way.
::::

| Number | Each line by itself | All the same way |
|:--|--:|--:|
| strength | 2.6 % | 15 % |
| width | 0.53 % | 1.9 % |
| heat exponent | 0.14 % | 0.53 % |
| shift | 0.013 % | 0.010 % |
| noise of the light, one pixel | 0.45 % | |

The strengths decide. With independent errors, 15 % per line becomes 2.6 % in the methane, a factor of 5.7 less. That's what you'd get from 33 equal lines, not from 2,453. A few lines do most of the work here: the 20 longest bars make up 68 % of the sum.

::::{figure}
:label: fig-ftm-line-by-line-lists

:::{anywidget} figures/line_by_line.mjs
:css: figures/start.css

{
  "figure": "lists",
  "alt": "A histogram of the error in the methane for 400 made line lists. It's a bell with a standard deviation of 2.8 percent, much wider than plus or minus 1 percent"
}
:::

Then press "After the cell", which is Step 4.
::::

We drew 400 sets of errors for the list, bell-shaped with HITRAN's error bars as their widths, and multiplied each by the gradient. Seven out of ten make the methane wrong by more than 1 %.

:::{important} Noise and lists are different kinds of error
The noise is new in each pixel, so 100 pixels make it ten times smaller. The list is the same in every pixel of every orbit. Its error stays, however much you average. It's a sea level gauge with a wrong zero, not one with waves on it.
:::

What is it in practice? The classes are wide, so many numbers are probably better than theirs. But the errors of lines from the same experiment go together, and that pushes the total up, towards the right column. So don't read 2.7 % as the error of a real satellite. Read it as what the list *by itself* can promise. Real missions close the gap by comparing with instruments on the ground, and correct what's left.

Heat belongs in this list too. If the air is 1 K warmer than you thought, all the way up, you read 0.23 % less methane. It's the same backward pass, for one more number.

(ftm-line-by-line-step-4)=
### Step 4: Measure the lines better

The same gradient tells you what to do about it: it ranks the lines. We take the 120 that matter most and measure them in a laboratory. It's a made-up one, so that we know the truth.

- **The cell.** A tube with 2 × 10¹⁹ molecules of methane per cm², half of what the atmosphere holds, mixed with air at 296 K. We measure at 0.05, 0.3 and 1 atm.
- **The light.** It's a much better spectrometer than a satellite's, with a sample every 0.01 cm⁻¹ and a noise of 0.2 %.
- **The fit.** It looks for the 120 strengths and the 120 widths and knows everything else exactly, so this is a best case. It starts from HITRAN, with its error bars as the prior. The derivatives come from JAX, and five rounds of Gauss–Newton are enough.

::::{figure}
:label: fig-ftm-line-by-line-lab

:::{anywidget} figures/line_by_line.mjs
:css: figures/start.css

{
  "figure": "lab",
  "alt": "What the fit finds for the strength of 120 lines against the truth. Most dots lie on the diagonal with small error bars. A few lie off it, with long error bars: those are lines that hide behind a stronger neighbour"
}
:::

Point at a line, and look at the widths too.
::::

Half of the strengths are now known to 1.2 % or better, and two thirds to 2 %. The rest keep longer error bars, up to 15 %. The worst hide behind a stronger neighbour and only the sum of the two is known. That's fine: the satellite can't tell them apart either.

| | Error in the methane |
|:--|--:|
| before the cell, HITRAN's error bars | 2.7 % |
| from the 120 fitted lines, after | 0.06 % |
| from everything else: other lines, heat exponents, shifts | 0.16 % |
| both together | 0.17 % |

In our made-up world the errors of these 120 lines moved the methane by −4.8 %. After the fit, what's left of them moves it by +0.05 %.

Two things don't get better. The cell is at one temperature, so it says nothing about the heat exponents, and they are most of the 0.16 %. For those you have to cool it. And the cell only knows the strengths as well as you know how much methane is in it. A pressure gauge that is 1 % wrong makes *every* strength 1 % wrong, and by [](#ftm-line-by-line-eq-sum) the methane is 1 % wrong too. No number of lines averages that away.

(ftm-line-by-line-continuum)=
## Between the lines

So far all the absorption came from lines that end after 25 cm⁻¹. But water also takes light where it has no line close by. This smooth, weak rest is called the **continuum**. Part of it is the far feet of water's strong lines, which don't look like a Lorentz shape any more. Part of it may be pairs of water molecules that stick together for a moment. Nobody computes it from first principles in a forward model. Most models use the same curves, fitted to measurements and called MT_CKD [@mlawer2012]:

$$
\begin{aligned}
k_c &= r \; \frac{\rho}{\rho_0} \left[ x \, C_s + (1 - x) \, C_f \right] \\
C_s &= C_{296} \left( \frac{296}{T} \right)^{m} \\
r &= \nu \tanh \left( \frac{c_2 \, \nu}{2 \, T} \right)
\end{aligned}
$$ (ftm-line-by-line-eq-continuum)

Here $x$ is the share of water in the air, and $\rho / \rho_0$ is the density of the air relative to 296 K and 1013 hPa. $C_s$ is for water that meets water, and it's stronger in cold air: near 2.3 µm the exponent $m$ is about 5. $C_f$ is for water that meets other air. The factor $r$ holds the light that excited molecules give back, as in [7.1](#ftm-lines).

Look at the $x$ in front of $C_s$. The optical depth is $k_c$ times the amount of water, so this part grows with the *square* of the water. Three times the water is nine times the absorption.

::::{figure}
:label: fig-ftm-line-by-line-between-lines

:::{anywidget} figures/line_by_line.mjs
:css: figures/start.css

{
  "figure": "between_lines",
  "alt": "The light that the continuum of water takes between 1540 and 2500 nanometres. In standard air it's under 1 percent near 1650 nanometres and a few percent at 2317. With three times the water it reaches 17 percent at 2317. It takes everything near 1870"
}
:::

Make the air more humid.
::::

At 2.3 µm the continuum takes 3.7 % of the light in standard air. In air as wet as in the tropics, with three times the water, it takes 17 %, which is as much as all of methane's lines in our window. Near 1.65 µm it's 0.1 % and 0.5 %. That's an advantage of the window at 1.65 µm.

**Does it spoil the methane?** We leave the continuum out of the fit and put it in the truth:

::::{figure}
:label: fig-ftm-line-by-line-bend

:::{anywidget} figures/line_by_line.mjs
:css: figures/start.css

{
  "figure": "bend",
  "alt": "The error in the methane if the continuum is forgotten, near 2.3 micrometres. With a flat ground 0.37 percent in standard air and 1.5 percent with three times the water. With a ground that has a slope it's below 0.06 percent, and with a bend below 0.01"
}
:::

The ground of the fit gets more freedom from top to bottom.
::::

It depends on the ground. If the fit only knows one brightness for the whole window, it has to blame the methane, up to 1.5 % in humid air. As soon as the ground may have a slope, the error is below 0.1 %. The continuum is smooth, and the lines of methane aren't. So the fit takes the continuum for a slightly darker ground, and that's harmless for the methane.

It's not harmless for the ground. If you want the *brightness* itself, or if you compare two bands with a single number for each, you need the continuum.

:::{tip} One rule for both
The continuum is what was measured minus water's lines, and those were cut at 25 cm⁻¹. So a line list and a continuum are a pair: if you use MT_CKD, cut the lines at the same place, or you count the same light twice. MT_CKD also counts the low plinth that each line stands on at its cut, so we take that away from the lines before we add the continuum. Here it's an optical depth of only 0.0001.
:::

(ftm-line-by-line-code)=
## The code

The block has eight real lines, one layer of air and a small instrument. It runs in a few seconds, without a download:

:::{dropdown} One backward pass, from the methane to the lines
```python
import jax
import jax.numpy as jnp
from jax.scipy.special import wofz

jax.config.update("jax_enable_x64", True)

# the eight strongest lines of methane between 4310 and 4320 cm⁻¹, from HITRAN
nu0 = jnp.array([4311.140992, 4313.179651, 4314.185389, 4315.346713, 4315.684704, 4316.007801, 4316.040337, 4316.615233])
lines = {
    "strength": jnp.array([1.707e-21, 1.591e-21, 1.968e-21, 2.486e-21, 5.45e-21, 2.037e-21, 1.708e-21, 3.273e-21]),  # cm per molecule
    "width": jnp.array([0.0609, 0.0732, 0.0679, 0.0689, 0.067, 0.0668, 0.0686, 0.0666]),  # cm⁻¹ atm⁻¹
}
nu = jnp.arange(4305.0, 4325.0, 0.01)                     # cm⁻¹
pixels = jnp.arange(4307.0, 4323.0, 0.2)                  # cm⁻¹
blur = jnp.exp(-0.5 * ((nu - pixels[:, None]) / 0.2) ** 2)
blur /= blur.sum(1, keepdims=True)                        # (pixel, colour)
SIGMA, N = 0.0055, 1e20                                   # cm⁻¹; molecules cm⁻², there and back


def light(x, change):
    """What each pixel sees of x times the methane, with shares added to the list."""
    S = lines["strength"] * (1 + change["strength"])
    gamma = lines["width"] * (1 + change["width"]) * 0.8  # at 0.8 atm
    z = (nu[:, None] - nu0 + 1j * gamma) / (SIGMA * jnp.sqrt(2))
    k = (S * jnp.real(wofz(z))).sum(-1) / (SIGMA * jnp.sqrt(2 * jnp.pi))
    return blur @ jnp.exp(-x * N * k)                     # (pixel,)


still = {name: jnp.zeros(8) for name in lines}
y, by_gas = jax.jvp(lambda x: light(x, still), (1.0,), (1.0,))
s = jnp.linspace(-1, 1, pixels.size)
H = jnp.column_stack([by_gas, y, y * s])                  # methane, brightness, slope
gain = jnp.linalg.pinv(H)[0]                              # (pixel,)

# the methane that you'd read if the true lines were not the listed ones
read = lambda change: 1 + gain @ (light(1.0, change) - y)
slopes = jax.grad(read)(still)                            # one backward pass
for name, slope in slopes.items():
    print(f"{name:8s}", " ".join(f"{v:+.3f}" for v in slope), f"  sum {slope.sum():+.3f}")
```
:::

The strengths add up to +1.000, as they have to. The line at 4315.68 cm⁻¹ carries a quarter of the total by itself.

To use this for a real spectrum you need all the lines, all the layers and `jax.checkpoint` around each block of the sum. The full version is `lines.py` and `fit_backwards.py` in the report. `radtrax` itself works from tables, and its gradients go back to the gas, the temperature and the pressure, but not to the lines.

(ftm-line-by-line-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| small errors, so that a straight line will do | a strength is wrong by tens of percent | the real shift is a bit different from the gradient's | put the changed list into the full fit |
| HITRAN's classes are standard deviations | always, they are ranges | a budget that is too large or too small | the error bars of the original measurement |
| each line errs by itself | lines come from the same experiment | an error closer to the "same way" column | a covariance between the lines |
| the laws are right and only their numbers are wrong | line mixing, speed-dependent shapes | something left over that no list can fit | a better shape first, then fit the numbers |
| the continuum is known | dry windows, where it's hard to measure | darker ground than there is | let the fit scale it |

If you remember one thing: **the noise averages out and the list doesn't, and one backward pass tells you which lines to measure again.**

The spectrum is done. With the slab of [chapter 8](#ftm-ch8) and these cross-sections, [chapter 9](#ftm-ch9) stacks up the layers and builds the whole path of the light.

(ftm-line-by-line-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\boldsymbol{\theta}$ | the numbers of the list that we doubt | $\mathbb{R}^{9812}$ | mixed |
| $\delta\theta_l$ | how wrong one of them may be | $\mathbb{R}_{>0}$ | as $\theta_l$ |
| $S_l$ | the strength of line $l$ | $\mathbb{R}_{>0}$ | cm per molecule |
| $k$, $k_c$ | the cross-section of the lines, and of the continuum | $\mathbb{R}_{\geq 0}$ | cm² per molecule |
| $N_j$ | the methane of layer $j$ | $\mathbb{R}_{>0}^{39}$ | molecules cm⁻² |
| $\tau$ | the optical depth, straight up | $\mathbb{R}_{\geq 0}$ | — |
| $A$ | the length of the path, in columns | 2.41 | — |
| $B_i(\nu)$ | what channel $i$ sees, with area one | $\mathbb{R}_{\geq 0}$ | cm |
| $y_i$ | the light of channel $i$, over the light without gas | $\mathbb{R}^{150}$ | — |
| $\hat{x}$ | the methane that the fit reads, as a multiple of the truth | $\mathbb{R}$ | — |
| $g_i$ | what channel $i$ adds to the methane | $\mathbb{R}^{150}$ | — |
| $\mathbf{H}$ | how the light changes with the methane, the water and the ground | $\mathbb{R}^{150 \times 6}$ | — |
| $\epsilon$ | the error in the methane from the list | $\mathbb{R}_{\geq 0}$ | — |
| $x$ | the share of water in the air | $[0, 1]$ | — |
| $\rho / \rho_0$ | the density of the air, over that at 296 K and 1013 hPa | $\mathbb{R}_{>0}$ | — |
| $m$ | how the water-water part changes with heat | $\mathbb{R}_{>0}$ | — |
| $C_s$, $C_{296}$, $C_f$ | the curves of the continuum: water with water, the same at 296 K, and water with air | $\mathbb{R}_{\geq 0}$ | cm² per molecule, per cm⁻¹ |
| $r$ | the correction for light that is given back, times $\nu$ | $\mathbb{R}_{>0}$ | cm⁻¹ |

:::

:::{dropdown} Words

- **Line by line**: adding up all lines at each colour, with no shortcut.
- **Adjoint**, or reverse mode: going back through a computation once, to get the derivative of one output with respect to every input.
- **Checkpoint**: forgetting an intermediate result and computing it again when the backward pass needs it.
- **Gain**: how much a change of the light changes what the fit reads.
- **Systematic error**: an error that is the same in every measurement, so that averaging doesn't help.
- **Continuum**: the smooth absorption of water between its lines.
- **MT_CKD**: curves of that absorption, fitted to measurements, version 4.3 here.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-spectroscopy/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-spectroscopy). The continuum is © Atmospheric and Environmental Research, Inc., 2022, free for research.
