---
title: "21.4 · No slopes? Ask a crowd"
subtitle: "Follow the methane · how much?"
short_title: "21.4 Ask a crowd"
description: "Fit a leak with a model that you can only run, not open. Fifty guesses go in, fifty pictures come out, and their scatter replaces the slopes. Then a simulator of torn gas goes into the box, and the error bars start to hold."
label: "ftm-no-slopes"
date: "2027-01-01"
keywords: ["methane", "ensemble Kalman inversion", "derivative-free", "ensemble smoother", "ensemble collapse", "calibration"]
---

+++ {"part": "abstract"}

Every fit so far asked our model: "if I turn the plume a little, what changes?" JAX answers that for us. Most models can't. They're large programs in Fortran, and all you can do is run them. So run them fifty times, with fifty different guesses, and look at which guesses go with which pictures. That's enough: for our smooth plume, fifty guesses end within about 4 % of the fit with slopes. And there's a bonus. Now we may put *any* simulator into the box, also one that tears the gas in a new way each time. Its bars hold the truth in 81 % of the cases when they promise 80 %, where the smooth fit holds it in 35 %. But only if you tell the crowd three numbers about the picture, and not two thousand.

+++

(ftm-no-slopes-problem)=
## The problem

This chapter fits a model to what was measured: to the light in [21.1](#ftm-one-fit), to a whole morning in [21.2](#ftm-changing-leak), to two satellites in [21.3](#ftm-two-satellites). Each time we needed **slopes**, which say how the picture changes if the leak changes a little. Our models are written in JAX, so slopes come for free.

Now think of the model that your colleague has. An ocean model, say, with twenty years of Fortran in it. You can set the wind stress and press start. Nobody will write you its adjoint by Friday. And still people fit such models to altimeter data every day, with an ensemble Kalman filter: run the model many times, each time a little different, and let the runs tell you what goes with what.

**Can we find a leak with a model that we can only run?**

### Running example: a compressor station

It's the picture of [20.1](#ftm-fit-plume): a simulated leak of 1,500 kg/h in a wind of 3 m/s, torn by eddies, on real desert. There, the fit with slopes ended at 1,940 kg/h and claimed 3 %. We know both flaws of that fit by now. It's too high, and it's far too sure.

(ftm-no-slopes-idea)=
## The idea

**ELI5: hot and cold.** Fifty children look for a hidden ball in the dark. Nobody knows the way. But each one can shout how warm it is where they stand. After one round of shouting you know a lot: on the left they say "cold", on the right "warmer". So everyone takes a step to the right, and you shout again.

The children are **guesses** $\mathbf{x}_i$: a size of the leak, a direction, a width and so on. What they shout is a picture $\mathbf{g}_i$, what our model makes of that guess. And what we learn from a round is a **covariance**: when the guess goes up, which cells of the picture go up with it?

$$
\mathbf{x}_i \leftarrow \mathbf{x}_i + \mathbf{C}_{xg} \left( \mathbf{C}_{gg} + \alpha \mathbf{R} \right)^{-1} \left( \mathbf{y}_i - \mathbf{g}_i \right)
$$

Read it from the right. $\mathbf{y}_i - \mathbf{g}_i$ is the miss: the real picture (with a bit of extra noise, new for each guess) minus the picture of this guess. $\mathbf{C}_{gg}$ and $\mathbf{R}$ say how much of the miss to believe, where $\mathbf{R}$ is the noise of the picture. And $\mathbf{C}_{xg}$ turns the miss in the picture into a step in the guess. Both $\mathbf{C}$ are counted from the crowd. There's no slope anywhere in this rule.

:::{prf:algorithm} Fit with a crowd
:label: ftm-no-slopes-alg

**Input:** a picture, its noise, a program that turns a guess into a picture, and a rough idea of the answer.

1. Draw guesses from the rough idea, run the program on each, and read slopes off the crowd ([Step 1](#ftm-no-slopes-step-1)).
2. Move each guess by the rule above, in $\alpha = 16$ small steps ([Step 2](#ftm-no-slopes-step-2)).
3. Check that the crowd is large enough ([Step 3](#ftm-no-slopes-step-3)).
4. Put a better simulator into the box ([Step 4](#ftm-no-slopes-step-4)).
5. Tell the crowd a few good numbers and not the whole picture ([Step 5](#ftm-no-slopes-step-5)).
:::

(ftm-no-slopes-fit)=
## Fit without slopes

(ftm-no-slopes-step-1)=
### Step 1: A slope out of a crowd

Take one cell of the picture, 1.5 km downwind and a little to one side of the plume. Each dot below is a guess: on the x-axis its direction, on the y-axis what the model says this cell reads.

::::{figure}
:label: fig-ftm-no-slopes-slope

:::{anywidget} figures/no_slopes.mjs
:css: figures/start.css

{
  "figure": "slope",
  "alt": "Fifty guesses as dots: the direction of the plume against the reading of one cell. A line through the dots has a slope of minus 80 ppm m per degree at one edge, where the exact slope at the best fit is minus 118, and 94 against 116 at the other"
}
:::

Two cells, one on each side of the plume. The dashed line is the slope that JAX gives.
::::

Turn the plume away from a cell and it reads less. Turn it towards the cell, and it reads more. The crowd sees that without asking anybody for a slope.

It isn't the *same* slope, though: 80 ppm m per degree against 118 on one side, 94 against 116 on the other. The dots scatter, because the guesses also differ in their size and width. And the crowd is spread out, so it sees the slope over the whole spread and not at one point. That can even help. A crowd doesn't fall into every little hole on the way.

(ftm-no-slopes-step-2)=
### Step 2: Sixteen small steps

One big step would be wrong here, because the picture doesn't change in a straight line with the direction. So we let the picture in slowly. In each of 16 steps we pretend that its noise is larger, with 16 times the variance. If the picture changed in a straight line, sixteen such looks would be worth exactly one real one. Here it's close.

We borrow one thing from the fit with slopes: how large the noise $\mathbf{R}$ is.

::::{figure}
:label: fig-ftm-no-slopes-crowd

:::{anywidget} figures/no_slopes.mjs
:css: figures/start.css

{
  "figure": "crowd",
  "alt": "Fifty guesses, by their direction and their leak. Before the first step they're spread over almost 80 degrees and a factor of almost 300. After 16 steps they sit in one spot next to the fit with slopes"
}
:::

Move the slider. The orange dot is the fit with slopes from 20.1, and the dashed line is the truth.
::::

At the start the guesses are all over the place. After five steps they point the right way. After sixteen they sit on one spot, at 1,860 kg/h, and scatter by 3.3 %. The fit with slopes said 1,940 ± 3.3 %. So we get almost the same answer, *and* an error bar, which is just the scatter of the crowd.

It took 800 runs of the model. They don't wait for each other, though: within a step, all fifty can run at once.

(ftm-no-slopes-step-3)=
### Step 3: How many guesses?

::::{figure}
:label: fig-ftm-no-slopes-members

:::{anywidget} figures/no_slopes.mjs
:css: figures/start.css

{
  "figure": "members",
  "alt": "The leak that comes out, over the number of guesses. With 5 to 10 guesses crowds end between 490 and 2,150 kilograms per hour. From 20 on they end close to the fit with slopes at 1,940"
}
:::

24 crowds for each size. The band holds 8 of 10 of them.
::::

With 5, 7 or 10 guesses the answers are a lottery. From 20 on they're close, about 9 % off the fit with slopes, and with 50 a typical crowd is 4 % off.

Why does it break so suddenly? Look at the rule again. Each step adds a mix of the guesses that are *already there*. The crowd can only recombine itself. Our plume has six unknowns, so with five guesses there are directions in which nobody ever looks. And even with ten, a few are lost along the way.

That's the price, and it's worth knowing: **you need clearly more guesses than unknowns.** Six unknowns are easy. A rate for every five minutes, as in [21.2](#ftm-changing-leak), would need hundreds of guesses, and there a model that runs backwards wins. People who run weather models get around it by letting each place listen only to what's near. That trick is called localisation, and it has [its own tutorials](https://jejjohnson.github.io/vardax/notebooks/tutorials/).

(ftm-no-slopes-torn)=
## A better box

(ftm-no-slopes-step-4)=
### Step 4: Now tear the gas

So we get the old answer in a new way, flaws included. On the 200 test leaks of [20.1](#ftm-fit-plume-step-5), the smooth fit claims 5 % and its 80 % bars hold the truth in 35 % ([20.3](#ftm-posterior)). The reason is most likely the *shape*: real gas is torn, and smooth puffs aren't.

But the box doesn't care what's inside. So let's throw out the smooth plume and put in a simulator of torn gas. A guess goes in, and a picture comes out with eddies of its own and a piece of desert of its own. Run it twice with the same guess and you get two different pictures. No slope in the world will help you with that, and the crowd doesn't need one.

This crowd has an easier job than the last one. It only looks for the size of the leak: it's told the direction and the place, and it starts within 50 % of what a mask says. So one step is enough here, and not sixteen.

There's something nice about it. All the errors are now *inside* the box: the eddies, the ground, what the filter reads. So we don't have to write down $\mathbf{R}$ at all. The scatter of the fifty pictures is the error.

::::{figure}
:label: fig-ftm-no-slopes-station

:::{anywidget} figures/no_slopes.mjs
:css: figures/start.css

{
  "figure": "station",
  "alt": "The leak of the station. First guess from a mask: about 1,400 kilograms per hour, and wide. The crowd of smooth plumes: about 1,860 and very sure. The crowd of torn plumes: about 1,780, with a bar that holds the true 1,500"
}
:::

The same picture, seen by two boxes. The torn crowd has 200 guesses here.
::::

The smooth crowd is sure of itself, and wrong. The torn crowd says 1,760 ± 343 kg/h. It's still a bit high, but the truth is inside its bar.

We cheat a little here, and you should know where. The eddies in the box come from 200 plumes that we simulated, and the test plumes come from 200 *others* of the same kind. And all the ground is cut from the same desert. So the box knows what kind of eddies and what kind of ground to expect. In the real world your simulator would be wrong in some way of its own.

(ftm-no-slopes-step-5)=
### Step 5: Don't tell them everything

One question is left: what does the crowd get to see of the picture? All of it, surely?

::::{figure}
:label: fig-ftm-no-slopes-numbers

:::{anywidget} figures/no_slopes.mjs
:css: figures/start.css

{
  "figure": "numbers",
  "alt": "How often an 80 percent bar holds the truth, over how many numbers the crowd gets from each picture. With 1 or 3 numbers 74 to 85 percent. With 2,000 numbers zero, for any size of the crowd"
}
:::

Each point is 200 test leaks. The second button shows how long the bars are.
::::

No! Give the crowd three numbers, and its bars hold the truth in 81 % of the cases. Give it all 2,000 cells, and they hold it in 0 %. The bars shrink to nothing.

It's a familiar trap. We have fifty guesses and 2,000 cells. With so many cells, *some* mix of them goes along with the leak in these fifty runs, just by luck. It's like explaining fifty years of sea ice with 2,000 random time series: it always works, and it means nothing. So the crowd finds a perfect rule, believes it, and every guess jumps to the same value. More guesses push the problem away (the green line) but don't solve it.

Why was the crowd in Step 2 fine with all 2,000? There the same guess always gives the same picture, and we told it how large the noise is. Here each picture has eddies of its own, and the crowd takes their luck for a rule.

So cut the picture down to what matters. We take the gas downwind in three pieces of the way, each 1.5 km long. That's the mass per metre of [19.3](#ftm-flux-lines), only coarser. The middle answer is 0.96 times the truth, 8 of 10 lie between 0.73 and 1.40, and the bar is 24 % long. That's close to the scatter of 20 to 22 % that the fits of [20.1](#ftm-fit-plume-step-5) had.

Be careful with what we won, though. The answers themselves aren't better. With the smooth fit, 8 of 10 lie between 0.82 and 1.26, and with the mask that we started from between 0.79 and 1.33. What we won is a bar that you can believe.

We picked "three" after looking at this figure, so its 81 % is a little flattered. But one number would have given 83 %, so not much hangs on it.

(ftm-no-slopes-code)=
## The code

The rule is `eki_step` in gaussx. Around it goes a loop, and `run` can be any program that takes guesses and returns pictures. Here it's plumax's smooth plume, so that we can check against real slopes at the end.

:::{dropdown} A crowd of guesses finds a leak
```python
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from gaussx_infer import eki_step
from plumax.gauss_plume import ColumnPlume, PlumeGeometry

jax.config.update("jax_enable_x64", True)
SIZE, NOISE, WIND = 39.2, 1.3e-4, 3.0                     # m, kg m-2, m/s
x, y = np.meshgrid((np.arange(80) - 5) * SIZE, (np.arange(40) - 20) * SIZE)
pixels = jnp.stack([x.ravel(), y.ravel()], -1)
plume = ColumnPlume(initial_width=25.0, upwind_scale=10.0, pixel_size=SIZE)


@jax.jit
@jax.vmap
def run(guess):
    """One run of the model: log of the leak [kg/h], direction [rad], log of the width [m]."""
    shape = PlumeGeometry(jnp.zeros(2), guess[1], jnp.exp(guess[2]), 0.8)
    return jnp.exp(guess[0]) / 3600 / WIND * plume(pixels, shape)


def ensemble(run, seen, guesses, steps, rng):
    """Let a picture in, in many small steps. `run` may be any program: nobody asks it for slopes."""
    noise = lx.DiagonalLinearOperator(jnp.full(len(seen), NOISE**2))
    for _ in range(steps):
        # each guess is told a picture with its own noise, `steps` times as large in variance
        told = seen + np.sqrt(steps) * NOISE * rng.normal(size=(len(guesses), len(seen)))
        guesses = eki_step(guesses, run(guesses), seen, noise, dt=1 / steps, perturbed_obs=told)
    return np.asarray(guesses)


rng = np.random.default_rng(0)
truth = np.array([np.log(1500.0), 0.1, np.log(60.0)])
seen = np.asarray(run(truth[None]))[0] + NOISE * rng.normal(size=len(pixels))

for members in (4, 10, 50, 200):
    first = np.array([np.log(1000.0), 0.0, np.log(80.0)]) + [1.0, 0.2, 0.4] * rng.normal(size=(members, 3))
    last = ensemble(run, seen, first, steps=16, rng=rng)
    print(f"{members:3} guesses: {np.exp(last[:, 0].mean()):5.0f} kg/h ± {100 * last[:, 0].std(ddof=1):4.1f} %, "
          f"direction {np.degrees(last[:, 1].mean()):4.1f}° (true {np.degrees(truth[1]):.1f})")

# the slopes that JAX would have given, for the same picture
slopes = np.asarray(jax.jacfwd(lambda g: run(g[None])[0])(jnp.asarray(truth))) / NOISE
bar = np.sqrt(np.linalg.inv(slopes.T @ slopes + np.diag(1 / np.array([1.0, 0.2, 0.4]) ** 2))[0, 0])
print(f"with slopes, a bar of {100 * bar:.1f} %")
```
:::

With 4 or 10 guesses the answer is off by 20 %, and the crowd swears that it's good to 2 %. That's the dangerous part: a crowd that's too small doesn't look confused. It looks *certain*. With 50 it says 1,476 ± 1.4 %, and the slopes say that 1.2 % is right.

plumax has no function for this yet ([plumax#164](https://github.com/jejjohnson/plumax/issues/164) is where it would go), so the loop is on the page.

(ftm-no-slopes-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| many more guesses than unknowns | a field of 100 wells | a crowd that agrees on nonsense | more guesses, localisation, or a model with slopes |
| few numbers per picture | a random simulator, and you give it every cell | bars of almost zero | totals, sections, or a network that boils the picture down |
| guesses and pictures go together roughly in a line | two wells, and the leak is at one or the other | a crowd that ends in the middle, at neither | [20.4](#ftm-two-leaks) asks how many leaks there are |
| the eddies in the box are like the real ones | always a bit wrong | nothing at all | check against leaks that somebody measured |
| a run is cheap | a large-eddy simulation: hours | a long wait | an emulator in the box |

If you remember one thing: **a crowd gives you slopes and error bars for the price of running your model many times. But a small crowd is always sure of itself.**

That's the end of the chapter, and of this part. We started from a map of gas and a ruler, and ended with the light itself, a whole morning, two satellites and a box with anything in it. What we still don't know is *what* is leaking. That's [chapter 22](#ftm-ch22): what is on the ground?

(ftm-no-slopes-words)=
## Words and symbols

:::{dropdown} Words

- **$\mathbf{x}_i$**: guess number $i$: leak, direction, width, place.
- **$\mathbf{g}_i$**: what the model makes of that guess, as one list of numbers.
- **$\mathbf{y}_i$**: the real picture, with a bit of extra noise that's new for each guess.
- **$\mathbf{C}_{xg}$, $\mathbf{C}_{gg}$**: what goes with what, counted from the crowd.
- **$\mathbf{R}$**: the noise of the picture. **$\alpha$**: in how many steps we let it in.
- **Ensemble**: the crowd. **Member**: one guess.
- **Ensemble Kalman inversion**, or ES-MDA: this rule in many small steps.
- **Collapse**: all guesses end at the same value, and the bar is far too short.
- **Localisation**: each unknown listens only to what's near it.
:::

The fits and the drawing code are in GeoBench, in [`reports/ftm-one-model/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-one-model). The scene is © Planet Labs PBC, CC BY 4.0, and we cut it.
