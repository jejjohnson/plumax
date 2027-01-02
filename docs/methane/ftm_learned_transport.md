---
title: "6.5 · Teach a network to carry the gas"
subtitle: "Follow the methane · the gas in the wind"
short_title: "6.5 Learn the transport"
description: "We train four networks to copy a grid model on boxes that are four times larger. The one with the best gas has the worst slopes, and it finds leaks worst. And in stronger gusts an old scheme is the only one that never fails."
label: "ftm-learned-transport"
date: "2027-01-02"
keywords: ["methane", "emulator", "surrogate model", "adjoint", "footprint", "neural network", "JAX", "inversion"]
---

+++ {"part": "abstract"}

To find a leak you have to run a transport model again and again. So people train networks to copy it. We train four of them, on a small flat grid, in boxes that are four times larger. Three of them get the gas of a new wind to about 16 %, where an old-fashioned scheme on the same boxes is 30 % off. But finding a leak needs the *slopes*: how does a reading change if a leak changes? Here the plain network that was trained on gas alone is 39 % off, worse than the old scheme. Two things repair this: show it some slopes too, or build it so that it can only move gas. Then we make the gusts twice as strong, and every network fails in some winds. The old scheme doesn't.

+++

(ftm-learned-transport-problem)=
## The problem

In [6.4](#ftm-five-models) we sent one leak through five models. The better ones are slow. And we rarely need a model only once. To find out who leaks, and how much, we have to ask it "what if this one leaked more?" again and again.

So people train a network to do what the slow model does. It's called an emulator. You run the slow model a few hundred times, and let the network learn what comes out. Weather centres do this with years of their own forecasts, and the networks are very good at it.

But a forecast is only half of what we need. We want to go *backwards*, from the gas to the leak. For this we need to know how the reading of a sensor changes if a leak somewhere gets a bit larger. That's the **slope** of the model. In oceanography you'd call it the adjoint, and for gas it's a footprint ([24.1](#ftm-footprint)). With JAX we get the slope of any network for free. Nobody tells us whether it's the right one.

**If a network gets the gas right, does it also know where the gas came from?**

### Running example: nine sites and twelve sensors

A compressor station leaks 1,500 kg/h, somewhere on a map of 4.8 by 4.8 km. Later there are nine sites, all leaking, with twelve sensors scattered at random. We only look at the map from above, and the wind has swirls of a few hundred metres to a few km in it, which change within half an hour.

(ftm-learned-transport-idea)=
## The idea

**ELI5: a parrot and a cook.** You show two pupils a thousand plates of soup and say what's in them. One learns what each soup looks like. He can describe a new soup quite well. But ask him "what changes if I add a spoon of salt?", and he has no idea, because he only ever looked at finished plates. The other one learned what each step does: cut, stir, add. She can answer, because salt is one of the steps.

Training on pictures of gas makes parrots. There are two ways out. You can also show them the answers to "what if", or you can build the network so that it can only learn steps that make sense.

:::{prf:algorithm} Copy a transport model
:label: ftm-learned-transport-alg

**Input:** a model that you trust, winds, a box size.

1. Run the model for many winds and leaks. Keep the gas in boxes after each minute, and a few footprints ([Step 1](#ftm-learned-transport-step-1)).
2. Let the network make one step of a minute, and train it on *whole runs*, so that it feels its own mistakes ([Step 2](#ftm-learned-transport-step-2)).
3. Build in what you know: no gas gets lost, and twice the leak is twice the gas ([Step 3](#ftm-learned-transport-step-3)).
4. Check the gas on new winds. Then check the slopes ([Step 4](#ftm-learned-transport-step-4)).
5. Try winds unlike those of the training ([Step 5](#ftm-learned-transport-step-5)).
6. Use it for the job you need it for, next to a plain model that's as fast ([Step 6](#ftm-learned-transport-step-6)).
:::

(ftm-learned-transport-copy)=
## Four pupils and a teacher

(ftm-learned-transport-step-1)=
### Step 1: The teacher

The teacher is a grid like in [6.1](#ftm-boxes), seen from above: 96 by 96 cells of 50 m, and steps of 6 s. The wind has a mean of 2 to 5 m/s, and swirls about as strong as those of [6.3](#ftm-large-eddies). Write the gas after minute $t$ as $C_t$ and the leak as a map $q$. Then a step of the teacher is

$$
C_{t+1} = A(\mathbf{u}_t)\, C_t + q\, \Delta t
$$

$A$ is a huge matrix that only depends on the wind. So the gas is *linear* in the leak: two leaks give the sum of their plumes, and twice the leak gives twice the gas.

Now ask the other way round. What does the reading of a sensor, $y = \mathbf{e}^\top C_T$, owe to each place? Follow the matrices backwards:

$$
\frac{\partial y}{\partial q} = \Delta t \sum_{t} A_{t+1}^\top \cdots A_{T-1}^\top\, \mathbf{e}
$$

That's the footprint. You start with a one at the sensor, and blow it upwind. `jax.vjp` does this for us, and one backwards run costs as much as a few forward runs (here five to eight, see [Step 7](#ftm-learned-transport-step-7)). We checked it: footprint times leak is the reading, to the seventh digit.

(ftm-learned-transport-step-2)=
### Step 2: The pupils

The pupils only see boxes of 200 m and steps of one minute. They get the mean wind through each wall of a box. Everything smaller is hidden from them, and that's what they must learn to make up for.

| Pupil | What goes in | What it's trained on |
|---|---|---|
| copy of the gas | gas, wind, leak | the gas |
| copy of gas and slopes | gas, wind, leak | the gas, and footprints of four sensors |
| copy by walls | only the wind | the gas |
| copy by shares | only the wind | the gas |

All four are small nets of four layers that look at the neighbours. They saw 256 winds, each with two leaks, over 12 minutes, in 2,000 rounds. The second one starts from the finished first one, and gets 600 rounds more, with slopes. The test is 24 new winds over 30 minutes.

(ftm-learned-transport-step-3)=
### Step 3: Two networks that only move gas

The other two pupils never see the gas. They look at the wind, and say how gas moves in it. Both get a head start: before any training they already carry the gas along with the mean wind, and the network only corrects that. The first two have to find out for themselves that gas goes where the wind blows. So we can't say how much of what follows comes from the form of a network, and how much from the head start. The two differ in how much we forbid.

**By walls.** This one guesses, for each wall of a box, which part of the gas in the boxes nearby goes through in the next minute:

$$
F = F_\text{wind} + \sum_{b\, \in\, \text{nearby}} w_b(\mathbf{u})\, C_b
$$

Here $F_\text{wind}$ is what the mean wind sweeps through the wall. What leaves one box through a wall enters the next one. It's a closure like in [6.2](#ftm-closures), only learned, and with more freedom than one $K$. Whatever it learns, two things are always true. No gas gets lost. And twice the leak is twice the gas, because neither part knows about the gas.

**By shares.** This one says for each box where its gas will be a minute later: so much stays, so much goes one box east, so much two boxes east and one north. There are 49 boxes that it can reach. Call the share that goes from box $b$ to box $a$ $P_{ab}$:

$$
\begin{aligned}
C_{t+1,\,a} &= \sum_{b\, \in\, \text{nearby}} P_{ab}(\mathbf{u}_t)\; C_{t,\,b} \\
P_{ab} &\ge 0, \quad \sum_a P_{ab} = 1
\end{aligned}
$$

A softmax at the end of the network makes sure of the last line. You know $P$ from statistics: it's the transition matrix of a Markov chain. It's also what particles do in [5.1](#ftm-eddy-memory), told for boxes instead of single particles. This one can never have less than no gas in a box, and in no wind can the gas grow out of hand.

That safety has a price. If you work with ocean models you know it from their advection schemes: a linear scheme that never goes below zero is at most of first order, so it smears (a form of Godunov's theorem). A network can't get around a theorem.

There's also a fifth one without a network: the teacher's own scheme on the boxes of 200 m. Its only free number is a $K$ for the swirls that it can't see, and we picked it on 12 other winds (5 m² s⁻¹). If the networks can't beat that one, we've wasted our time.

(ftm-learned-transport-test)=
## The test

::::{figure}
:label: fig-ftm-learned-transport-copies

:::{anywidget} figures/learned_transport.mjs
:css: figures/start.css

{
  "figure": "copies",
  "alt": "Maps of the gas from one leak after half an hour. The fine grid shows a bent and ragged plume. The same scheme on boxes of 200 metres gets its place right but spreads it out. Three of the networks look nearly like the fine grid, and the one that works by shares is a bit paler."
}
:::

One leak after half an hour, in winds that no copy has seen.
::::

::::{figure}
:label: fig-ftm-learned-transport-minutes

:::{anywidget} figures/learned_transport.mjs
:css: figures/start.css

{
  "figure": "minutes",
  "alt": "The gas of the five models is off by 20 to 38 percent after one minute. From 10 minutes on the copy of the gas, the copy of gas and slopes and the copy by walls stay near 20 percent, the same scheme on boxes near 30 percent, and the copy by shares goes up to 33 percent."
}
:::

How far the gas is off, minute by minute, with all winds in one pot. The training runs stopped after 12 minutes.
::::

In a usual new wind, the copy of the gas is 14 % off after half an hour (that's the median of 24 winds), the one by walls 16 %, and the one of gas and slopes 18 %. The old scheme on the same boxes is 30 % off. (In the figure the numbers are a bit higher, because the winds with the worst errors count more there.) So the networks did learn something about what happens inside a box. And it lasts: the training runs were 12 minutes long, and after 30 minutes the three are no worse. The one by shares pays for its safety, as the theorem said. It gets 26 %, and it smears a bit more with each minute.

If you stopped here, you'd take the first one. It has the best gas, and it's the simplest to train.

(ftm-learned-transport-step-4)=
### Step 4: Now ask for the slopes

::::{figure}
:label: fig-ftm-learned-transport-prints

:::{anywidget} figures/learned_transport.mjs
:css: figures/start.css

{
  "figure": "prints",
  "alt": "Maps of where a leak would raise the reading of one sensor after half an hour. The fine grid shows a narrow fan against the wind. The copy of the gas has a fan of the right shape with the wrong strength and some patches below zero. The copies of gas and slopes and by walls look like the fine grid, and the one by shares is smoother."
}
:::

The footprint of one sensor. Go through the models.
::::

The dark fan shows where a leak would be felt. The copy of the gas has found the fan too, but it's too strong in some places and too weak in others. In a few boxes it's even below zero. It says that a leak *there* would take gas away from the sensor. Nothing in its training told it that this is nonsense, because nobody ever asked. (The old scheme has such spots too, close beside the fan. It draws straight lines through the gas, and they overshoot at the edges. Only the one by shares has none.)

::::{figure}
:label: fig-ftm-learned-transport-both

:::{anywidget} figures/learned_transport.mjs
:css: figures/start.css

{
  "figure": "both",
  "alt": "A dot for each model and wind, with the error of the gas to the right and the error of the slopes upwards. The dots of the copy of the gas lie far above the dashed line, with gas off by 9 to 47 percent and slopes by 30 to 64 percent. The dots of the other four lie around the line."
}
:::

Each dot is one wind: the gas to the right, the slopes upwards.
::::

| Off by (the median of 24 winds) | Gas | Slopes |
|---|---|---|
| same scheme on boxes | 30 % | 31 % |
| copy of the gas | 14 % | 39 % |
| copy of gas and slopes | 18 % | 19 % |
| copy by walls | 16 % | 19 % |
| copy by shares | 26 % | 28 % |

**The copy with the best gas has the worst slopes.** From its error in the gas you'd never guess it. The one that also saw footprints is twice as good there, and its gas is only a bit worse.

Now look at the two that only move gas, by walls and by shares. Nobody showed them a footprint, and still their slopes are nearly as good as their gas. That's no luck. For a linear model, all the gas and all the footprints are in one matrix: each leak is a column, and each sensor is a row. If the columns are right, the rows are right. A network that isn't linear has no such matrix. Double the leak, and the copy of the gas misses twice the gas by 18 %.

None of them gets the slopes to 5 %, which is what [plumax#95](https://github.com/jejjohnson/plumax/issues/95) asks for. We don't think that larger networks would do it on these boxes. A copy only knows how much gas is in a box of 200 m, and not in which corner. That's lost, and no network can learn it back.

(ftm-learned-transport-step-5)=
### Step 5: Other winds

The training winds had swirls about as strong as those of a warm afternoon. Now we make them twice as strong, and change nothing else.

| Off by, and in how many of 24 winds by more than 100 % | Gas | Slopes |
|---|---|---|
| same scheme on boxes | 34 %, 0 | 35 %, 2 |
| copy of the gas | 55 %, 6 | 62 %, 6 |
| copy of gas and slopes | 63 %, 7 | 49 %, 4 |
| copy by walls | 28 %, 5 | 65 %, 8 |
| copy by shares | 40 %, 1 | 52 %, 0 |

Look at the gas first. The copy by walls is the best one in 11 of these 24 winds, and the worst one in 6. In one of them its gas is off by a factor of 400. Some of its boxes give away more gas than they have. Then they have less than none, and the next minute makes it worse. It never loses a gram, and it's still useless. By shares this can't happen, and its worst wind is 109 % off.

For the slopes it's worse. The copy by walls was among the best in usual winds, and here it's the worst. **Only the old scheme is nearly as good as before.** It doesn't know any weather. It only knows that gas goes where the wind blows, and that's as true in a storm. (It has its limits too. In two winds the gusts carry gas further in a step than the scheme can take, and its slopes go wrong.)

You see trouble coming if you look at the wind first. In training the swirls had a strength of 1 m/s in each direction. If yours have much more, don't ask the network.

(ftm-learned-transport-step-6)=
### Step 6: Nine sites

Now the job that all this is for. Nine sites leak, each with its own rate, and twelve sensors read the gas after 10, 20 and 30 minutes, with 5 % noise. We look for the rates with Gauss–Newton: ask the model for the readings and the slopes, move the rates, and repeat. Before it sees any sensor, the fit believes that each site lets go 1,500 kg/h, give or take as much. Readings come from the teacher, and each pupil is used as the model.

::::{figure}
:label: fig-ftm-learned-transport-sites

:::{anywidget} figures/learned_transport.mjs
:css: figures/start.css

{
  "figure": "sites",
  "alt": "Two bars for each of nine sites, what it lets go and what a model finds. With the fine grid the bars agree at nearly all sites. With the copies and the old scheme many sites are off by several hundred kilograms per hour, and a few are found below zero."
}
:::

What each site lets go, and what we find with each model.
::::

We tell each fit how wrong its model usually is (on those 12 other winds), so that it doesn't trust the sensors more than it should. When we left this out, the copies got worse by half or more.

| Model in the fit | A single site is off by | Sites below zero, of 216 | All nine together off by |
|---|---|---|---|
| fine grid | 110 kg/h | 1 | 2 % |
| same scheme on boxes | 490 kg/h | 3 | 11 % |
| copy of the gas | 640 kg/h | 18 | 13 % |
| copy of gas and slopes | 470 kg/h | 14 | 14 % |
| copy by walls | 350 kg/h | 4 | 9 % |
| copy by shares | 460 kg/h | 3 | 8 % |
| no sensors at all, 1,500 for each | 755 kg/h | 0 | 26 % |

(Medians over all winds.)

Here the order changes once more. The copy of the gas had the best gas, and it finds the sites *worst*. For a single site it isn't much better than the last row, which doesn't look at any sensor. With slopes in the training the usual site is as good as with the old scheme, but there are more bad misses, and more sites below zero. That's probably because nine leaks at once is more gas than either of them has ever seen. The copy by walls doesn't care about the number of leaks, and it's the only one that's clearly better than the old scheme.

And look at the first row. With the same twelve sensors and the same noise, the fine grid is three times better than the best copy. The model is the weak part here, not the sensors. For all nine together even the worst one is off by only 14 %, partly because what one site gets too much its neighbour gets too little. But most copies find a bit too little in total.

(ftm-learned-transport-step-7)=
### Step 7: Is it worth it?

Half an hour of wind, on four cores:

| Model | The gas | One footprint |
|---|---|---|
| fine grid | 10 ms | 82 ms |
| fine grid, with checkpoints | 9 ms | 57 ms |
| same scheme on boxes | 0.3 ms | 2 ms |
| copy of the gas | 31 ms | 70 ms |
| copy by walls | 39 ms | 42 ms |
| copy by shares | 63 ms | 64 ms |

Look at the first column. **Our copies are slower than what they copy.** They have a sixteenth of the boxes and a tenth of the steps, but each step goes through four layers with 16 channels. Our teacher is a flat grid that fits into the processor's fast memory. That makes it good for learning how copies fail, because we can check everything. But nobody needs a copy of it.

It looks different with an expensive teacher. The grid of [6.4](#ftm-five-models) took 11 seconds for one map, so there a copy like ours would win by a factor of a few hundred. What about the large eddies of [6.3](#ftm-large-eddies), with their 18 minutes for an hour? Most of that goes into making the *wind*, and our copies need the wind as an input. To replace such a run, a network would have to learn the wind too. And whatever the teacher is, you have to run it a few hundred times first, and the copy has to pass the tests of Steps 4 and 5.

The checkpoints are a free gift. To run a model backwards, JAX keeps what it worked out in every step on the way: 76 MB here. With `jax.checkpoint` around each minute it keeps only the start of each minute, and works out the rest again on the way back. That takes 3 MB, and here it's even faster, probably because moving memory around costs time too. (Our teacher is linear in the gas, so by hand you could do it with the winds alone. JAX doesn't know that.) If your teacher is too large to run backwards, try this before you train a network.

So our order is: run the teacher backwards if you can. If you can't, take the same scheme on larger boxes. If that isn't good enough, train a network that can only move gas, and keep the old scheme beside it for the days that aren't like the training.

(ftm-learned-transport-code)=
## The code

plumax has no emulator for its grid yet ([plumax#95](https://github.com/jejjohnson/plumax/issues/95)), so here's a small one from scratch, with the teacher in it. It trains a plain net and one that shares out, on a smaller map and for ten minutes of wind. It takes about a minute and a half on four cores.

:::{dropdown} A teacher and two pupils
```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

N, T, D, DT = 64, 4, 50.0, 6.0                    # fine cells, cells in a box, m, s
M, BOX, MINUTE = N // T, D * T, 60.0              # boxes, m, s
roll, rng = jnp.roll, np.random.default_rng(0)
boxes = lambda f: f.reshape(M, T, M, T).mean((1, 3))


def winds():
    """A mean wind and swirls that neither make nor lose air, on the walls of the cells."""
    k = np.fft.fftfreq(N, 1 / N)
    size = np.hypot(k[:, None], k[None])
    shape = np.where((size > 1) & (size < 12), np.maximum(size, 1) ** -2.3, 0)
    psi = np.fft.ifft2(np.fft.fft2(rng.normal(size=(N, N))) * shape).real
    u, v = psi - np.roll(psi, 1, 0), np.roll(psi, 1, 1) - psi
    return jnp.stack([u, v]) / np.std(u) + jnp.array([3.0, 0.0])[:, None, None]


def teacher(w, q, steps=10):
    """The fine model: ten minutes, and the gas in boxes after each. Linear in the leak q."""
    def step(c, _):
        for axis, flow in ((1, w[0]), (0, w[1])):
            s = flow * DT / D
            a, b = roll(c, -1, axis), roll(c, 1, axis)
            ahead, back = c + (1 - abs(s)) * (a - b) / 4, a - (1 - abs(s)) * (roll(a, -1, axis) - c) / 4
            flux = s * jnp.where(s > 0, ahead, back) - 10 * DT / D**2 * (a - c)
            c = c - flux + roll(flux, 1, axis)
        return c + jnp.repeat(jnp.repeat(q, T, 0), T, 1) * DT / MINUTE, None
    def minute(c, _):
        c, _ = jax.lax.scan(step, c, None, 10)
        return c, boxes(c)
    return jax.lax.scan(minute, jnp.zeros((N, N)), None, steps)[1]


def on_boxes(w):
    u = w[0][:, T - 1 :: T].reshape(M, T, M).mean(1)
    return jnp.stack([u, w[1][T - 1 :: T].reshape(M, M, T).mean(2)])


square = lambda r: [(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1)]


class Net(eqx.Module):
    layers: list
    shares: bool = eqx.field(static=True)

    def __init__(self, shares, key):
        a, b = (2, 25) if shares else (4, 1)      # what goes in, what comes out
        keys, sizes = jax.random.split(key, 3), ((a, 24), (24, 24), (24, b))
        self.layers = [eqx.nn.Linear(9 * i, o, key=k) for (i, o), k in zip(sizes, keys)]
        self.shares = shares

    def __call__(self, c, w, q):
        x = w / 3 if self.shares else jnp.concatenate([c[None], w / 3, q[None]])
        for n, layer in enumerate(self.layers):   # each layer sees a box and its eight neighbours
            x = jnp.concatenate([roll(x, by, (1, 2)) for by in square(1)])
            x = jnp.einsum("oi,iyx->oyx", layer.weight, x) + layer.bias[:, None, None]
            x = jax.nn.silu(x) if n < 2 else x
        if not self.shares:
            return c + q + 0.1 * x[0]             # anything may happen to the gas
        share = jax.nn.softmax(x, 0)              # where each box's gas goes: 25 positive shares, sum 1
        moved = share * (c + q / 2)               # new gas is halfway through its first minute
        return q / 2 + sum(roll(m, by, (0, 1)) for m, by in zip(moved, square(2)))


def copy(net, w, q):
    step = lambda c, _: (net(c, w, q),) * 2
    return jax.lax.scan(step, jnp.zeros((M, M)), None, 10)[1]


spot = lambda a, b: jnp.zeros((M, M)).at[a, b].set(1.0)
fine = jnp.stack([winds() for _ in range(144)])
leaks = jnp.stack([spot(*rng.integers(0, M, 2)) + spot(*rng.integers(0, M, 2)) for _ in fine])
gas, coarse = jax.lax.map(lambda a: teacher(*a), (fine, leaks)), jax.vmap(on_boxes)(fine)
looks = jax.grad(lambda q, w, model: model(w, q)[-1, 8, 12])      # which leaks does this box feel?
miss = lambda a, b: float(jnp.sqrt(((a - b) ** 2).sum() / (b**2).sum()))

for shares in (False, True):
    net = Net(shares, jax.random.PRNGKey(1))
    adam = optax.adam(optax.cosine_decay_schedule(3e-3, 300))
    state = adam.init(eqx.filter(net, eqx.is_array))

    @eqx.filter_jit
    def better(net, state, pick):
        loss = lambda n: ((jax.vmap(lambda w, q: copy(n, w, q))(coarse[pick], leaks[pick]) - gas[pick]) ** 2).mean()
        move, state = adam.update(eqx.filter_grad(loss)(net), state)
        return eqx.apply_updates(net, move), state

    for _ in range(300):
        net, state = better(net, state, rng.integers(0, 128, 8))
    test = range(128, 144)                        # winds that it hasn't seen
    says = jnp.stack([copy(net, coarse[i], leaks[i])[-1] for i in test])
    mine = jnp.stack([looks(leaks[i], coarse[i], lambda w, q: copy(net, w, q)) for i in test])
    real = jnp.stack([looks(leaks[i], fine[i], teacher) for i in test])
    print("shares" if shares else "plain ", f"gas off by {miss(says, gas[128:, -1]):.0%}, slopes by {miss(mine, real):.0%}")
```
:::

It prints

```text
plain  gas off by 64%, slopes by 59%
shares gas off by 37%, slopes by 35%
```

Both had the same short training, 300 rounds with 128 winds, against the 2,000 rounds with 256 winds of the page. The plain one still has to find out that gas moves with the wind and doesn't vanish. The one by shares can't lose gas, and can only move it to boxes nearby, so it has less to learn. And its slopes come for free.

(ftm-learned-transport-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| good gas means good slopes | the network has the gas as an input | footprints with the wrong strength, and leaks below zero | train on slopes too, or build the network so that it's linear |
| no gas lost means it can't go wrong | gusts stronger than in training | gas that grows without end | shares, or an old scheme |
| new winds look like the training | a stormier day, another season | errors that grow every minute | train on a wider range, and warn outside it |
| the gas doesn't change the wind or itself | hot plumes, chemistry | twice the leak isn't twice the gas | give the gas back to the network, and train on slopes |
| the copy is much cheaper | the teacher is small | no gain | use the teacher |
| the teacher is right | always a bit wrong | a perfect copy of its mistakes | real releases ([6.2](#ftm-closures), [6.4](#ftm-five-models)) |

If you remember one thing: **a copy that gets the gas right can still be wrong about where it came from. Test the slopes before you look for leaks with it, and test both in a wind that it hasn't seen.**

That was the last model of this part. Next comes the light: [chapter 7](#ftm-ch7).

(ftm-learned-transport-words)=
## Words and symbols

:::{dropdown} Words

- **Emulator**: a network that's trained to do what a slower model does.
- **Teacher, pupil**: the slow model, and the network that copies it.
- **Slope, adjoint, footprint**: how much a reading changes if the leak at a place gets larger. For a leak in kg m⁻² s⁻¹ and gas in kg m⁻² it's in s.
- **$C_t$**: the gas in each box after minute $t$, in kg m⁻².
- **$q$**: the leak in each box, in kg m⁻² s⁻¹.
- **$A$**: what a minute of wind does to the gas.
- **$\mathbf{e}$**: a one at the sensor's box, and zero elsewhere.
- **$w_b$**: which part of the gas in box $b$ goes through a wall in a minute. **$F$** is their sum.
- **$P_{ab}$**: which share of the gas in box $b$ is in box $a$ a minute later.
:::

The runs and the drawing code are in GeoBench, in [`reports/ftm-large-eddies/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-large-eddies).
