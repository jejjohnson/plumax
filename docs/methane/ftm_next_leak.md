---
title: "26.4 · Wait time, occurrence, survival and hazard"
subtitle: "Follow the methane · how often a site leaks"
short_title: "26.4 How long until the next leak?"
description: "Three leaks a day: is it worth the drive, and how long will you wait? We turn a rate into a waiting time and a chance per shift, show what it costs to pretend that you know the rate, and check on 336 sources that every quiet day makes the next leak less likely."
label: "ftm-next-leak"
date: "2027-01-02"
keywords: ["methane", "persistency", "waiting time", "survival function", "hazard", "Poisson process", "Lomax", "leak detection and repair", "expected_wait_time"]
---

+++ {"part": "abstract"}

A rate is a number for a report. Somebody in a truck needs to know: how long will I wait, and what's the chance to see it in my shift? For a source with 2.7 leaks a day the mean wait is 9 hours, and an eight-hour shift sees a leak begin with a chance of 60 %. But we know this rate only from three plumes. Take that into account and the mean wait becomes 13 hours, since a few of the rates that fit are very slow. And if a leak lasts 10 hours and not 3.3, it's 35 hours. It also changes what a quiet spell means. With a known rate a quiet day tells you nothing. With an unknown one, it tells you that the rate is probably low. We check this on 336 sources in the Permian Basin. After a day on which a source was seen, the chance to see it on the next day with looks is 58 %. After one empty day it's 29 %, after two 11 %. Most of this fall comes out of a model in which every source has a chance of its own and never changes. And at our well in Algeria we ask how many empty looks in a row you need before you may say "repaired".

+++

(ftm-next-leak-problem)=
## The problem

In [26.3](#ftm-share-to-rate) we found a rate for one source in the Permian Basin: 2.7 leaks begin per day, with a range from 0.7 to 5.8. Now you get a phone call from the crew that should go there and find the broken valve. They have questions:

- If we drive there now, how long until it leaks?
- What's the chance that we see it in one shift?
- It's been quiet since yesterday. Is it repaired?

All three are about the *next* leak, and a rate alone isn't yet an answer.

### Running example: two places again

For the first two questions we stay with source 96 from [26.3](#ftm-share-to-rate): three plumes in 13 looks. For the last one we go to all sources in the same flights [@cusworth2026], and then to the well in Algeria that leaked for ten months ([26.1](#ftm-seen-k-of-n)).

(ftm-next-leak-idea)=
## The idea

**ELI5: waiting for a bus without a timetable.** Buses come at random, one every ten minutes on average. You get to the stop. How long do you wait? Ten minutes on average. And if you've already waited for ten minutes? *Still* ten minutes. The bus doesn't know that you're there.

But now say you don't know how often the buses come. You've waited for an hour and nothing came. Would you still bet on ten minutes? You'd start to think that it's Sunday. The bus forgets, and *you* learn.

That's the whole tutorial in two paragraphs. The rest is to put numbers on it.

:::{important} Three ways to say the same thing

- **Survival**, the chance that nothing has happened until $t$: $\; S(t) = e^{-\lambda t}$
- **Occurrence**, the chance of at least one leak in a shift of length $\tau$: $\; 1 - e^{-\lambda \tau}$
- **Mean wait**: $\; \displaystyle\int_0^\infty S(t) \, \mathrm{d}t = \frac{1}{\lambda}$
:::

There's a fourth word, the **hazard**. It's the chance that the leak begins in the next moment, *given* that it hasn't yet, per unit of time:

$$
h(t) = -\frac{\mathrm{d}}{\mathrm{d}t} \ln S(t)
$$ (ftm-next-leak-eq-hazard)

For $S = e^{-\lambda t}$ the hazard is $\lambda$ at all times. That's the bus that forgets. If the hazard *falls*, every quiet hour makes the next one quieter. If it *rises*, something is building up, like pressure in a tank until the valve opens.

:::{prf:algorithm} What to tell the crew
:label: ftm-next-leak-alg

**Input:** the number of plumes $k$ and the time $T$ that the looks cover, from {ref}`26.3 <ftm-share-to-rate-alg>`; a shift of length $\tau$.

1. Keep the whole law of the rate, $\lambda \sim \text{Gamma}(k, T)$, and not only its mean.
2. The chance that nothing comes until $t$ is the mean of $e^{-\lambda t}$ over this law.
3. The chance of a leak in the shift is one minus that, at $t = \tau$.
4. After $q$ quiet hours on site, put $T + q$ in place of $T$, and repeat.
:::

(ftm-next-leak-crew)=
## Answers for the crew

(ftm-next-leak-step-1)=
### Step 1: If we knew the rate

Take 2.7 leaks a day as the truth. The mean wait is $24 / 2.7 = 9$ hours. It's the same at any time of the day, and after any quiet stretch. In a shift of eight hours you expect 0.92 leaks. So the chance of at least one is $1 - e^{-0.92} = 60$ %.

::::{figure}
:label: fig-ftm-next-leak-shift

:::{anywidget} figures/next_leak.mjs
:css: figures/start.css

{
  "figure": "shift",
  "alt": "The chance to see a leak begin against the hours on site, for a rate that you choose. At 2.7 leaks a day it is 60 percent after 8 hours. The range of rates of our source gives anything from 22 to 85 percent"
}
:::

Set your own rate and your own shift. The orange band is what three plumes tell us, if a leak lasts 3.3 hours.
::::

Don't mix up 0.92 and 60 %. The first is how many leaks you'd see on average, and sometimes it's two or three. The second is how often you don't come in vain.

And note what "see one" means here: a leak *begins* while you're there. If you arrive in the middle of one you also see it, and at this source one is on for 30 % of the time.

There's some small print too. We let a leak begin at any time, also while another is still on, as at a site with many valves. If there's only one valve, the next leak has to wait for the end of the last one. Then all 2.7 leaks a day begin in the 70 % of the time that is quiet, and there the rate is $\lambda / (1 - \pi_\text{on}) = 3.9$ a day. The wait falls to 6.1 hours, and the chance for the shift rises to 73 %. For a site that is rarely on, the two are the same.

(ftm-next-leak-step-2)=
### Step 2: But we don't

Our rate comes from three plumes. The band in the figure says what that means: the chance for the shift is between 22 and 85 %. So "60 %" sounds much better than it is.

What do you say if you have to give one number? Don't take the middle rate. Take *all* rates that fit, work out the answer for each, and average. For a Gamma law the sum is easy:

$$
S(t) = \int_0^\infty e^{-\lambda t} \, p(\lambda) \, \mathrm{d}\lambda = \left( \frac{T}{T + t} \right)^{k}
$$ (ftm-next-leak-eq-lomax)

Check it at $t = 0$: the fraction is 1, so $S = 1$, and nothing has happened yet. For large $t$ it goes down as $t^{-k}$. That's a power law, and it's much slower than any $e^{-\lambda t}$.

::::{figure}
:label: fig-ftm-next-leak-nothing

:::{anywidget} figures/next_leak.mjs
:css: figures/start.css

{
  "figure": "nothing",
  "alt": "The chance that no leak has begun yet, over 72 hours. With one known rate it is 40 percent after 8 hours, with all rates that fit 45 percent. Later the second curve stays well above the first"
}
:::

Move to 48 hours. With one rate nearly all waits are over. With all rates that fit, they aren't.
::::

In the first hours the two curves agree. So for *one shift* it hardly matters: 55 % instead of 60 %. But the mean wait goes from 9 to **13 hours**. That's because of the slow rates. If the true rate is 0.75 a day, you wait for 32 hours, and those long waits pull the mean up. Half of all waits are still shorter than 6.8 hours.

With a single plume it's worse. Then $k = 1$, and the integral of {eq}`ftm-next-leak-eq-lomax` doesn't end. There's no mean wait at all. (With Jeffreys' start, as in [26.1](#ftm-seen-k-of-n), the law is $\text{Gamma}(k + \tfrac12, T)$. Then the mean exists, but it hangs on that one half.) So for rare sites give the median, or the chance per shift, and never the mean.

And the larger doubt isn't in any of these numbers. We took 3.3 hours for the length of a leak, and [26.3](#ftm-share-to-rate) showed that the looks can't tell. Here is what it does to the answer:

| if one leak lasts | 1 hour | 3.3 hours | 10 hours | 30 hours |
|---|---|---|---|---|
| mean wait | 5 hours | 13 hours | 35 hours | 8 days |
| a leak begins in the shift | 85 % | 55 % | 27 % | 8 % |

So the honest answer on the phone is a question: does anybody there know how long it usually lasts?

(ftm-next-leak-step-3)=
### Step 3: It's been quiet since yesterday

Now somebody has watched the site for 24 hours, and nothing began. What's the chance for the next shift?

::::{figure}
:label: fig-ftm-next-leak-after

:::{anywidget} figures/next_leak.mjs
:css: figures/start.css

{
  "figure": "after",
  "alt": "The chance of a leak in the next 8 hours against the quiet hours before. With a known rate it stays at 60 percent. With a rate that we have to learn it falls from 55 percent to 36 after a day and 21 after three days"
}
:::

The blue line is the bus that forgets, the orange one is you at the bus stop.
::::

With a known rate, still 60 %. With the rate that we have to learn, it has dropped to about 36 %, and after three quiet days to 21 %. The site didn't change. Our idea of it did.

(ftm-next-leak-basin)=
## Is it true?

(ftm-next-leak-step-4)=
### Step 4: 336 sources, one day after the other

This can be tested. Take every source in the Permian list, and begin after the first day that it was seen. Then go from one day with looks to the next, and count how many *empty* days there were since the last plume. How often is it seen on the following day?

::::{figure}
:label: fig-ftm-next-leak-basin

:::{anywidget} figures/next_leak.mjs
:css: figures/start.css

{
  "figure": "basin",
  "alt": "Share of sources that are seen on the next day with looks, by the number of empty days since they were last seen: 58 percent after none, 29 after one, 11 after two and 12 after three. A model with one chance for all says 46 percent every time. A model in which each source keeps a chance of its own says 56, 33, 22 and 17, and one in which all are alike but leaks last for days says 58, 28, 13 and 8"
}
:::

Blue is what the aircraft saw. The purple line would be right if all sources were alike.
::::

| empty days since it was last seen | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| seen on the next day | 362 of 624 | 53 of 184 | 9 of 79 | 4 of 32 |
| share | 58 % | 29 % | 11 % | 12 % |
| one chance for all | 46 % | 46 % | 46 % | 46 % |
| each source has its own, and keeps it | 56 % | 33 % | 22 % | 17 % |
| … and may end for good | 58 % | 28 % | 16 % | 12 % |
| all alike, but leaks last for days | 58 % | 28 % | 13 % | 8 % |

The chance falls, and steeply. Now look at the fourth row. It comes from a model in which *nothing ever changes*. Each source has a chance of its own to be seen on a day, drawn once from a beta law, and keeps it forever. The chance falls all the same, because a source that's on every day is never quiet for long. So the quiet ones are, more and more, those that seldom leak. The silence sorts the sources.

With a source's own chance $p \sim \text{Beta}(a, b)$, and plumes on $j$ of the $n$ days since the first one, the chance for the next day is

$$
\frac{a + j}{a + b + n}
$$ (ftm-next-leak-eq-beta)

Every empty day adds one to $n$ and nothing to $j$. The best fit has $a = 0.44$ and $b = 0.56$: many sources are seen nearly every day, many hardly ever, and few lie in between. We fitted on four fifths of the basin and forecast the last fifth, five times over. Against one chance for all it gains 91 nats over 928 days (68 to 114). In words: for each day it puts, on average, 10 % more chance on what really happened.

There's a second way to get such a fall. Say all sources are alike, but a leak lasts for days. Then yesterday's plume makes one today likely, and every empty day makes it less so. That's the last row of the table, and its bars fit as well as any. So the table alone can't decide. The forecasts can. This model gains 62 nats, 29 fewer than sources that differ, because it forgets too much: a source that was seen five times and then missed once isn't the same as one that was seen once and then missed. Surely both things are true to some degree, but the larger part is that sources differ.

If you come from ocean data you've seen this before. Mix many processes that each forget, with different time scales, and the mixture remembers.

(ftm-next-leak-step-5)=
### Step 5: Silent, or repaired?

Of course a leak can also *end*. Somebody tightens a bolt. In the table, the model without an end is a bit too hopeful after two or three empty days. So we add one more number: the chance that a source ends for good between one day with looks and the next. That's the last row, and it fits better. The best value is 4 %.

Is it real? On the hidden parts of the basin it gains 5 more nats, and the range of that goes from $-0.5$ to 10. So it's a hint and no more. In two weeks of flights, a source that's over and one that leaks on two days a year look nearly the same. If you read "the emission stopped" in a report, ask how long they looked.

It matters for the crew, though. Our source 96 was seen on the first three of its nine days, and then on none of six. What's the chance to see it on the next one? If sources never change, 27 %. If they may end for good, 3 %. So before you send a truck for "55 % per shift", look at the order of the plumes. A rate can't see it. It takes three plumes in 13 looks the same way, wherever they are. This one looks like a leak that somebody has repaired already.

It's different if you know that the source was *steady*. Take our well in Algeria. During those ten months a look showed a plume in 79 % of the cases ([26.2](#ftm-clear-looks)), and 21 % were empty. About half of these are misses, and the others may be short pauses. For our question we don't have to know which.

::::{figure}
:label: fig-ftm-next-leak-well

:::{anywidget} figures/next_leak.mjs
:css: figures/start.css

{
  "figure": "well",
  "alt": "Stretches of empty looks in a row during the ten months of the leak: 18 of at least one, 4 of at least two and none of three. If each look were empty on its own we would expect 17.5, 3.6 and 0.7"
}
:::

If the empty looks came in bunches, for a whole quiet month say, the blue bars would be longer than the orange ones.
::::

They come one by one, as if each look threw its own coin. So as long as the leak goes on like this, a given stretch of $r$ looks is empty with the chance $0.21^r$:

| empty looks in a row | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| chance, if the leak goes on | 21 % | 4.3 % | 0.9 % | 0.2 % |
| how often it happened in ten months | 18 times | 4 times | never | never |
| how often we'd expect it | 17.5 | 3.6 | 0.7 | 0.15 |

Two empty looks happened four times in ten months, so they prove nothing. Three sound rare, 0.9 %, but you get many tries in a year: we'd expect them 0.7 times without any repair. So ring the bell after *four*. At this well a look came about every three days, so that's twelve days. For a source that leaks a tenth of the time, you'd need about sixty empty looks for the same 0.2 %.

(ftm-next-leak-code)=
## The code

:::{dropdown} Waits and shifts, for a known rate and for the rates that fit
```python
import numpy as np
from plumax.population import expected_wait_time, occurrence_probability

plumes, watched = 3, 26.2 / 24                                        # from 26.3: three plumes in 26.2 hours
rate, shift = plumes / watched, 8 / 24                                # per day, days
print(f"known rate:      wait {24 * float(expected_wait_time('constant', 0.0, lambda_0=rate)):.0f} h, "
      f"a leak in the shift {float(occurrence_probability('constant', 0.0, shift, lambda_0=rate)):.0%}")


def nothing_until(t, quiet=0.0):
    """S(t) over all rates that fit, after some quiet days on site."""
    return ((watched + quiet) / (watched + quiet + t)) ** plumes


print(f"rates that fit:  wait {24 * watched / (plumes - 1):.0f} h, a leak in the shift {1 - nothing_until(shift):.0%}")
for quiet in (1, 2, 3):
    print(f"after {quiet} quiet day(s): {1 - nothing_until(shift, quiet):.0%}")

# sources that never change, and a chance that falls all the same
rng = np.random.default_rng(0)
own = rng.beta(0.44, 0.56, 20000)                                     # each source's chance to be seen on a day
empty, tried, hit = np.zeros(20000, int), np.zeros(3), np.zeros(3)
for day in range(3):                                                  # as many days as a source has in the list
    seen = rng.random(20000) < own
    for m in range(3):
        tried[m] += (empty == m).sum()
        hit[m] += seen[empty == m].sum()
    empty = np.where(seen, 0, empty + 1)
print("seen after 0, 1, 2 empty days:", " ".join(f"{h / t:.0%}" for h, t in zip(hit, tried)))
```
:::

The last line is the point of Step 4. Every source in there has a fixed chance, and still the chance falls with every empty day.

`expected_wait_time` also takes rates that follow the time of day, and then the wait depends on when you arrive. That's chapter 27. And for a site that fills up and lets go, where the hazard *rises*, there is `conditional_wait_time`.

(ftm-next-leak-breaks)=
## When the assumptions break

| We assumed | Fails when | What you see | Then |
|---|---|---|---|
| the rate is the same at all hours | tanks warm up in the sun, crews work by day | leaks at the same hour | a rate with a daily cycle: chapter 27 |
| the next leak doesn't know of the last one | a valve that opens when the pressure is high | regular gaps | a rising hazard |
| leaks don't set off others | a broken part that fails again | leaks in bunches | chapter 16 of the [extremes series](https://jejjohnson.github.io/pyrox/tutorials/) |
| we know how long a leak lasts | nearly always | a wait that follows your guess | give two answers, for a short and a long one, as in Step 2 |
| a day with looks is a day with looks | more looks on some days than on others | more plumes on busy days | count the time watched, as in [26.3](#ftm-share-to-rate) |

If you remember one thing: **a leak may have no memory, but you do. Every quiet day should change your forecast, unless you already know the rate.**

Next, in [26.5](#ftm-fools-back): sites that the detector calls a leak again and again, and that don't leak at all.

(ftm-next-leak-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\lambda$ | how many leaks begin in a day | scalar | 1/day |
| $t$ | time from now | scalar | day |
| $\tau$ | length of a shift | scalar | day |
| $S(t)$ | chance that no leak has begun until $t$ | function | – |
| $h(t)$ | hazard | function | 1/day |
| $k$, $T$ | plumes, and the time that the looks cover | scalar | –, day |
| $q$ | quiet time on site | scalar | day |
| $a, b$ | the law of the sources' chances | scalar | – |
| $p$ | a source's own chance to be seen on a day | scalar | – |
| $n$, $j$ | days with looks since the first plume, and those with a plume | scalar | – |
| $r$ | empty looks in a row | scalar | – |

:::

:::{dropdown} Words

- **Memoryless**: what came before doesn't change what comes next.
- **Survival function**: the chance to get past $t$ without an event. The name comes from medicine.
- **Nat**: a unit of how much better one forecast is than another. One nat means 2.7 times as much chance on what happened.
- **Median wait**: half of all waits are shorter.
:::

The code, the settings and the figures are in GeoBench, in [`reports/ftm-persistency/`](https://github.com/jejjohnson/geobench/tree/main/reports/ftm-persistency). The aircraft's looks are from Cusworth et al. (2026). The passes over the well contain modified Copernicus Sentinel data, 2019 to 2020.
