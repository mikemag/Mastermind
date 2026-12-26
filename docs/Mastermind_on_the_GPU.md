# Mastermind on the GPU

This is an algorithm to play all games of Mastermind on a GPU. All possible games are played at once, in parallel,
arranging per-game work and data effectively for the GPU. By doing so, we can also compute the next best guess for
(often large) groups of games just once, and we can further gather work across games into units that make the best
utilization of GPU resources. All game state is kept on-device, with minimal copying back to the host each round and
reduced synchronization overhead. Games are batched to improve scheduling and occupancy.

This document also outlines a CUDA implementation of the algorithm and discusses details and tradeoffs. This
implementation represents a significant speedup vs previous serial and GPU versions, allowing larger
games to be played in reasonable times.

Prior methods are adaptations of game-at-a-time approaches and use the GPU to accelerate the core scoring loop, or
attempt to play a single game at a time on the device. These methods have limited effectiveness, with high CPU and
host-to-device overhead, and make poor use of GPU resources per-game.

I've provided an optimized CUDA implementation, a simple reference CPU version, and a more optimized CPU version for
comparison. [Results are provided](/results/README.md) for many games up to 8 pins or 15 colors.

Multiple strategies are implemented: Knuth[^1], Expected Size from Irving[^5], Entropy from Neuwirth[^6], and Most Parts
from Kooi[^3]. All four are described and compared by Ville[^2].

For a 7 pin 7 color game, using Knuth's algorithm, my previous best game-at-a-time CUDA algorithm executed in 24.3s.
The current algorithm executes in 14.2s.

# Notation

Games are named by their size, so 4p6c has 4 pins and 6 colors.

| Symbol                 | Meaning                                                                    |
|:-----------------------|:---------------------------------------------------------------------------|
| $p$, $c$               | The number of pins and colors                                              |
| $n = c^p$              | The number of codewords, and so the number of games                        |
| $\mathrm{AC}$          | All codewords                                                              |
| $\mathrm{PS}$          | The possible solutions for a game, given its guesses and scores so far     |
| $x$, $y$               | Any two codewords                                                          |
| $g$                    | A game, which is identified by its secret                                  |
| $G$                    | The games which are still being played                                     |
| $q$                    | A guess. $q_i$ is the one played on turn $i$                               |
| $b$, $w$               | The number of black and white hits                                         |
| $s$                    | A score, which is a pair $(b, w)$                                          |
| $\mathrm{score}(x, y)$ | The [score](Scoring_Functions.md#scoring) for $x$ and $y$, in either order |
| $t$                    | The number of different scores, $p(p + 3)/2$                               |
| $h$                    | A history: a sequence of scores. $h(g)$ is the history of game $g$         |
| $R_h$                  | A region: the set of all games with history $h$                            |
| $N(g)$                 | The next guess for game $g$                                                |
| $m_s$                  | How many codewords in $\mathrm{PS}$ have the score $s$ for some guess      |
| $\mathrm{AC_r}$        | The codewords left to consider after case equivalence                      |

# Prior Approaches

The core of most interesting Mastermind algorithms comes from the method described by Knuth[^1]. It involves scoring all
codewords, $\mathrm{AC}$, against a diminishing set of possible solutions, $\mathrm{PS}$, which splits them into subsets
based on their scores. The sizes of those subsets guide the selection of the next guess to play. For a game of $c$
colors and $p$ pins, there are $n = c^p$ codewords and thus up to $n^2$ scores computed for each guess played in a game.

Playing all $n$ games is the focus of this paper, and doing that from scratch for each one would be $\mathcal{O}(n^3)$.
But games which have seen the same guesses and scores share the same next guess, which need only be found once. At any
turn each possible solution belongs to just one such group of games, so finding all the next guesses for that turn takes
at most $n^2$ scores. Overall this is $\mathcal{O}(d n^2)$, where $d$ is the number of turns needed. E.g., Knuth's
algorithm computes $4.8 n^2$ scores to play every 8 pin 8 color game.

Algorithms which play a single game at a time will play the next guess, reduce $\mathrm{PS}$ by removing any codewords
which couldn't possibly be the solution anymore, select a new guess, and try again until the game is won. Memoization of
intermediate results significantly accelerates later games as the initial paths through the solution space are shared by
many games, and are the most expensive with large $\mathrm{PS}$.[^4] With everything memoized, such an algorithm
computes the same scores as one which plays all games at once. The difference is in how well that work can be packed
onto a GPU.

A reasonable first approach to solving Mastermind on the GPU is to move the most expensive portion of the CPU-based
algorithm into a GPU kernel, accelerating that portion, and then move more pieces as warranted. This can work quite
well, especially since finding the next guess is so extremely expensive and amenable to parallelism.

However, these approaches hit practical limits of memory bandwidth, both on-device and host-to-device, and work
scheduling as they are unable to effectively group work between games.

# Playing all games at once

When the same initial guess is played for all games (each with an unknown but unique secret), the resulting scores
partition the games into disjoint regions with a common property: all games within a region have the same reduced
$\mathrm{PS}$. As such, all games in a region get the same next guess, and when that guess is played the region is
further partitioned into new, disjoint regions with the same property. This continues until each region reduces to a
single game which is then won. If each game is identified by its secret, then the list of games and $\mathrm{PS}$ are
initially the same, and each region's games are the same as that region's $\mathrm{PS}$.

To be precise, the *history* of a game is the sequence of scores it's had so far, $h = (s_1, s_2, \dots, s_i)$. The
*region* $R_h$ is the set of all games with history $h$. Every region has a different history, so $h$ is also the
region's id.

**Claim.** The possible solutions for any game in $R_h$ are $R_h$ itself.

**Proof.** Every game starts with the same guess, and each guess after that depends only on the guesses and scores
before it. So all the games in $R_h$ have played the same guesses, $q_1, q_2, \dots, q_i$. Their possible solutions are
the codewords which would have had the same scores for those guesses:

$$\mathrm{PS} = \lbrace x \in \mathrm{AC} : \mathrm{score}(q_j, x) = s_j \text{ for all } j \le i \rbrace$$

A codeword is in $\mathrm{PS}$ exactly when the game with that secret has history $h$, i.e., when it's in $R_h$.

All games in a region share the same $\mathrm{PS}$, so the next guess is the same for them all.

Because every such region is disjoint from all others at a given depth, they may all be computed in parallel without
synchronization or regard to order. Regions of similar size, or with similar other properties, may be grouped and
dispatched to the GPU in any way that best exploits the nature of the device at hand.

This is also what limits the work to $n^2$ scores for each turn. No game is in two regions, so their sizes add up to at
most $n$. Scoring all codewords against every region takes

$$\sum_h \lvert \mathrm{AC} \rvert \cdot \lvert R_h \rvert = n \sum_h \lvert R_h \rvert \le n^2$$

## The algorithm

Every game's history is initially empty, and scores are appended with each turn until a winning score is added and the
history is complete.

Identify each game $g$ by its secret. This provides a simple, convenient ordering and a good way to lookup region ids
and next guesses for a game.

1. Start with all games, $G = \mathrm{AC}$
2. For each game $g$ in $G$, set its next guess $N(g) = q_1$, the precomputed starting guess, and its history
   $h(g) = ()$
3. While there are games in $G$:
1. For each $g$ in $G$, append $\mathrm{score}(N(g), g)$ to $h(g)$
2. Remove any game just won from $G$, i.e., where $N(g) = g$
3. For each different history $h$ of the games left in $G$:
1. Using $\mathrm{PS} = R_h$, compute a new guess $q$
2. Set $N(g) = q$ for each $g$ in $R_h$

This algorithm has a few important properties:

* Order in each step doesn't matter. For example, in step 3.i we can score games and build region ids in any order.
* Each step is parallelizable, with no shared state between games or regions within each step.
* We can order and group work by region size in a variety of different ways depending on how we want to use GPU
  resources.
  Other properties than region size may also be useful, though region size is a good way to pack the $n^2$ work onto the
  GPU.
* Almost all game state can be held on the GPU, which minimizes copies between host and device memory, and minimizes
  synchronization barriers.

Note that any algorithm can be applied in step 3.iii.a, such as those from Knuth[^1], Ville[^2], etc.

These algorithms rank guesses using only the sizes of the subsets they produce, so ties are common. All of the
implementations here break them the same way: prefer a guess which is in $\mathrm{PS}$, and so could be the solution,
then take the lexically first. This is the same rule used by Knuth[^1] and Ville[^2]. It makes the results repeatable,
and it's what lets the case equivalence optimization below skip codewords without changing which guess is played.

## Reference CPU Implementation

A simple, serial, CPU-only, C++ implementation of this algorithm is given
in [
`solver_cpu_reference.inl`](https://github.com/mikemag/Mastermind/blob/178bebe5765c98d13e3053f8a9b5949a51c7fec3/solver_cpu_reference.inl#L37).
There are no optimizations, and it should be fairly readable and easily proved correct, if a little slow.

# Translation to CUDA

This is broken down into two phases. In Phase 1 we play a turn for all active games and organize the resulting regions,
and in Phase 2 we find new guesses to play on the next turn.

Note: this has been tailored for compute capability 8.6, CUDA 11.7, running on an NVIDIA GeForce RTX 3070. Other GPUs
might have capabilities which would suggest different tuning.

## Phase 1

Every game gets a stable index, which is the same as the index for its winning secret in $\mathrm{AC}$. $\mathrm{AC}$ is
held in a single device vector, and game indexes are used in a variety of places.

There is a single device vector of next moves, $N$, which is a parallel vector to $\mathrm{AC}$ and is pre-filled with
the
initial guess appropriate for the game configuration. I use $N_i$ to mean the contents of $N$ for turn $i$; each turn
the
new guesses $N_{i+1}$ overwrite $N_i$ in place, after $N_i$ has been scored. At the end of each turn $N$ is copied back
to
the host, which keeps the sequence of $N_i$ for post-processing into per-game moves and strategy output. We don't need a
set of used codewords on the device: a codeword which has already been played can never be chosen again. Every possible
solution got the same score from it, so it puts them all in a single subset, which is the worst possible rank, while any
possible solution used as a guess separates itself from the rest and ranks strictly better whenever there is more than
one possible solution left.

There is a single device vector, `dRegionIDs`, which holds the region id $h(g)$ for each game, and the game's index in
$\mathrm{AC}$. This allows us to reorder the regions after each turn and still reference quickly into $\mathrm{AC}$,
$N_i$, etc. using the game's index.

The next move for each game is played and scored in parallel for all active games. There is no ordering requirement.
Region ids are updated with the new score.

`dRegionIDs` is partitioned to bring active regions (games) to the front and push completed regions to the back. This
partitioning requires that the index of the last active region is returned to the CPU and is an early synchronization
barrier. The algorithm terminates when there are no active regions. All subsequent steps, and iterations for further
turns, operate on the reduced set of active regions only.

`dRegionIDs` is sorted by id to bring the active regions together. This doesn't need to be stable. Game indexes are used
to break ties any time lexical ordering is required, and there are no ordering guarantees when splitting work across
blocks on the GPU.

Next, a list of start offsets and lengths for regions in `dRegionIDs` is formed. This is a two-step
process. First, a `reduce_by_key` gets us run lengths, then an `exclusive_scan` builds start offsets. The reduction
returns the count of regions to the CPU, which is a second synchronization barrier.

If the case equivalence optimization is enabled, discussed below, we build the zero and free sets for every active
region with `buildZerosAndFrees`. The actual code is somewhat complicated, with a reduction fused with a few transforms
to build the zero set, a simpler transform to build the free set, and a zipped transform to combine the sets and adjust
free based on zero. The sets are represented by bit fields, each bit set representing a color present.

Next, the start offsets and lengths are sorted by region length in order to facilitate better grouping by work size
later. At this point the region lengths are returned to the CPU for a third synchronization barrier, and a larger data
transfer, though still small in the grand scheme of things.

Finally, some pre-optimization is done to reduce indirection when finding new guesses. Region ids are translated to game
indexes and codewords for secrets.

This ends Phase 1. We now have a sorted, coalesced vector of regions, offsets and lengths into it, and other optimized
data prepared to help later. We have the number of regions and the lengths of the regions, in order, on the CPU.

This sounds like a lot of work, but it is insignificant compared to the time spent in Phase 2. As an example, for a
large game like 7p7c, the largest round spends 0.0075s in Phase 1 and 4.0350s in Phase 2. There are a number of obvious
optimization opportunities in the current version of the code, but given the trivial time spent vs. the extra complexity
I have chosen to ignore all of them.

## Phase 2

Next, we search for a new guess for every active region, and record those guesses in the $N_{i+1}$ vector to be played
on
the next round.

We consider regions of size 1 and 2 "tiny", and these are all handled at once by a single kernel. This
kernel, `nextGuessTiny`, is a single block of 128 threads with each thread handling a tiny region in parallel. The
threads stride through these regions to request codewords in parallel and update $N_{i+1}$ with the trivially selected
next guess.

All other regions are considered "big" and handled the same. This includes seemingly tiny regions like size 3, and
regions no larger than the number of possible scores for a game (e.g., $t = 14$ for 4p games). I implemented a raft of
different optimizations and custom kernels for each of these cases and tested them all, and much like all of Phase 1 the
gains are insignificant vs. the work done on larger regions. Again, I've left them all out in favor of simplicity.

Big regions no larger than the total number of possible scores might have a fully discriminating guess, discussed
below. Regions are sorted by length, so these are the ones right after the tiny regions. The `fullyDiscriminatingOpt`
kernel is launched once for all of them, with a block of just 32 threads per region. Each thread considers a single
codeword from $\mathrm{PS}$ and does the work to score it against every other codeword in $\mathrm{PS}$, computing the
number of subsets. If a codeword is found which fully discriminates the possibilities in $\mathrm{PS}$ then that is used
as the best guess and $N_{i+1}$ is updated appropriately. Each region is flagged with whether a guess was found, and a
partition on those flags moves the regions which are done in front of the rest. The rest need the full search, along
with all the larger regions.

If the case equivalence optimization is enabled, discussed below, the regions which still need the full search are
sorted by Zero/Free colors. This allows regions to share each $\mathrm{AC_r}$, and lets us build them in groups. The
starts and lengths of these regions are returned to the CPU, along with their Zero/Free colors.

The main kernel, `subsettingAlgosKernel`, is used when no other optimization can be performed, and we must consider
every codeword in $\mathrm{AC}$ (or $\mathrm{AC_r}$) as a possible next guess. It's launched with maximum parallelism
and is specialized for GPU occupancy based on the size of the region (and thus $\mathrm{PS}$). See the discussion of
subset sizes below for more details.

Each thread considers a single codeword from $\mathrm{AC}$ (or $\mathrm{AC_r}$) and does the work to score it against
every codeword in $\mathrm{PS}$ (aka $R_h$) to accumulate subset sizes. The thread's codeword is given a rank based on
the algorithm being run (Knuth, Most Parts, etc.), and that rank is used by each thread block to reduce a single best
guess for the block. Each block deposits the per-block best guess into temporary global GPU memory, and a reduction
kernel, `reduceBestGuess`, is used to reduce these to the single best guess. This is written to $N_{i+1}$ in parallel by
the reduction threads.

The CPU launches these searches directly, since it already has the length of every region. It groups the regions by
the subset size type they need and by the length of the $\mathrm{AC}$ or $\mathrm{AC_r}$ they search, so every region in
a group needs the same number of blocks. Each group is launched in batches of up to 256 regions, with the batch's
regions passed to the kernel by value as a `__grid_constant__` parameter. The grid is two dimensional: `blockIdx.y`
picks the region, and `blockIdx.x` picks a slice of its $\mathrm{AC}$ or $\mathrm{AC_r}$. `reduceBestGuess` then
runs with a block for each region in the batch.

All of these launches go into the same CUDA stream, so a fixed temporary space for 256 regions can be used for the
storage between `subsettingAlgosKernel` and `reduceBestGuess`. The CPU never waits on the GPU while it queues them.

Once all kernels are launched we synchronize for the last time this round, waiting for all next guesses to be computed.
We now have next guesses updated for all active games in the $N_{i+1}$ vector.

Launch overhead is negligible. On a 4090, the median gap between search kernels is under a microsecond, and in games
taking 20 to 50 seconds the GPU sits idle within the searches for only 2 to 5 ms per game. In the busy turns, nearly all
launches carry a full 256 regions.

### Dynamic Parallelism

Earlier versions made these decisions on the GPU with CUDA dynamic parallelism. We looked at the size of each big region
in parallel and launched `fullyDiscriminatingOpt` or `subsettingAlgosKernel` for it from the device,
and `fullyDiscriminatingOpt` launched `subsettingAlgosKernel` itself when it found no fully discriminating guess. This
was superior to my CPU launch implementation at the time, but it made every big region a separate launch. Recent
versions of CUDA dynamic parallelism developed a bug which also caused these kernels to randomly stall, which ultimately
motivated me to move away from it.

The CPU already has the length of every region after Phase 1, and it gets the fully discriminating results back with
one partition, so it can size and batch every launch itself. The host-launched version is simpler, 3% to 10% faster on
its own, and it made room for building $\mathrm{AC_r}$ in groups, below, which made the 6p13c and 6p14c games 12% to 44%
faster.

# Computing Subset Sizes

There are various well-known algorithms for playing Mastermind, and all the interesting ones are centered around
computing scores of one codeword vs every element of $\mathrm{PS}$, and counting how many of each score is observed.
This effectively partitions $\mathrm{PS}$ into subsets by score, and it's the sizes of these subsets that become
interesting. For a guess $q$, the subset with score $s$ has size

$$m_s = \left\lvert \lbrace x \in \mathrm{PS} : \mathrm{score}(q, x) = s \rbrace \right\rvert$$

and each algorithm selects the guess with the best sizes, in its own way:

| Algorithm         | Selects the guess with the                                                                                                          |
|:------------------|:------------------------------------------------------------------------------------------------------------------------------------|
| Knuth[^1]         | smallest $\max_s m_s$, the largest subset                                                                                           |
| Most Parts[^3]    | most scores where $m_s > 0$, and thus the most subsets                                                                              |
| Expected Size[^5] | smallest $\frac{1}{\lvert \mathrm{PS} \rvert} \sum_s m_s^2$, the average size of the subset the secret is in                        |
| Entropy[^6]       | largest $-\sum_s \frac{m_s}{\lvert \mathrm{PS} \rvert} \log \frac{m_s}{\lvert \mathrm{PS} \rvert}$, over the scores where $m_s > 0$ |

The number of different scores per Ville(2013)[^2] is $t = p(p + 3)/2$, plus 1 for inefficient packing (see below),
which is 15 for 4p games, and maxes out at 45 for 8p games.

That seemingly small number of counters quickly becomes large. Significant performance improvement comes from storing
these counters in shared GPU memory, even though the counters don't need to be shared between threads. Such memory is
typically limited to kilobytes per streaming multiprocessor (SM), and on an NVidia RTX 3070 the default effective shared
memory size per thread block is 47KiB. With 32-bit counters, 45 subsets yields an upper limit of 267 threads. Rounded
down to the warp size of 32, it's a practical limit of 256 concurrent threads per SM, which is not enough to keep each
processor busy each cycle, resulting in suboptimal occupancy and thus GPU utilization. The result is blocks which are
ready to run, but cannot be scheduled only due to a lack of shared memory.

We need a counter for each possible score value which is large enough to count up to, at most,
$\lvert \mathrm{PS} \rvert$. For any reasonable game, $\mathrm{PS}$ is initially rather large and a 32bit counter is
required. But $\mathrm{PS}$ diminishes quickly and even large games reduce $\mathrm{PS}$ below 64k quickly, and a
significant amount of work is spent on $\mathrm{PS}$ smaller than 256.

Specializing the compute kernels with a properly sized counter type allows 2x or 4x the number of concurrent threads,
and yields significant improvement for these games.

We can pack counters for subset sizes tightly and index them directly with the score by using the packed scores
described in [Packed Indices for Mastermind Scores](Score_Ordinals.md). These score values cost a little more to
compute, but it's very minor. And these strange score values never escape the GPU, only being used to index into the
subset sizes, so it's okay that they're completely different from scores used elsewhere.

The Most Parts algorithm[^3] doesn't even need to compute subset sizes, only record usage of a subset, and thus a single
bit will do for all sizes of $\mathrm{PS}$. These can be packed into a single 64bit word with no shared memory use,
again using the packed scores. The performance difference of this vs. 8-bit counters is insignificant, though, and the
implementation has been left out.

# Fully Discriminating Guesses Optimization

There is a good optimization due to Ville(2013)[^2]: if a codeword produces one subset for every member of $\mathrm{PS}$
it is "fully discriminating" and can be played right away. It will produce regions of a single codeword, and thus those
games will be won on the subsequent turn. This is only possible if $\lvert \mathrm{PS} \rvert \le t$, the number of
possible scores.

A separate kernel, `fullyDiscriminatingOpt`, is launched for such regions which is optimized for small sizes. If it
identifies a fully discriminating codeword, it is used as the next guess for the region, otherwise the region goes on to
the larger subsetting kernel for a complete search.

A previous CPU implementation also looked for fully discriminating codewords in the full subsetting kernel, and
performed a simple reduction to select the lexically first such codeword and play that. This saved significant CPU time
each round, however in the current GPU implementation playing all games at once it turns out that the overhead to record
and reduce this is strictly slower than simply playing the result of the normal reduction. Multiple approaches were
tried, but in every case the extra overhead of the comparisons or the extra memory defeated the purpose. Thus, it has
been left out of the current implementation.

# Case Equivalence Optimization

Another good optimization due to Ville(2013)[^2] is to exploit case equivalence in codewords based on colors not yet
played (free colors) and colors which cannot possibly be part of the solution (zero colors). This can lead to a
significant reduction in $\lvert \mathrm{AC} \rvert$ in many cases. The GPU and CPU implementations here are very
similar, with the GPU version focused on computing the sets efficiently for all regions on each round, and building
$\mathrm{AC_r}$ in parallel.

Currently, this optimization is only applied when $c^p > 400{,}000$. Games smaller than this complete in less than a
second, and in such fast games the extra overhead isn't really worth it. A fun comparison is the cutoff for
`SolverCPUFaster`: 256.

Also note that this is applied *after* the fully discriminating optimization described above, and only to the regions
where it found no guess. Earlier versions couldn't know ahead of time if the FD opt would apply, so they built
$\mathrm{AC_r}$ for every FD region even though it might not be used.

The work done to both compute the Zero and Free sets, and to build every necessary $\mathrm{AC_r}$ sounds large, but in
fact is almost trivial vs the work to compute the next guess. I originally did it all in its own phase between 1 and 2
to measure the extra time, but it honestly wasn't worth noting. Much like the work done in Phase 1, it is such a tiny
fraction of the real work needed that it's not worth measuring. It also parallelizes on a GPU easily.

An earlier version had a poor implementation of this, though, with too much host synchronization which left the GPU idle
for significant time on large games. The switch to building them in groups, described below, brought it back to the
trivial time noted above.

While each $\mathrm{AC_r}$ is much smaller than $\mathrm{AC}$, there can be a large number of regions in play mid-game,
and thus a large number of $\mathrm{AC_r}$ needed for those rounds. For games up to a few million codewords, all
necessary $\mathrm{AC_r}$ were able to fit into device memory on a single 4090 w/ 24GB memory, but larger games
exhausted the RAM on this system. Thus, a fixed-sized buffer is used for the $\mathrm{AC_r}$, and when it's full the big
kernels are launched to consume them, then the buffer is filled again, and we rinse and repeat until the round is done.

The buffer holds 128 of the largest $\mathrm{AC_r}$, which is the one for no Zero colors and 2 Free colors: the
codewords using neither Free color, plus half of the rest, or $(c^p + (c-2)^p)/2$. This ensures at least
one $\mathrm{AC_r}$ fits in the empty buffer. That's 1.6GiB for 6p13c and 2.5GiB for 6p14c. Each extra fill costs a few
partly filled search launches, well under a millisecond, and in timing runs everything from 64 to 256 of the
largest $\mathrm{AC_r}$, or a fixed 8 or 16GiB, played the same games within 0.1% of each other.

The pre-computed $\mathrm{AC_r}$ sizes (see [Symmetry and Case Equivalence in
Mastermind](Symmetry_and_Case_Equivalence.ipynb)) are used to determine how the sets can pack into the fixed buffer, so
only a very small constant space is needed to build each new set. A predicate which rejects codewords which are not
class representatives is used to filter $\mathrm{AC}$ into $\mathrm{AC_r}$ for any combination of Free and Zero colors.
The sets are represented with bit fields, and we can determine if a codeword is a class representative by exploiting the
fact that we use the lexically first codeword as the representative. See [isClassRepresentative](../codeword.inl).

The `buildACr` kernel builds up to 2,048 $\mathrm{AC_r}$ in one pass over $\mathrm{AC}$, with the Zero and Free colors
of each and where it goes in the buffer passed to the kernel by value. 2,048 is the largest power of two whose list fits
within the 32KB limit on kernel parameters. Each thread checks one codeword against every $\mathrm{AC_r}$ in the list.
For each one, a warp gathers its class representatives with a ballot and takes space for them all with a single atomic
add, so the order of codewords within each $\mathrm{AC_r}$ can differ from run to run. That doesn't change any results,
since the reduction breaks ties by codeword index. Nothing waits for the builds: they're queued in the same stream, just
ahead of the searches which use them.

Within each fill of the buffer, the regions are grouped for launching by subset size type and $\mathrm{AC_r}$ length,
as described in Phase 2. The work done is $\lvert \mathrm{AC_r} \rvert \cdot \lvert \mathrm{PS} \rvert$ for each
region, so the regions in a batch still do different amounts of work, but the GPU stays busy throughout.

It's also possible, if not likely, that this optimization isn't necessary for $\mathrm{PS}$ of size 3, and maybe even 4
or 5. Those experiments have also not yet been done.

Note that while pre-computed $\mathrm{AC_r}$ sizes are used, they're not really necessary. They're quick to compute, but
I implemented them in Python first as part of my initial experiments, and I was just too lazy to re-do it in C++.

## Some Numbers

Possible $\mathrm{AC_r}$ sizes can be seen in [ACReduced.json](../ACReduced.json), but it's useful to see the impact on
actual runs. After all, it's not readily apparent how many $\mathrm{AC_r}$ will be produced for any given game, nor how
many games they impact in terms of scoring operations or time.

|   7p7c   | Time (s) |      Scores       | Scores / $n^2$ |
|:--------:|:--------:|:-----------------:|:--------------:|
| Original |  3.5283  | 2,594,858,890,338 |      3.83      |
|  CE Opt  |  2.6222  | 1,688,549,605,473 |      2.49      |
| Speedup  |  1.35x   |       1.54x       |                |

|   8p8c   | Time (s) |        Scores         | Scores / $n^2$ |
|:--------:|:--------:|:---------------------:|:--------------:|
| Original |  1,974   | 1,346,760,512,102,540 |      4.78      |
|  CE Opt  |   955    |  701,717,829,399,382  |      2.49      |
| Speedup  |  2.07x   |         1.92x         |                |

And here are log scale plots of the scores performed in all games to-date, with and without this optimization.
Recall that the optimization is only enabled when $c^p > 400{,}000$.

![Scores, Knuth, CE opt, all games](images/scores_knuth_ce_all.jpg)

![Scores, Knuth, CE opt, just biggies](images/scores_knuth_ce_big.jpg)

# Scoring Function on the GPU

The scoring function used is based on the hand-vectorized version in [codeword.inl](../codeword.inl). The first portion,
computing $b$ with the constant operations on a single 32 bit value was kept unchanged. Happily, GPUs
provide `popcount`.

The second part, computing all hits based on color counts, changed a bit. GPUs can work on four 8-bit integers packed
into a single 32-bit value. There are functions for many operations like this, e.g. `__vminu4` for the minimum, but only
the sum of absolute differences, `__vsadu4`, is a single instruction on recent GPUs. The rest are emulated. Luckily,
that one is enough. The smaller of two numbers $u$ and $v$ is $(u + v - \lvert u - v \rvert) / 2$. Let $x_j$ be the
number of pins in codeword $x$ with color $j$. Those add up to $p$ for any codeword, so all hits $a$ for $x$ and $y$ are

$$a = \sum_{j=1}^{c} \min(x_j, y_j) = p - \frac{1}{2} \sum_{j=1}^{c} \lvert x_j - y_j \rvert$$

This takes one instruction for every four colors, plus a few to total them up.

This ends up being very efficient and, like the CPU version, far faster than any attempts to memoize results for reuse
later.

# Storing Codewords

A codeword up to 8 pins is encoded in a single 32-bit value, with each pin up to 15 colors represented by 4 bits. The
scoring function also needs color counts, which are encoded with 8 bits per count. For a 15 color game we need 120 bits,
so they're packed into a 128-bit value, while games with 8 or fewer colors use a 64-bit value.

Color counts can always be computed from the pins, so the GPU stores only the pins, as `CodewordPins`. Earlier versions
stored the color counts with each codeword, as the CPU still does in `Codeword`. With the alignment requirements on the
type that took 16 bytes per codeword for up to 8 colors and 32 bytes for more, vs. 4 bytes for just the pins. This
yields better coalescing of global memory requests, increased useful data with each request, etc.

Every thread in a block scores the same $\mathrm{PS}$, so there's no need for each of them to compute the color counts.
Instead the block works through $\mathrm{PS}$ together, in chunks of 128 codewords. The threads split up the work of
reading a chunk and computing its color counts, and leave the results in shared memory. Then each thread scores its own
codeword against the whole chunk. This takes no more than 2.5KiB of the shared memory, which fits in the space left over
by the subset sizes.

Finally, the scoring function only reads the color counts a game needs. Fewer colors take fewer vector ops to compute
all hits, for an extra time savings.

# Processing Results

There are two interesting results from this algorithm. First, the number of guesses needed to win a game configuration,
average and maximum, and second the tree of guesses played and scores.

All of this is captured in the `dRegionIDs` and $N$ vectors on the device. These are returned to the CPU after all work
is done. `dRegionIDs` lets us compute the max turns required, and the average. $N$ allows us to build a strategy graph
which shows what sequence guesses to make for any game played.

There are other interesting stats as a byproduct of the implementation, e.g. number of scoring operations, time spent,
region counts at each level, etc. These are accumulated in device memory and extracted afterward as well.

[^1]: D.E. Knuth. The computer as Master Mind. Journal of Recreational Mathematics, 9(1):1–6, 1976.

[^2]: Geoffroy Ville, An Optimal Mastermind (4,7) Strategy and More Results in the Expected Case, March 2013, arXiv:
1305.1010 [cs.GT]. https://arxiv.org/abs/1305.1010

[^3]: Barteld Kooi, Yet another mastermind Strategy. International Computer Games Association Journal,
28(1):13–20, 2005. https://www.researchgate.net/publication/30485793_Yet_another_Mastermind_strategy

[^4]: My previous implementation which played games serially can be found on
the [`game_at_a_time` branch](https://github.com/mikemag/Mastermind/tree/game_at_a_time).

[^5]: Robert W. Irving. Towards an optimum Mastermind strategy. Journal of Recreational Mathematics, 11(2):81–87,
1978–79. Irving used it only for the first two guesses, and searched exhaustively after that.

[^6]: E. Neuwirth. Some strategies for Mastermind. Zeitschrift für Operations Research, 26:B257–B278, 1982.
