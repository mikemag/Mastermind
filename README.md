# Mastermind

This repo contains code to play the game of Mastermind with various numbers of colors and pins using various well-known
algorithms. There are scalar, vectorized, and GPU variants of both the scoring functions and the gameplay including a
novel algorithm for playing all games at once on the GPU, implemented in CUDA and described in
[Mastermind on the GPU](docs/Mastermind_on_the_GPU.md).

I was motivated to dig into Mastermind through volunteer work with APCS high school students taught
by [Michael Miyoshi](https://github.com/MichaelTMiyoshi) at Cedarcrest High School. They are given an assignment to
write the scoring function for Mastermind, which is quite a challenge for new students to get right. I had never heard
of the game before, and I found attempting to play all games efficiently to be a pretty fun challenge myself.

This repo holds most of my work on playing all games of various sizes quickly:

- A GPU implementation using CUDA which runs all games at once. This
  has been tailored for compute capability 8.9, CUDA 12.2, running on an NVIDIA GeForce RTX 4090.
- A simple reference CPU implementation, and a more optimized CPU variant to compare with the GPU version.
- Multiple versions of the scoring function, including a vectorized version using SSE2. See the comments
  in [codeword.inl](codeword.inl) for details, and Compiler Explorer links showing the generated code.
- The following algorithms for playing all games. See [algos.hpp](algos.hpp)
  and [solver.hpp](solver.hpp) for more details.
  - Knuth
  - Most Parts
  - Expected Size
  - Entropy
- Various gameplay optimizations from Ville[2].

## Docs

* [Mastermind on the GPU](docs/Mastermind_on_the_GPU.md)
* [Symmetry and Case Equivalence](docs/Symmetry_and_Case_Equivalence.ipynb)
* [Efficient Scoring Functions](docs/Scoring_Functions.md)
* [Packed Indices for Mastermind Scores](docs/Score_Ordinals.md)
* [Score Caching Considered Harmful](docs/Score_Cache.md)
* [Initial Guesses](docs/Initial_Guesses.md)

## Results

More results and data are in the [results directory](results/).
Using the GPU for larger games is much faster, as you would expect. 5p8c is a nice example, SolverCPUFaster vs.
SolverCUDA:

|   Strategy    | Initial Guess | Max Turns | Average Turns | CPU-only (s) | GPU-only (s) |
|:-------------:|:-------------:|:---------:|:-------------:|:------------:|:------------:|
|     Knuth     |     11223     |     7     |    5.6084     |    2.4373    |    0.0177    |
|  Most Parts   |     11223     |     8     |    5.5491     |    1.0209    |    0.0175    |
| Expected Size |     11223     |     7     |    5.4997     |    2.5254    |    0.0175    |
|    Entropy    |     11223     |     7     |    5.4856     |    3.1512    |    0.0182    |

## Strategy Output

Results are post-processed into a "strategy" for playing any game of a given size. These strategies are output
as [GraphViz](https://graphviz.org/) graphs which can be rendered with any of the standard GraphViz engines.
See the [results directory](results/) for examples.

![4p 3-15c games w/ Knuth's algorithm](results/mastermind_strategy_knuth_4p.gif)

## Previous Versions and Easier Implementations

I originally wrote similar code in Java, since I was first motivated by the APCS students. I've kept the Java version
pretty straightforward, and it is an easier introduction to the problem than the optimized C++ code you'll find here.
See https://github.com/mikemag/CS-Education/tree/master/APCS/Mastermind

This C++ version was originally an evolution of the Java version, based on playing one game at a time. It grew to
include a GPU implementation written in Apple's Metal API for AMD GPUs, which I then ported to CUDA for Nvidia. However,
playing one game at a time isn't the best way to take full advantage of available GPU resources, so I made a large
switch to playing all games concurrently. The older version is interesting for a) the Metal impl, and b) the caching
approach to growing a gameplay strategy over time. I've kept it on
the [game_at_a_time](https://github.com/mikemag/Mastermind/tree/game_at_a_time) branch in this repo for reference.

## Building and Running

Most recently built and tested on the following systems:

* Ubuntu 22.04.2 LTS, g++ 11.4.0, CUDA Toolkit 13.5 (12.2 also works), w/ various Nvidia Ampere and Lovelace GPUs.
* macOS Tahoe 26.6, Apple M4 Max, Apple clang version 21.0.0.

If you build with CMake without the Nvidia CUDA Toolkit installed then the GPU support is turned off. 
Building on Ubuntu w/ the CUDA toolkit installed turns on the GPU support automatically. The GPU code is built for
compute capability 8.9 (RTX 4090) only; to run on an Ampere GPU like the RTX 3070 or 3090, change `CUDA_ARCHITECTURES`
in `CMakeLists.txt` to `86`, or `86;89` to build for both.

There is a CLion workspace included in the repo, so if you use CLion you can just clone and go. This is the way I
develop 95% of the code. Works with CLion 2025.3 and its bundled CMake 4.1.

To build and run from the command line instead (CMake 3.25.2 or later; the build type defaults to Release):

```bash
cmake -S . -B build
cmake --build build
./build/mastermind
```

Run it from the repo root: it reads `valid_solutions.json` and `ACReduced.json` from the current directory and writes
its stats file there.

This isn't an easy-to-use program; there are no command line options.
Basic config is done by editing settings at the top of main.cpp. Multiple runs over different algorithms are done by
changing the config vars in main.cpp to include the specific instantiations you wish to test.
Various experiment control flags are scattered throughout the Strategy classes.
A JSON file with stats and run parameters is produced at the end.

The program will tell you about the GPUs on your system and which one it selected when you run. 
System, CPU, and GPU details are recorded in the .json files.

## License

Code is licensed under the MIT license except as otherwise noted.
See [LICENSE](https://github.com/mikemag/Mastermind/blob/master/LICENSE) for details.

Documents and images are copyright by [Michael Magruder](https://github.com/mikemag) and licensed under a
[Creative Commons Attribution-ShareAlike 4.0 International License](http://creativecommons.org/licenses/by-sa/4.0/).

## References

[1] D.E. Knuth. The computer as Master Mind. Journal of Recreational Mathematics, 9(1):1–6, 1976.

[2] Geoffroy Ville, An Optimal Mastermind (4,7) Strategy and More Results in the Expected Case, March 2013, arXiv:
1305.1010 [cs.GT]. https://arxiv.org/abs/1305.1010

[3] Barteld Kooi, Yet another mastermind strategy. International Computer Games Association Journal, 28(1):13–20, 2005. https://www.researchgate.net/publication/30485793_Yet_another_Mastermind_strategy

  