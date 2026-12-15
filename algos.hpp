// Copyright (c) Michael M. Magruder (https://github.com/mikemag)
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cmath>

#include "preset_initial_guesses.h"

// Multiple algorithms for solving Mastermind
//
// There are many strategies for selecting the next "best" guess when playing Mastermind, and the types here capture
// some common ones. Most of them rely on splitting the remaining possible guesses into groups or subsets based on their
// scores vs each other.
//
// References:
// [1] D.E. Knuth. The computer as Master Mind. Journal of Recreational Mathematics, 9(1):1–6, 1976.
// https://www.cs.uni.edu/~wallingf/teaching/cs3530/resources/knuth-mastermind.pdf
//
// [2] Geoffroy Ville, An Optimal Mastermind (4,7) Strategy and More Results in the Expected Case, March
// 2013, arXiv:1305.1010 [cs.GT].
//
// [3] Barteld Kooi, Yet another mastermind Strategy. International Computer Games Association Journal,
// 28(1):13–20, 2005. https://www.researchgate.net/publication/30485793_Yet_another_Mastermind_strategy

// Each strategy has a version, which is recorded with every run. Bump it whenever a change makes the strategy play any
// game differently, i.e., whenever a strategy hash changes. That includes changes to code the strategies share, which
// need a bump for every strategy they affect. The scripts use the runs from the latest version of each strategy, and
// fall back to older ones for games which haven't been re-run yet. Runs from before this was recorded are version 0.

namespace Algos {

struct Knuth {
  using MaxSubsetSizeT = int32_t;
  constexpr static const char* name = "Knuth";
  constexpr static int version = 1;

  template <typename SubsetSizeT>
  CUDA_HOST_AND_DEVICE static void accumulateSubsetSize(SubsetSizeT& s) {
    s++;
  }

  using RankingAccumulatorType = uint32_t;
  using RankT = uint32_t;

  template <typename SubsetSizeT>
  CUDA_HOST_AND_DEVICE static void accumulateRanking(RankingAccumulatorType& rankingAccumulator, SubsetSizeT& s,
                                                     uint32_t possibleSolutionsCount) {
    if (s > rankingAccumulator) rankingAccumulator = s;
  }

  CUDA_HOST_AND_DEVICE static RankT computeRank(const RankingAccumulatorType rankingAccumulator,
                                                const uint32_t possibleSolutionsCount) {
    return possibleSolutionsCount - rankingAccumulator;
  }

  template <uint8_t PIN_COUNT, uint8_t COLOR_COUNT>
  constexpr static uint32_t presetInitialGuess() {
    return presetInitialGuessKnuth<PIN_COUNT, COLOR_COUNT>();
  }
};

struct MostParts {
  using MaxSubsetSizeT = int8_t;
  constexpr static const char* name = "Most Parts";
  constexpr static int version = 1;

  template <typename SubsetSizeT>
  CUDA_HOST_AND_DEVICE static void accumulateSubsetSize(SubsetSizeT& s) {
    s = 1;
  }

  using RankingAccumulatorType = uint32_t;
  using RankT = uint32_t;

  template <typename SubsetSizeT>
  CUDA_HOST_AND_DEVICE static void accumulateRanking(RankingAccumulatorType& rankingAccumulator, SubsetSizeT& s,
                                                     uint32_t possibleSolutionsCount) {
    rankingAccumulator++;
  }

  CUDA_HOST_AND_DEVICE static RankT computeRank(RankingAccumulatorType rankingAccumulator,
                                                uint32_t possibleSolutionsCount) {
    return rankingAccumulator;
  }

  template <uint8_t PIN_COUNT, uint8_t COLOR_COUNT>
  constexpr static uint32_t presetInitialGuess() {
    return presetInitialGuessMostParts<PIN_COUNT, COLOR_COUNT>();
  }
};

struct ExpectedSize {
  using MaxSubsetSizeT = int32_t;
  constexpr static const char* name = "Expected Size";
  constexpr static int version = 2;

  template <typename SubsetSizeT>
  CUDA_HOST_AND_DEVICE static void accumulateSubsetSize(SubsetSizeT& s) {
    s++;
  }

  using RankingAccumulatorType = uint64_t;
  using RankT = uint64_t;

  template <typename SubsetSizeT>
  CUDA_HOST_AND_DEVICE static void accumulateRanking(RankingAccumulatorType& rankingAccumulator, SubsetSizeT& s,
                                                     uint32_t possibleSolutionsCount) {
    rankingAccumulator += static_cast<uint64_t>(s) * static_cast<uint64_t>(s);
  }

  // The expected size of a guess is sum(s*s) / n over the subset sizes s, with n possible solutions. n is the same for
  // every guess in a region, so minimizing the expected size is the same as minimizing sum(s*s). Rank must be larger
  // for better guesses, so use n*n - sum(s*s). This is exact, with no floating point, and is always non-negative since
  // sum(s*s) <= n*n. Scaling a floating point expected size into 32 bits is not enough: with n up to ~43 million the
  // expected size is easily over 4295, and scaling by 1e6 then overflows, so every guess in a large region tied.
  CUDA_HOST_AND_DEVICE constexpr static RankT computeRank(RankingAccumulatorType rankingAccumulator,
                                                          uint32_t possibleSolutionsCount) {
    return static_cast<uint64_t>(possibleSolutionsCount) * possibleSolutionsCount - rankingAccumulator;
  }

  template <uint8_t PIN_COUNT, uint8_t COLOR_COUNT>
  constexpr static uint32_t presetInitialGuess() {
    return presetInitialGuessExpectedSize<PIN_COUNT, COLOR_COUNT>();
  }
};

struct Entropy {
  using MaxSubsetSizeT = int32_t;
  constexpr static const char* name = "Entropy";
  constexpr static int version = 1;

  template <typename SubsetSizeT>
  CUDA_HOST_AND_DEVICE static void accumulateSubsetSize(SubsetSizeT& s) {
    s++;
  }

  using RankingAccumulatorType = float;
  using RankT = uint32_t;

  template <typename SubsetSizeT>
  CUDA_HOST_AND_DEVICE static void accumulateRanking(RankingAccumulatorType& rankingAccumulator, SubsetSizeT& s,
                                                     uint32_t possibleSolutionsCount) {
    float pi = (float)s / possibleSolutionsCount;
    rankingAccumulator -= pi * log(pi);
  }

  CUDA_HOST_AND_DEVICE static RankT computeRank(RankingAccumulatorType rankingAccumulator,
                                                uint32_t possibleSolutionsCount) {
    return round(rankingAccumulator * 1'000'000'000.0);  // 9 digits of precision
  }

  template <uint8_t PIN_COUNT, uint8_t COLOR_COUNT>
  constexpr static uint32_t presetInitialGuess() {
    return presetInitialGuessEntropy<PIN_COUNT, COLOR_COUNT>();
  }
};

// Little tests: for 1M possible solutions, these two used to saturate a 32-bit rank and tie.
static_assert(ExpectedSize::computeRank(450'000'000'000, 1'000'000) <
              ExpectedSize::computeRank(440'000'000'000, 1'000'000));

}  // namespace Algos
