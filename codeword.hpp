// Copyright (c) Michael M. Magruder (https://github.com/mikemag)
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <iostream>
#include <vector>

#include "score.hpp"
#include "utils.hpp"

// Class to hold just the pins of a codeword. These use less memory and bandwidth, and let us make the tradeoff between
// extra CPU time to compute color counts vs. memory. Currently, the GPU uses only these while the CPU uses Codeword,
// below, which adds colors and scoring methods.
//
// This is represented as a packed group of 4-bit digits, up to 8 digits. Colors are computed as needed, and packed into
// 64 or 128 bits.
template <uint8_t PIN_COUNT, uint8_t COLOR_COUNT>
class CodewordPins {
 public:
  using CT = typename std::conditional<(COLOR_COUNT <= sizeof(uint64_t)), uint64_t, unsigned __int128>::type;

  CUDA_HOST_AND_DEVICE constexpr CodewordPins() noexcept : codeword(0xFFFFFFFF) {}

  constexpr CodewordPins(uint32_t codeword) noexcept : codeword(codeword) {}

  CUDA_HOST_AND_DEVICE bool isInvalid() const { return codeword == 0xFFFFFFFF; }

  CUDA_HOST_AND_DEVICE bool operator==(const CodewordPins other) const { return codeword == other.codeword; }

  CUDA_HOST_AND_DEVICE uint32_t packedCodeword() const { return codeword; }
  CUDA_HOST_AND_DEVICE CT packedColors() const { return computeColorCounts<CT>(codeword); }

  constexpr static uint64_t TOTAL_CODEWORDS = constPow<uint64_t>(COLOR_COUNT, PIN_COUNT);
  constexpr static uint32_t ONE_PINS = 0x11111111u & ((1lu << PIN_COUNT * 4u) - 1);

  static std::vector<CodewordPins> &getAllCodewords();

  constexpr static uint32_t computeOrdinal(uint32_t word) {
    uint32_t o = 0;
    uint32_t mult = 1;
    for (int i = 0; i < PIN_COUNT; i++) {
      o += ((word & 0xFu) - 1) * mult;
      word >>= 4u;
      mult *= COLOR_COUNT;
    }
    return o;
  }

  CUDA_HOST_AND_DEVICE bool isClassRepresentative(uint32_t isZero, uint32_t isFree) const;

  // Compute color counts for a codeword, packed into a T. The 8-bit counters are needed for SSE/AVX vectorization, both
  // auto and by-hand, and for SIMD on the GPU. https://godbolt.org/z/bfM86K
  template <typename T>
  CUDA_HOST_AND_DEVICE constexpr static T computeColorCounts(uint32_t word) {
    T cc8 = 0;
    for (int i = 0; i < PIN_COUNT; i++) {
      cc8 += ((T)1) << (((word & 0xFu) - 1) * 8);
      word >>= 4u;
    }
    return cc8;
  }

 private:
  uint32_t codeword;

  // All codewords for the given pin and color counts.
  static inline std::vector<CodewordPins> allCodewords;
};

// Class to hold a codeword with its colors.
//
// Colors are pre-computed and packed into 128 bits for different versions of the scoring functions.
template <uint8_t PIN_COUNT, uint8_t COLOR_COUNT>
class Codeword {
 public:
  using PinsT = CodewordPins<PIN_COUNT, COLOR_COUNT>;

  // TODO: improve the CPU version to handle smaller color counts
  using CT = unsigned __int128;

  constexpr Codeword() noexcept : colorCounts(0) {}

  // nb: count straight into 128 bits. Apple clang 21 miscompiles widening packedColors() when it vectorizes this. Fixed
  // in LLVM 22, see https://github.com/llvm/llvm-project/issues/174046.
  constexpr Codeword(uint32_t codeword) noexcept
      : colorCounts(PinsT::template computeColorCounts<CT>(codeword)), pins(codeword) {}

  bool isInvalid() const { return pins.isInvalid(); }

  bool operator==(const Codeword other) const { return pins == other.pins; }

  uint32_t packedCodeword() const { return pins.packedCodeword(); }
  CT packedColors() const { return colorCounts; }

  constexpr static uint64_t TOTAL_CODEWORDS = PinsT::TOTAL_CODEWORDS;
  constexpr static Score WINNING_SCORE = Score(PIN_COUNT, 0);  // "0x40" for a 4-pin game.
  constexpr static uint32_t ONE_PINS = PinsT::ONE_PINS;

  Score score(const Codeword &guess) const;

  static std::vector<Codeword> &getAllCodewords();

  std::ostream &dump(std::ostream &stream) const;

  constexpr static uint32_t computeOrdinal(uint32_t word) { return PinsT::computeOrdinal(word); }

  bool isClassRepresentative(uint32_t isZero, uint32_t isFree) const {
    return pins.isClassRepresentative(isZero, isFree);
  }

 private:
  CT colorCounts;  // Room for 16 8-bit counters. nb: keep this first, scoring is slower with it after the pins.
  PinsT pins;

  // All codewords for the given pin and color counts.
  static inline std::vector<Codeword> allCodewords;

  Score scoreSimpleLoops(const Codeword &guess) const;
  Score scoreCountingScalar(const Codeword &guess) const;
  Score scoreCountingAutoVec(const Codeword &guess) const;
#if defined(__x86_64__) || defined(__ARM_NEON)
  Score scoreCountingHandVec(const Codeword &guess) const;
#endif
};

static_assert(sizeof(CodewordPins<4, 8>) == 4);
static_assert(sizeof(CodewordPins<4, 9>) == 4);
static_assert(sizeof(Codeword<4, 8>) == 32);
static_assert(__alignof__(Codeword<4, 8>) == 16);
static_assert(sizeof(Codeword<4, 9>) == 32);
static_assert(__alignof__(Codeword<4, 9>) == 16);

template <uint8_t PIN_COUNT, uint8_t COLOR_COUNT>
std::ostream &operator<<(std::ostream &stream, const Codeword<PIN_COUNT, COLOR_COUNT> &codeword);

#include "codeword.inl"
