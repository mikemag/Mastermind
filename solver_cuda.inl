// Copyright (c) Michael M. Magruder (https://github.com/mikemag)
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

#define CUB_STDERR
#include <thrust/device_free.h>
#include <thrust/device_malloc.h>
#include <thrust/device_vector.h>
#include <thrust/for_each.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/logical.h>
#include <thrust/memory.h>
#include <thrust/partition.h>
#include <thrust/tuple.h>
#include <thrust/unique.h>
#include <thrust/zip_function.h>

#include <algorithm>
#include <cassert>
#include <cub/cub.cuh>
#include <cuda/barrier>
#include <cuda/functional>
#include <cuda/iterator>
#include <map>
#include <new>
#include <vector>

#include "algos.hpp"
#include "codeword.hpp"

// CUDA implementation for playing all games at once
//
// See solver_cuda.hpp for an overview.
//
// nb: scores here are not the classic combination of black hits and white hits. A score's ordinal is (b(p + 1) -
// ((b - 1)b) / 2) + w. See docs/Score_Ordinals.md for details. By using the score's ordinal we can have densely packed
// set of counters to form the subset counts as we go.

// Counter's we'll use on both the CPU and GPU
template <typename SolverConfig>
struct Counters {
  using S = SolverCUDA<SolverConfig>;
  constexpr static int SCORES = find_counter(S::counterDescs, "Scores");
  constexpr static int TINY_REGIONS = find_counter(S::counterDescs, "Tiny Regions");
  constexpr static int TINY_GAMES = find_counter(S::counterDescs, "Tiny Games");
  constexpr static int FDOPT_REGIONS = find_counter(S::counterDescs, "FDOpt Regions");
  constexpr static int FDOPT_GAMES = find_counter(S::counterDescs, "FDOpt Games");
  constexpr static int BIG_REGIONS = find_counter(S::counterDescs, "Big Regions");
  constexpr static int ACR_COUNT = find_counter(S::counterDescs, "ACr Count");
  constexpr static int ACR_SIZE = find_counter(S::counterDescs, "ACr Size");
};

// Mastermind scoring function
//
// This mirrors the scalar version very closely. It's the full counting method from Knuth, plus some fun bit twiddling
// hacks and SWAR action. This is O(1) using warp SIMD intrinsics.
//
// Find black hits with xor, which leaves zero nibbles on matches, then count the zeros in the result. This is a
// variation on determining if a word has a zero byte from https://graphics.stanford.edu/~seander/bithacks.html. This
// part ends with using the GPU's SIMD popcount() to count the zero nibbles.
//
// Next, color counts come pre-computed, and we can run over them and add up total hits, per Knuth[1], by aggregating
// min color counts between the secret and guess. There's no fast SIMD min on the GPU, though. Maxwell and later emulate
// __vminu4 with several instructions. But they do have a sum of absolute differences, and since
//
//   min(s, g) = (s + g - |s - g|) / 2
//
// and the color counts for a codeword always sum to p, the sum of the mins is p - sum(|s - g|) / 2. The sum of absolute
// differences is always even.
//
// Note this is specialized based on the number of colors in the game. There are 4 colors in each word, and games with
// fewer colors require fewer ops to reduce. Words past the last color are never read. PSChunk relies on this.
//
// Here's the asm for an early draft: https://godbolt.org/z/n1GE5P5GP The current code has a bunch of dependencies that
// make a quick compiler explorer link hard.
template <typename SolverConfig>
__device__ uint scoreCodewords(const uint32_t secret, const uint4 secretColors, const uint32_t guess,
                               const uint4 guessColors) {
  constexpr uint unusedPinsMask = 0xFFFFFFFFu & ~((1lu << SolverConfig::PIN_COUNT * 4u) - 1);
  uint v = secret ^ guess;  // Matched pins are now 0.
  v |= unusedPinsMask;      // Ensure that any unused pin positions are non-zero.
  uint r = ~((((v & 0x77777777u) + 0x77777777u) | v) | 0x77777777u);  // Yields 1 bit per matched pin
  uint b = __popc(r);

  uint sad = __vsadu4(secretColors.x, guessColors.x);
  sad += __vsadu4(secretColors.y, guessColors.y);
  if constexpr (SolverConfig::COLOR_COUNT > 8) sad += __vsadu4(secretColors.z, guessColors.z);
  if constexpr (SolverConfig::COLOR_COUNT > 12) sad += __vsadu4(secretColors.w, guessColors.w);
  uint allHits = SolverConfig::PIN_COUNT - sad / 2;

  return ((b * (2 * SolverConfig::PIN_COUNT + 1 - b)) / 2) + allHits;
}

// Color counts for a codeword, computed from its pins and split into 32-bit words for scoreCodewords().
template <typename CodewordT>
__device__ uint4 packedColorsCUDA(const CodewordT& codeword) {
  auto cc = codeword.packedColors();
  if constexpr (sizeof(cc) == 8) {
    return {uint(cc), uint(cc >> 32), 0, 0};
  } else {
    return {uint(cc), uint(cc >> 32), uint(cc >> 64), uint(cc >> 96)};
  }
}

// A piece of PS in shared memory, with color counts. Codewords in global memory are just pins, and every thread in a
// block scores the same PS, so the block reads PS and builds the color counts once for all of its threads.
//
// Games with up to 12 colors don't use the last word of color counts, so the pins go there and one load gets it all.
template <typename SolverConfig>
struct PSChunk {
  constexpr static uint32_t SIZE = 128;
  constexpr static bool PINS_WITH_COLORS = SolverConfig::COLOR_COUNT <= 12;

  uint4 colors[SIZE];
  uint32_t pins[PINS_WITH_COLORS ? 1 : SIZE];  // Unused when the pins are with the colors

  // Every thread in the block loads a share of the colors. nb: sync before scoring the chunk, and before loading the
  // next one.
  template <typename CodewordT>
  __device__ void load(const CodewordT* __restrict__ ps, uint32_t length) {
    for (uint32_t i = threadIdx.x; i < length; i += blockDim.x) {
      uint4 c = packedColorsCUDA(ps[i]);
      if constexpr (PINS_WITH_COLORS) {
        c.w = ps[i].packedCodeword();
      } else {
        pins[i] = ps[i].packedCodeword();
      }
      colors[i] = c;
    }
  }
};

// Score a chunk of possible solutions against a given secret and add them to the subset sizes, which are the number of
// codewords per score.
template <typename SolverConfig, typename SubsetSizeT>
__device__ void computeSubsetSizes(SubsetSizeT* __restrict__ subsetSizes, const uint32_t secret,
                                   const uint4 secretColors, const PSChunk<SolverConfig>& chunk, uint32_t length) {
  for (uint32_t i = 0; i < length; i++) {
    uint4 psColors = chunk.colors[i];
    uint32_t ps = PSChunk<SolverConfig>::PINS_WITH_COLORS ? psColors.w : chunk.pins[i];
    uint score = scoreCodewords<SolverConfig>(secret, secretColors, ps, psColors);
    SolverConfig::ALGO::accumulateSubsetSize(subsetSizes[score]);
  }
}

// TODO: this is an attempt to stagger access to PS across all threads in the block, to try to parallelize and coalesce
// reads. It's strictly worse than the normal way above, though I expected it to do better. Too much overhead? Bad
// theory? Shrinking bs to 16 or 8 goes faster than blockDim.x
template <typename SolverConfig, typename SubsetSizeT, typename CodewordT>
__device__ void computeSubsetSizesStaggered(SubsetSizeT* __restrict__ subsetSizes, const uint32_t secret,
                                            const uint4 secretColors, const CodewordT* __restrict__ regionIDsAsCodeword,
                                            uint32_t regionStart, uint32_t regionLength) {
  auto s = regionStart;
  auto e = regionStart + regionLength;
  auto bs = blockDim.x;
  for (auto i = s; i < e; i += bs) {
    auto l = min(bs, e - i);
    auto j = i + (threadIdx.x % l);
    auto ke = i + l;
    for (auto k = i; k < ke; k++) {
      auto& ps = regionIDsAsCodeword[j++];
      if (j == ke) j = i;
      uint score = scoreCodewords<SolverConfig>(secret, secretColors, ps.packedCodeword(), packedColorsCUDA(ps));
      SolverConfig::ALGO::accumulateSubsetSize(subsetSizes[score]);
    }
  }
}

// Keeps an index into the all codewords vector together with a rank on the GPU, and whether this codeword is a
// possible solution. The rank is first to keep a 64-bit rank from padding this out to 24 bytes.
template <typename RankT>
struct IndexAndRank {
  RankT rank;
  uint32_t index;
  bool isPossibleSolution;
};

// Reducer for per-thread guesses, used for CUB per-block and device reductions.
template <typename RankT>
struct IndexAndRankReducer {
  __device__ __forceinline__ IndexAndRank<RankT> operator()(const IndexAndRank<RankT>& a,
                                                            const IndexAndRank<RankT>& b) const {
    // Always take the best rank. If it's a tie, take the one that could be a solution. If that's a tie, take lexically
    // first.
    if (b.rank > a.rank) return b;
    if (a.rank > b.rank) return a;  // nb: 'b.rank <' could be parsed as the start of std::rank<> in this template
    if (b.isPossibleSolution ^ a.isPossibleSolution) return b.isPossibleSolution ? b : a;
    return (b.index < a.index) ? b : a;
  }
};

// Holds all the constants we need to kick off the CUDA kernel for all the subsetting algos given a solver config.
// Computes how many threads per block, blocks needed, and importantly shared memory size. Can override the subset
// counter type to be smaller than the one given by the Strategy when we know the max subset size is small enough.
template <typename SolverConfig_, typename SubsetSizeOverrideT = uint32_t>
struct SubsettingAlgosKernelConfig {
  using SolverConfig = SolverConfig_;
  static constexpr uint8_t PIN_COUNT = SolverConfig::PIN_COUNT;
  static constexpr uint8_t COLOR_COUNT = SolverConfig::COLOR_COUNT;
  static constexpr bool LOG = SolverConfig::LOG;
  using ALGO = typename SolverConfig::ALGO;
  using CodewordT = typename SolverConfig::CodewordT::PinsT;
  using IndexAndRankT = IndexAndRank<typename ALGO::RankT>;

  // Total scores = (PIN_COUNT * (PIN_COUNT + 3)) / 2, but +1 for imperfect packing.
  static constexpr int TOTAL_PACKED_SCORES = ((PIN_COUNT * (PIN_COUNT + 3)) / 2) + 1;

  using SubsetSizeT =
      typename std::conditional<sizeof(SubsetSizeOverrideT) < sizeof(typename SolverConfig::SubsetSizeT),
                                SubsetSizeOverrideT, typename SolverConfig::SubsetSizeT>::type;

  // This subset size is good given the PS size, or this is the default type provided by the Strategy.
  // No subset can be larger than PS, but a single subset may equal PS in the worst case.
  __host__ __device__ static bool shouldUseType(uint32_t possibleSolutionsCount) {
    return possibleSolutionsCount < cuda::std::numeric_limits<SubsetSizeT>::max() ||
           sizeof(SubsetSizeOverrideT) == sizeof(typename SolverConfig::SubsetSizeT);
  }

  static constexpr uint32_t SHARED_MEM_SIZE = 48 * 1024;  // Appears to be the limit on all modern CUDA devices

  // Max threads we could put in a group given how much shared memory space we need for packed subset counters.
  // This is rounded down to the prior power of two to satisfy the final reduction step.
  template <typename T>
  __host__ __device__ constexpr static uint32_t maxThreadsFromSubsetType() {
    uint32_t sharedMemPerThread = sizeof(T) * TOTAL_PACKED_SCORES;
    uint32_t threadsPerBlock = nextPowerOfTwo((SHARED_MEM_SIZE / sharedMemPerThread) / 2);
    return threadsPerBlock;
  }

  // How many threads will be put in each block. Always at least one warp, but no more than 512 (which needs to be tuned
  // more; 512 is picked based on results from 8p5c runs on MostParts and Knuth.)
  template <typename T>
  __host__ __device__ constexpr static uint32_t threadsPerBlock(const uint64_t totalCodewords) {
    return cudaExtra::std::clamp(
        cudaExtra::std::min(static_cast<uint64_t>(maxThreadsFromSubsetType<T>()), totalCodewords), 32ul, 512ul);
  }
  static constexpr uint32_t THREADS_PER_BLOCK = threadsPerBlock<SubsetSizeT>(CodewordT::TOTAL_CODEWORDS);

  // How many blocks we'll launch. This is rounded up to ensure we capture the last partial block. All kernels are
  // written to tolerate an incomplete final block.
  __host__ __device__ constexpr static uint32_t numBlocks(const uint64_t totalCodewords,
                                                          const uint32_t threadsPerBlock) {
    return (totalCodewords + threadsPerBlock - 1) / threadsPerBlock;
  }
  static constexpr uint32_t NUM_BLOCKS = numBlocks(CodewordT::TOTAL_CODEWORDS, THREADS_PER_BLOCK);

  // These are the worst-case values over all types this config will be specialized with. Currently, those are 1, 2, and
  // 4 byte types. We use the most blocks with the largest type, but we need the most space for codewords with the
  // smallest type since the block size is larger, and we round up a full block.
  static constexpr uint32_t LARGEST_NUM_BLOCKS =
      numBlocks(CodewordT::TOTAL_CODEWORDS, threadsPerBlock<uint32_t>(CodewordT::TOTAL_CODEWORDS));

  using BlockReduce = cub::BlockReduce<IndexAndRankT, THREADS_PER_BLOCK>;

  union SharedMemLayout {
    SubsetSizeT subsetSizes[TOTAL_PACKED_SCORES * THREADS_PER_BLOCK];
    typename BlockReduce::TempStorage reducerTmpStorage;
    IndexAndRankT aggregate;  // Ensure alignment for these
  };
};

// Little tests
using testConfig = SubsettingAlgosKernelConfig<SolverConfig<8, 5, false, Algos::Knuth>>;
static_assert(nextPowerOfTwo(uint32_t(136)) == 256);
static_assert(testConfig::maxThreadsFromSubsetType<uint32_t>() == 256);
static_assert(testConfig::numBlocks(testConfig::CodewordT::TOTAL_CODEWORDS,
                                    testConfig::threadsPerBlock<uint32_t>(testConfig::CodewordT::TOTAL_CODEWORDS)) ==
              1526);

// Most regions given to one launch of the full subsetting kernel.
constexpr static uint32_t concurrentSubsettingKernels = 256;

// The regions given to one launch of the full subsetting kernel, passed to the kernels by value. They all use the same
// subset size type and the same AC or ACr length, so they all get the same number of blocks. Region i of the launch is
// blockIdx.y == i.
struct SubsettingRegions {
  struct Region {
    uint32_t start;
    uint32_t length;
    uint32_t acrStart;  // Where its ACr is in the ACr buffer, or max() if it uses all of AC
  } regions[concurrentSubsettingKernels];
};

// This takes two sets of codewords: the "all codewords" set, which is every possible codeword, and the "possible
// solutions" set. The all codewords set is placed into GPU memory once at program start and remains constant. The
// possible solutions set changes each time, both content and length, and is a sub-set of allCodewords.
//
// All codeword pairs are scored and subset sizes computed, then each codeword is ranked for the algorithm we're
// running. Finally, each block computes the best ranked codeword in the group, and we look for fully discriminating
// codewords.
//
// Output is an array of IndexAndRanks for the best selections from each block, and a single fully discriminating
// guess.
//
// Finally, there's shared block memory for each thread with enough room for all the intermediate subset sizes,
// reduction space, etc., and for the chunk of possible solutions the whole block is scoring.
//
// One launch handles a batch of regions, one per blockIdx.y. Each region's blocks leave their best guesses in their own
// row of perBlockSolutions.
template <typename SubsettingAlgosKernelConfig, typename CodewordT>
__global__ void subsettingAlgosKernel(
    const CodewordT* __restrict__ allCodewords, const CodewordT* __restrict__ regionIDsAsCodeword,
    const __grid_constant__ SubsettingRegions regions,
    typename SubsettingAlgosKernelConfig::IndexAndRankT* __restrict__ perBlockSolutions,
    const uint32_t* __restrict__ acrBuffer, uint32_t acrLength) {
  __shared__ typename SubsettingAlgosKernelConfig::SharedMemLayout sharedMem;
  using Chunk = PSChunk<typename SubsettingAlgosKernelConfig::SolverConfig>;
  __shared__ Chunk chunk;
  static_assert(sizeof(sharedMem) + sizeof(chunk) <= SubsettingAlgosKernelConfig::SHARED_MEM_SIZE);

  const uint32_t regionStart = regions.regions[blockIdx.y].start;
  const uint32_t regionLength = regions.regions[blockIdx.y].length;
  const uint32_t acrStart = regions.regions[blockIdx.y].acrStart;
  const uint32_t* acr = acrStart == cuda::std::numeric_limits<uint32_t>::max() ? nullptr : &acrBuffer[acrStart];
  perBlockSolutions += gridDim.x * blockIdx.y;

  const uint tidGrid = blockDim.x * blockIdx.x + threadIdx.x;

  bool isPossibleSolution = false;
  using ALGO = typename SubsettingAlgosKernelConfig::SolverConfig::ALGO;
  typename ALGO::RankT rank = 0;  // A rank of 0 will prevent invalid codewords from being chosen.

  // Initially assume we're working on the full AC
  auto totalCodewords = SubsettingAlgosKernelConfig::CodewordT::TOTAL_CODEWORDS;
  uint32_t acIndex = tidGrid;

  // If we do have a ACr, then reduce the number of codewords we're working on, and indirect through it to get the
  // actual codeword from AC.
  if (acr != nullptr) {
    totalCodewords = acrLength;
  }

  // The whole block works together on each chunk of PS. Extra threads in the last block score the first codeword to
  // keep in step, but don't rank it.
  if (tidGrid >= totalCodewords) {
    acIndex = 0;
  } else if (acr != nullptr) {
    acIndex = acr[tidGrid];
  }

  auto subsetSizes = &sharedMem.subsetSizes[threadIdx.x * SubsettingAlgosKernelConfig::TOTAL_PACKED_SCORES];
  for (int i = 0; i < SubsettingAlgosKernelConfig::TOTAL_PACKED_SCORES; i++) subsetSizes[i] = 0;

  const uint32_t secret = allCodewords[acIndex].packedCodeword();
  const uint4 secretColors = packedColorsCUDA(allCodewords[acIndex]);
  for (uint32_t i = 0; i < regionLength; i += Chunk::SIZE) {
    uint32_t chunkLength = min(Chunk::SIZE, regionLength - i);
    chunk.load(&regionIDsAsCodeword[regionStart + i], chunkLength);
    __syncthreads(); // Colors for this chunk loaded
    computeSubsetSizes(subsetSizes, secret, secretColors, chunk, chunkLength);
    __syncthreads(); // Ready to go around and load more colors again
  }

  if (tidGrid < totalCodewords) {
    auto possibleSolutionsCount = regionLength;
    isPossibleSolution = subsetSizes[SubsettingAlgosKernelConfig::TOTAL_PACKED_SCORES - 1] > 0;

    typename ALGO::RankingAccumulatorType rankingAccumulator{};
    for (int i = 0; i < SubsettingAlgosKernelConfig::TOTAL_PACKED_SCORES; i++) {
      if (subsetSizes[i] > 0) {
        ALGO::accumulateRanking(rankingAccumulator, subsetSizes[i], possibleSolutionsCount);
      }
    }

    rank = ALGO::computeRank(rankingAccumulator, possibleSolutionsCount);
  }

  // Reduce to find the best solution we have in this block. This keeps the codeword index, rank, and possible solution
  // indicator together.
  __syncthreads();
  typename SubsettingAlgosKernelConfig::IndexAndRankT iar{rank, acIndex, isPossibleSolution};
  typename SubsettingAlgosKernelConfig::IndexAndRankT bestSolution =
      typename SubsettingAlgosKernelConfig::BlockReduce(sharedMem.reducerTmpStorage)
          .Reduce(iar, IndexAndRankReducer<typename ALGO::RankT>());

  if (threadIdx.x == 0) {
    perBlockSolutions[blockIdx.x] = bestSolution;
  }
}

// Reduce the per-block best guesses from subsettingAlgosKernel to generate a single, best guess. This is then set
// as the next move for the region. One block per region.
template <uint32_t blockSize, typename RankT>
__global__ void reduceBestGuess(IndexAndRank<RankT>* __restrict__ perBlockSolutions, const uint32_t solutionsCount,
                                const uint32_t* __restrict__ regionIDsAsIndex, uint32_t* __restrict__ nextMoves,
                                const __grid_constant__ SubsettingRegions regions) {
  perBlockSolutions += solutionsCount * blockIdx.x;
  const uint32_t regionStart = regions.regions[blockIdx.x].start;
  const uint32_t regionLength = regions.regions[blockIdx.x].length;

  uint32_t idx = threadIdx.x;
  IndexAndRankReducer<RankT> reduce;
  IndexAndRank<RankT> bestGuess{0, 0, false};
  for (uint32_t i = idx; i < solutionsCount; i += blockSize) {
    bestGuess = reduce(bestGuess, perBlockSolutions[i]);
  }

  __shared__ IndexAndRank<RankT> shared[blockSize];
  shared[idx] = bestGuess;
  __syncthreads();

  for (uint32_t size = blockSize / 2; size > 0; size /= 2) {
    if (idx < size) {
      shared[idx] = reduce(shared[idx], shared[idx + size]);
    }
    __syncthreads();
  }

  for (uint32_t i = idx; i < regionLength; i += blockSize) {
    nextMoves[regionIDsAsIndex[i + regionStart]] = shared[0].index;
  }
}

// Runs the full kernel for all the subsetting algorithms, plus the reducer afterwards, for regionCount regions which
// all use this config's subset size type and the same AC or ACr length. Results in nextMoves populated with the best
// guess for each region.
template <typename SubsettingAlgosKernelConfig, typename CodewordT>
void launchSubsettingKernel(const CodewordT* __restrict__ allCodewords,
                            const CodewordT* __restrict__ regionIDsAsCodeword,
                            const uint32_t* __restrict__ regionIDsAsIndex, uint32_t* __restrict__ nextMoves,
                            const SubsettingRegions& regions, const uint32_t regionCount,
                            typename SubsettingAlgosKernelConfig::IndexAndRankT* __restrict__ perBlockSolutions,
                            const uint32_t* __restrict__ acrBuffer, uint32_t acrLength) {
  // There's a constant def for blocks, threads, and shared mem layout based on |AC|. With the case equivalence opt,
  // those values are too large as |ACr| < |AC|, often by quite a lot. Adjust the number of blocks here. The threads per
  // block and shared mem size won't change, and they're too large, but that's not the end of the world. Ideally I'd
  // switch to dynamic shared memory, but I'm lazy.
  auto numBlocks = SubsettingAlgosKernelConfig::NUM_BLOCKS;
  if (acrLength != CodewordT::TOTAL_CODEWORDS) {
    numBlocks = SubsettingAlgosKernelConfig::numBlocks(acrLength, SubsettingAlgosKernelConfig::THREADS_PER_BLOCK);
  }

  subsettingAlgosKernel<SubsettingAlgosKernelConfig>
      <<<dim3(numBlocks, regionCount), SubsettingAlgosKernelConfig::THREADS_PER_BLOCK>>>(
          allCodewords, regionIDsAsCodeword, regions, perBlockSolutions, acrBuffer, acrLength);
  CubDebug(cudaGetLastError());

  // nb: block size on this one must be a power of 2
  reduceBestGuess<128, typename SubsettingAlgosKernelConfig::ALGO::RankT>
      <<<regionCount, 128>>>(perBlockSolutions, numBlocks, regionIDsAsIndex, nextMoves, regions);
  CubDebug(cudaGetLastError());
}

// Holds all the constants we need to kick off the CUDA kernel for all the fully discriminating optimization given a
// solver config.
template <typename SolverConfig_>
struct FDOptKernelConfig {
  using SolverConfig = SolverConfig_;
  static constexpr uint8_t PIN_COUNT = SolverConfig::PIN_COUNT;
  static constexpr uint8_t COLOR_COUNT = SolverConfig::COLOR_COUNT;
  static constexpr bool LOG = SolverConfig::LOG;
  using CodewordT = typename SolverConfig::CodewordT::PinsT;

  // Total scores = (PIN_COUNT * (PIN_COUNT + 3)) / 2, but +1 for imperfect packing.
  static constexpr int TOTAL_PACKED_SCORES = ((PIN_COUNT * (PIN_COUNT + 3)) / 2) + 1;

  using SubsetSizeT = uint8_t;

  static constexpr uint32_t THREADS_PER_BLOCK = 32;
  static constexpr uint32_t NUM_BLOCKS = 1;

  using SmallOptsBlockReduce = cub::WarpReduce<uint>;

  union SharedMemLayout {
    SubsetSizeT subsetSizes[TOTAL_PACKED_SCORES * THREADS_PER_BLOCK];
    typename SmallOptsBlockReduce::TempStorage smallOptsReducerTmpStorage;
  };
};

// Optimization from [2]: if the possible solution set is smaller than the number of possible scores, and if one
// codeword can fully discriminate all the possible solutions (i.e., it produces a different score for each one), then
// play it right away since it will tell us the winner.
//
// This compares PS with itself looking for a fully discriminating guess, and marks the region found if there is one.
// The rest are left for the full algo.
//
// This is an interesting shortcut. It doesn't change the results of the subsetting algorithms at all: average turns,
// max turns, max secret, and the full histograms all remain precisely the same. What does change is the number of
// scores computed, and the run time.
//
// nb: one block, one warp per region for this one. Max region length is 45 for 8 pin games, which is our pin max, so
// fewer than half the threads even have to loop to pickup all the data, and we get away with a single warp reduction.
template <typename FDOptKernelConfig, typename CodewordT>
__global__ void fullyDiscriminatingOpt(const CodewordT* __restrict__ regionIDsAsCodeword,
                                       const uint32_t* __restrict__ regionIDsAsIndex,
                                       const uint32_t* __restrict__ regionStarts,
                                       const uint32_t* __restrict__ regionLengths, const uint32_t offset,
                                       uint32_t* __restrict__ nextMoves, uint8_t* __restrict__ found) {
  assert(blockDim.x == 32);  // Single warp

  const uint32_t regionStart = regionStarts[offset + blockIdx.x];
  const uint32_t regionLength = regionLengths[offset + blockIdx.x];

  using SolverConfig = typename FDOptKernelConfig::SolverConfig;
  __shared__ typename FDOptKernelConfig::SharedMemLayout sharedMem;
  uint result = cuda::std::numeric_limits<uint>::max();

  // These regions always fit in a single chunk
  __shared__ PSChunk<SolverConfig> chunk;
  static_assert(SolverConfig::TOTAL_PACKED_SCORES <= PSChunk<SolverConfig>::SIZE);
  chunk.load(&regionIDsAsCodeword[regionStart], regionLength);
  __syncthreads();

  for (uint idx = threadIdx.x; idx < regionLength; idx += blockDim.x) {
    auto subsetSizes = &sharedMem.subsetSizes[threadIdx.x * SolverConfig::TOTAL_PACKED_SCORES];
    for (int i = 0; i < SolverConfig::TOTAL_PACKED_SCORES; i++) subsetSizes[i] = 0;

    computeSubsetSizes(subsetSizes, regionIDsAsCodeword[idx + regionStart].packedCodeword(),
                       packedColorsCUDA(regionIDsAsCodeword[idx + regionStart]), chunk, regionLength);

    uint32_t totalUsedSubsets = 0;
    for (int i = 0; i < SolverConfig::TOTAL_PACKED_SCORES; i++) {
      if (subsetSizes[i] > 0) {
        totalUsedSubsets++;
      }
    }

    if (totalUsedSubsets == regionLength) {
      result = min(result, regionIDsAsIndex[idx + regionStart]);
    }
  }

  __syncthreads();
  uint bestSolution = typename FDOptKernelConfig::SmallOptsBlockReduce(sharedMem.smallOptsReducerTmpStorage)
                          .Reduce(result, [](uint a, uint b) { return min(a, b); });

  if (threadIdx.x == 0) {
    found[blockIdx.x] = bestSolution < cuda::std::numeric_limits<uint>::max();
    if (bestSolution < cuda::std::numeric_limits<uint>::max()) {
      for (int i = 0; i < regionLength; i++) {
        nextMoves[regionIDsAsIndex[i + regionStart]] = bestSolution;
      }
    }
  }
}

// Handle all the 1 & 2 size regions by selecting the first guess.
__global__ void nextGuessTiny(const uint32_t* __restrict__ regionIDsAsIndex, uint32_t* __restrict__ nextMoves,
                              const uint32_t* __restrict__ regionStarts, const uint32_t* __restrict__ regionLengths,
                              const uint32_t regionCount) {
  for (uint32_t runIndex = threadIdx.x; runIndex < regionCount; runIndex += blockDim.x) {
    auto regionStart = regionStarts[runIndex];
    auto regionLength = regionLengths[runIndex];
    if (regionLength == 1) {
      nextMoves[regionIDsAsIndex[regionStart]] = regionIDsAsIndex[regionStart];
    } else if (regionLength == 2) {
      auto lexicallyFirst = min(regionIDsAsIndex[regionStart], regionIDsAsIndex[regionStart + 1]);
      nextMoves[regionIDsAsIndex[regionStart]] = lexicallyFirst;
      nextMoves[regionIDsAsIndex[regionStart + 1]] = lexicallyFirst;
    }
  }
}

// The Zero and Free colors of each ACr to build in one pass over AC, and where it goes in the ACr buffer. Passed to the
// kernel by value.
constexpr static uint32_t acrPerBuildLaunch = 2048;  // Largest power of two within the 32 KB kernel parameter limit
constexpr static uint32_t acrBuildThreadsPerBlock = 256;   // Arbitrary: 64-256 give the same occupancy
constexpr static uint32_t acrBufferMaxACrs = 128;          // ACr buffer size, in the game's largest ACr
constexpr static uint64_t acrBufferMaxBytes = 8ull << 30;  // Cap, so the biggest games still fit in GPU memory
struct ACrBuildList {
  struct ACr {
    uint32_t zero;
    uint32_t free;
    uint32_t start;
  } acr[acrPerBuildLaunch];
};

// Builds a list of ACr in one pass over AC. Each thread checks one codeword against every ACr in the list, and appends
// it to the ones it's the class representative for. The order within each ACr doesn't matter, since the reducers break
// ties by codeword index. Each warp takes the space for its codewords with one atomic per ACr.
template <typename CodewordT>
__global__ void buildACr(const CodewordT* __restrict__ allCodewords, const __grid_constant__ ACrBuildList builds,
                         const uint32_t buildCount, uint32_t* __restrict__ acrFill, uint32_t* __restrict__ acrBuffer) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const bool isCodeword = index < CodewordT::TOTAL_CODEWORDS;
  const CodewordT cw = allCodewords[isCodeword ? index : 0];
  const uint32_t lane = threadIdx.x % 32;

  for (uint32_t k = 0; k < buildCount; k++) {
    const bool isRepresentative = isCodeword && cw.isClassRepresentative(builds.acr[k].zero, builds.acr[k].free);
    const uint32_t representatives = __ballot_sync(0xFFFFFFFF, isRepresentative);
    if (representatives == 0) continue;  // none in this warp!

    const int leader = __ffs(representatives) - 1;
    uint32_t base = 0;
    if (lane == leader) base = atomicAdd(&acrFill[k], __popc(representatives));  // space for this warp's results
    base = __shfl_sync(0xFFFFFFFF, base, leader);
    if (isRepresentative) {
      acrBuffer[builds.acr[k].start + base + __popc(representatives & ((1u << lane) - 1))] = index;
    }
  }
}

// See the overview of the algorithm in solver_cuda.hpp.
//
// This builds all the buffers we need on-device for gameplay state, then loops playing all games a turn at a time
// until all games have been won. I've used Thrust to try to keep the bulk of it fairly simple.
//
// Note: this uses a lot of device memory right now. Need to figure out the max size game as is and go from there.
//  - could make a packed regionID w/ 6bit scores
//  - region starts and lengths could be delta coded and variable size, etc.
//
// Much of this work is a serial list of Thrust kernels and could be a parallel graph, but the time spent outside the
// main subsetting kernel is a tiny fraction of the overall work right now, so keeping it simple.
template <typename SolverConfig>
std::chrono::nanoseconds SolverCUDA<SolverConfig>::playAllGames(uint32_t packedInitialGuess) {
  constexpr static bool LOG = SolverConfig::LOG;

  auto overallStartTime = chrono::high_resolution_clock::now();

  // All codewords go to the device once
  thrust::device_vector<CodewordT> dAllCodewords = CodewordT::getAllCodewords();

  // Hold the next moves in a parallel vector to the all codewords vector. Only the current turn's guesses are needed
  // on-device, so there's a single vector which is reused every turn. At the end of each turn it is copied to the host
  // and appended to nextMovesList, so we can form the full output graphs of moves when done. Played codewords never
  // need to be excluded when picking a new guess, so older turns' guesses are not needed on-device.
  constexpr static int MAX_SUPPORTED_TURNS = 16;

  // Starting case: all games playable, same initial guess.
  const uint32_t initialGuessOrdinal = CodewordT::computeOrdinal(packedInitialGuess);
  thrust::device_vector<uint32_t> dNextMoves(dAllCodewords.size(), initialGuessOrdinal);
  auto pdNextMoves = thrust::raw_pointer_cast(dNextMoves.data());
  nextMovesList.emplace_back(dAllCodewords.size(), initialGuessOrdinal);

  // All region ids start empty, with their index set to the sequence of all codewords
  thrust::host_vector<RegionID> hRegionIDs(dAllCodewords.size());
  for (uint32_t i = 0; i < hRegionIDs.size(); i++) hRegionIDs[i].index = i;
  thrust::device_vector<RegionID> dRegionIDs = hRegionIDs;

  // Space for the region locations
  thrust::device_vector<uint32_t> dRegionStarts(dRegionIDs.size());
  thrust::device_vector<uint32_t> dRegionLengths(dRegionIDs.size());
  thrust::host_vector<uint32_t> hRegionLengths(dRegionIDs.size());
  thrust::host_vector<uint32_t> hRegionStarts(dRegionIDs.size());

  // Space for the intermediate reduction results out of the main subsetting algos kernel. We need a chunk of space for
  // every region in a launch, and we more or less blocks depending on the subset sizes. So allocate the max number of
  // blocks possible, one set per region.
  thrust::device_vector<IndexAndRank<typename SolverConfig::ALGO::RankT>> dPerBlockSolutions(
      SubsettingAlgosKernelConfig<SolverConfig, uint32_t>::LARGEST_NUM_BLOCKS * concurrentSubsettingKernels);

  // Which of the regions given to the fully discriminating opt it found a guess for.
  thrust::device_vector<uint8_t> dFDFound(dRegionIDs.size());

  // Space to pre-process regions to codeword indices, or actual codewords. Helps speed up some later kernels as they
  // can avoid multiple reads due to indirection. At the expense of a decent amount of memory, though.
  thrust::device_vector<uint32_t> dRegionIDsAsIndex(dRegionIDs.size());
  thrust::device_vector<CodewordT> dRegionIDsAsCodeword(dRegionIDs.size());

  // Space for the Case Equivalence opts
  // How full each ACr being built is, for the ones built together in one pass over AC
  thrust::device_vector<uint32_t> dACrFill(applySymOpt ? acrPerBuildLaunch : 0);
  thrust::device_vector<ZFColors> dZFColors(dRegionIDs.size());
  // The colors each game has played so far, with bit `color` set if played. Starts empty.
  thrust::device_vector<uint32_t> dPlayedColors(applySymOpt ? dRegionIDs.size() : 0);
  auto pdPlayedColors = thrust::raw_pointer_cast(dPlayedColors.data());

  // The ACr buffer holds acrBufferMaxACrs of the largest ACr, which is the one for no Zero and 2 Free colors: the
  // codewords using neither Free color, plus half of the rest. So any ACr fits in an empty buffer. It's capped at
  // acrBufferMaxBytes, which still holds the largest ACr of any game.
  uint32_t ACR_BUFFER_SIZE = 0;
  if constexpr (applySymOpt) {
    constexpr uint64_t neitherFree = constPow<uint64_t>(SolverConfig::COLOR_COUNT - 2, SolverConfig::PIN_COUNT);
    constexpr uint64_t largestACr = (CodewordT::TOTAL_CODEWORDS + neitherFree) / 2;
    constexpr uint64_t maxSize = acrBufferMaxBytes / sizeof(uint32_t);
    static_assert(largestACr <= maxSize);
    ACR_BUFFER_SIZE = std::min<uint64_t>(largestACr * acrBufferMaxACrs, maxSize);
  }
  thrust::device_vector<uint32_t> dACrBuffer(ACR_BUFFER_SIZE);
  auto pdACrBuffer = thrust::raw_pointer_cast(dACrBuffer.data());

  int depth = 0;
  auto dRegionIDsEnd = dRegionIDs.end();  // The set of active games contracts as we go

  while (true) {
    auto startTime = chrono::high_resolution_clock::now();
    depth++;

    if (LOG) printf("\nDepth = %d\n", depth);

    // Score all games against their next guess, if any, which was given per-region. Append the score to the game's
    // region id, and note the colors played if we'll need them to find Free below.
    auto pdAllCodewords = thrust::raw_pointer_cast(dAllCodewords.data());
    thrust::for_each(dRegionIDs.begin(), dRegionIDsEnd,
                     [depth, pdAllCodewords, pdNextMoves, pdPlayedColors] __device__(RegionID & regionID) {
                       auto cwi = regionID.index;
                       uint8_t s = scoreCodewords<SolverConfig>(pdAllCodewords[cwi].packedCodeword(),
                                                                packedColorsCUDA(pdAllCodewords[cwi]),
                                                                pdAllCodewords[pdNextMoves[cwi]].packedCodeword(),
                                                                packedColorsCUDA(pdAllCodewords[pdNextMoves[cwi]]));
                       regionID.append(s, depth);

                       if constexpr (applySymOpt) {
                         auto guessColors = pdAllCodewords[pdNextMoves[cwi]].packedColors();
                         for (uint8_t color = 1; color <= SolverConfig::COLOR_COUNT; color++) {
                           if ((guessColors & 0xFF) != 0) {
                             pdPlayedColors[cwi] |= (1 << color);
                           }
                           guessColors >>= 8;
                         }
                       }
                     });
    counters[Counters<SolverConfig>::SCORES] += dRegionIDsEnd - dRegionIDs.begin();

    // Push won games to the end and focus on the remaining games
    dRegionIDsEnd = thrust::partition(dRegionIDs.begin(), dRegionIDsEnd,
                                      [] __device__(const RegionID& r) { return !r.isGameOver(); });

    if (LOG) cout << "Number of games left: " << commaString(dRegionIDsEnd - dRegionIDs.begin()) << endl;

    // If no games need new moves, then we're done
    if (dRegionIDsEnd - dRegionIDs.begin() == 0) break;

    // Sort all games by region id. Doesn't need to be stable since all of our reducers have to use the index to get
    // back lexical ordering anyway.
    thrust::sort(dRegionIDs.begin(), dRegionIDsEnd,
                 [] __device__(const RegionID& a, const RegionID& b) { return a.value < b.value; });

    // Get run length for each region. nb: discarding the keys since the computed starts are sufficient.
    auto regionCount =
        thrust::reduce_by_key(dRegionIDs.begin(), dRegionIDsEnd, cuda::constant_iterator<int>(1),
                              thrust::make_discard_iterator(), dRegionLengths.begin(),
                              [] __device__(const RegionID& a, const RegionID& b) { return a.value == b.value; })
            .second -
        dRegionLengths.begin();
    if (LOG) cout << "Number of regions: " << commaString(regionCount) << endl;

    // Now build starts for each region
    thrust::exclusive_scan(dRegionLengths.begin(), dRegionLengths.begin() + regionCount, dRegionStarts.begin());

    // Optimization for Symmetry and Case Equivalence
    //
    // Adapted from Ville[2], section 5.4. See docs/Symmetry_and_Case_Equivalence.ipynb for full details.
    // The first step is to gather the Zero and Free info for each region.
    if constexpr (applySymOpt) {
      buildZerosAndFrees(pdAllCodewords, dRegionIDs, dRegionIDsEnd, regionCount, dRegionStarts, pdPlayedColors,
                         dZFColors);

      // Sort the regions by length. Lets us batch up work for regions of different interesting sizes below. Include the
      // zero and free data, too.
      thrust::sort_by_key(dRegionLengths.begin(), dRegionLengths.begin() + regionCount,
                          thrust::make_zip_iterator(dRegionStarts.begin(), dZFColors.begin()));
    } else {
      // Sort the regions by length. Lets us batch up work for regions of different interesting sizes below
      thrust::sort_by_key(dRegionLengths.begin(), dRegionLengths.begin() + regionCount, dRegionStarts.begin());
    }

    // Have to take the hit and pull the region lengths back, so we can launch different kernels
    hRegionLengths = dRegionLengths;

    // How many regions are "tiny"? We'll process these separately below, and avoid doing any more CE work for them too.
    uint32_t tinyRegionCount = 0;
    uint32_t tinyGameCount = 0;
    for (uint32_t i = 0; i < regionCount && hRegionLengths[i] <= 2; i++) {
      tinyGameCount += hRegionLengths[tinyRegionCount];
      tinyRegionCount++;
    }

    // TODO: these could probably be one zipped transform
    // TODO: re-test these. Trades a lot of device space for a small time gain, worth it?
    thrust::transform(dRegionIDs.begin(), dRegionIDsEnd, dRegionIDsAsIndex.begin(),
                      [] __device__(const RegionID& r) { return r.index; });
    thrust::transform(dRegionIDs.begin(), dRegionIDsEnd, dRegionIDsAsCodeword.begin(),
                      [pdAllCodewords] __device__(const RegionID& r) { return pdAllCodewords[r.index]; });

    if (LOG) {
      auto endTime = chrono::high_resolution_clock::now();
      chrono::duration<float> elapsedS = endTime - startTime;
      cout << "Phase 1 elapsed time " << commaString(elapsedS.count()) << "s" << endl;
      startTime = chrono::high_resolution_clock::now();
    }

    // For reach region:
    //   games with a win at the end of their region id get no new guess
    //   otherwise, find next guess using the region itself as the possible solutions set PS
    //
    // Also treat regions of different lengths specially. There are some simple opts for size 1 & 2 regions,
    // and a nice early shortcut for regions which can potentially be fully discriminated.
    auto pdRegionStarts = thrust::raw_pointer_cast(dRegionStarts.data());
    auto pdRegionLengths = thrust::raw_pointer_cast(dRegionLengths.data());
    auto pdRegionsAsIndex = thrust::raw_pointer_cast(dRegionIDsAsIndex.data());
    auto pdRegionsAsCodeword = thrust::raw_pointer_cast(dRegionIDsAsCodeword.data());

    // Process "tiny" regions specially. They need virtually no work, but it all has to act on device memory, so we use
    // a single small kernel to take care of them all very, very quickly.
    //
    // nb: from here on, the kernels overwrite next moves in place with the guesses for the next turn. Scoring, above,
    // is the only thing that reads the guesses just played.
    if (tinyRegionCount > 0) {
      nextGuessTiny<<<1, 128>>>(pdRegionsAsIndex, pdNextMoves, pdRegionStarts, pdRegionLengths, tinyRegionCount);
    }

    // Small regions are amenable to the fully discriminating opt. Regions are sorted by length, so these are the ones
    // right after the tiny regions.
    uint32_t fdRegionCount = 0;
    uint32_t fdGameCount = 0;
    for (uint32_t i = tinyRegionCount; i < regionCount && hRegionLengths[i] < SolverConfig::TOTAL_PACKED_SCORES; i++) {
      fdGameCount += hRegionLengths[i];
      fdRegionCount++;
      counters[Counters<SolverConfig>::SCORES] += static_cast<uint64_t>(hRegionLengths[i]) * hRegionLengths[i];
    }

    // Look for a fully discriminating guess for each of them, a block per region. The regions which have one are done,
    // so move them in front of the rest, which still need the full search below.
    uint32_t fdFoundCount = 0;
    if (fdRegionCount > 0) {
      using configFDOpt = FDOptKernelConfig<SolverConfig>;
      fullyDiscriminatingOpt<configFDOpt><<<fdRegionCount, configFDOpt::THREADS_PER_BLOCK>>>(
          pdRegionsAsCodeword, pdRegionsAsIndex, pdRegionStarts, pdRegionLengths, tinyRegionCount, pdNextMoves,
          thrust::raw_pointer_cast(dFDFound.data()));
      CubDebug(cudaGetLastError());

      auto begin =
          thrust::make_zip_iterator(dRegionStarts.begin() + tinyRegionCount, dRegionLengths.begin() + tinyRegionCount,
                                    dZFColors.begin() + tinyRegionCount);
      fdFoundCount = thrust::partition(begin, begin + fdRegionCount, dFDFound.begin(),
                                       [] __device__(uint8_t found) { return found != 0; }) -
                     begin;
    }
    uint32_t searchStart = tinyRegionCount + fdFoundCount;

    thrust::host_vector<ZFColors> hZFColors;
    if constexpr (applySymOpt) {
      // Sort the remaining regions by Zero/Free colors, so we can share ACr among them. nb: skipping the tiny and fully
      // discriminated regions, and keeping region starts and lengths associated with the Zero and Free data.
      auto begin = thrust::make_zip_iterator(
          thrust::make_tuple(dRegionStarts.begin() + searchStart, dRegionLengths.begin() + searchStart));
      thrust::sort_by_key(dZFColors.begin() + searchStart, dZFColors.begin() + regionCount, begin);
      hZFColors = dZFColors;
    }

    // The remaining regions have moved, so pull their starts and lengths back again to group them for the launches.
    thrust::copy(dRegionStarts.begin() + searchStart, dRegionStarts.begin() + regionCount,
                 hRegionStarts.begin() + searchStart);
    thrust::copy(dRegionLengths.begin() + searchStart, dRegionLengths.begin() + regionCount,
                 hRegionLengths.begin() + searchStart);

    using config8 = SubsettingAlgosKernelConfig<SolverConfig, uint8_t>;
    using config16 = SubsettingAlgosKernelConfig<SolverConfig, uint16_t>;
    using config32 = SubsettingAlgosKernelConfig<SolverConfig, uint32_t>;
    auto subsetSizeBytes = [](uint32_t regionLength) {
      return config8::shouldUseType(regionLength) ? 1 : config16::shouldUseType(regionLength) ? 2 : 4;
    };

    thrust::host_vector<uint32_t> hACrStarts;
    thrust::host_vector<uint32_t> hACrLengths;
    uint32_t offset = searchStart;
    while (offset < regionCount) {
      auto end = regionCount;
      if constexpr (applySymOpt) {
        // Build as many ACr as will fit within our fixed buffer.
        end =
            buildSomeACr(offset, hZFColors, dAllCodewords, regionCount, dACrBuffer, dACrFill, hACrStarts, hACrLengths);
      }

      // Kickoff the full subsetting kernel for these regions. Each launch takes up to concurrentSubsettingKernels
      // regions which use the same subset size type and the same AC or ACr length, so they all get the same number of
      // blocks. This is where all the time is spent.
      std::map<std::pair<int, uint32_t>, std::vector<uint32_t>> batches;  // By subset size type and AC or ACr length
      for (uint32_t i = offset; i < end; i++) {
        uint32_t acrLength = CodewordT::TOTAL_CODEWORDS;
        if (applySymOpt && hACrStarts[i] != cuda::std::numeric_limits<uint32_t>::max()) {
          acrLength = hACrLengths[i];
        }
        batches[{subsetSizeBytes(hRegionLengths[i]), acrLength}].push_back(i);
        counters[Counters<SolverConfig>::SCORES] += static_cast<uint64_t>(acrLength) * hRegionLengths[i];
      }

      auto pdPerBlockSolutions = thrust::raw_pointer_cast(dPerBlockSolutions.data());
      for (auto& [batch, regionIndices] : batches) {
        auto [bytes, acrLength] = batch;
        for (size_t j = 0; j < regionIndices.size(); j += concurrentSubsettingKernels) {
          uint32_t regionsToDo = std::min<size_t>(concurrentSubsettingKernels, regionIndices.size() - j);
          SubsettingRegions regions;
          for (uint32_t k = 0; k < regionsToDo; k++) {
            auto i = regionIndices[j + k];
            regions.regions[k] = {hRegionStarts[i], hRegionLengths[i],
                                  applySymOpt ? hACrStarts[i] : cuda::std::numeric_limits<uint32_t>::max()};
          }

          if (bytes == 1) {
            launchSubsettingKernel<config8>(pdAllCodewords, pdRegionsAsCodeword, pdRegionsAsIndex, pdNextMoves, regions,
                                            regionsToDo, pdPerBlockSolutions, pdACrBuffer, acrLength);
          } else if (bytes == 2) {
            launchSubsettingKernel<config16>(pdAllCodewords, pdRegionsAsCodeword, pdRegionsAsIndex, pdNextMoves,
                                             regions, regionsToDo, pdPerBlockSolutions, pdACrBuffer, acrLength);
          } else {
            launchSubsettingKernel<config32>(pdAllCodewords, pdRegionsAsCodeword, pdRegionsAsIndex, pdNextMoves,
                                             regions, regionsToDo, pdPerBlockSolutions, pdACrBuffer, acrLength);
          }
        }
      }
      offset = end;
    }

    counters[Counters<SolverConfig>::TINY_REGIONS] += tinyRegionCount;
    counters[Counters<SolverConfig>::TINY_GAMES] += tinyGameCount;
    counters[Counters<SolverConfig>::FDOPT_REGIONS] += fdRegionCount;
    counters[Counters<SolverConfig>::FDOPT_GAMES] += fdGameCount;

    uint32_t bigRegionCount = regionCount - tinyRegionCount - fdRegionCount;
    counters[Counters<SolverConfig>::BIG_REGIONS] += bigRegionCount;

    if (LOG) {
      printf("Tiny regions: %s, totalling %s games\n", commaString(tinyRegionCount).c_str(),
             commaString(tinyGameCount).c_str());
      printf("Possibly fully discriminating regions: %s, totalling %s games, %s found\n",
             commaString(fdRegionCount).c_str(), commaString(fdGameCount).c_str(), commaString(fdFoundCount).c_str());
      printf("Big regions: %s\n", commaString(bigRegionCount).c_str());
    }

    CubDebug(cudaDeviceSynchronize());

    if (LOG) {
      auto endTime = chrono::high_resolution_clock::now();
      chrono::duration<float> elapsedS = endTime - startTime;
      cout << "Phase 2 elapsed time " << commaString(elapsedS.count()) << "s" << endl;
    }

    if (depth == MAX_SUPPORTED_TURNS) {
      printf("\nMax depth reached, impl is broken!\n");
      break;
    }

    // The kernels above have all finished, so next moves now holds the guesses for the next turn. Save them off.
    nextMovesList.emplace_back(dNextMoves.size());
    thrust::copy(dNextMoves.begin(), dNextMoves.end(), nextMovesList.back().begin());
  }

  auto overallEndTime = chrono::high_resolution_clock::now();

  if (LOG) cout << "Last actual depth: " << depth << endl;

  // Post-process for stats
  hRegionIDs = dRegionIDs;
  for (int i = 0; i < hRegionIDs.size(); i++) {
    auto c = hRegionIDs[i].countMovesPacked();
    this->maxDepth = max<size_t>(this->maxDepth, c);
    this->totalTurns += c;
  }

  // Copy solution data off the GPU, so we can use it to dump strategy graphs and other stats. nextMovesList was filled
  // in as we went.
  regionIDs = std::vector<RegionID>(hRegionIDs.begin(), hRegionIDs.end());

  return overallEndTime - overallStartTime;
}

template <typename SolverConfig>
void SolverCUDA<SolverConfig>::dump() {
  Solver::dump<SolverConfig, CodewordT>(regionIDs);
}

template <typename SolverConfig>
vector<uint32_t> SolverCUDA<SolverConfig>::getGuessesForGame(uint32_t packedCodeword) {
  return Solver::getGuessesForGame<SolverCUDA, SolverConfig, CodewordT>(packedCodeword, regionIDs);
}

// Optimization for Symmetry and Case Equivalence
//
// Adapted from Ville[2], section 5.4. See docs/Symmetry_and_Case_Equivalence.ipynb for full details.

// Zero and Free sets for each region.
template <typename SolverConfig>
void SolverCUDA<SolverConfig>::buildZerosAndFrees(const CodewordT* pdAllCodewords,
                                                  thrust::device_vector<RegionID>& dRegionIDs,
                                                  thrust::device_vector<RegionID>::iterator& dRegionIDsEnd,
                                                  uint32_t regionCount, thrust::device_vector<uint32_t>& dRegionStarts,
                                                  const uint32_t* pdPlayedColors,
                                                  thrust::device_vector<ZFColors>& dZFColors) {
  thrust::device_vector<uint32_t> dZFZero(dRegionIDs.size());
  thrust::device_vector<uint32_t> dZFFree(dRegionIDs.size());

  // Build Zero for each region, ordered with the current regions. This is a reduction of each region (PS).
  auto usedColorsToZerosMask = [] __device__(typename CodewordT::CT usedColors) -> uint32_t {
    uint32_t isZero = 0;
    for (uint8_t color = 1; color <= SolverConfig::COLOR_COUNT; color++) {
      if ((usedColors & 0xFF) == 0) {
        isZero |= (1 << color);
      }
      usedColors >>= 8;
    }
    if (__popc(isZero) == 1) return 0;
    return isZero;
  };

  auto zerosForRegions = thrust::reduce_by_key(
      dRegionIDs.begin(), dRegionIDsEnd,
      thrust::make_transform_iterator(
          dRegionIDs.begin(),
          [pdAllCodewords] __host__ __device__(const RegionID& v) { return pdAllCodewords[v.index].packedColors(); }),
      thrust::make_discard_iterator(), thrust::make_transform_output_iterator(dZFZero.begin(), usedColorsToZerosMask),
      [] __device__(const RegionID& a, const RegionID& b) { return a.value == b.value; },
      [] __device__(const typename CodewordT::CT a, const typename CodewordT::CT b) { return a | b; });
  assert(zerosForRegions.second.base() - dZFZero.begin() == regionCount);

  // Build Free for each region, ordered with the current regions. This is every color the region hasn't played yet. All
  // games in a region have played the same guesses, so any of them will do.
  auto pdRegionIDs = thrust::raw_pointer_cast(dRegionIDs.data());
  thrust::transform(dRegionStarts.begin(), dRegionStarts.begin() + regionCount, dZFFree.begin(),
                    [pdPlayedColors, pdRegionIDs] __device__(uint32_t regionStart) {
                      constexpr uint32_t allColors = ((1u << SolverConfig::COLOR_COUNT) - 1) << 1;
                      auto cwi = pdRegionIDs[regionStart].index;
                      uint32_t isFree = allColors & ~pdPlayedColors[cwi];
                      if (__popc(isFree) == 1) isFree = 0;
                      return isFree;
                    });

  // Build combined Zero/Free colors for each region, still in order of current regions & starts
  thrust::transform(
      thrust::make_zip_iterator(thrust::make_tuple(dZFZero.begin(), dZFFree.begin())),
      thrust::make_zip_iterator(thrust::make_tuple(dZFZero.begin() + regionCount, dZFFree.begin() + regionCount)),
      dZFColors.begin(), thrust::make_zip_function([] __device__(uint32_t z, uint32_t f) {
        // Zeros can't also be frees
        f &= ~z;
        return ZFColors{z, f};
      }));
}

// Build as many ACr as will fit in the fixed-size buffer, and leave their locations and lengths in hACrStarts and
// hACrLengths, associated with each region.
template <typename SolverConfig>
uint32_t SolverCUDA<SolverConfig>::buildSomeACr(uint32_t start, thrust::host_vector<ZFColors>& hZFColors,
                                                thrust::device_vector<CodewordT>& dAllCodewords, uint32_t regionCount,
                                                thrust::device_vector<uint32_t>& dACrBuffer,
                                                thrust::device_vector<uint32_t>& dACrFill,
                                                thrust::host_vector<uint32_t>& hACrStarts,
                                                thrust::host_vector<uint32_t>& hACrLengths) {
  auto& acrCache = getACrCache();

  // The ACr are gathered up, then built up to acrPerBuildLaunch at a time with one pass over AC each. Nothing waits for
  // the builds, they just queue up ahead of the searches.
  ACrBuildList builds;
  uint32_t buildCount = 0;
#ifndef NDEBUG
  std::vector<uint32_t> buildLengths;  // Only to check the builds in debug builds
#endif
  auto pdACrFill = thrust::raw_pointer_cast(dACrFill.data());

  auto launchBuilds = [&]() {
    if (buildCount == 0) return;
    CubDebug(cudaMemsetAsync(pdACrFill, 0, buildCount * sizeof(uint32_t)));
    const uint32_t blocks = (CodewordT::TOTAL_CODEWORDS + acrBuildThreadsPerBlock - 1) / acrBuildThreadsPerBlock;
    buildACr<<<blocks, acrBuildThreadsPerBlock>>>(thrust::raw_pointer_cast(dAllCodewords.data()), builds, buildCount,
                                                  pdACrFill, thrust::raw_pointer_cast(dACrBuffer.data()));
    CubDebug(cudaGetLastError());
#ifndef NDEBUG
    thrust::host_vector<uint32_t> fill(dACrFill.begin(), dACrFill.begin() + buildCount);
    for (uint32_t k = 0; k < buildCount; k++) assert(fill[k] == buildLengths[k]);
    buildLengths.clear();
#endif
    buildCount = 0;
  };

  hACrStarts.resize(hZFColors.size());
  hACrLengths.resize(hZFColors.size());
  ZFColors lastColors{0, 0};
  uint32_t currentACrStart = 0;
  uint32_t currentACrLength = 0;
  auto i = start;
  for (; i < regionCount; i++) {
    auto& c = hZFColors[i];
    int zeroSize = popcount(c.zero);
    int freeSize = popcount(c.free);

    if (zeroSize == 0 && freeSize == 0) {
      hACrStarts[i] = cuda::std::numeric_limits<uint32_t>::max();
      hACrLengths[i] = cuda::std::numeric_limits<uint32_t>::max();
      continue;
    }

    if (c == lastColors) {
      hACrStarts[i] = currentACrStart;
      hACrLengths[i] = currentACrLength;
      continue;
    }

    int ck = SolverConfig::PIN_COUNT * 1000000 + SolverConfig::COLOR_COUNT * 10000 + zeroSize * 100 + freeSize;
    if (!acrCache.contains(ck)) {
      hACrStarts[i] = cuda::std::numeric_limits<uint32_t>::max();
      hACrLengths[i] = cuda::std::numeric_limits<uint32_t>::max();
      cout << "WARNING: acrCache[" << ck << "]: missing entry" << endl;
      continue;
    }

    currentACrStart += currentACrLength;
    currentACrLength = acrCache[ck];
    lastColors = c;
    if (dACrBuffer.size() - currentACrStart <= currentACrLength) {
      break;  // Out of buffer space
    }

    builds.acr[buildCount++] = {c.zero, c.free, currentACrStart};
#ifndef NDEBUG
    buildLengths.push_back(currentACrLength);
#endif
    if (buildCount == acrPerBuildLaunch) launchBuilds();
    hACrStarts[i] = currentACrStart;
    hACrLengths[i] = currentACrLength;
    counters[Counters<SolverConfig>::ACR_COUNT] += 1;
    counters[Counters<SolverConfig>::ACR_SIZE] += currentACrLength;
  }
  launchBuilds();

  return i;
}
