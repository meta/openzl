// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

// Planned field_lz parses. A plan places literal slots, runs of repeats, and
// copies of earlier values in a frame, so field_lz finds the matches that the
// plan places. The float and integer writers share the plans, the random
// draws, and the byte model below.

namespace openzl::gpu::testkit {

// Two kinds of planned matches between literals:
// - Up to `runs` runs of `runLength` repeats of the previous value, or of a
//   length drawn from [runLength, maxRunLength] if maxRunLength is larger.
//   field_lz encodes them as repeat matches.
// - Up to `copies` copies of earlier values. field_lz encodes them as
//   matches with explicit offsets, except a copy from distance 1, which
//   repeats a value. A copy is `copyLength` values long, or draws its length
//   from [copyLength, maxCopyLength] if maxCopyLength is larger.
// The plan places each run and copy at a random free position. It drops a
// run or copy that collides 100 times in a row, unless it is at least 64
// values long and a scan finds a free stretch for it, so a dense plan gets
// fewer matches on some frames. A `packed` plan whose runs and copies cover
// more than kPackedShare of the frame instead lays them out in a random order
// with random literal gaps between them, some of them empty (at least one
// literal follows a run, so field_lz does not extend the run), because random
// free positions jam near 75% coverage. With `trackOffsets`, a copy reads from
// a recent match distance with probability `reuseShare`, so field_lz codes it
// with a repeat offset, and otherwise avoids the recent distances, so field_lz
// codes a new offset. Copies need exactly one distance option. With
// `copyOffsetCodes`, a copy reads from distance [2^c, 2^(c+1)), with c uniform
// in [0, copyOffsetCodes). With `minCopyDistance`, a copy reads from at least
// that far back.
struct ParsePlan {
    uint32_t runs            = 0;
    uint32_t runLength       = 0;
    uint32_t copies          = 0;
    uint32_t copyLength      = 1;
    uint32_t copyOffsetCodes = 0;
    uint32_t minCopyDistance = 0;
    uint32_t maxCopyLength   = 0;
    uint32_t maxRunLength    = 0;
    double reuseShare        = 0;
    bool trackOffsets        = false;
    bool packed              = false;
    // A copy at position `at` draws c only where 2^(c+1) - 1 <= at, so that
    // every distance fits, and copies may start near the front.
    bool fitDistances = false;
};

inline constexpr double kPackedShare = 0.6;

enum class ParseSlot : uint8_t { literal, repeat, copyStart, copyRest };

// Returns a value in [0, bound). Throws std::invalid_argument if `bound` is 0.
size_t uniformBelow(std::mt19937_64& rng, size_t bound);

// Returns true with probability `p`. Throws std::invalid_argument unless `p`
// is in [0, 1].
bool chance(std::mt19937_64& rng, double p);

// Returns how many draws in a row continue with probability `q`, up to `cap`.
// Throws std::invalid_argument unless `q` is below 1.
size_t geometric(std::mt19937_64& rng, double q, size_t cap);

// Returns a value in [2^log2, 2^(log2 + 1)).
size_t inOctave(std::mt19937_64& rng, size_t log2);

// Returns 0 with probability 1 - move. Otherwise returns
// 1 + min(geometric(grow), 64) with a random sign.
int signedStep(std::mt19937_64& rng, double move, double grow);

// Draws an index below `n`, with weight 1/(k+1)^exponent for index k.
template <typename T>
std::discrete_distribution<T> zipfDistribution(size_t n, double exponent = 1)
{
    std::vector<double> weights(n);
    for (size_t k = 0; k < n; ++k) {
        weights[k] = exponent == 1
                ? 1.0 / static_cast<double>(k + 1)
                : std::pow(static_cast<double>(k + 1), -exponent);
    }
    return std::discrete_distribution<T>(weights.begin(), weights.end());
}

// One byte stream drawn in 8-byte windows. A window is one of `patterns`
// patterns, or skewed bytes: one of 16 common values with some probability,
// and uniform if not. drawCommon() and drawPatterns() are separate so that a
// caller with several streams can keep its draw order.
class WindowBytes {
   public:
    explicit WindowBytes(size_t patterns = 64);

    void drawCommon(std::mt19937_64& rng);

    void drawPatterns(std::mt19937_64& rng, double commonShare);

    uint8_t next(std::mt19937_64& rng, double patternShare, double commonShare);

   private:
    uint8_t skewed(std::mt19937_64& rng, double commonShare);

    std::array<uint8_t, 16> common_{};
    std::vector<std::array<uint8_t, 8>> patterns_;
    size_t pattern_  = 0;
    size_t offset_   = 0;
    bool usePattern_ = false;
};

// Returns the slot of each of `numElts` values. Places the runs of `plan`
// first, then its copies in the slots that stay free, or for a dense packed
// plan, both in one shuffled order (see ParsePlan). Throws
// std::invalid_argument if `plan` is invalid or cannot fit `numElts` values.
std::vector<ParseSlot>
planParse(const ParsePlan& plan, size_t numElts, std::mt19937_64& rng);

// Returns a source position for the copy that starts at position `at`. Draws
// up to 100 candidates and returns the first literal slot, or the last
// candidate if none is literal.
size_t copySource(
        const ParsePlan& plan,
        const std::vector<ParseSlot>& slots,
        size_t at,
        std::mt19937_64& rng);

// Returns one value for each slot: nextLiteral() for a literal slot, the
// previous value for a repeat, and the values from copySource() for a copy.
// A nextLiteral that takes the values so far gets them.

template <typename T, typename NextLiteral>
std::vector<T> fillParse(
        const ParsePlan& plan,
        const std::vector<ParseSlot>& slots,
        std::mt19937_64& rng,
        NextLiteral&& nextLiteral)
{
    std::vector<T> values;
    values.reserve(slots.size());
    size_t copyFrom = 0;
    // The repeat offsets of field_lz: the last 3 match distances, updated
    // move-to-front as its decoder does. A new copy draws its distance again
    // if it lands on one of them.
    std::array<size_t, 3> recent{};
    const auto remember = [&](size_t distance) {
        if (distance == recent[0]) {
            return;
        }
        if (distance == recent[1]) {
            recent = { recent[1], recent[0], recent[2] };
        } else if (distance == recent[2]) {
            recent = { recent[2], recent[0], recent[1] };
        } else {
            recent = { distance, recent[0], recent[1] };
        }
    };
    const auto isRecent = [&](size_t distance) {
        return distance == recent[0] || distance == recent[1]
                || distance == recent[2];
    };
    // A reused distance must still fit the plan's distance range.
    const auto inRange = [&](size_t distance, size_t at) {
        if (distance == 0 || distance > at) {
            return false;
        }
        if (plan.copyOffsetCodes > 0 && !plan.fitDistances) {
            return distance < (size_t{ 2 } << (plan.copyOffsetCodes - 1));
        }
        return distance >= plan.minCopyDistance;
    };
    for (size_t i = 0; i < slots.size(); ++i) {
        switch (slots[i]) {
            case ParseSlot::literal:
                if constexpr (std::is_invocable_v<
                                      NextLiteral,
                                      const std::vector<T>&>) {
                    values.push_back(nextLiteral(std::as_const(values)));
                } else {
                    values.push_back(nextLiteral());
                }
                break;
            case ParseSlot::repeat:
                if (i == 0 || slots[i - 1] != ParseSlot::repeat) {
                    remember(1);
                }
                values.push_back(values.back());
                break;
            case ParseSlot::copyStart: {
                // A copy right after a match with the same distance would
                // extend that match, so it reuses another recent distance.
                // A run has distance 1.
                const size_t previous = i == 0               ? 0
                        : slots[i - 1] == ParseSlot::repeat  ? 1
                        : slots[i - 1] == ParseSlot::literal ? 0
                                                             : recent[0];
                size_t reused         = 0;
                for (const size_t d : recent) {
                    if (d != previous && inRange(d, i)) {
                        reused = d;
                        break;
                    }
                }
                const bool reuse = plan.trackOffsets && reused > 0
                        && plan.reuseShare > 0 && chance(rng, plan.reuseShare);
                size_t from =
                        reuse ? i - reused : copySource(plan, slots, i, rng);
                for (int tries = 0; plan.trackOffsets && !reuse && tries < 8
                     && isRecent(i - from);
                     ++tries) {
                    from = copySource(plan, slots, i, rng);
                }
                remember(i - from);
                copyFrom = from + 1;
                values.push_back(values[from]);
                break;
            }
            case ParseSlot::copyRest:
                values.push_back(values[copyFrom++]);
                break;
        }
    }
    return values;
}

} // namespace openzl::gpu::testkit
