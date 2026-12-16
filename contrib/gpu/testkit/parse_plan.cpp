// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/testkit/parse_plan.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace openzl::gpu::testkit {

namespace {

// A placement gives up after this many collisions in a row.
constexpr int kMaxTries = 100;

bool allLiteral(const std::vector<ParseSlot>& slots, size_t first, size_t last)
{
    for (size_t i = first; i <= last && i < slots.size(); ++i) {
        if (slots[i] != ParseSlot::literal) {
            return false;
        }
    }
    return true;
}

// Spans at least this long scan for a free stretch when random draws miss.
constexpr size_t kScanSpanLength = 64;

// Places `count` spans at positions from `minAt`, each with a literal slot on
// both sides. A span is `minLength` slots long, or draws its length from
// [minLength, maxLength] if maxLength is larger. It starts with `first`, and
// its other slots get `rest`. A span that collides kMaxTries times in a row is
// dropped, unless it is at least kScanSpanLength long and a free stretch
// fits it. Throws std::invalid_argument if a span cannot fit at all.

void placeSpans(
        std::vector<ParseSlot>& slots,
        uint32_t count,
        size_t minLength,
        size_t maxLength,
        size_t minAt,
        ParseSlot first,
        ParseSlot rest,
        std::mt19937_64& rng)
{
    maxLength = std::max(minLength, maxLength);
    if (count > 0 && (minLength == 0 || slots.size() < minAt + maxLength + 1)) {
        throw std::invalid_argument("the spans do not fit the frame");
    }
    // The shortest span length that a full scan found no room for.
    size_t noFit = std::numeric_limits<size_t>::max();
    for (uint32_t s = 0; s < count; ++s) {
        const size_t length = maxLength > minLength
                ? minLength + uniformBelow(rng, maxLength - minLength + 1)
                : minLength;
        bool placed         = false;
        for (int tries = 0; tries < kMaxTries && !placed; ++tries) {
            const size_t at =
                    minAt + uniformBelow(rng, slots.size() - minAt - length);
            if (allLiteral(slots, at - 1, at + length)) {
                slots[at] = first;
                std::fill_n(slots.begin() + at + 1, length - 1, rest);
                placed = true;
            }
        }
        // A long span rarely lands in a free stretch by chance once the
        // frame fills up, so it takes the first stretch that fits after a
        // random start. Short spans skip the scan, which costs a pass over
        // the frame.
        if (!placed && length >= kScanSpanLength && length < noFit) {
            // Candidate starts are [minAt, minAt + starts), and a start `at`
            // needs literal slots at-1 through at+length.
            const size_t starts = slots.size() - minAt - length;
            const size_t start  = uniformBelow(rng, starts);
            for (int pass = 0; pass < 2 && !placed; ++pass) {
                const size_t from = minAt - 1 + (pass == 0 ? start : 0);
                const size_t to   = pass == 0
                          ? slots.size()
                          : std::min(slots.size(), minAt + start + length + 1);
                size_t run        = 0;
                for (size_t j = from; j < to && !placed; ++j) {
                    run = slots[j] == ParseSlot::literal ? run + 1 : 0;
                    if (run >= length + 2) {
                        const size_t at = j - length;
                        slots[at]       = first;
                        std::fill_n(slots.begin() + at + 1, length - 1, rest);
                        placed = true;
                    }
                }
            }
            // Spans only take slots, so no later span this long fits.
            if (!placed) {
                noFit = length;
            }
        }
    }
}

// Lays out the runs and copies of `plan` after `minAt` in a random order, with
// random literal gaps between them. A gap can be empty, so the spans can
// cover almost every slot. Drops the spans that do not fit.
void packSpans(
        const ParsePlan& plan,
        size_t minAt,
        std::vector<ParseSlot>& slots,
        std::mt19937_64& rng)
{
    struct Span {
        size_t length;
        bool copy;
    };
    const auto drawLength = [&](size_t least, size_t most) {
        most = std::max(least, most);
        return most > least ? least + uniformBelow(rng, most - least + 1)
                            : least;
    };
    std::vector<Span> spans;
    spans.reserve(size_t{ plan.runs } + plan.copies);
    const size_t room = slots.size() > minAt + 1 ? slots.size() - minAt - 1 : 0;
    for (uint32_t r = 0; r < plan.runs; ++r) {
        spans.push_back(
                { drawLength(plan.runLength, plan.maxRunLength), false });
    }
    for (uint32_t c = 0; c < plan.copies; ++c) {
        spans.push_back(
                { drawLength(plan.copyLength, plan.maxCopyLength), true });
    }
    std::shuffle(spans.begin(), spans.end(), rng);
    // A span after a run needs a literal between them, or field_lz extends
    // the run into it. Keep each span that still fits, in order.
    std::vector<Span> kept;
    kept.reserve(spans.size());
    size_t total = 0;
    for (const Span& span : spans) {
        const size_t gap = !kept.empty() && !kept.back().copy ? 1 : 0;
        if (total + gap + span.length <= room) {
            total += gap + span.length;
            kept.push_back(span);
        }
    }
    spans = std::move(kept);
    // Random gap lengths that add up to the free slots: sorted cut points.
    const size_t free = room - total;
    std::vector<size_t> cuts(spans.size());
    for (size_t& cut : cuts) {
        cut = free == 0 ? 0 : uniformBelow(rng, free + 1);
    }
    std::sort(cuts.begin(), cuts.end());
    size_t at = minAt, previousCut = 0;
    for (size_t k = 0; k < spans.size(); ++k) {
        at += cuts[k] - previousCut;
        previousCut = cuts[k];
        if (k > 0 && !spans[k - 1].copy) {
            ++at;
        }
        slots[at] = spans[k].copy ? ParseSlot::copyStart : ParseSlot::repeat;
        std::fill_n(
                slots.begin() + at + 1,
                spans[k].length - 1,
                spans[k].copy ? ParseSlot::copyRest : ParseSlot::repeat);
        at += spans[k].length;
    }
}

} // namespace

size_t uniformBelow(std::mt19937_64& rng, size_t bound)
{
    if (bound == 0) {
        throw std::invalid_argument("a bound must be positive");
    }
    return std::uniform_int_distribution<size_t>(0, bound - 1)(rng);
}

bool chance(std::mt19937_64& rng, double p)
{
    if (!(p >= 0 && p <= 1)) {
        throw std::invalid_argument("a probability must be in [0, 1]");
    }
    return std::bernoulli_distribution(p)(rng);
}

size_t geometric(std::mt19937_64& rng, double q, size_t cap)
{
    // std::geometric_distribution needs a success probability in (0, 1).
    if (!(q < 1)) {
        throw std::invalid_argument("a continue probability must be below 1");
    }
    if (q <= 0) {
        return 0;
    }
    return std::min<size_t>(
            cap, std::geometric_distribution<size_t>(1.0 - q)(rng));
}

size_t inOctave(std::mt19937_64& rng, size_t log2)
{
    const size_t low = size_t{ 1 } << log2;
    return low + uniformBelow(rng, low);
}

int signedStep(std::mt19937_64& rng, double move, double grow)
{
    if (!chance(rng, move)) {
        return 0;
    }
    const int size = 1 + static_cast<int>(geometric(rng, grow, 64));
    return (rng() & 1) ? size : -size;
}

WindowBytes::WindowBytes(size_t patterns) : patterns_(patterns) {}

void WindowBytes::drawCommon(std::mt19937_64& rng)
{
    for (uint8_t& value : common_) {
        value = static_cast<uint8_t>(rng());
    }
}

void WindowBytes::drawPatterns(std::mt19937_64& rng, double commonShare)
{
    for (auto& pattern : patterns_) {
        for (uint8_t& value : pattern) {
            value = skewed(rng, commonShare);
        }
    }
}

uint8_t
WindowBytes::next(std::mt19937_64& rng, double patternShare, double commonShare)
{
    if (offset_ == 0) {
        pattern_    = uniformBelow(rng, patterns_.size());
        usePattern_ = chance(rng, patternShare);
    }
    const uint8_t value = usePattern_ ? patterns_[pattern_][offset_]
                                      : skewed(rng, commonShare);
    offset_             = (offset_ + 1) % patterns_[0].size();
    return value;
}

uint8_t WindowBytes::skewed(std::mt19937_64& rng, double commonShare)
{
    return chance(rng, commonShare) ? common_[uniformBelow(rng, common_.size())]
                                    : static_cast<uint8_t>(rng());
}

std::vector<ParseSlot>
planParse(const ParsePlan& plan, size_t numElts, std::mt19937_64& rng)
{
    if (plan.copies > 0
        && (plan.copyLength == 0 || plan.copyOffsetCodes > 30
            || (plan.copyOffsetCodes > 0) == (plan.minCopyDistance > 0)
            || (plan.fitDistances && plan.copyOffsetCodes == 0))) {
        throw std::invalid_argument("the parse plan is invalid");
    }
    const size_t minCopyAt = plan.copies == 0 ? size_t{ 0 }
            : plan.fitDistances               ? size_t{ 4 }
            : plan.copyOffsetCodes > 0
            ? (size_t{ 2 } << std::min(plan.copyOffsetCodes, uint32_t{ 30 }))
                    + 4
            : 2 * size_t{ plan.minCopyDistance };
    if ((plan.runs > 0
         && (plan.runLength == 0
             || numElts < std::max(plan.runLength, plan.maxRunLength)
                             + size_t{ 4 }))
        || (plan.copies > 0
            && numElts < minCopyAt
                            + std::max(plan.copyLength, plan.maxCopyLength)
                            + 2)) {
        throw std::invalid_argument("the parse plan does not fit the frame");
    }
    std::vector<ParseSlot> slots(numElts, ParseSlot::literal);
    const double runMean =
            (plan.runLength + std::max(plan.runLength, plan.maxRunLength))
            / 2.0;
    const double copyMean =
            (plan.copyLength + std::max(plan.copyLength, plan.maxCopyLength))
            / 2.0;
    const double covered = plan.runs * runMean + plan.copies * copyMean;
    if (plan.packed && numElts > minCopyAt
        && covered > kPackedShare * static_cast<double>(numElts - minCopyAt)) {
        packSpans(plan, std::max<size_t>(minCopyAt, 2), slots, rng);
        return slots;
    }
    placeSpans(
            slots,
            plan.runs,
            plan.runLength,
            plan.maxRunLength,
            2,
            ParseSlot::repeat,
            ParseSlot::repeat,
            rng);
    placeSpans(
            slots,
            plan.copies,
            plan.copyLength,
            plan.maxCopyLength,
            minCopyAt,
            ParseSlot::copyStart,
            ParseSlot::copyRest,
            rng);
    return slots;
}

size_t copySource(
        const ParsePlan& plan,
        const std::vector<ParseSlot>& slots,
        size_t at,
        std::mt19937_64& rng)
{
    size_t from = 0;
    for (int tries = 0; tries < kMaxTries; ++tries) {
        if (plan.fitDistances && plan.copyOffsetCodes > 0) {
            // Distances in [2^c, 2^(c+1)) fit if 2^(c+1) - 1 <= at.
            uint32_t fit = 0;
            while (fit + 1 < 31 && (size_t{ 2 } << (fit + 1)) - 1 <= at) {
                ++fit;
            }
            const uint32_t codes = std::min(plan.copyOffsetCodes, fit + 1);
            from                 = at - inOctave(rng, uniformBelow(rng, codes));
        } else {
            from = plan.copyOffsetCodes > 0
                    ? at
                            - inOctave(
                                    rng,
                                    uniformBelow(rng, plan.copyOffsetCodes))
                    : uniformBelow(rng, at - plan.minCopyDistance);
        }
        if (slots[from] == ParseSlot::literal) {
            break;
        }
    }
    return from;
}

} // namespace openzl::gpu::testkit
