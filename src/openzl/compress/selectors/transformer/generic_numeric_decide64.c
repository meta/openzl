// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "generic_numeric_decide.h"

#include <string.h>

#include "numeric_extract.h"
#include "openzl/common/assertion.h"
#include "openzl/compress/selectors/transformer/generated/score_numeric64.h"
#include "openzl/shared/utils.h" // ZL_MIN
#include "score_guard.h"

ZL_STATIC_ASSERT(
        TRS_SCORE_NUM64_N_OPERATIONS > 0,
        "num64 scorer must expose at least one operation");
ZL_STATIC_ASSERT(
        TRS_SCORE_NUM64_N_OPERATIONS <= TRS_GENERIC_NUMERIC_MAX_OPERATION_COUNT,
        "num64 scorer exceeds the decision score buffer");

/*
 * The num64 scorer reads `min_u` and `range_u` as raw magnitudes, so a single
 * header value or sentinel can move both far enough to change the selected
 * operation for the whole stream. Score such streams on the range of the
 * remaining values instead.
 */
#define TRS_ISOLATED_EXTREMES_MAX 16
/* At most one value in this many may be ignored on each side. */
#define TRS_ISOLATED_EXTREMES_MIN_RATIO 1024
/* An extreme is isolated when a gap of at least range / 8 separates it. */
#define TRS_ISOLATED_EXTREMES_GAP_SHIFT 3

/* Inserts `value` into the ascending array `kept`, dropping the largest. */
static void keep_smallest(uint64_t* kept, size_t size, uint64_t value)
{
    size_t i = size - 1;
    for (; i > 0 && kept[i - 1] > value; --i) {
        kept[i] = kept[i - 1];
    }
    kept[i] = value;
}

/* Returns the first value of `kept` that follows the last isolating gap. */
static uint64_t
skip_isolated(const uint64_t* kept, size_t size, uint64_t min_gap)
{
    for (size_t i = size - 1; i > 0; --i) {
        if (kept[i] - kept[i - 1] >= min_gap) {
            return kept[i];
        }
    }
    return kept[0];
}

/*
 * Replaces `min_u` and `range_u` by those of the stream without its isolated
 * extremes. Streams that have none keep their exact features.
 */
static void ignore_isolated_extremes(
        TRS_NumericFeaturesV2* features,
        const uint64_t* data,
        size_t n_elements)
{
    size_t const max_ignored =
            ZL_MIN((size_t)TRS_ISOLATED_EXTREMES_MAX,
                   n_elements / TRS_ISOLATED_EXTREMES_MIN_RATIO);
    uint64_t const min_gap =
            features->range_u >> TRS_ISOLATED_EXTREMES_GAP_SHIFT;
    if (max_ignored == 0 || min_gap == 0) {
        return;
    }

    /* `high` holds complemented values, so both sides keep the smallest. */
    uint64_t low[TRS_ISOLATED_EXTREMES_MAX + 1];
    uint64_t high[TRS_ISOLATED_EXTREMES_MAX + 1];
    size_t const size = max_ignored + 1;
    for (size_t i = 0; i < size; ++i) {
        low[i]  = UINT64_MAX;
        high[i] = UINT64_MAX;
    }
    for (size_t i = 0; i < n_elements; ++i) {
        if (data[i] < low[size - 1]) {
            keep_smallest(low, size, data[i]);
        }
        if (~data[i] < high[size - 1]) {
            keep_smallest(high, size, ~data[i]);
        }
    }

    uint64_t const min = skip_isolated(low, size, min_gap);
    uint64_t const max = ~skip_isolated(high, size, min_gap);
    /* Each side ignores at most 1/1024 of the values, so min <= max. */
    ZL_ASSERT_LE(min, max);
    features->min_u   = min;
    features->range_u = max - min;
}

static void generic_numeric_finish_decide64_v2(
        TRS_GenericNumericDecision64V2* decision,
        const uint64_t* data,
        size_t n_elements)
{
    TRS_GenericNumericDecisionCore* const core = &decision->core;
    if (decision->features.range_s == 0) {
        core->best_op = TRS_GENERIC_NUMERIC_OP_CONSTANT;
        return;
    }

    core->score_count = TRS_SCORE_NUM64_N_OPERATIONS;
    /* The guards below still need the exact extremes. */
    TRS_NumericFeaturesV2 scored = decision->features;
    ignore_isolated_extremes(&scored, data, n_elements);
    TRS_score_num64_operations_with_logits(
            &scored, core->raw_scores, core->logits);
    memcpy(core->scores,
           core->raw_scores,
           sizeof(float) * (size_t)core->score_count);
    TRS_apply_score_guards_v2(
            core->scores,
            core->score_count,
            TRS_score_num64_operation_ids,
            &decision->features,
            TRS_numeric_half_width_threshold(8));
    core->best_index = TRS_score_guard_argmax_masked(
            core->logits, core->scores, core->score_count);
    if (core->best_index >= 0) {
        core->best_op = TRS_score_num64_operation_ids[core->best_index];
    }
}

TRS_GenericNumericDecision64V2 TRS_generic_numeric_decide64_v2(
        const uint8_t* data_bytes,
        size_t n_bytes,
        const TRS_NumericExtractWorkspace* workspace)
{
    TRS_GenericNumericDecision64V2 decision = {
        .core = {
            .best_op    = TRS_GENERIC_NUMERIC_OP_INVALID,
            .best_index = -1,
        },
    };

    if (!TRS_numericFeaturesV2_extract_from_bytes(
                &decision.features, data_bytes, n_bytes, 8, workspace)) {
        return decision;
    }
    generic_numeric_finish_decide64_v2(
            &decision,
            (const uint64_t*)(const void*)data_bytes,
            n_bytes / sizeof(uint64_t));
    return decision;
}

TRS_GenericNumericDecision64V2 TRS_generic_numeric_decide64_v2_fast(
        const uint8_t* data_bytes,
        size_t n_bytes,
        const TRS_NumericExtractWorkspace* workspace)
{
    TRS_GenericNumericDecision64V2 decision = {
        .core = {
            .best_op    = TRS_GENERIC_NUMERIC_OP_INVALID,
            .best_index = -1,
        },
    };

    ZL_ASSERT_EQ(n_bytes % sizeof(uint64_t), 0);
    if (n_bytes != 0) {
        ZL_ASSERT_NN(data_bytes);
        ZL_ASSERT_EQ((uintptr_t)data_bytes % sizeof(uint64_t), (uintptr_t)0);
    }
    decision.features = TRS_numericFeaturesV2_extract_num64_decision(
            (const uint64_t*)(const void*)data_bytes,
            n_bytes / sizeof(uint64_t),
            workspace);
    generic_numeric_finish_decide64_v2(
            &decision,
            (const uint64_t*)(const void*)data_bytes,
            n_bytes / sizeof(uint64_t));
    return decision;
}
