// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifndef OPENZL_COMPRESS_SELECTORS_TRANSFORMER_SCORE_GUARD_H
#define OPENZL_COMPRESS_SELECTORS_TRANSFORMER_SCORE_GUARD_H

#include <stdint.h>
#include "generic_numeric_ops.h"
#include "numeric_features.h"
#include "numeric_features_v2.h"
#include "openzl/common/assertion.h"

static inline int TRS_score_guard_argmax_masked(
        const float* ranking_values,
        const float* guarded_scores,
        int n)
{
    ZL_ASSERT_GT(n, 0);

    if (!guarded_scores)
        return -1;

    const float* values = ranking_values ? ranking_values : guarded_scores;
    int best            = -1;
    for (int i = 0; i < n; i++) {
        if (guarded_scores[i] <= 0.0f) {
            continue;
        }
        if (best < 0 || values[i] > values[best]) {
            best = i;
        }
    }

    return best;
}

/* The mask is indexed by operation ID, independent of each model's output
 * order. Only the byte and 16-bit models have exact value cardinalities. */
static inline void TRS_apply_score_guards(
        float* scores,
        int n,
        const TRS_GenericNumericOpId* op_ids,
        const TRS_NumericFeaturesV2* f,
        uint32_t disallowed)
{
    ZL_STATIC_ASSERT(
            TRS_GENERIC_NUMERIC_OP_COUNT <= 32, "operation mask too small");
    if (f->min_lb0 == 0 || f->min_u == 1) {
        disallowed |= 1u << TRS_GENERIC_NUMERIC_OP_DIVIDE_BY_GCD;
    }
    if (f->min_u == 0
        && f->max_u >= TRS_numeric_half_width_threshold(f->elt_width)) {
        disallowed |= 1u << TRS_GENERIC_NUMERIC_OP_RANGE_PACK;
    }
    if (f->zero_count == 0) {
        disallowed |= 1u << TRS_GENERIC_NUMERIC_OP_SPARSE_NUM;
    }
    if (f->elt_width <= 2 && f->cardinality_est == f->range_u + 1) {
        disallowed |= 1u << TRS_GENERIC_NUMERIC_OP_TOKENIZE_NUMERIC_SORTED;
    }
    for (int i = 0; i < n; ++i) {
        ZL_ASSERT_GE((int)op_ids[i], 0);
        ZL_ASSERT_LT((int)op_ids[i], (int)TRS_GENERIC_NUMERIC_OP_COUNT);
        if (disallowed & (1u << (unsigned)op_ids[i])) {
            scores[i] = 0.0f;
        }
    }
}

#endif /* OPENZL_COMPRESS_SELECTORS_TRANSFORMER_SCORE_GUARD_H */
