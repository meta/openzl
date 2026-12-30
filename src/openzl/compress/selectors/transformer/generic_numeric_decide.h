// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifndef OPENZL_COMPRESS_SELECTORS_TRANSFORMER_GENERIC_NUMERIC_DECIDE_H
#define OPENZL_COMPRESS_SELECTORS_TRANSFORMER_GENERIC_NUMERIC_DECIDE_H

#include <stddef.h> /* size_t */
#include <stdint.h> /* uint8_t */
#include <string.h>

#include "generic_numeric_ops.h"
#include "numeric_extract.h"
#include "numeric_features_v2.h"
#include "openzl/shared/portability.h"
#include "score_guard.h"

ZL_BEGIN_C_DECLS

typedef struct {
    TRS_GenericNumericOpId best_op;
    int best_index;  /* Width-local scorer index, or -1 for constant/invalid. */
    int score_count; /* Number of valid entries in scores[]. */
    float scores[TRS_GENERIC_NUMERIC_MAX_OPERATION_COUNT]; /* Post-guard scores
                                                          used for routing. */
    float raw_scores[TRS_GENERIC_NUMERIC_MAX_OPERATION_COUNT]; /* Pre-guard
                                                              sigmoid outputs.
                                                            */
    float logits[TRS_GENERIC_NUMERIC_MAX_OPERATION_COUNT];     /* Pre-sigmoid
                                                                * outputs.
                                                                */
} TRS_GenericNumericDecisionCore;

typedef struct {
    TRS_NumericFeaturesV2 features;
    TRS_GenericNumericDecisionCore core;
} TRS_GenericNumericDecision;

typedef enum {
    TRS_EXTRACT_DECISION,
    TRS_EXTRACT_FULL,
} TRS_ExtractionMode;

/*
 * Production uses TRS_EXTRACT_DECISION. TRS_EXTRACT_FULL also computes
 * diagnostic features and requires the full byte extractor's workspace.
 * Missing scratch yields an invalid decision. Each bit of disallowed
 * excludes the operation with that ID for this decision only.
 */
TRS_GenericNumericDecision TRS_generic_numeric_decide8(
        const uint8_t* data_bytes,
        size_t n_bytes,
        const TRS_NumericExtractWorkspace* workspace,
        TRS_ExtractionMode mode,
        uint32_t disallowed);

TRS_GenericNumericDecision TRS_generic_numeric_decide16(
        const uint8_t* data_bytes,
        size_t n_bytes,
        const TRS_NumericExtractWorkspace* workspace,
        TRS_ExtractionMode mode,
        uint32_t disallowed);

TRS_GenericNumericDecision TRS_generic_numeric_decide32(
        const uint8_t* data_bytes,
        size_t n_bytes,
        const TRS_NumericExtractWorkspace* workspace,
        TRS_ExtractionMode mode,
        uint32_t disallowed);

TRS_GenericNumericDecision TRS_generic_numeric_decide64(
        const uint8_t* data_bytes,
        size_t n_bytes,
        const TRS_NumericExtractWorkspace* workspace,
        TRS_ExtractionMode mode,
        uint32_t disallowed);

typedef int (*TRS_NumericScorer)(
        const TRS_NumericFeaturesV2* features,
        float* scores,
        float* logits);

static inline TRS_GenericNumericDecision TRS_generic_numeric_decide(
        const uint8_t* data,
        size_t size,
        const TRS_NumericExtractWorkspace* workspace,
        TRS_ExtractionMode mode,
        uint32_t disallowed,
        size_t width,
        int count,
        const TRS_GenericNumericOpId* ops,
        TRS_NumericScorer score)
{
    TRS_GenericNumericDecision decision;
    memset(&decision, 0, sizeof(decision));
    TRS_GenericNumericDecisionCore* const core = &decision.core;
    core->best_op                              = TRS_GENERIC_NUMERIC_OP_INVALID;
    core->best_index                           = -1;
    int const ok                               = mode == TRS_EXTRACT_FULL
                                          ? TRS_numericFeaturesV2_extract_from_bytes(
                      &decision.features, data, size, width, workspace)
                                          : TRS_numericFeaturesV2_extract_decision_from_bytes(
                      &decision.features, data, size, width, workspace);
    if (!ok) {
        return decision;
    }
    if (decision.features.range_s == 0) {
        core->best_op = TRS_GENERIC_NUMERIC_OP_CONSTANT;
        return decision;
    }

    core->score_count = count;
    score(&decision.features, core->raw_scores, core->logits);
    memcpy(core->scores, core->raw_scores, sizeof(float) * (size_t)count);
    TRS_apply_score_guards(
            core->scores, count, ops, &decision.features, disallowed);
    core->best_index =
            TRS_score_guard_argmax_masked(core->logits, core->scores, count);
    if (core->best_index >= 0) {
        core->best_op = ops[core->best_index];
    }
    return decision;
}

ZL_END_C_DECLS

#endif /* OPENZL_COMPRESS_SELECTORS_TRANSFORMER_GENERIC_NUMERIC_DECIDE_H */
