// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "generic_numeric_decide.h"

#include "openzl/common/assertion.h"
#include "openzl/compress/selectors/transformer/generated/score_numeric8.h"

ZL_STATIC_ASSERT(
        TRS_SCORE_NUM8_N_OPERATIONS > 0,
        "num8 scorer must expose at least one operation");
ZL_STATIC_ASSERT(
        TRS_SCORE_NUM8_N_OPERATIONS <= TRS_GENERIC_NUMERIC_MAX_OPERATION_COUNT,
        "num8 scorer exceeds the decision score buffer");

TRS_GenericNumericDecision TRS_generic_numeric_decide8(
        const uint8_t* data_bytes,
        size_t n_bytes,
        const TRS_NumericExtractWorkspace* workspace,
        TRS_ExtractionMode mode,
        uint32_t disallowed)
{
    return TRS_generic_numeric_decide(
            data_bytes,
            n_bytes,
            workspace,
            mode,
            disallowed,
            1,
            TRS_SCORE_NUM8_N_OPERATIONS,
            TRS_score_num8_operation_ids,
            TRS_score_num8_operations_with_logits);
}
