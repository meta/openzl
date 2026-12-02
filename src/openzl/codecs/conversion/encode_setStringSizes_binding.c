// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <stdint.h>
#include "openzl/codecs/conversion/encode_conversion_binding.h"
#include "openzl/common/assertion.h"
#include "openzl/common/logging.h"            // ZL_DLOG
#include "openzl/compress/enc_interface.h"    // ENC_*
#include "openzl/compress/localparams.h"      // LP_getRefParamOnly
#include "openzl/compress/private_nodes.h"    // ZL_NODE_SETSTRINGLENS
#include "openzl/shared/mem.h"                // ZL_memcpy
#include "openzl/shared/numeric_operations.h" // NUMOP_*
#include "openzl/zl_ctransform.h"
#include "openzl/zl_data.h"      // ZS2_Data_*
#include "openzl/zl_graph_api.h" // ZL_Edge_runNode_withParams
#include "openzl/zl_localParams.h"
#include "openzl/zl_public_nodes.h"

/* ----- Set String Sizes --------- */

struct ZL_SetStringLensState_s {
    ZL_Encoder* eictx;
};

typedef struct {
    ZL_SetStringLensParserFn f;
    void const* opaque;
} SetStringLens_Parser_s;

/**
 * Reads the external parser from the refParams. Function pointers are only
 * meaningful in the process that registered them, so they travel as refParams,
 * which serialization refuses to transport.
 */
static SetStringLens_Parser_s getExtParser(ZL_Encoder const* eictx)
{
    SetStringLens_Parser_s extParser = { NULL, NULL };
    const ZL_LocalParams* const lp   = ZL_Encoder_getLocalParams(eictx);
    ZL_RefParam const fn =
            LP_getRefParamOnly(lp, ZL_SETSTRINGLENS_PARSINGF_PID);
    // memcpy avoids casting an object pointer to a function pointer.
    memcpy(&extParser.f, &fn.paramRef, sizeof(extParser.f));
    extParser.opaque =
            LP_getRefParamOnly(lp, ZL_SETSTRINGLENS_PARSING_OPAQUE_PTR_PID)
                    .paramRef;
    return extParser;
}

static ZL_SetStringLensInstructions getStringLens(
        ZL_Encoder* eictx,
        const ZL_Input* in)
{
    ZL_DLOG(SEQ, "getStringLens()");

    // Receive lengths as a reference to an array
    ZL_RefParam stringLensParam =
            ZL_Encoder_getLocalParam(eictx, ZL_SETSTRINGLENS_ARRAY_PID);
    if (stringLensParam.paramId == ZL_SETSTRINGLENS_ARRAY_PID) {
        return (ZL_SetStringLensInstructions){
            .nbStrings  = (size_t)stringLensParam.paramSize / sizeof(uint32_t),
            .stringLens = stringLensParam.paramRef,
        };
    }

    // Generate lengths via a parser function
    const SetStringLens_Parser_s s = getExtParser(eictx);
    if (s.f == NULL) {
        ZL_DLOG(ERROR, "setStringLens parser not provided");
        return (ZL_SetStringLensInstructions){ NULL, (size_t)(-1) };
    }

    ZL_SetStringLensState allocState = { eictx };
    return s.f(&allocState, in);
}

ZL_Report
EI_setStringLens(ZL_Encoder* eictx, const ZL_Input* ins[], size_t nbIns)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(eictx);
    ZL_ASSERT_EQ(nbIns, 1);
    ZL_ASSERT_NN(ins);
    const ZL_Input* in = ins[0];
    ZL_ASSERT_NN(in);
    size_t const inputSize = ZL_Input_numElts(in);
    ZL_DLOG(BLOCK, "EI_setStringLens (in:%zu bytes)", inputSize);
    ZL_ASSERT_EQ(ZL_Input_type(in), ZL_Type_serial);
    ZL_ASSERT_NN(eictx);

    ZL_SetStringLensInstructions sfsi = getStringLens(eictx, in);
    const size_t nbStrings            = sfsi.nbStrings;
    const uint32_t* const stringLens  = sfsi.stringLens;

    ZL_ERR_IF(nbStrings && stringLens == NULL, nodeParameter_invalid);

    ZL_DLOG(BLOCK,
            "EI_setStringLens: converting %zu bytes into %zu strings",
            inputSize,
            nbStrings);

    // Here : check parser's output
    uint64_t const parserTotalSize = NUMOP_sumArray32(stringLens, nbStrings);
    ZL_ERR_IF_NE(
            parserTotalSize,
            (uint64_t)inputSize,
            nodeParameter_invalidValue,
            "EI_setStringLens: the external parser provides invalid total size");

    ZL_Output* const out = ENC_refTypedStream(eictx, 0, 1, inputSize, in, 0);
    ZL_ERR_IF_NULL(out, allocation);

    uint32_t* const fs = ZL_Output_reserveStringLens(out, nbStrings);
    ZL_ERR_IF_NULL(fs, allocation);

    ZL_memcpy(fs, stringLens, nbStrings * sizeof(uint32_t));

    ZL_ERR_IF_ERR(ZL_Output_commit(out, nbStrings));

    return ZL_returnSuccess();
}

void* ZL_SetStringLensState_malloc(ZL_SetStringLensState* state, size_t size)
{
    return ZL_Encoder_getScratchSpace(state->eictx, size);
}

const void* ZL_SetStringLensState_getOpaquePtr(
        const ZL_SetStringLensState* state)
{
    return getExtParser(state->eictx).opaque;
}

ZL_NodeID ZL_Compressor_registerConvertSerialToStringNode(
        ZL_Compressor* cgraph,
        ZL_SetStringLensParserFn f,
        void const* opaque)
{
    ZL_DLOG(SEQ, "ZL_Compressor_registerConvertSerialToStringNode");
    ZL_RefParam const refParams[2] = {
        { .paramId  = ZL_SETSTRINGLENS_PARSINGF_PID,
          .paramRef = (void const*)f },
        { .paramId  = ZL_SETSTRINGLENS_PARSING_OPAQUE_PTR_PID,
          .paramRef = opaque }
    };
    ZL_LocalRefParams const lrp  = { refParams, 2 };
    ZL_LocalParams const lParams = { .refParams = lrp };
    return ZL_Compressor_registerParameterizedNode(
            cgraph,
            &(const ZL_ParameterizedNodeDesc){
                    .node        = ZL_NODE_SETSTRINGLENS,
                    .localParams = &lParams,
            });
}

ZL_RESULT_OF(ZL_EdgeList)
ZL_Edge_runConvertSerialToStringNode(
        ZL_Edge* sctx,
        const uint32_t* stringLens,
        size_t nbString)
{
    if (nbString)
        ZL_ASSERT_NN(stringLens);

    const ZL_LocalParams params = {
        .refParams = ZL_REFPARAMS(
                { ZL_SETSTRINGLENS_ARRAY_PID,
                  stringLens,
                  nbString * sizeof(uint32_t) }),
    };

    return ZL_Edge_runNode_withParams(sctx, ZL_NODE_SETSTRINGLENS, &params);
}
