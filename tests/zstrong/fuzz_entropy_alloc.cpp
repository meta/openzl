// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <security/lionhead/utils/lib_ftest/ftest.h>

#include "openzl/common/assertion.h"
#include "openzl/common/errors_internal.h"
#include "openzl/compress/private_nodes.h"
#include "openzl/shared/histogram.h"
#include "openzl/zl_compress.h"
#include "openzl/zl_compressor.h"
#include "tests/datagen/DataGen.h"
#include "tests/fuzz_utils.h"

namespace openzl {
namespace tests {
namespace {

// The hook below is a C function that receives only a size, so the state it
// needs cannot be passed in; the shared allocation-failure entry keeps its
// own state the same way. Fuzz entries run single-threaded.
// NOLINTBEGIN(facebook-avoid-non-const-global-variables)
bool gFailHistogramSizedAllocs     = false;
size_t gHistogramSizedAllocsFailed = 0;
// NOLINTEND(facebook-avoid-non-const-global-variables)

} // namespace
} // namespace tests
} // namespace openzl

// The fuzzing build routes ZL_malloc/ZL_calloc/ZL_realloc through this weak
// hook with the request size. Failing only requests at least as large as a
// ZL_Histogram16 singles out the entropy histogram's scratch space: every
// other allocation this graph makes is smaller.
extern "C" bool ZS2_malloc_should_fail(size_t size);
extern "C" bool ZS2_malloc_should_fail(size_t size)
{
    if (!openzl::tests::gFailHistogramSizedAllocs
        || size < sizeof(ZL_Histogram16)) {
        return false;
    }
    ++openzl::tests::gHistogramSizedAllocsFailed;
    return true;
}

namespace openzl {
namespace tests {
namespace {

FUZZ(EntropyAllocTest, FuzzHistogramAllocFailure)
{
    datagen::DataGen dg       = fromFDP(f);
    gFailHistogramSizedAllocs = false;

    // Set-up failures are not input shapes: if any of them starts failing,
    // this entry must fail rather than skip every input and prove nothing.
    ZL_Compressor* const compressor = ZL_Compressor_create();
    ZL_REQUIRE_NN(compressor);
    ZL_REQUIRE_SUCCESS(ZL_Compressor_setParameter(
            compressor, ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION));

    ZL_GraphID const successors[2] = { ZL_GRAPH_STORE, ZL_GRAPH_STORE };
    ZL_GraphID const graph         = ZL_Compressor_registerStaticGraph_fromNode(
            compressor,
            ZL_MAKE_NODE_ID(ZL_PrivateStandardNodeID_huffman_struct_v2),
            successors,
            2);
    ZL_REQUIRE_NE(graph.gid, ZL_GRAPH_ILLEGAL.gid);
    ZL_REQUIRE_SUCCESS(ZL_Compressor_selectStartingGraphID(compressor, graph));

    // Every input this entry keeps must reach the histogram allocation, so
    // that the requirements below can be unconditional. Two-byte elements
    // need an even size, and a single input shorter than
    // ZL_MINSTREAMSIZE_DEFAULT is stored without running the graph at all.
    // The only legitimate skip: an input whose SHAPE cannot reach the
    // allocation at all.
    std::string input = dg.randString("input_str");
    input.resize(input.size() & ~(size_t)1);
    if (input.size() <= ZL_MINSTREAMSIZE_DEFAULT) {
        ZL_Compressor_free(compressor);
        return;
    }
    std::vector<uint8_t> dst(ZL_compressBound(input.size()));

    ZL_CCtx* const cctx = ZL_CCtx_create();
    ZL_REQUIRE_NN(cctx);
    ZL_REQUIRE_SUCCESS(ZL_CCtx_refCompressor(cctx, compressor));
    ZL_REQUIRE_SUCCESS(ZL_CCtx_setParameter(
            cctx, ZL_CParam_formatVersion, ZL_MAX_FORMAT_VERSION));

    ZL_TypedRef* const in =
            ZL_TypedRef_createStruct(input.data(), 2, input.size() / 2);
    ZL_REQUIRE_NN(in);

    gHistogramSizedAllocsFailed = 0;
    gFailHistogramSizedAllocs   = true;
    ZL_Report const r =
            ZL_CCtx_compressTypedRef(cctx, dst.data(), dst.size(), in);
    gFailHistogramSizedAllocs = false;

    // The injection must have fired, or this entry proves nothing; and the
    // encoder must report the failure rather than dereferencing what it did
    // not get, with `allocation`, so that a check with the wrong error code
    // fails here too. ZL_REQUIRE, not a gtest assertion: a failed gtest
    // expectation does not stop a fuzzer.
    ZL_REQUIRE_GT(gHistogramSizedAllocsFailed, 0);
    ZL_REQUIRE(ZL_isError(r));
    ZL_REQUIRE_EQ((int)ZL_errorCode(r), (int)ZL_ErrorCode_allocation);

    ZL_TypedRef_free(in);
    ZL_CCtx_free(cctx);
    ZL_Compressor_free(compressor);
}

} // namespace
} // namespace tests
} // namespace openzl
