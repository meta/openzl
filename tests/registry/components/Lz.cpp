// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include <array>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "openzl/codecs/lz/common_lz_dict.h"
#include "openzl/codecs/zl_lz.h"
#include "openzl/codecs/zl_store.h"
#include "openzl/common/assertion.h"
#include "openzl/common/errors_internal.h"
#include "openzl/common/logging.h"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/Compressor.hpp"
#include "openzl/cpp/Exception.hpp"
#include "openzl/cpp/LocalParams.hpp"
#include "openzl/dict/bundle.h"
#include "openzl/dict/dict.h"
#include "openzl/dict/dict_constants.h"
#include "openzl/zl_compressor.h"
#include "openzl/zl_errors.h"
#include "openzl/zl_opaque_types.h"
#include "openzl/zl_unique_id.h"
#include "tests/datagen/DataGen.h"
#include "tests/datagen/structures/CompressibleStringProducer.h"
#include "tests/registry/OpenZLComponent.h"
#include "tests/registry/OpenZLComponents.h"
#include "tests/registry/OpenZLInput.h"
#include "tests/utils.h"

namespace openzl::tests::components {
namespace {

constexpr size_t kMaxHistorySize = size_t(1) << 17;
constexpr size_t kMaxMatchLength = 1024;

ZL_DictID generateDictID(datagen::DataGen& gen)
{
    ZL_DictID dictID = {};
    auto const id    = gen.randStringWithLength("dict_id", ZL_UNIQUE_ID_SIZE);
    ZL_UniqueID_read(&dictID.id, id.c_str());
    if (!ZL_UniqueID_isValid(&dictID.id)) {
        dictID.id.bytes[0] = 1;
    }
    return dictID;
}

std::vector<uint8_t> packLzDictContent(const std::string& history)
{
    std::vector<uint8_t> content(ZL_LzDictContent_packedSize(history.size()));
    ZL_REQUIRE_EQ(
            ZL_LzDictContent_pack(
                    content.data(),
                    content.size(),
                    history.data(),
                    history.size()),
            content.size());
    return content;
}

/// Packs @p content, which is not required to be valid LZ dict content, into a
/// fat bundle with a single dict.
std::vector<uint8_t> packFatBundle(
        ZL_DictID dictID,
        const std::vector<uint8_t>& content)
{
    std::vector<uint8_t> dict(ZL_DICT_HEADER_SIZE + content.size());
    ZL_Report const dictReport = Dict_pack(
            dict.data(),
            dict.size(),
            dictID,
            ZL_StandardTransformID_lz,
            /* isCustomCodec */ false,
            content.data(),
            content.size());
    ZL_REQUIRE_SUCCESS(dictReport);
    dict.resize(ZL_validResult(dictReport));

    const void* dictPtr = dict.data();
    size_t dictSize     = dict.size();
    std::vector<uint8_t> fatBundle(
            ZL_BUNDLE_HEADER_SIZE + ZL_UNIQUE_ID_SIZE + dictSize);
    ZL_Report const bundleReport = ZL_DictBundle_packFatBundle(
            fatBundle.data(), fatBundle.size(), &dictPtr, &dictSize, 1);
    ZL_REQUIRE_SUCCESS(bundleReport);
    fatBundle.resize(ZL_validResult(bundleReport));
    return fatBundle;
}

/// Generates an input that mixes matches into the history, overlapping matches
/// into the input itself, and random literals.
std::string generateDictInput(
        datagen::DataGen& gen,
        const std::string& history,
        size_t maxInputSize)
{
    size_t const targetSize = gen.usize_range("input_size", 0, maxInputSize);
    std::string input;
    while (input.size() < targetSize && gen.has_more_data()) {
        size_t const len = gen.usize_range("len", 1, kMaxMatchLength);
        switch (gen.u8_range("op", 0, 2)) {
            case 0:
                if (!history.empty()) {
                    size_t const start = gen.usize_range(
                            "history_start", 0, history.size() - 1);
                    input += history.substr(start, len);
                    break;
                }
                [[fallthrough]];
            case 1:
                if (!input.empty()) {
                    size_t const start =
                            gen.usize_range("input_start", 0, input.size() - 1);
                    for (size_t i = 0; i < len; ++i) {
                        input.push_back(input[start + i]);
                    }
                    break;
                }
                [[fallthrough]];
            default:
                input += gen.randString("literals", len);
                break;
        }
    }
    input.resize(std::min(input.size(), targetSize));
    return input;
}

class LzComponent : public OpenZLComponent {
   public:
    std::string name() const override
    {
        return "Lz";
    }

    int minFormatVersion() const override
    {
        return 24;
    }

    std::vector<NodeID> predefinedNodes(Compressor& compressor) const override
    {
        std::vector<NodeID> nodes;
        nodes.push_back(ZL_NODE_LZ);
        {
            LocalParams params;
            params.addIntParam(ZL_LzParam_compressionLevel, -2);
            nodes.push_back(compressor.parameterizeNode(
                    ZL_NODE_LZ,
                    NodeParameters{ .localParams = std::move(params) }));
        }
        for (int level : { 3, 5, 7 }) {
            LocalParams params;
            params.addIntParam(ZL_LzParam_compressionLevel, level);
            nodes.push_back(compressor.parameterizeNode(
                    ZL_NODE_LZ,
                    NodeParameters{ .localParams = std::move(params) }));
        }
        return nodes;
    }

    static GraphID lzWithLevel(Compressor& compressor, int level)
    {
        LocalParams params;
        params.addIntParam(ZL_LzParam_compressionLevel, level);
        return compressor.parameterizeGraph(
                ZL_GRAPH_LZ,
                GraphParameters{ .localParams = std::move(params) });
    }

    std::vector<GraphID> predefinedGraphs(Compressor& compressor) const override
    {
        std::vector<GraphID> graphs;
        graphs.push_back(ZL_GRAPH_LZ);
        graphs.push_back(lzWithLevel(compressor, -2));
        graphs.push_back(lzWithLevel(compressor, 5));
        graphs.push_back(lzWithLevel(compressor, 7));
        return graphs;
    }

    static void maybeSetParam(
            LocalParams& params,
            datagen::DataGen& gen,
            int param,
            int min,
            int max)
    {
        if (gen.u8_range("set_param", 0, 1) == 1) {
            params.addIntParam(param, gen.i32_range("param", min, max));
        }
    }

    static void setRandomMatchFinderParams(
            LocalParams& params,
            datagen::DataGen& gen)
    {
        maybeSetParam(params, gen, ZL_LzParam_compressionLevel, -10, 10);
        maybeSetParam(params, gen, ZL_LzParam_acceleration, -10, 100);
        maybeSetParam(params, gen, ZL_LzParam_windowLog, 10, 28);
        maybeSetParam(
                params,
                gen,
                ZL_LzParam_strategy,
                ZL_LZPARAM_STRATEGY_MIN,
                ZL_LZPARAM_STRATEGY_MAX);
        maybeSetParam(params, gen, ZL_LzParam_hashLog1, 10, 18);
        maybeSetParam(params, gen, ZL_LzParam_hashLog2, 10, 18);
        maybeSetParam(params, gen, ZL_LzParam_hashLength, 4, 7);
        maybeSetParam(
                params,
                gen,
                ZL_LzParam_searchLog,
                ZL_LZPARAM_SEARCHLOG_MIN,
                ZL_LZPARAM_SEARCHLOG_MAX);
    }

    static void maybeOverrideSuccessor(
            LocalParams& params,
            std::vector<GraphID>& successors,
            datagen::DataGen& gen,
            int overrideParam)
    {
        if (gen.u8_range("override_successor", 0, 1) == 1) {
            params.addIntParam(overrideParam, (int)successors.size());
            successors.push_back(ZL_GRAPH_STORE);
        }
    }

    std::vector<GraphID> generateGraphs(
            Compressor& compressor,
            datagen::DataGen& gen,
            size_t num) const override
    {
        std::vector<GraphID> graphs;
        graphs.reserve(num);
        for (size_t i = 0; i < num; ++i) {
            LocalParams params;
            std::vector<GraphID> successors;
            setRandomMatchFinderParams(params, gen);

            maybeOverrideSuccessor(
                    params, successors, gen, ZL_LzParam_literalsGraphIdx);
            maybeOverrideSuccessor(
                    params, successors, gen, ZL_LzParam_offsetsGraphIdx);
            maybeOverrideSuccessor(
                    params, successors, gen, ZL_LzParam_muxedBytesGraphIdx);
            maybeOverrideSuccessor(
                    params,
                    successors,
                    gen,
                    ZL_LzParam_overflowLengthsGraphIdx);
            maybeOverrideSuccessor(
                    params, successors, gen, ZL_LzParam_muxLengthsGraphIdx);

            maybeSetParam(
                    params, gen, ZL_LzParam_minGainForEntropyBytes, 0, 100);
            maybeSetParam(params, gen, ZL_LzParam_minGainForEntropyPct, 0, 10);

            graphs.push_back(compressor.parameterizeGraph(
                    ZL_GRAPH_LZ,
                    GraphParameters{
                            .customGraphs = std::move(successors),
                            .localParams  = std::move(params),
                    }));
        }
        return graphs;
    }

    bool supportsDictionaries() const override
    {
        return true;
    }

    DictTestCase generateDictTestCase(
            Compressor& compressor,
            datagen::DataGen& gen,
            size_t maxInputSize,
            bool allowMalformedDict) const override
    {
        std::string history    = gen.randString("history", kMaxHistorySize);
        ZL_DictID const dictID = generateDictID(gen);
        // A malformed dict has arbitrary bytes instead of a valid envelope.
        // The bytes are still used as the history to generate inputs.
        auto const content = allowMalformedDict && gen.boolean("malformed_dict")
                ? std::vector<uint8_t>(history.begin(), history.end())
                : packLzDictContent(history);
        auto fatBundle     = packFatBundle(dictID, content);

        LocalParams params;
        setRandomMatchFinderParams(params, gen);
        ZL_NodeParameters const nodeParams{
            .localParams = params.get(),
            .dictID      = dictID,
        };
        NodeID const node = compressor.unwrap(ZL_Compressor_parameterizeNode(
                compressor.get(), ZL_NODE_LZ, &nodeParams));

        // Building the graph validates it, which requires the bundle.
        compressor.unwrap(ZL_Compressor_loadDictBundle(
                compressor.get(), fatBundle.data(), fatBundle.size()));
        GraphID const graph = compressor.buildStaticGraph(
                node,
                { ZL_GRAPH_STORE,
                  ZL_GRAPH_STORE,
                  ZL_GRAPH_STORE,
                  ZL_GRAPH_STORE });

        DictTestCase testCase{
            .graph            = graph,
            .fatBundle        = std::move(fatBundle),
            .inputs           = {},
            .minFormatVersion = ZL_LZ_DICT_VERSION_MIN,
        };
        testCase.inputs.push_back(
                SerialOpenZLInput::make(
                        generateDictInput(gen, history, maxInputSize)));
        return testCase;
    }

    std::vector<std::unique_ptr<OpenZLInput>> predefinedInputs() const override
    {
        std::vector<std::unique_ptr<OpenZLInput>> inputs;
        // Empty input
        inputs.push_back(std::make_unique<SerialOpenZLInput>(""));
        // Single byte
        inputs.push_back(std::make_unique<SerialOpenZLInput>("x"));
        // Short input (shorter than minimum match length)
        inputs.push_back(std::make_unique<SerialOpenZLInput>("abc"));
        // Repeated bytes (should produce matches)
        inputs.push_back(
                std::make_unique<SerialOpenZLInput>(std::string(1000, 'x')));
        inputs.push_back(
                std::make_unique<SerialOpenZLInput>(std::string(100000, 'x')));
        // Input with repeating pattern (good for LZ matching)
        {
            std::string pattern;
            for (int i = 0; i < 100; ++i) {
                pattern += "Hello World! ";
            }
            inputs.push_back(std::make_unique<SerialOpenZLInput>(pattern));
        }
        // Standard test data
        inputs.push_back(std::make_unique<SerialOpenZLInput>(kLoremTestInput));
        inputs.push_back(
                std::make_unique<SerialOpenZLInput>(kAudioPCMS32LETestInput));
        return inputs;
    }

    std::vector<std::unique_ptr<OpenZLInput>> generateInputs(
            datagen::DataGen& gen,
            size_t num,
            size_t maxInputSize,
            const Compressor&,
            GraphID) const override
    {
        std::vector<std::unique_ptr<OpenZLInput>> inputs;
        inputs.reserve(num);
        for (size_t i = 0; i < num; ++i) {
            datagen::CompressibleStringProducer producer(
                    gen.getRandWrapper(),
                    gen.usize_range("input_size", 0, maxInputSize),
                    gen.u32_range("match_prob", 0, 100) / 100.0);
            inputs.push_back(
                    std::make_unique<SerialOpenZLInput>(producer("input")));
        }
        return inputs;
    }

    std::vector<Benchmark> benchmarks(
            Compressor& compressor,
            datagen::DataGen& gen) const override
    {
        struct Param {
            size_t inputSize;
            size_t numInputs;
            int compressionLevel;
        };
        constexpr std::array<Param, 15> kParams = {
            Param{ 1000, 200, 1 },  Param{ 10000, 50, 1 },
            Param{ 100000, 10, 1 }, Param{ 1000, 200, -1 },
            Param{ 10000, 50, -1 }, Param{ 100000, 10, -1 },
            Param{ 1000, 200, 3 },  Param{ 10000, 50, 3 },
            Param{ 100000, 10, 3 }, Param{ 1000, 200, 5 },
            Param{ 10000, 50, 5 },  Param{ 100000, 10, 5 },
            Param{ 1000, 200, 7 },  Param{ 10000, 50, 7 },
            Param{ 100000, 10, 7 },
        };

        std::vector<Benchmark> benchmarks;
        benchmarks.reserve(kParams.size());
        for (const auto& param : kParams) {
            datagen::CompressibleStringProducer producer(
                    gen.getRandWrapper(), param.inputSize);
            std::vector<std::unique_ptr<OpenZLInput>> inputs;
            inputs.reserve(param.numInputs);
            for (size_t i = 0; i < param.numInputs; ++i) {
                inputs.push_back(
                        std::make_unique<SerialOpenZLInput>(producer("input")));
            }
            benchmarks.push_back(
                    Benchmark{
                            .name = "InputSize:"
                                    + std::to_string(param.inputSize)
                                    + "/CompressionLevel:"
                                    + std::to_string(param.compressionLevel),
                            .graph = lzWithLevel(
                                    compressor, param.compressionLevel),
                            .inputs = std::move(inputs),
                    });
        }
        return benchmarks;
    }
};
} // namespace

std::unique_ptr<OpenZLComponent> makeLzComponent()
{
    return std::make_unique<LzComponent>();
}
} // namespace openzl::tests::components
