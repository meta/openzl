// (c) Meta Platforms, Inc. and affiliates.

#include <stdint.h>
#include <stdio.h>
#include <algorithm>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "openzl/common/limits.h"
#include "openzl/cpp/CCtx.hpp"
#include "openzl/cpp/CParam.hpp"
#include "openzl/cpp/Compressor.hpp"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/cpp/DictLoader.hpp"
#include "openzl/cpp/Exception.hpp"
#include "openzl/cpp/FatBundleDictLoader.hpp"
#include "openzl/cpp/Input.hpp"
#include "openzl/cpp/Type.hpp"
#include "openzl/zl_common_types.h"
#include "openzl/zl_errors_types.h"
#include "openzl/zl_opaque_types.h"
#include "openzl/zl_reflection.h"
#include "openzl/zl_version.h"
#include "security/lionhead/utils/lib_ftest/harness_macro/harness.h"
#include "security/lionhead/utils/lib_ftest/logging.h"
#include "tests/datagen/DataGen.h"
#include "tests/fuzz_utils.h"
#include "tests/registry/OpenZLComponent.h"
#include "tests/registry/OpenZLComponents.h"
#include "tests/registry/OpenZLInput.h"
#include "tests/utils.h"

namespace openzl::tests {
namespace {

constexpr bool kDebug = false;

void fuzzRoundTrip(
        const OpenZLComponent& component,
        Compressor& compressor,
        const OpenZLInput& input,
        GraphID graph,
        int formatVersion,
        DictLoader* dictLoader = nullptr)
{
    auto inputs = input.inputs();
    if (kDebug) {
        fprintf(stderr, "# inputs = %zu\n", inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            fprintf(stderr,
                    "input %zu: type=%d, width=%zu, numElts=%zu, contentSize=%zu\n",
                    i,
                    int(inputs[i].type()),
                    inputs[i].eltWidth(),
                    inputs[i].numElts(),
                    inputs[i].contentSize());
        }
    }
    std::string compressed;
    compressed.resize(component.compressBound(inputs));
    if (kDebug) {
        fprintf(stderr, "compressed bound = %zu\n", compressed.size());
    }
    if (inputs.empty()) {
        return;
    }

    CCtx cctx;
    DCtx dctx;
    component.registerComponent(dctx);
    if (dictLoader != nullptr) {
        dctx.refDictLoader(*dictLoader);
    }
    testRoundTrip(
            compressed, compressor, cctx, dctx, graph, formatVersion, inputs);
}

GraphID getGraph(
        const OpenZLComponent& component,
        datagen::DataGen& gen,
        Compressor& compressor)
{
    std::vector<GraphID> graphs = component.predefinedGraphs(compressor);
    for (auto graph : component.generateGraphs(compressor, gen, 1)) {
        graphs.push_back(graph);
    }
    for (auto node : component.predefinedNodes(compressor)) {
        graphs.push_back(buildTrivialGraph(compressor.get(), node));
    }
    for (auto node : component.generateNodes(compressor, gen, 1)) {
        graphs.push_back(buildTrivialGraph(compressor.get(), node));
    }
    return gen.choices("graph", graphs);
}

int getFormatVersion(
        const OpenZLComponent& component,
        datagen::DataGen& gen,
        int minFormatVersion = ZL_MIN_FORMAT_VERSION)
{
    auto min = std::max(
            { component.minFormatVersion(),
              ZL_MIN_FORMAT_VERSION,
              minFormatVersion });
    auto max = std::min(component.maxFormatVersion(), ZL_MAX_FORMAT_VERSION);
    if (min > max) {
        throw std::runtime_error("Invalid format version range");
    }
    return gen.i32_range("format_version", min, max);
}

std::unique_ptr<OpenZLInput>
generateInput(datagen::DataGen& gen, TypeMask typeMask, int formatVersion)
{
    std::vector<Type> supportedTypes;
    if ((typeMask & TypeMask::Serial) != TypeMask::None) {
        supportedTypes.push_back(Type::Serial);
    }
    if ((typeMask & TypeMask::Struct) != TypeMask::None) {
        supportedTypes.push_back(Type::Struct);
    }
    if ((typeMask & TypeMask::Numeric) != TypeMask::None) {
        supportedTypes.push_back(Type::Numeric);
    }
    if ((typeMask & TypeMask::String) != TypeMask::None
        && formatVersion >= 10) {
        supportedTypes.push_back(Type::String);
    }
    auto type = gen.choices("type", supportedTypes);
    switch (type) {
        case Type::Serial:
            return SerialOpenZLInput::make(gen.randString("serial_data"));
        case Type::Struct: {
            auto width = gen.i32_range("struct_width", 1, 10);
            return StructOpenZLInput::make(
                    gen.randStringWithQuantizedLength("struct_data", width),
                    width);
        }
        case Type::Numeric: {
            auto width =
                    gen.choices("num_width", std::vector<size_t>{ 1, 2, 4, 8 });
            return makeNumericInput(
                    gen.randStringWithQuantizedLength("num_data", width),
                    width);
        }
        case Type::String: {
            auto content = gen.randString("string_content");
            std::vector<uint32_t> lens;
            size_t totalLen = 0;
            while (gen.has_more_data() && totalLen < content.size()) {
                auto len =
                        gen.u32_range("str_len", 0, content.size() - totalLen);
                lens.push_back(len);
                totalLen += len;
            }
            if (totalLen < content.size()) {
                lens.push_back(content.size() - totalLen);
            }
            return StringOpenZLInput::make(std::move(content), std::move(lens));
        }
    }
}

std::unique_ptr<OpenZLInput> generateInput(
        datagen::DataGen& gen,
        const Compressor& compressor,
        GraphID graph,
        int formatVersion)
{
    const auto numInputs =
            ZL_Compressor_Graph_getNumInputs(compressor.get(), graph);
    const auto isVariableInput =
            ZL_Compressor_Graph_isVariableInput(compressor.get(), graph);

    std::vector<std::unique_ptr<OpenZLInput>> inputs;
    for (size_t i = 0; i < numInputs; ++i) {
        if (i + 1 == numInputs && isVariableInput) {
            while (gen.has_more_data() && gen.boolean("more_variable_inputs")
                   && inputs.size() < ZL_runtimeInputLimit(formatVersion)) {
                inputs.push_back(generateInput(
                        gen,
                        TypeMask(ZL_Compressor_Graph_getInputMask(
                                compressor.get(), graph, i)),
                        formatVersion));
            }
        } else {
            inputs.push_back(generateInput(
                    gen,
                    TypeMask(ZL_Compressor_Graph_getInputMask(
                            compressor.get(), graph, 0)),
                    formatVersion));
        }
    }

    if (inputs.size() == 1) {
        return std::move(inputs[0]);
    } else {
        return MultiOpenZLInput::make(std::move(inputs));
    }
}
} // namespace

/**
 * Fuzz on inputs generated by the component.
 * These inputs are guaranteed to be valid inputs for the component,
 * so we can check that compression always succeeds.
 */
FUZZ(OpenZLComponentFuzzer, FuzzRoundTrip)
{
    datagen::DataGen gen = fromFDP(f);
    auto id              = gen.i32_range(
            "component", 0, int(OpenZLComponentID::NumComponents) - 1);
    auto component = makeOpenZLComponent(OpenZLComponentID(id));

    Compressor compressor;
    component->registerComponent(compressor);
    compressor.setParameter(openzl::CParam::MinStreamSize, -1);
    compressor.setParameter(
            openzl::CParam::StoreOnExpansion, ZL_TernaryParam_disable);
    // Compression must succeed on inputs generated by the component
    compressor.setParameter(openzl::CParam::PermissiveCompression, 0);

    auto graph         = getGraph(*component, gen, compressor);
    auto formatVersion = getFormatVersion(*component, gen);

    if (kDebug) {
        fprintf(stderr,
                "component = %s, formatVersion = %d\n",
                component->name().c_str(),
                formatVersion);
    }

    // Assume 4 bytes required per input byte
    const size_t maxInputSize =
            std::max<size_t>(1, gen.num_remaining_bytes() / 4);
    const size_t size = gen.usize_range("input_size", 1, maxInputSize);
    auto inputs = component->generateInputs(gen, 1, size, compressor, graph);
    for (const auto& input : inputs) {
        try {
            fuzzRoundTrip(*component, compressor, *input, graph, formatVersion);
        } catch (const Exception& e) {
            // The format version and graph are selected independently by
            // the fuzzer. A graph may exceed the runtime limits (nodes,
            // streams, inputs) of an older format version. This is not an
            // input validity issue, so we allow it.
            if (e.code() != ZL_ErrorCode_formatVersion_unsupported) {
                throw;
            }
            return;
        }
    }
}

void fuzzDictRoundTrip(datagen::DataGen& gen, bool allowMalformedDict)
{
    std::vector<const OpenZLComponent*> components;
    for (const auto& component : getAllOpenZLComponents()) {
        if (component->supportsDictionaries()) {
            components.push_back(component.get());
        }
    }
    const OpenZLComponent& component = *gen.choices("component", components);

    Compressor compressor;
    component.registerComponent(compressor);
    compressor.setParameter(openzl::CParam::MinStreamSize, -1);
    compressor.setParameter(
            openzl::CParam::StoreOnExpansion, ZL_TernaryParam_disable);
    // Errors must surface rather than fall back to generic compression
    compressor.setParameter(openzl::CParam::PermissiveCompression, 0);

    // Assume 4 bytes required per input byte
    const size_t maxInputSize =
            std::max<size_t>(1, gen.num_remaining_bytes() / 4);
    auto testCase = component.generateDictTestCase(
            compressor, gen, maxInputSize, allowMalformedDict);
    auto formatVersion =
            getFormatVersion(component, gen, testCase.minFormatVersion);

    FatBundleDictLoader loader;
    loader.loadFatBundle(
            { reinterpret_cast<const char*>(testCase.fatBundle.data()),
              testCase.fatBundle.size() });

    for (const auto& input : testCase.inputs) {
        try {
            fuzzRoundTrip(
                    component,
                    compressor,
                    *input,
                    testCase.graph,
                    formatVersion,
                    &loader);
        } catch (const Exception& e) {
            if (e.code() != ZL_ErrorCode_formatVersion_unsupported) {
                throw;
            }
            return;
        }
    }
}

/**
 * Fuzz on inputs generated by a component that uses dictionaries.
 * Same as FuzzRoundTrip, except the graph references dictionaries, and only is
 * tested with components that support dictionaries.
 */
FUZZ(OpenZLComponentFuzzer, FuzzRoundTripWithDict)
{
    datagen::DataGen gen = fromFDP(f);
    fuzzDictRoundTrip(gen, /* allowMalformedDict */ false);
}

/**
 * Fuzz on dictionaries that are not guaranteed to be well-formed.
 * Compression is not in permissive mode, so a malformed dictionary may fail
 * compression, but it must never crash. If compression succeeds, the data
 * must round trip.
 */
FUZZ(OpenZLComponentFuzzer, FuzzCompressWithDict)
{
    datagen::DataGen gen = fromFDP(f);
    try {
        fuzzDictRoundTrip(gen, /* allowMalformedDict */ true);
    } catch (...) {
        // Raising exceptions is okay, just can't crash
    }
}

/**
 * Fuzz on randomly generated inputs.
 * We ensure the types match the component's inputs, but the
 * inputs are generated completely by the fuzzer, and aren't
 * guaranteed to be valid inputs for the component, so we
 * enable permissive mode, since compression is allowed to fail.
 */
FUZZ(OpenZLComponentFuzzer, FuzzCompress)
{
    datagen::DataGen gen = fromFDP(f);
    auto id              = gen.i32_range(
            "component", 0, int(OpenZLComponentID::NumComponents) - 1);
    auto component = makeOpenZLComponent(OpenZLComponentID(id));

    Compressor compressor;
    component->registerComponent(compressor);
    compressor.setParameter(openzl::CParam::MinStreamSize, -1);
    compressor.setParameter(
            openzl::CParam::StoreOnExpansion, ZL_TernaryParam_disable);
    // No guarantee that compression will succeed
    compressor.setParameter(openzl::CParam::PermissiveCompression, 1);

    auto graph         = getGraph(*component, gen, compressor);
    auto formatVersion = getFormatVersion(*component, gen);

    if (kDebug) {
        fprintf(stderr,
                "component = %s, formatVersion = %d\n",
                component->name().c_str(),
                formatVersion);
    }

    auto input = generateInput(gen, compressor, graph, formatVersion);
    try {
        // TODO: Permissive mode doesn't guarantee success when hitting
        // runtime limits on the number of nodes or streams.
        fuzzRoundTrip(*component, compressor, *input, graph, formatVersion);
    } catch (...) {
        // Raising exceptions is okay, just can't crash
    }
}

/**
 * Fuzz decompression on random data.
 * This validates that decompression doesn't crash on invalid inputs.
 */
FUZZ(OpenZLComponentFuzzer, FuzzDecompress)
{
    DCtx dctx;
    for (const auto& component : getAllOpenZLComponents()) {
        component->registerComponent(dctx);
    }
    std::string_view data{ (const char*)Data, Size };
    try {
        (void)dctx.decompress(data);
    } catch (...) {
        // Raising exceptions is okay, just can't crash
    }
}

} // namespace openzl::tests
