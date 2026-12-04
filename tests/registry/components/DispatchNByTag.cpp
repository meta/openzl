// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "openzl/codecs/zl_dispatch.h"
#include "tests/registry/OpenZLComponents.h"
#include "tests/registry/OpenZLInput.h"

namespace openzl::tests::components {
namespace {

constexpr unsigned kNbTags = 4;

/// Cuts the input into records of a 1-byte tag, a 1-byte payload length and
/// the payload, and tags each record with its tag byte modulo kNbTags. A
/// record running past the end of the input is cut short.
ZL_DispatchInstructions dispatchRecords(
        ZL_DispatchState* state,
        const ZL_Input* in) noexcept
{
    const size_t size = ZL_Input_numElts(in);
    const auto* src   = (const uint8_t*)ZL_Input_ptr(in);
    // Every record but the last is at least 2 bytes.
    const size_t maxSegments = size / 2 + 1;
    auto* segmentSizes       = (size_t*)ZL_DispatchState_malloc(
            state, maxSegments * sizeof(size_t));
    auto* tags = (unsigned*)ZL_DispatchState_malloc(
            state, maxSegments * sizeof(unsigned));
    if (segmentSizes == nullptr || tags == nullptr) {
        return ZL_DispatchState_returnError(state, "allocation failed");
    }
    size_t nbSegments = 0;
    size_t pos        = 0;
    while (pos < size) {
        const size_t remaining   = size - pos;
        const size_t recordSize  = remaining < 2
                 ? remaining
                 : std::min<size_t>(2 + src[pos + 1], remaining);
        segmentSizes[nbSegments] = recordSize;
        tags[nbSegments]         = src[pos] % kNbTags;
        ++nbSegments;
        pos += recordSize;
    }
    return ZL_DispatchInstructions{ .segmentSizes = segmentSizes,
                                    .tags         = tags,
                                    .nbSegments   = nbSegments,
                                    .nbTags       = kNbTags };
}

/// Serializes records in the format dispatchRecords() parses.
std::string makeRecords(
        const std::vector<std::pair<uint8_t, std::string>>& records)
{
    std::string data;
    for (const auto& [tag, payload] : records) {
        data.push_back((char)tag);
        data.push_back((char)payload.size());
        data += payload;
    }
    return data;
}

class DispatchNByTagComponent : public OpenZLComponent {
   public:
    std::string name() const override
    {
        return "DispatchNByTag";
    }

    int minFormatVersion() const override
    {
        return 9;
    }

    bool isStandardComponent() const override
    {
        return false;
    }

    bool supportsSerialization() const override
    {
        return false;
    }

    std::vector<NodeID> predefinedNodes(Compressor& compressor) const override
    {
        return { ZL_Compressor_registerDispatchNode(
                compressor.get(), dispatchRecords, nullptr) };
    }

    std::vector<ParamTarget> paramTargets(Compressor& compressor) const override
    {
        // Graphs hand the node its instructions at runtime, through
        // ZL_Edge_runDispatchNode().
        auto targets = OpenZLComponent::paramTargets(compressor);
        targets[0].paramIds.push_back(ZL_DISPATCH_INSTRUCTIONS_PID);
        return targets;
    }

    std::vector<std::unique_ptr<OpenZLInput>> predefinedInputs() const override
    {
        std::vector<std::unique_ptr<OpenZLInput>> inputs;
        // No segments, so every output is empty
        inputs.push_back(SerialOpenZLInput::make(""));
        // A single segment, so a single non-empty output
        inputs.push_back(
                SerialOpenZLInput::make(makeRecords({ { 1, "id=42" } })));
        // Interleaved tags, so each output concatenates scattered segments
        inputs.push_back(
                SerialOpenZLInput::make(makeRecords(
                        {
                                { 0, "GET" },
                                { 1, "/index.html" },
                                { 2, "200" },
                                { 3, "text/html" },
                                { 0, "POST" },
                                { 1, "/api/login" },
                                { 2, "302" },
                                { 3, "application/json" },
                        })));
        // A single tag, so every other output is empty
        inputs.push_back(
                SerialOpenZLInput::make(makeRecords(
                        {
                                { 2, "first" },
                                { 2, "second" },
                                { 2, "third" },
                        })));
        // Empty payloads, so the smallest segments
        inputs.push_back(
                SerialOpenZLInput::make(makeRecords(
                        { { 0, "" }, { 1, "" }, { 2, "" }, { 3, "" } })));
        // Maximal payloads, so the largest segment sizes
        inputs.push_back(
                SerialOpenZLInput::make(makeRecords(
                        {
                                { 0, std::string(255, 'a') },
                                { 3, std::string(255, 'b') },
                        })));
        // Many segments, so long tags and sizes outputs
        {
            std::vector<std::pair<uint8_t, std::string>> records;
            records.reserve(1000);
            for (size_t i = 0; i < 1000; ++i) {
                records.emplace_back(
                        (uint8_t)(i % kNbTags), std::string(i % 17, 'x'));
            }
            inputs.push_back(SerialOpenZLInput::make(makeRecords(records)));
        }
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
            const auto size = gen.usize_range("input_size", 0, maxInputSize);
            inputs.push_back(
                    SerialOpenZLInput::make(
                            gen.randStringWithLength("input", size)));
        }
        return inputs;
    }
};

} // namespace

std::unique_ptr<OpenZLComponent> makeDispatchNByTagComponent()
{
    return std::make_unique<DispatchNByTagComponent>();
}

} // namespace openzl::tests::components
