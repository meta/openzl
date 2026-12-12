// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <cctype>
#include <string>

#include "openzl/zl_selector.h"
#include "tests/registry/OpenZLComponents.h"
#include "tests/registry/OpenZLInput.h"

namespace openzl::tests::components {
namespace {

/// Sends input starting with printable text to the second successor, zstd,
/// and anything else to the first, store.
ZL_GraphID selectByContent(
        const void* src,
        size_t srcSize,
        const ZL_GraphID* customGraphs,
        size_t) noexcept
{
    const bool isText = srcSize > 0 && std::isprint(*(const unsigned char*)src);
    return customGraphs[isText ? 1 : 0];
}

class SerialSelectorComponent : public OpenZLComponent {
   public:
    std::string name() const override
    {
        return "SerialSelector";
    }

    int minFormatVersion() const override
    {
        return ZL_MIN_FORMAT_VERSION;
    }

    bool isStandardComponent() const override
    {
        return false;
    }

    void registerComponent(Compressor& compressor) const override
    {
        selectorGraph(compressor);
    }

    std::vector<GraphID> predefinedGraphs(Compressor& compressor) const override
    {
        return { selectorGraph(compressor) };
    }

    std::vector<std::unique_ptr<OpenZLInput>> predefinedInputs() const override
    {
        std::vector<std::unique_ptr<OpenZLInput>> inputs;
        // Empty input, sent to store
        inputs.push_back(SerialOpenZLInput::make(""));
        // Text, sent to zstd
        inputs.push_back(SerialOpenZLInput::make(kLoremTestInput));
        // Binary data, sent to store
        {
            std::string data;
            for (int b = 0; b < 256; ++b) {
                data.push_back(static_cast<char>(b));
            }
            inputs.push_back(SerialOpenZLInput::make(std::move(data)));
        }
        // Text followed by binary data, sent to zstd
        inputs.push_back(
                SerialOpenZLInput::make(
                        std::string("header:") + std::string(64, '\0')));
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

   private:
    static GraphID selectorGraph(Compressor& compressor)
    {
        if (auto graph = compressor.getGraph("tests.registry.SerialSelector")) {
            return *graph;
        }
        const ZL_GraphID successors[]    = { ZL_GRAPH_STORE, ZL_GRAPH_ZSTD };
        const ZL_SerialSelectorDesc desc = {
            .selector_f     = selectByContent,
            .customGraphs   = successors,
            .nbCustomGraphs = 2,
            .name           = "!tests.registry.SerialSelector",
        };
        return ZL_Compressor_registerSerialSelectorGraph(
                compressor.get(), &desc);
    }
};

} // namespace

std::unique_ptr<OpenZLComponent> makeSerialSelectorComponent()
{
    return std::make_unique<SerialSelectorComponent>();
}

} // namespace openzl::tests::components
