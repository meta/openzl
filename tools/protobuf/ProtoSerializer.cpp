// Copyright (c) Meta Platforms, Inc. and affiliates.
#include "tools/protobuf/ProtoSerializer.h"
#include <google/protobuf/reflection.h>
#include <limits>
#include <stdexcept>
#include "openzl/codecs/zl_clustering.h"
#include "openzl/common/stream.h"
#include "openzl/cpp/Input.hpp"
#include "tools/protobuf/StringWriter.h"
#include "tools/protobuf/Types.h"

namespace openzl {
namespace protobuf {
namespace {
class InputCopy : public Input {
   public:
    explicit InputCopy(ZL_Input* input)
            : Input(ZL_codemodMutDataAsInput(
                            STREAM_create(ZL_DATA_ID_INPUTSTREAM)),
                    ZL_TypedRef_free)
    {
        openzl::unwrap(
                STREAM_copy(
                        ZL_codemodMutInputAsData(get()),
                        ZL_codemodInputAsData(input)),
                "Failed to copy input data");
    }
};

struct WriteState {
    std::vector<std::unique_ptr<StringWriter>> writers;
    std::unique_ptr<std::vector<uint32_t>> stringLens;
};

/**
 * Create an Input from a given buffer, templated on the InputType.
 */
struct CreateInput {
    template <InputType Type>
    Input operator()(
            const void* buf,
            const size_t size,
            const std::vector<uint32_t>& stringLens)
    {
        auto zl_type = InputTraits<Type>::zl_type;
        auto width   = InputTraits<Type>::elm_width;
        if (zl_type == ZL_Type_serial) {
            return Input::refSerial(buf, size);
        }
        if (zl_type == ZL_Type_numeric) {
            return Input::refNumeric(buf, width, size / width);
        }
        if (zl_type == ZL_Type_string) {
            static constexpr uint32_t kEmptyLen = 0;
            const uint32_t* lensPtr =
                    stringLens.empty() ? &kEmptyLen : stringLens.data();
            return Input::refString(buf, size, lensPtr, stringLens.size());
        }
        throw std::runtime_error("Unsupported type");
    }
};

/**
 * Write a primitive value to the given state based on its corresponding
 * InputType.
 */
template <InputType Type>
size_t write(const typename InputTraits<Type>::type& val, WriteState& state)
{
    using T = typename InputTraits<Type>::type;
    if constexpr (std::is_same_v<T, std::string>) {
        if (val.size() > std::numeric_limits<uint32_t>::max()) {
            throw std::length_error("String length exceeds uint32_t max");
        }
        state.stringLens->push_back(static_cast<uint32_t>(val.size()));
        state.writers.at((int)Type)->write(val);
        return val.size() + sizeof(uint32_t);
    } else {
        state.writers.at((int)Type)->writeLE(val);
        return sizeof(T);
    }
}

/**
 * Write a primitive field to the given state based on its corresponding
 * InputType.
 */
struct WriteField {
    template <InputType Type>
    size_t operator()(
            const Reflection* ref,
            const Message& message,
            const FieldDescriptor* field,
            WriteState& state)
    {
        using Traits = InputTraits<Type>;
        using T      = typename InputTraits<Type>::type;
        size_t total = 0;
        if (!field->is_repeated()) {
            auto val = (ref->*Traits::Get)(message, field);
            total += write<Type>(val, state);
        } else {
            auto repeated = ref->GetRepeatedFieldRef<T>(message, field);
            total += write<InputType::FIELD_LENGTH>(repeated.size(), state);
            for (const auto& val : repeated) {
                total += write<Type>(val, state);
            }
        }
        return total;
    }
};

/**
 * Write a message to the given state and return the total number of bytes
 * written.
 */
size_t writeMessage(const Message& message, WriteState& state)
{
    // Get the field descriptors for the message
    const auto ref = message.GetReflection();
    std::vector<const FieldDescriptor*> fields;
    ref->ListFields(message, &fields);

    size_t total = 0;
    for (auto& field : fields) {
        total += write<InputType::FIELD_ID>(field->number(), state);
        total += write<InputType::FIELD_TYPE>(field->cpp_type(), state);

        // Handle primitive types
        if (field->cpp_type() != FieldDescriptor::CPPTYPE_MESSAGE) {
            total +=
                    call(CPPTypeToInputType[field->cpp_type()],
                         WriteField{},
                         ref,
                         message,
                         field,
                         state);
            continue;
        }

        // Handle nested messages
        if (!field->is_repeated()) {
            total += writeMessage(ref->GetMessage(message, field), state);
        } else {
            auto repeated = ref->GetRepeatedFieldRef<Message>(message, field);
            total += write<InputType::FIELD_LENGTH>(repeated.size(), state);
            for (const auto& val : repeated) {
                total += writeMessage(val, state);
            }
        }
    }
    total += write<InputType::FIELD_TYPE>(kStop, state);
    return total;
}

struct InputsAndBufs {
    std::vector<Input> inputs;
    std::vector<std::unique_ptr<std::string>> bufs;
    std::unique_ptr<std::vector<uint32_t>> stringLens;
};

InputsAndBufs getInputs(const Message& message)
{
    // Initialize the output queues and writers
    WriteState state;
    state.writers.resize(kNumInputs);
    state.stringLens = std::make_unique<std::vector<uint32_t>>();
    std::vector<InputType> types(kNumInputs);
    for (size_t i = 0; i < kNumInputs; i++) {
        state.writers[i] = std::make_unique<StringWriter>();
        types[i]         = InputType(i);
    }

    auto size = writeMessage(message, state);
    (void)size;

    // Coalesce the buffers and create the inputs
    InputsAndBufs result;
    result.stringLens = std::move(state.stringLens);
    for (size_t i = 0; i < kNumInputs; ++i) {
        auto buf = std::make_unique<std::string>(state.writers[i]->move());
        result.inputs.emplace_back(
                call(types[i],
                     CreateInput{},
                     buf->data(),
                     buf->size(),
                     *result.stringLens));
        // TODO: T235159924 For the type split implementation we'll just tag
        // inputs with the input idx. Eventually we want to use the path here.
        result.inputs[i].setIntMetadata(ZL_CLUSTERING_TAG_METADATA_ID, i);
        result.bufs.emplace_back(std::move(buf));
    }

    return result;
};
} // namespace

std::vector<Input> ProtoSerializer::getTrainingInputs(const Message& message)
{
    auto inputsAndBufs = getInputs(message);
    auto copied        = std::vector<Input>();
    for (size_t i = 0; i < inputsAndBufs.inputs.size(); ++i) {
        copied.emplace_back(InputCopy(inputsAndBufs.inputs[i].get()));
    }
    return copied;
};

std::string ProtoSerializer::serialize(const Message& message)
{
    auto inputsAndBufs = getInputs(message);
    // Multi-input compression may exceed ZL_compressBound()'s single-input
    // contract due to per-stream overhead in chunk headers.
    size_t inputSize = 0;
    for (auto const& input : inputsAndBufs.inputs) {
        inputSize += input.contentSize();
        if (input.type() == openzl::Type::String) {
            inputSize += input.numElts() * sizeof(uint32_t);
        }
    }
    std::string output;
    output.resize(2 * ZL_compressBound(inputSize) + 1024, '\0');
    output.resize(cctx_.compress(output, inputsAndBufs.inputs));
    return output;
};
} // namespace protobuf
} // namespace openzl
