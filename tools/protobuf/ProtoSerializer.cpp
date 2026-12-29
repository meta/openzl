// Copyright (c) Meta Platforms, Inc. and affiliates.
#include "tools/protobuf/ProtoSerializer.h"
#include <google/protobuf/reflection.h>
#include <limits>
#include <stdexcept>
#include <unordered_map>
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

struct ValueColumnWriter {
    InputType type;
    int tag;
    std::unique_ptr<StringWriter> writer;
    std::unique_ptr<std::vector<uint32_t>> stringLens;
};

struct WriteState {
    StringWriter fieldIds;
    StringWriter fieldLengths;
    std::vector<ValueColumnWriter> columns;
    std::unordered_map<FieldPath, size_t, FieldPathHash> pathToColumn;

    ValueColumnWriter& getOrCreateColumn(const FieldPath& path, InputType type)
    {
        auto [it, inserted] = pathToColumn.emplace(path, columns.size());
        if (inserted) {
            ValueColumnWriter col;
            col.type   = type;
            col.tag    = fieldPathClusteringTag(path);
            col.writer = std::make_unique<StringWriter>();
            if (type == InputType::STRING) {
                col.stringLens = std::make_unique<std::vector<uint32_t>>();
            }
            columns.push_back(std::move(col));
        } else if (columns[it->second].type != type) {
            throw std::runtime_error(
                    "Conflicting InputType encountered for identical field path");
        }
        return columns[it->second];
    }
};

/**
 * Create an Input from a given buffer, templated on the InputType.
 */
struct CreateInput {
    template <InputType Type>
    Input operator()(
            const void* buf,
            const size_t size,
            const std::vector<uint32_t>* stringLens)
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
            const size_t numStrings = stringLens ? stringLens->size() : 0;
            const uint32_t* lensPtr = (stringLens && !stringLens->empty())
                    ? stringLens->data()
                    : &kEmptyLen;
            return Input::refString(buf, size, lensPtr, numStrings);
        }
        throw std::runtime_error("Unsupported type");
    }
};

/**
 * Write a primitive value to the given column writer.
 */
template <InputType Type>
size_t writeValue(
        const typename InputTraits<Type>::type& val,
        ValueColumnWriter& column)
{
    using T = typename InputTraits<Type>::type;
    if constexpr (std::is_same_v<T, std::string>) {
        if (val.size() > std::numeric_limits<uint32_t>::max()) {
            throw std::length_error("String length exceeds uint32_t max");
        }
        column.stringLens->push_back(static_cast<uint32_t>(val.size()));
        column.writer->write(val);
        return val.size() + sizeof(uint32_t);
    } else {
        column.writer->writeLE(val);
        return sizeof(T);
    }
}

/**
 * Write a primitive field into its path-specific column stream.
 */
struct WriteField {
    template <InputType Type>
    size_t operator()(
            const Reflection* ref,
            const Message& message,
            const FieldDescriptor* field,
            const FieldPath& path,
            WriteState& state)
    {
        using Traits = InputTraits<Type>;
        using T      = typename InputTraits<Type>::type;
        auto& column = state.getOrCreateColumn(path, Type);
        size_t total = 0;
        if (!field->is_repeated()) {
            auto val = (ref->*Traits::Get)(message, field);
            total += writeValue<Type>(val, column);
        } else {
            auto repeated = ref->GetRepeatedFieldRef<T>(message, field);
            state.fieldLengths.writeLE<uint32_t>(
                    static_cast<uint32_t>(repeated.size()));
            total += sizeof(uint32_t);
            for (const auto& val : repeated) {
                total += writeValue<Type>(val, column);
            }
        }
        return total;
    }
};

/**
 * Write a message to the given state and return the total number of bytes
 * written.
 */
size_t writeMessage(
        const Message& message,
        WriteState& state,
        FieldPathTracker& tracker)
{
    const auto ref = message.GetReflection();
    std::vector<const FieldDescriptor*> fields;
    ref->ListFields(message, &fields);

    size_t total = 0;
    for (auto& field : fields) {
        const uint32_t fieldNumber = static_cast<uint32_t>(field->number());
        state.fieldIds.writeLE<uint32_t>(fieldNumber);
        total += sizeof(uint32_t);

        // Handle primitive types
        if (field->cpp_type() != FieldDescriptor::CPPTYPE_MESSAGE) {
            const FieldPath leaf = tracker.leafPath(fieldNumber);
            total +=
                    call(CPPTypeToInputType[field->cpp_type()],
                         WriteField{},
                         ref,
                         message,
                         field,
                         leaf,
                         state);
            continue;
        }

        // Handle nested messages
        FieldPathTracker::Scope scope(
                tracker, fieldNumber, field->message_type());
        if (!field->is_repeated()) {
            total += writeMessage(
                    ref->GetMessage(message, field), state, tracker);
        } else {
            auto repeated = ref->GetRepeatedFieldRef<Message>(message, field);
            state.fieldLengths.writeLE<uint32_t>(
                    static_cast<uint32_t>(repeated.size()));
            total += sizeof(uint32_t);
            for (const auto& val : repeated) {
                total += writeMessage(val, state, tracker);
            }
        }
    }
    state.fieldIds.writeLE<uint32_t>(kStop);
    total += sizeof(uint32_t);
    return total;
}

struct InputsAndBufs {
    std::vector<Input> inputs;
    std::vector<std::unique_ptr<std::string>> bufs;
    std::vector<std::unique_ptr<std::vector<uint32_t>>> stringLens;
};

InputsAndBufs getInputs(const Message& message)
{
    WriteState state;
    FieldPathTracker tracker(message.GetDescriptor());
    auto size = writeMessage(message, state, tracker);
    (void)size;

    InputsAndBufs result;
    const size_t totalStreams = kFirstValueStreamIdx + state.columns.size();
    result.inputs.reserve(totalStreams);
    result.bufs.reserve(totalStreams);

    // Metadata stream 0: FIELD_ID
    {
        auto buf = std::make_unique<std::string>(state.fieldIds.move());
        auto in =
                call(InputType::FIELD_ID,
                     CreateInput{},
                     buf->data(),
                     buf->size(),
                     nullptr);
        in.setIntMetadata(
                ZL_CLUSTERING_TAG_METADATA_ID,
                static_cast<int>(kFieldIdStreamIdx));
        result.inputs.emplace_back(std::move(in));
        result.bufs.emplace_back(std::move(buf));
    }

    // Metadata stream 1: FIELD_LENGTH
    {
        auto buf = std::make_unique<std::string>(state.fieldLengths.move());
        auto in =
                call(InputType::FIELD_LENGTH,
                     CreateInput{},
                     buf->data(),
                     buf->size(),
                     nullptr);
        in.setIntMetadata(
                ZL_CLUSTERING_TAG_METADATA_ID,
                static_cast<int>(kFieldLengthStreamIdx));
        result.inputs.emplace_back(std::move(in));
        result.bufs.emplace_back(std::move(buf));
    }

    // Per-path value streams in deterministic DFS first-encounter order
    for (auto& col : state.columns) {
        auto buf = std::make_unique<std::string>(col.writer->move());
        const std::vector<uint32_t>* lensPtr = nullptr;
        if (col.stringLens != nullptr) {
            lensPtr = col.stringLens.get();
            result.stringLens.emplace_back(std::move(col.stringLens));
        }
        auto in = call(
                col.type, CreateInput{}, buf->data(), buf->size(), lensPtr);
        in.setIntMetadata(ZL_CLUSTERING_TAG_METADATA_ID, col.tag);
        result.inputs.emplace_back(std::move(in));
        result.bufs.emplace_back(std::move(buf));
    }

    return result;
}
} // namespace

std::vector<Input> ProtoSerializer::getTrainingInputs(const Message& message)
{
    auto inputsAndBufs = getInputs(message);
    auto copied        = std::vector<Input>();
    copied.reserve(inputsAndBufs.inputs.size());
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
