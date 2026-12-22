// Copyright (c) Meta Platforms, Inc. and affiliates.
#include "tools/protobuf/ProtoDeserializer.h"
#include <google/protobuf/message.h>
#include <sstream>
#include <stdexcept>
#include "openzl/cpp/DCtx.hpp"
#include "openzl/cpp/Output.hpp"
#include "tools/protobuf/StringReader.h"

namespace openzl {
namespace protobuf {
namespace {

class StringStreamReader {
   public:
    StringStreamReader(
            std::string_view data,
            const uint32_t* lens,
            size_t numElts)
            : data_(data), lens_(lens), numElts_(numElts)
    {
    }

    size_t readNext(std::string& val)
    {
        if (idx_ >= numElts_) {
            throw std::out_of_range(
                    "StringStreamReader: string count out of bounds");
        }
        const uint32_t len = lens_[idx_++];
        if (len > data_.size() - pos_) {
            throw std::out_of_range(
                    "StringStreamReader: string bytes out of bounds");
        }
        val.assign(data_.data() + pos_, len);
        pos_ += len;
        return len;
    }

   private:
    std::string_view data_;
    const uint32_t* lens_;
    size_t numElts_;
    size_t idx_ = 0;
    size_t pos_ = 0;
};

struct ReadState {
    std::vector<std::unique_ptr<StringReader>> readers;
    std::unique_ptr<StringStreamReader> stringReader;
};

struct ValidateOutput {
    template <InputType Type>
    void operator()(const Output& output)
    {
        constexpr ZL_Type expectedType = InputTraits<Type>::zl_type;
        if (static_cast<ZL_Type>(output.type()) != expectedType) {
            throw std::runtime_error(
                    "Unexpected output type in protobuf frame");
        }
        if constexpr (expectedType == ZL_Type_numeric) {
            if (output.eltWidth() != InputTraits<Type>::elm_width) {
                throw std::runtime_error(
                        "Unexpected numeric element width in protobuf frame");
            }
        }
    }
};

/**
 * Read a primitive value from the given state based on its corresponding
 * InputType.
 */
template <InputType Type>
size_t read(typename InputTraits<Type>::type& val, ReadState& state)
{
    using T = typename InputTraits<Type>::type;
    if constexpr (std::is_same_v<T, std::string>) {
        return state.stringReader->readNext(val);
    } else {
        state.readers.at((int)Type)->readLE(val);
        return sizeof(T);
    }
}

/**
 * Read a primitive field from the given state based on the input type.
 */
struct ReadField {
    template <InputType Type>
    size_t operator()(
            const Reflection* ref,
            Message& message,
            const FieldDescriptor* field,
            ReadState& state)
    {
        using T      = typename InputTraits<Type>::type;
        size_t total = 0;
        if (!field->is_repeated()) {
            T val;
            total += read<Type>(val, state);
            (ref->*InputTraits<Type>::Set)(&message, field, std::move(val));
        } else {
            uint32_t len;
            total += read<InputType::FIELD_LENGTH>(len, state);
            auto repeated = ref->GetMutableRepeatedFieldRef<T>(&message, field);
            for (size_t i = 0; i < len; ++i) {
                T val;
                total += read<Type>(val, state);
                repeated.Add(std::move(val));
            }
        }

        return total;
    }
};

/**
 * Populate a message from the given state and return the total number of
 * bytes read.
 */
size_t readMessage(Message& message, ReadState& state)
{
    // Get the field descriptors for the message
    const auto ref  = message.GetReflection();
    const auto desc = message.GetDescriptor();

    uint32_t total = 0;
    // Read the message fields
    while (!state.readers.at((int)InputType::FIELD_ID)->atEnd()) {
        uint32_t field_type;
        total += read<InputType::FIELD_TYPE>(field_type, state);
        if (field_type == kStop) {
            return total;
        }

        uint32_t field_id;
        total += read<InputType::FIELD_ID>(field_id, state);

        auto field = desc->FindFieldByNumber(field_id);
        if (field == nullptr) {
            std::ostringstream msg;
            msg << "Unknown field id " << field_id << " in " << desc->name();
            throw std::runtime_error(msg.str());
        }

        auto expected_type = field->cpp_type();
        if (field_type != expected_type) {
            std::ostringstream msg;
            msg << "Field type mismatch for field_id " << field_id << " name "
                << field->name() << " in " << desc->name() << ": expected "
                << static_cast<uint32_t>(expected_type) << "("
                << field->CppTypeName(
                           static_cast<FieldDescriptor::CppType>(
                                   expected_type));
            throw std::runtime_error(msg.str());
        }

        if (field_type != FieldDescriptor::CPPTYPE_MESSAGE) {
            total +=
                    call(CPPTypeToInputType[field_type],
                         ReadField{},
                         ref,
                         message,
                         field,
                         state);
            continue;
        }

        // Handle nested messages
        if (!field->is_repeated()) {
            Message* nested = ref->MutableMessage(&message, field);
            total += readMessage(*nested, state);
        } else {
            uint32_t len;
            total += read<InputType::FIELD_LENGTH>(len, state);
            for (size_t i = 0; i < len; i++) {
                auto nested = ref->AddMessage(&message, field);
                total += readMessage(*nested, state);
            }
        }
    }
    return total;
}
} // namespace

void ProtoDeserializer::deserialize(
        const std::string& serialized,
        Message& message)
{
    const auto outputs = dctx_.decompress(serialized);
    if (outputs.size() != kNumInputs) {
        throw std::runtime_error(
                "Unexpected number of streams in protobuf frame");
    }

    ReadState state;
    state.readers.resize(outputs.size());
    for (size_t i = 0; i < outputs.size(); ++i) {
        const Output& output = outputs[i];
        call(static_cast<InputType>(i), ValidateOutput{}, output);
        std::string_view view(
                static_cast<const char*>(output.ptr()), output.contentSize());
        if (output.type() == Type::String) {
            state.stringReader = std::make_unique<StringStreamReader>(
                    view, output.stringLens(), output.numElts());
        } else {
            state.readers.at(i) = std::make_unique<StringReader>(view);
        }
    }

    auto size = readMessage(message, state);
    (void)size;
};

} // namespace protobuf
} // namespace openzl
