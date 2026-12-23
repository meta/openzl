// Copyright (c) Meta Platforms, Inc. and affiliates.
#include "tools/protobuf/ProtoDeserializer.h"
#include <google/protobuf/message.h>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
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

struct ValueColumnReader {
    InputType type;
    std::unique_ptr<StringReader> reader;
    std::unique_ptr<StringStreamReader> stringReader;
};

struct ReadState {
    StringReader fieldIds;
    StringReader fieldLengths;
    const std::vector<Output>& outputs;
    std::vector<ValueColumnReader> columns;
    std::unordered_map<FieldPath, size_t, FieldPathHash> pathToColumn;

    ReadState(
            std::string_view fieldIdView,
            std::string_view fieldLengthView,
            const std::vector<Output>& outs)
            : fieldIds(fieldIdView),
              fieldLengths(fieldLengthView),
              outputs(outs)
    {
    }

    ValueColumnReader& getOrCreateColumn(const FieldPath& path, InputType type)
    {
        auto [it, inserted] = pathToColumn.emplace(path, columns.size());
        if (inserted) {
            const size_t outputIdx = kFirstValueStreamIdx + columns.size();
            if (outputIdx >= outputs.size()) {
                throw std::runtime_error(
                        "Protobuf frame has fewer value streams than referenced fields");
            }
            const Output& output = outputs[outputIdx];
            call(type, ValidateOutput{}, output);

            std::string_view view(
                    static_cast<const char*>(output.ptr()),
                    output.contentSize());
            ValueColumnReader col;
            col.type = type;
            if (output.type() == Type::String) {
                col.stringReader = std::make_unique<StringStreamReader>(
                        view, output.stringLens(), output.numElts());
            } else {
                col.reader = std::make_unique<StringReader>(view);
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
 * Read a primitive value from the given column reader.
 */
template <InputType Type>
size_t readValue(
        typename InputTraits<Type>::type& val,
        ValueColumnReader& column)
{
    using T = typename InputTraits<Type>::type;
    if constexpr (std::is_same_v<T, std::string>) {
        return column.stringReader->readNext(val);
    } else {
        column.reader->readLE(val);
        return sizeof(T);
    }
}

/**
 * Read a primitive field from its path-specific column stream.
 */
struct ReadField {
    template <InputType Type>
    size_t operator()(
            const Reflection* ref,
            Message& message,
            const FieldDescriptor* field,
            const FieldPath& path,
            ReadState& state)
    {
        using T      = typename InputTraits<Type>::type;
        auto& column = state.getOrCreateColumn(path, Type);
        size_t total = 0;
        if (!field->is_repeated()) {
            T val;
            total += readValue<Type>(val, column);
            (ref->*InputTraits<Type>::Set)(&message, field, std::move(val));
        } else {
            uint32_t len;
            state.fieldLengths.readLE(len);
            total += sizeof(uint32_t);
            auto repeated = ref->GetMutableRepeatedFieldRef<T>(&message, field);
            for (size_t i = 0; i < len; ++i) {
                T val;
                total += readValue<Type>(val, column);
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
size_t
readMessage(Message& message, ReadState& state, FieldPathTracker& tracker)
{
    const auto ref  = message.GetReflection();
    const auto desc = message.GetDescriptor();

    size_t total = 0;
    while (true) {
        uint32_t field_id;
        state.fieldIds.readLE(field_id);
        total += sizeof(uint32_t);
        if (field_id == kStop) {
            return total;
        }

        auto field = desc->FindFieldByNumber(static_cast<int>(field_id));
        if (field == nullptr) {
            std::ostringstream msg;
            msg << "Unknown field id " << field_id << " in " << desc->name();
            throw std::runtime_error(msg.str());
        }

        auto field_type = field->cpp_type();
        if (field_type != FieldDescriptor::CPPTYPE_MESSAGE) {
            const FieldPath leaf = tracker.leafPath(field_id);
            total +=
                    call(CPPTypeToInputType[field_type],
                         ReadField{},
                         ref,
                         message,
                         field,
                         leaf,
                         state);
            continue;
        }

        // Handle nested messages
        FieldPathTracker::Scope scope(tracker, field_id, field->message_type());
        if (!field->is_repeated()) {
            Message* nested = ref->MutableMessage(&message, field);
            total += readMessage(*nested, state, tracker);
        } else {
            uint32_t len;
            state.fieldLengths.readLE(len);
            total += sizeof(uint32_t);
            for (size_t i = 0; i < len; i++) {
                auto nested = ref->AddMessage(&message, field);
                total += readMessage(*nested, state, tracker);
            }
        }
    }
}
} // namespace

void ProtoDeserializer::deserialize(
        const std::string& serialized,
        Message& message)
{
    const auto outputs = dctx_.decompress(serialized);
    if (outputs.size() < kFirstValueStreamIdx) {
        throw std::runtime_error(
                "Unexpected number of streams in protobuf frame");
    }

    const Output& fieldIdOut     = outputs[kFieldIdStreamIdx];
    const Output& fieldLengthOut = outputs[kFieldLengthStreamIdx];
    call(InputType::FIELD_ID, ValidateOutput{}, fieldIdOut);
    call(InputType::FIELD_LENGTH, ValidateOutput{}, fieldLengthOut);

    std::string_view fieldIdView(
            static_cast<const char*>(fieldIdOut.ptr()),
            fieldIdOut.contentSize());
    std::string_view fieldLengthView(
            static_cast<const char*>(fieldLengthOut.ptr()),
            fieldLengthOut.contentSize());

    ReadState state(fieldIdView, fieldLengthView, outputs);
    FieldPathTracker tracker(message.GetDescriptor());
    auto size = readMessage(message, state, tracker);
    (void)size;
    if (kFirstValueStreamIdx + state.columns.size() != outputs.size()) {
        throw std::runtime_error(
                "Protobuf frame has unreferenced trailing value streams");
    }
};

} // namespace protobuf
} // namespace openzl
