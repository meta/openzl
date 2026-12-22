// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once
#include <google/protobuf/descriptor.h>
#include <google/protobuf/reflection.h>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include "openzl/zl_data.h"

namespace openzl {
namespace protobuf {
using Reflection      = google::protobuf::Reflection;
using Message         = google::protobuf::Message;
using FieldDescriptor = google::protobuf::FieldDescriptor;
using CPPType         = google::protobuf::FieldDescriptor::CppType;

/**
 * The type of the input that is passed to OpenZL.
 */
enum class InputType {
    INVALID      = -1,
    FIELD_ID     = 0,
    FIELD_LENGTH = 1,
    INT32        = 2,
    INT64        = 3,
    UINT32       = 4,
    UINT64       = 5,
    FLOAT        = 6,
    DOUBLE       = 7,
    BOOL         = 8,
    ENUM         = 9,
    STRING       = 10,
    MAX          = 10 // keep last
};
constexpr size_t kNumInputs = (int)InputType::MAX + 1;

/**
 * Maps from the C++ type to the InputType enum.
 */
constexpr std::array<InputType, CPPType::MAX_CPPTYPE + 1> CPPTypeToInputType = {
    InputType::INVALID, InputType::INT32,  InputType::INT64,  InputType::UINT32,
    InputType::UINT64,  InputType::DOUBLE, InputType::FLOAT,  InputType::BOOL,
    InputType::ENUM,    InputType::STRING, InputType::INVALID
};
// Sentinel written to FIELD_ID to mark the end of a message. Protobuf field
// numbers are strictly >= 1, so 0 is guaranteed not to collide with any field.
constexpr uint32_t kStop = 0;

/**
 * Helper that calls a given function with the correct template parameter based
 * on the input type.
 *
 * @param t The input type
 * @param f The function to call
 * @param args The arguments to pass to the function
 */
template <typename Func, typename... Args>
auto call(const InputType& t, Func&& f, Args&&... args)
{
    switch (t) {
        case InputType::FIELD_ID:
            return f.template operator()<InputType::FIELD_ID>(
                    std::forward<Args>(args)...);
            break;
        case InputType::FIELD_LENGTH:
            return f.template operator()<InputType::FIELD_LENGTH>(
                    std::forward<Args>(args)...);
            break;
        case InputType::INT32:
            return f.template operator()<InputType::INT32>(
                    std::forward<Args>(args)...);
            break;
        case InputType::INT64:
            return f.template operator()<InputType::INT64>(
                    std::forward<Args>(args)...);
            break;
        case InputType::UINT32:
            return f.template operator()<InputType::UINT32>(
                    std::forward<Args>(args)...);
            break;
        case InputType::UINT64:
            return f.template operator()<InputType::UINT64>(
                    std::forward<Args>(args)...);
            break;
        case InputType::FLOAT:
            return f.template operator()<InputType::FLOAT>(
                    std::forward<Args>(args)...);
            break;
        case InputType::DOUBLE:
            return f.template operator()<InputType::DOUBLE>(
                    std::forward<Args>(args)...);
            break;
        case InputType::BOOL:
            return f.template operator()<InputType::BOOL>(
                    std::forward<Args>(args)...);
            break;
        case InputType::ENUM:
            return f.template operator()<InputType::ENUM>(
                    std::forward<Args>(args)...);
            break;
        case InputType::STRING:
            return f.template operator()<InputType::STRING>(
                    std::forward<Args>(args)...);
            break;
        case InputType::INVALID:
        default:
            throw std::invalid_argument("Unknown InputType");
    }
}

template <typename T>
using GetFn = T (Reflection::*)(const Message&, const FieldDescriptor*) const;
template <typename T>
using SetFn = void (Reflection::*)(Message*, const FieldDescriptor*, T) const;

template <InputType Type>
struct InputTraits {
    using type                          = uint32_t;
    static constexpr ZL_Type zl_type    = ZL_Type_numeric;
    static constexpr uint16_t elm_width = 4;
    static constexpr GetFn<type> Get    = nullptr;
    static constexpr SetFn<type> Set    = nullptr;
};

template <>
struct InputTraits<InputType::INT32> {
    using type                          = int32_t;
    static constexpr ZL_Type zl_type    = ZL_Type_numeric;
    static constexpr uint16_t elm_width = 4;
    static constexpr GetFn<type> Get    = &Reflection::GetInt32;
    static constexpr SetFn<type> Set    = &Reflection::SetInt32;
};

template <>
struct InputTraits<InputType::INT64> {
    using type                          = int64_t;
    static constexpr ZL_Type zl_type    = ZL_Type_numeric;
    static constexpr uint16_t elm_width = 8;
    static constexpr GetFn<type> Get    = &Reflection::GetInt64;
    static constexpr SetFn<type> Set    = &Reflection::SetInt64;
};

template <>
struct InputTraits<InputType::UINT32> {
    using type                          = uint32_t;
    static constexpr ZL_Type zl_type    = ZL_Type_numeric;
    static constexpr uint16_t elm_width = 4;
    static constexpr GetFn<type> Get    = &Reflection::GetUInt32;
    static constexpr SetFn<type> Set    = &Reflection::SetUInt32;
};

template <>
struct InputTraits<InputType::UINT64> {
    using type                          = uint64_t;
    static constexpr ZL_Type zl_type    = ZL_Type_numeric;
    static constexpr uint16_t elm_width = 8;
    static constexpr GetFn<type> Get    = &Reflection::GetUInt64;
    static constexpr SetFn<type> Set    = &Reflection::SetUInt64;
};

template <>
struct InputTraits<InputType::FLOAT> {
    using type                          = float;
    static constexpr ZL_Type zl_type    = ZL_Type_numeric;
    static constexpr uint16_t elm_width = 4;
    static constexpr GetFn<type> Get    = &Reflection::GetFloat;
    static constexpr SetFn<type> Set    = &Reflection::SetFloat;
};

template <>
struct InputTraits<InputType::DOUBLE> {
    using type                          = double;
    static constexpr ZL_Type zl_type    = ZL_Type_numeric;
    static constexpr uint16_t elm_width = 8;
    static constexpr GetFn<type> Get    = &Reflection::GetDouble;
    static constexpr SetFn<type> Set    = &Reflection::SetDouble;
};

template <>
struct InputTraits<InputType::BOOL> {
    using type                          = bool;
    static constexpr ZL_Type zl_type    = ZL_Type_numeric;
    static constexpr uint16_t elm_width = 1;
    static constexpr GetFn<type> Get    = &Reflection::GetBool;
    static constexpr SetFn<type> Set    = &Reflection::SetBool;
};

template <>
struct InputTraits<InputType::ENUM> {
    using type                          = int32_t;
    static constexpr ZL_Type zl_type    = ZL_Type_numeric;
    static constexpr uint16_t elm_width = 4;
    static constexpr GetFn<type> Get    = &Reflection::GetEnumValue;
    static constexpr SetFn<type> Set    = &Reflection::SetEnumValue;
};

template <>
struct InputTraits<InputType::STRING> {
    using type                          = std::string;
    static constexpr ZL_Type zl_type    = ZL_Type_string;
    static constexpr uint16_t elm_width = 1;
    static constexpr GetFn<type> Get    = &Reflection::GetString;
    static constexpr SetFn<type> Set    = &Reflection::SetString;
};

constexpr size_t kFieldIdStreamIdx     = 0;
constexpr size_t kFieldLengthStreamIdx = 1;
constexpr size_t kFirstValueStreamIdx  = 2;

using FieldPath = std::vector<uint32_t>;

inline uint64_t hashFieldPath64(const FieldPath& path) noexcept
{
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t fieldNum : path) {
        for (int shift = 0; shift < 32; shift += 8) {
            h ^= static_cast<uint8_t>((fieldNum >> shift) & 0xFFu);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

struct FieldPathHash {
    size_t operator()(const FieldPath& path) const noexcept
    {
        return static_cast<size_t>(hashFieldPath64(path));
    }
};

/**
 * Computes a deterministic non-negative clustering tag for a field path.
 * Tags 0 and 1 are reserved for the FIELD_ID and FIELD_LENGTH metadata streams.
 */
inline int fieldPathClusteringTag(const FieldPath& path) noexcept
{
    constexpr uint64_t kReserved = kFirstValueStreamIdx;
    constexpr uint64_t kRange =
            static_cast<uint64_t>(std::numeric_limits<int>::max()) - kReserved;
    return static_cast<int>(kReserved + (hashFieldPath64(path) % kRange));
}

/**
 * Tracks the canonical field-number path during DFS message traversal,
 * collapsing cycles on recursive message descriptors so recursive schemas
 * produce a bounded set of column paths.
 */
class FieldPathTracker {
   public:
    explicit FieldPathTracker(const google::protobuf::Descriptor* rootDesc)
    {
        descStack_.push_back(rootDesc);
    }

    class Scope {
       public:
        Scope(FieldPathTracker& tracker,
              uint32_t fieldNumber,
              const google::protobuf::Descriptor* childDesc)
                : tracker_(tracker)
        {
            for (size_t i = 0; i < tracker_.descStack_.size(); ++i) {
                if (tracker_.descStack_[i] == childDesc) {
                    collapsed_ = true;
                    savedDescs_.assign(
                            tracker_.descStack_.begin() + i + 1,
                            tracker_.descStack_.end());
                    savedPath_.assign(
                            tracker_.path_.begin() + i, tracker_.path_.end());
                    tracker_.descStack_.resize(i + 1);
                    tracker_.path_.resize(i);
                    return;
                }
            }
            tracker_.descStack_.push_back(childDesc);
            tracker_.path_.push_back(fieldNumber);
        }

        ~Scope()
        {
            if (collapsed_) {
                tracker_.descStack_.insert(
                        tracker_.descStack_.end(),
                        savedDescs_.begin(),
                        savedDescs_.end());
                tracker_.path_.insert(
                        tracker_.path_.end(),
                        savedPath_.begin(),
                        savedPath_.end());
            } else {
                tracker_.descStack_.pop_back();
                tracker_.path_.pop_back();
            }
        }

        Scope(const Scope&)            = delete;
        Scope& operator=(const Scope&) = delete;

       private:
        FieldPathTracker& tracker_;
        bool collapsed_ = false;
        std::vector<const google::protobuf::Descriptor*> savedDescs_;
        FieldPath savedPath_;
    };

    FieldPath leafPath(uint32_t fieldNumber) const
    {
        FieldPath path = path_;
        path.push_back(fieldNumber);
        return path;
    }

   private:
    std::vector<const google::protobuf::Descriptor*> descStack_;
    FieldPath path_;
};

} // namespace protobuf
} // namespace openzl
