// Copyright (c) Meta Platforms, Inc. and affiliates.
// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

#include "contrib/gpu/src/planning/codec_decode_registry.hpp"

#include <array>
#include <cstdint>

#include "contrib/gpu/src/codecs/bitunpack/plan_bitunpack_output.hpp"
#include "contrib/gpu/src/codecs/constant/plan_constant_output.hpp"
#include "contrib/gpu/src/codecs/conversion/plan_conversion_output.hpp"
#include "contrib/gpu/src/codecs/divide_by/divide_by.hpp"
#include "contrib/gpu/src/codecs/divide_by/plan_divide_by_output.hpp"
#include "contrib/gpu/src/codecs/float_deconstruct/plan_float_deconstruct_output.hpp"
#include "contrib/gpu/src/codecs/split_n/plan_split_n_output.hpp"
#include "contrib/gpu/src/codecs/tokenize/plan_tokenize_output.hpp"
#include "contrib/gpu/src/codecs/transpose_split/plan_transpose_split_output.hpp"
#include "contrib/gpu/src/codecs/zigzag/plan_zigzag_output.hpp"
#include "contrib/gpu/src/codecs/zigzag/zigzag.hpp"
#include "contrib/gpu/src/codecs/zstd/plan_zstd_output.hpp"
#include "openzl/common/wire_format.h"

namespace openzl::gpu {
namespace {

constexpr auto kRegistry = [] {
    std::array<DecodeCodecPlanner, ZL_StandardTransformID_end> registry{};
    registry[ZL_StandardTransformID_convert_serial_to_struct] = {
        3, planConversionOutputs
    };
    registry[ZL_StandardTransformID_convert_struct_to_serial] = {
        3, planConversionOutputs
    };
    registry[ZL_StandardTransformID_convert_struct_to_num_le] = {
        3, planConversionOutputs
    };
    registry[ZL_StandardTransformID_convert_num_to_struct_le] = {
        3, planConversionOutputs
    };
    registry[ZL_StandardTransformID_convert_serial_to_num_le] = {
        3, planConversionOutputs
    };
    registry[ZL_StandardTransformID_convert_num_to_serial_le] = {
        3, planConversionOutputs
    };
    registry[ZL_StandardTransformID_convert_struct_to_num_be] = {
        21, planConversionOutputs
    };
    registry[ZL_StandardTransformID_convert_serial_to_num_be] = {
        21, planConversionOutputs
    };
    registry[ZL_StandardTransformID_constant_serial]   = { 11,
                                                           planConstantOutputs };
    registry[ZL_StandardTransformID_constant_fixed]    = { 11,
                                                           planConstantOutputs };
    registry[ZL_StandardTransformID_float_deconstruct] = {
        4, planFloatDeconstructOutputs
    };
    registry[ZL_StandardTransformID_transpose_split] = {
        kTransposeSplitMinFormatVersion, planTransposeSplitOutputs
    };
    registry[ZL_StandardTransformID_zigzag]    = { kZigzagMinFormatVersion,
                                                   planZigzagOutputs };
    registry[ZL_StandardTransformID_divide_by] = { kDivideByMinFormatVersion,
                                                   planDivideByOutputs };
    registry[ZL_StandardTransformID_bitunpack] = { 6, planBitunpackOutputs };
    registry[ZL_StandardTransformID_zstd]      = { 3,
                                                   planZstdOutputs,
                                                   kZstdInputPrefixMax };

    registry[ZL_StandardTransformID_tokenize_fixed] = {
        kTokenizeMinFormatVersion, planTokenizeOutputs
    };
    registry[ZL_StandardTransformID_tokenize_numeric] = {
        kTokenizeMinFormatVersion, planTokenizeOutputs
    };

    registry[ZL_StandardTransformID_splitn]        = { kSplitNMinFormatVersion,
                                                       planSplitNOutputs };
    registry[ZL_StandardTransformID_splitn_struct] = {
        kTypedSplitNMinFormatVersion, planSplitNOutputs
    };
    registry[ZL_StandardTransformID_splitn_num] = {
        kTypedSplitNMinFormatVersion, planSplitNOutputs
    };
    return registry;
}();

} // namespace

const DecodeCodecPlanner* findDecodeCodecPlanner(
        PublicTransformInfo transform,
        uint32_t formatVersion)
{
    if (transform.trt != trt_standard || transform.trid >= kRegistry.size()) {
        return nullptr;
    }

    const DecodeCodecPlanner& planner = kRegistry[transform.trid];
    if (planner.planOutputs == nullptr
        || formatVersion < planner.minFormatVersion) {
        return nullptr;
    }
    return &planner;
}

} // namespace openzl::gpu
