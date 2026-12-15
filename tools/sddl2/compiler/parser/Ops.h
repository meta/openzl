// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "openzl/cpp/poly/StringView.hpp"

namespace openzl::sddl2 {

enum class Op {
    EXPECT,
    ASSIGN,
    SIZEOF,
    CONSUME,
    ASSUME,
    SEND,
    MEMBER,

    // Arithmetic Operators
    NEG,
    ADD,
    SUB,
    MUL,
    DIV,
    MOD,
    ABS,

    // Comparison Operators
    EQ,
    NE,
    GT,
    GE,
    LT,
    LE,

    // Bitwise Operators
    BIT_AND,
    BIT_OR,
    BIT_XOR,
    BIT_NOT,

    // Logical Operators
    LOG_AND,
    LOG_OR,
    LOG_NOT,
};

/// @returns a name string for an op.
/// (E.g., Op::ADD -> "ADD")
poly::string_view op_to_debug_str(Op op);

} // namespace openzl::sddl2
