// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <ostream>

#include "tests/datagen/distributions/Distribution.h"
#include "tests/datagen/random_producer/RandWrapper.h"

namespace openzl::tests::datagen {

template <typename RetType>
class ConstantDistribution : public Distribution<RetType> {
   public:
    explicit ConstantDistribution(RetType value)
            : Distribution<RetType>(nullptr), value_(value)
    {
    }

    RetType operator()(RandWrapper::NameType) override
    {
        return value_;
    }

    void print(std::ostream& os) const override
    {
        os << "ConstantDistribution(" << value_ << ")";
    }

   private:
    const RetType value_;
};

} // namespace openzl::tests::datagen
