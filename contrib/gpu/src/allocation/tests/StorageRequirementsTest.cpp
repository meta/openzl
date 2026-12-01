// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "contrib/gpu/src/allocation/storage_requirements.hpp"
#include "openzl/common/errors_internal.h"
#include "openzl/zl_errors.h"

namespace openzl::gpu {
namespace {

constexpr ZL_IDType kCodec = 1;

PublicTransformInfo standardTransform()
{
    PublicTransformInfo transform{};
    transform.trt  = trt_standard;
    transform.trid = kCodec;
    return transform;
}

PlannedStreamIndex addStream(
        DecodePlan& plan,
        StorageClass storageClass,
        std::optional<PlannedCodecRunIndex> producerCodecRun,
        size_t dataBytes,
        size_t elementWidth                           = 1,
        size_t stringLengthsBytes                     = 0,
        std::optional<PlannedStreamIndex> aliasStream = std::nullopt,
        ZL_Type type                                  = ZL_Type_serial)
{
    // A string stream counts strings and has no element width.
    const bool isString = type == ZL_Type_string;
    plan.streams.push_back(
            {
                    .shape = {
                            .type     = type,
                            .numElts  = isString
                                     ? stringLengthsBytes / sizeof(uint32_t)
                                     : elementWidth == 0 ? 0
                                                         : dataBytes / elementWidth,
                            .eltWidth = isString ? 0 : elementWidth,
                    },
                    .storageSize = {
                            .dataBytes          = dataBytes,
                            .stringLengthsBytes = stringLengthsBytes,
                    },
                    .storageClass     = storageClass,
                    .producerCodecRun = producerCodecRun,
                    .aliasStream      = aliasStream,
                    .aliasOffset      = 0,
            });
    return plan.streams.size() - 1;
}

PlannedCodecRunIndex addCodecRun(
        DecodePlan& plan,
        const std::vector<PlannedCodecRunIndex>& dependencies)
{
    const size_t begin = plan.codecRunIndices.size();
    plan.codecRunIndices.insert(
            plan.codecRunIndices.end(),
            dependencies.begin(),
            dependencies.end());
    plan.codecRuns.push_back(
            {
                    .transform = standardTransform(),
                    .dependencies = {
                            .begin = begin,
                            .count = dependencies.size(),
                    },
            });
    return plan.codecRuns.size() - 1;
}

void setOutputs(
        DecodePlan& plan,
        PlannedCodecRunIndex codecRun,
        const std::vector<PlannedStreamIndex>& outputs)
{
    const size_t begin = plan.streamIndices.size();
    plan.streamIndices.insert(
            plan.streamIndices.end(), outputs.begin(), outputs.end());
    plan.codecRuns.at(codecRun).outputs = {
        .begin = begin,
        .count = outputs.size(),
    };
}

/// Lists @p input as the only input of @p codecRun and records the consumer.
void consume(
        DecodePlan& plan,
        PlannedCodecRunIndex codecRun,
        PlannedStreamIndex input)
{
    plan.codecRuns.at(codecRun).inputs = {
        .begin = plan.streamIndices.size(),
        .count = 1,
    };
    plan.streamIndices.push_back(input);
    plan.streams.at(input).consumerCodecRun = codecRun;
}

/// Starts a frame, whose chunks the next setChunk calls add.
void startFrame(DecodePlan& plan)
{
    const size_t firstFinalOutput = plan.numFinalOutputs();
    const size_t frameIndex       = plan.frames.size();
    plan.frames.push_back(
            { .chunks           = { .begin = plan.chunks.size(), .count = 0 },
              .firstFinalOutput = firstFinalOutput,
              .frameIndex       = frameIndex });
}

/// Adds a chunk holding every stream added since the previous chunk, to the
/// last frame of @p plan. Starts frame 0 if @p plan has no frame.
void setChunk(DecodePlan& plan, size_t numOutputs)
{
    if (plan.frames.empty()) {
        startFrame(plan);
    }
    const size_t begin = plan.chunks.empty() ? 0
                                             : plan.chunks.back().streams.begin
                    + plan.chunks.back().streams.count;
    plan.chunks.push_back(
            {
                    .streams = {
                            .begin = begin,
                            .count = plan.streams.size() - begin,
                    },
                    .numOutputs = numOutputs,
            });
    ++plan.frames.back().chunks.count;
}

/// @returns The storage requirements of @p plan. Throws if derivation fails.
ExecutionRequirements storageRequirementsOrThrow(const DecodePlan& plan)
{
    Result<ExecutionRequirements> result = buildDecodeStorageRequirements(plan);
    if (result.isError()) {
        throw std::runtime_error(ZL_E_str(ZL_RES_error(result.report())));
    }
    return std::move(result).value();
}

/// @returns The index of the requirement that places @p region of @p stream.
std::optional<size_t> requirementOf(
        const ExecutionRequirements& requirements,
        PlannedStreamIndex stream,
        StreamRegion region = StreamRegion::Data)
{
    StreamRequirements indexes = requirements.streamRequirements.at(stream);
    return indexes.of(region);
}

DecodePlan makeChainPlan()
{
    DecodePlan plan;
    const PlannedStreamIndex source =
            addStream(plan, StorageClass::Stored, std::nullopt, 300);
    const PlannedCodecRunIndex first = addCodecRun(plan, {});
    const PlannedStreamIndex middle =
            addStream(plan, StorageClass::StreamArena, first, 100);
    setOutputs(plan, first, { middle });

    const PlannedCodecRunIndex second = addCodecRun(plan, { first });
    const PlannedStreamIndex final =
            addStream(plan, StorageClass::Destination, second, 400, 4);
    setOutputs(plan, second, { final });

    consume(plan, first, source);
    consume(plan, second, middle);
    setChunk(plan, 1);
    return plan;
}

TEST(StorageRequirementsTest, IncludesOnlyMaterializedStorageRegions)
{
    // This fails if frame-resident or alias-backed data receives an allocation,
    // or if materialized destination and workspace data is omitted.
    DecodePlan plan;
    const PlannedStreamIndex source =
            addStream(plan, StorageClass::Stored, std::nullopt, 300);
    const PlannedCodecRunIndex first = addCodecRun(plan, {});
    const PlannedStreamIndex middle =
            addStream(plan, StorageClass::StreamArena, first, 100);
    setOutputs(plan, first, { middle });

    const PlannedCodecRunIndex view = addCodecRun(plan, { first });
    const PlannedStreamIndex viewOutput =
            addStream(plan, StorageClass::StreamRef, view, 100, 1, 0, middle);
    setOutputs(plan, view, { viewOutput });

    const PlannedCodecRunIndex finalRun = addCodecRun(plan, { first });
    const PlannedStreamIndex final =
            addStream(plan, StorageClass::Destination, finalRun, 400, 4);
    setOutputs(plan, finalRun, { final });

    consume(plan, first, source);
    consume(plan, view, middle);
    setChunk(plan, 1);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 2);
    EXPECT_EQ(requirements.requirements.at(0).arena, ArenaClass::Destination);
    EXPECT_EQ(requirementOf(requirements, final), 0);
    EXPECT_EQ(requirements.requirements.at(1).arena, ArenaClass::StreamArena);
    EXPECT_EQ(requirementOf(requirements, middle), 1);
}

TEST(StorageRequirementsTest, IndexesTheRequirementsOfEachStream)
{
    // This fails if a stream's entry names the wrong requirement, misses one,
    // or names one for a region that has no requirement: an empty stream, a
    // stored stream, or a view of another stream's data.
    DecodePlan plan;
    const PlannedStreamIndex source =
            addStream(plan, StorageClass::Stored, std::nullopt, 300);
    const PlannedCodecRunIndex first = addCodecRun(plan, {});
    const PlannedStreamIndex empty =
            addStream(plan, StorageClass::StreamArena, first, 0);
    const PlannedStreamIndex middle =
            addStream(plan, StorageClass::StreamArena, first, 100);
    setOutputs(plan, first, { empty, middle });

    const PlannedCodecRunIndex second = addCodecRun(plan, { first });
    const PlannedStreamIndex view =
            addStream(plan, StorageClass::StreamRef, second, 100, 1, 0, middle);
    const PlannedStreamIndex final = addStream(
            plan,
            StorageClass::Destination,
            second,
            12,
            1,
            8,
            std::nullopt,
            ZL_Type_string);
    setOutputs(plan, second, { view, final });

    consume(plan, first, source);
    consume(plan, second, middle);
    setChunk(plan, 1);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    // Destination regions come first, then workspace regions in stream order.
    // source, empty, and view keep empty entries.
    std::vector<StreamRequirements> expected(plan.streams.size());
    expected.at(final)  = { .data = 0, .stringLengths = 1 };
    expected.at(middle) = { .data = 2 };
    EXPECT_EQ(requirements.streamRequirements, expected);
    ASSERT_EQ(requirements.requirements.size(), 3);
    EXPECT_EQ(requirements.requirements.at(0).size, 12);
    EXPECT_EQ(requirements.requirements.at(1).size, 8);
    EXPECT_EQ(requirements.requirements.at(2).size, 100);
}

TEST(StorageRequirementsTest, BoundsWorkspaceLifetimeByProducerAndConsumer)
{
    // This fails if workspace can be reclaimed before its consumer codec run
    // or remains live after that final use without reason.
    const DecodePlan plan                    = makeChainPlan();
    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 2);
    const StorageLifetime expected{
        .firstUse = DecodeExecutionStage::codecRun(0),
        .lastUse  = DecodeExecutionStage::codecRun(1),
    };
    EXPECT_EQ(requirements.requirements.at(1).lifetime, expected);
}

TEST(StorageRequirementsTest, ExtendsBackingLifetimeThroughAlias)
{
    // This fails if an alias does not keep its backing storage alive until the
    // alias's consumer codec run finishes reading it.
    DecodePlan plan;
    const PlannedCodecRunIndex source = addCodecRun(plan, {});
    const PlannedStreamIndex backing =
            addStream(plan, StorageClass::StreamArena, source, 100);
    setOutputs(plan, source, { backing });

    const PlannedCodecRunIndex view = addCodecRun(plan, { source });
    const PlannedStreamIndex alias =
            addStream(plan, StorageClass::StreamRef, view, 100, 1, 0, backing);
    setOutputs(plan, view, { alias });

    const PlannedCodecRunIndex consumer = addCodecRun(plan, { view });
    const PlannedStreamIndex consumed =
            addStream(plan, StorageClass::StreamArena, consumer, 100);
    setOutputs(plan, consumer, { consumed });

    consume(plan, view, backing);
    consume(plan, consumer, alias);
    setChunk(plan, 0);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 2);
    const StorageLifetime expected{
        .firstUse = DecodeExecutionStage::codecRun(source),
        .lastUse  = DecodeExecutionStage::codecRun(consumer),
    };
    EXPECT_EQ(requirements.requirements.at(0).lifetime, expected);
}

TEST(StorageRequirementsTest, KeepsBackingThroughIndependentAliasConsumers)
{
    // This fails if independent alias consumers are treated as sequential,
    // which would let an allocator reuse their shared backing while one of
    // them still reads it.
    DecodePlan plan;
    const PlannedCodecRunIndex source = addCodecRun(plan, {});
    const PlannedStreamIndex backing =
            addStream(plan, StorageClass::StreamArena, source, 100);
    setOutputs(plan, source, { backing });

    const PlannedCodecRunIndex view = addCodecRun(plan, { source });
    const PlannedStreamIndex firstAlias =
            addStream(plan, StorageClass::StreamRef, view, 100, 1, 0, backing);
    const PlannedStreamIndex secondAlias =
            addStream(plan, StorageClass::StreamRef, view, 100, 1, 0, backing);
    setOutputs(plan, view, { firstAlias, secondAlias });

    const PlannedCodecRunIndex firstConsumer  = addCodecRun(plan, { view });
    const PlannedCodecRunIndex secondConsumer = addCodecRun(plan, { view });
    consume(plan, view, backing);
    consume(plan, firstConsumer, firstAlias);
    consume(plan, secondConsumer, secondAlias);
    setChunk(plan, 0);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 1);
    const StorageLifetime expected{
        .firstUse = DecodeExecutionStage::codecRun(source),
        .lastUse  = DecodeExecutionStage::decodeEnd(),
    };
    EXPECT_EQ(requirements.requirements.at(0).lifetime, expected);
}

TEST(StorageRequirementsTest, KeepsDestinationForTheWholeDecode)
{
    // This fails if a final destination is considered reclaimable at any point
    // while decoding may still write or expose the caller's result.
    const ExecutionRequirements requirements =
            storageRequirementsOrThrow(makeChainPlan());

    const StorageLifetime expected{
        .firstUse = DecodeExecutionStage::decodeStart(),
        .lastUse  = DecodeExecutionStage::decodeEnd(),
    };
    EXPECT_EQ(requirements.requirements.at(0).lifetime, expected);
}

TEST(StorageRequirementsTest, PreservesIndependentCodecRunLifetimes)
{
    // This fails if independent branches collapse onto one ordinal, which
    // would hide from an allocator that their storage may overlap.
    DecodePlan plan;
    const PlannedCodecRunIndex first = addCodecRun(plan, {});
    setOutputs(
            plan,
            first,
            { addStream(plan, StorageClass::StreamArena, first, 100) });
    const PlannedCodecRunIndex second = addCodecRun(plan, {});
    setOutputs(
            plan,
            second,
            { addStream(plan, StorageClass::StreamArena, second, 100) });
    setChunk(plan, 0);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 2);
    EXPECT_EQ(
            requirements.requirements.at(0).lifetime.firstUse,
            DecodeExecutionStage::codecRun(first));
    EXPECT_EQ(
            requirements.requirements.at(0).lifetime.lastUse,
            DecodeExecutionStage::codecRun(first));
    EXPECT_EQ(
            requirements.requirements.at(1).lifetime.firstUse,
            DecodeExecutionStage::codecRun(second));
    EXPECT_EQ(
            requirements.requirements.at(1).lifetime.lastUse,
            DecodeExecutionStage::codecRun(second));
}

TEST(StorageRequirementsTest, DerivesDataAlignmentFromElementWidth)
{
    // This fails if fixed-width data can be placed at an incompatible address,
    // if a non-power-of-two width gains an alignment it does not require, or
    // if a wide power-of-two width is not capped at 16 bytes.
    DecodePlan plan;
    const PlannedCodecRunIndex codecRun = addCodecRun(plan, {});
    const std::vector<PlannedStreamIndex> streams{
        addStream(plan, StorageClass::StreamArena, codecRun, 400, 4),
        addStream(plan, StorageClass::StreamArena, codecRun, 300, 3),
        addStream(plan, StorageClass::StreamArena, codecRun, 400, 20),
        addStream(plan, StorageClass::StreamArena, codecRun, 640, 32),
    };
    setOutputs(plan, codecRun, streams);
    setChunk(plan, 0);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    std::vector<size_t> alignments;
    alignments.reserve(requirements.requirements.size());
    for (const StorageRequirement& requirement : requirements.requirements) {
        alignments.push_back(requirement.alignment);
    }
    const std::vector<size_t> expected{ 4, 1, 1, 16 };
    EXPECT_EQ(alignments, expected);
}

TEST(StorageRequirementsTest, AlignsWorkspaceForTheAliasesThatReadIt)
{
    // This fails if an owner keeps only its own alignment, which lets a wider
    // alias of it, such as a numeric view of serial bytes, start misaligned.
    DecodePlan plan;
    const PlannedCodecRunIndex source = addCodecRun(plan, {});
    const PlannedStreamIndex bytes =
            addStream(plan, StorageClass::StreamArena, source, 400, 1);
    setOutputs(plan, source, { bytes });

    const PlannedCodecRunIndex view = addCodecRun(plan, { source });
    const PlannedStreamIndex numbers =
            addStream(plan, StorageClass::StreamRef, view, 400, 4, 0, bytes);
    setOutputs(plan, view, { numbers });
    consume(plan, view, bytes);
    setChunk(plan, 0);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 1);
    EXPECT_EQ(requirementOf(requirements, bytes), 0);
    EXPECT_EQ(requirements.requirements.at(0).alignment, alignof(uint32_t));
}

TEST(StorageRequirementsTest, ExtendsTheOwnerThroughAnAliasChain)
{
    // This fails if a chained alias extends only its direct backing stream,
    // which would release the owner before the last alias is read.
    DecodePlan plan;
    const PlannedCodecRunIndex source = addCodecRun(plan, {});
    const PlannedStreamIndex owner =
            addStream(plan, StorageClass::StreamArena, source, 100);
    setOutputs(plan, source, { owner });

    const PlannedCodecRunIndex firstView = addCodecRun(plan, { source });
    const PlannedStreamIndex firstAlias  = addStream(
            plan, StorageClass::StreamRef, firstView, 100, 1, 0, owner);
    setOutputs(plan, firstView, { firstAlias });

    const PlannedCodecRunIndex secondView = addCodecRun(plan, { firstView });
    const PlannedStreamIndex secondAlias  = addStream(
            plan, StorageClass::StreamRef, secondView, 100, 1, 0, firstAlias);
    setOutputs(plan, secondView, { secondAlias });

    const PlannedCodecRunIndex consumer = addCodecRun(plan, { secondView });
    setOutputs(
            plan,
            consumer,
            { addStream(plan, StorageClass::StreamArena, consumer, 100) });
    consume(plan, firstView, owner);
    consume(plan, secondView, firstAlias);
    consume(plan, consumer, secondAlias);
    setChunk(plan, 0);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 2);
    EXPECT_EQ(requirementOf(requirements, owner), 0);
    const StorageLifetime expected{
        .firstUse = DecodeExecutionStage::codecRun(source),
        .lastUse  = DecodeExecutionStage::codecRun(consumer),
    };
    EXPECT_EQ(requirements.requirements.at(0).lifetime, expected);
}

TEST(StorageRequirementsTest, GivesNoWorkspaceToAnAliasOfAStoredStream)
{
    // This fails if an alias of frame-resident bytes gets workspace, or is
    // rejected, although its data already lives in the frame.
    DecodePlan plan;
    const PlannedStreamIndex stored =
            addStream(plan, StorageClass::Stored, std::nullopt, 100);
    const PlannedCodecRunIndex view = addCodecRun(plan, {});
    const PlannedStreamIndex alias =
            addStream(plan, StorageClass::StreamRef, view, 100, 1, 0, stored);
    setOutputs(plan, view, { alias });

    const PlannedCodecRunIndex consumer = addCodecRun(plan, { view });
    const PlannedStreamIndex output =
            addStream(plan, StorageClass::StreamArena, consumer, 100);
    setOutputs(plan, consumer, { output });
    consume(plan, view, stored);
    consume(plan, consumer, alias);
    setChunk(plan, 0);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 1);
    EXPECT_EQ(requirementOf(requirements, output), 0);
}

TEST(StorageRequirementsTest, PlacesStringLengthsSeparately)
{
    // This fails if a string-length table is folded into the data region and
    // therefore loses its independent size or uint32_t alignment.
    DecodePlan plan;
    const PlannedCodecRunIndex codecRun = addCodecRun(plan, {});
    const PlannedStreamIndex text       = addStream(
            plan,
            StorageClass::StreamArena,
            codecRun,
            90,
            1,
            40,
            std::nullopt,
            ZL_Type_string);
    setOutputs(plan, codecRun, { text });
    setChunk(plan, 0);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 2);
    EXPECT_EQ(requirements.requirements.at(0).region, StreamRegion::Data);
    EXPECT_EQ(
            requirements.requirements.at(1).region,
            StreamRegion::StringLengths);
    EXPECT_EQ(requirements.requirements.at(1).size, 40);
    EXPECT_EQ(requirements.requirements.at(1).alignment, alignof(uint32_t));
}

TEST(StorageRequirementsTest, PlacesLengthsForAliasedStringStream)
{
    // This fails if aliasing the data region also suppresses the independently
    // materialized string-length table.
    DecodePlan plan;
    const PlannedCodecRunIndex source = addCodecRun(plan, {});
    const PlannedStreamIndex backing =
            addStream(plan, StorageClass::StreamArena, source, 90);
    setOutputs(plan, source, { backing });

    const PlannedCodecRunIndex view = addCodecRun(plan, { source });
    const PlannedStreamIndex alias  = addStream(
            plan,
            StorageClass::StreamRef,
            view,
            90,
            1,
            40,
            backing,
            ZL_Type_string);
    setOutputs(plan, view, { alias });
    consume(plan, view, backing);
    setChunk(plan, 0);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 2);
    EXPECT_EQ(requirementOf(requirements, backing), 0);
    EXPECT_EQ(
            requirementOf(requirements, alias, StreamRegion::StringLengths), 1);
    EXPECT_EQ(
            requirements.requirements.at(1).region,
            StreamRegion::StringLengths);
}

TEST(StorageRequirementsTest, CreatesDestinationForStoredFinalOutput)
{
    // This fails if a frame-resident final output is mistaken for having no
    // destination merely because the executor must copy it after decoding.
    DecodePlan plan;
    const PlannedStreamIndex output =
            addStream(plan, StorageClass::Stored, std::nullopt, 300);
    setChunk(plan, 1);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 1);
    EXPECT_EQ(requirements.requirements.at(0).arena, ArenaClass::Destination);
    EXPECT_EQ(requirementOf(requirements, output), 0);
    EXPECT_EQ(requirements.requirements.at(0).size, 300);
}

TEST(StorageRequirementsTest, OrdersDestinationsByFinalOutputThenChunk)
{
    // This fails if destination regions follow chunk order across outputs,
    // which does not match core, where each final output is its own buffer
    // that receives each chunk's contribution in chunk order.
    DecodePlan plan;
    const PlannedStreamIndex chunk0Output1 =
            addStream(plan, StorageClass::Stored, std::nullopt, 10);
    const PlannedStreamIndex chunk0Output0 =
            addStream(plan, StorageClass::Stored, std::nullopt, 20);
    setChunk(plan, 2);
    const PlannedStreamIndex chunk1Output1 =
            addStream(plan, StorageClass::Stored, std::nullopt, 30);
    const PlannedStreamIndex chunk1Output0 =
            addStream(plan, StorageClass::Stored, std::nullopt, 40);
    setChunk(plan, 2);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    const std::vector<std::optional<size_t>> order{
        requirementOf(requirements, chunk0Output0),
        requirementOf(requirements, chunk1Output0),
        requirementOf(requirements, chunk0Output1),
        requirementOf(requirements, chunk1Output1),
    };
    EXPECT_EQ(order, (std::vector<std::optional<size_t>>{ 0, 1, 2, 3 }));
    std::vector<std::optional<size_t>> finalOutputs;
    for (const StorageRequirement& requirement : requirements.requirements) {
        finalOutputs.push_back(requirement.finalOutput);
    }
    EXPECT_EQ(finalOutputs, (std::vector<std::optional<size_t>>{ 0, 0, 1, 1 }));
}

TEST(StorageRequirementsTest, NumbersTheFinalOutputsOfEachFrame)
{
    // Each frame of a batch has its own output buffer. This fails if the
    // second frame's output joins the first frame's buffer.
    DecodePlan plan;
    const PlannedStreamIndex frame0Chunk0 =
            addStream(plan, StorageClass::Stored, std::nullopt, 10);
    setChunk(plan, 1);
    const PlannedStreamIndex frame0Chunk1 =
            addStream(plan, StorageClass::Stored, std::nullopt, 20);
    setChunk(plan, 1);
    startFrame(plan);
    const PlannedStreamIndex frame1Chunk0 =
            addStream(plan, StorageClass::Stored, std::nullopt, 30);
    setChunk(plan, 1);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    const auto finalOutputOf = [&](PlannedStreamIndex stream) {
        return requirements.requirements
                .at(*requirementOf(requirements, stream))
                .finalOutput;
    };
    EXPECT_EQ(finalOutputOf(frame0Chunk0), 0);
    EXPECT_EQ(finalOutputOf(frame0Chunk1), 0);
    EXPECT_EQ(finalOutputOf(frame1Chunk0), 1);
}

TEST(StorageRequirementsTest, TiesStringLengthsToTheirFinalOutput)
{
    // This fails if a final string output's lengths lose their output, which
    // a layout needs to place them in that output's separate lengths buffer.
    DecodePlan plan;
    const PlannedStreamIndex output = addStream(
            plan,
            StorageClass::Stored,
            std::nullopt,
            90,
            1,
            40,
            std::nullopt,
            ZL_Type_string);
    setChunk(plan, 1);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 2);
    EXPECT_EQ(
            requirementOf(requirements, output, StreamRegion::StringLengths),
            1);
    const StorageRequirement& lengths = requirements.requirements.at(1);
    EXPECT_EQ(lengths.region, StreamRegion::StringLengths);
    EXPECT_EQ(lengths.arena, ArenaClass::Destination);
    EXPECT_EQ(lengths.finalOutput, 0);
}

TEST(StorageRequirementsTest, UsesCoreAlignmentForDestinationData)
{
    // This fails if a final output asks for more alignment than core requires
    // of a caller's buffer: only numeric outputs are aligned to their width.
    DecodePlan plan;
    addStream(
            plan,
            StorageClass::Stored,
            std::nullopt,
            400,
            4,
            0,
            std::nullopt,
            ZL_Type_struct);
    addStream(
            plan,
            StorageClass::Stored,
            std::nullopt,
            400,
            4,
            0,
            std::nullopt,
            ZL_Type_numeric);
    setChunk(plan, 2);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 2);
    EXPECT_EQ(requirements.requirements.at(0).alignment, alignof(uint32_t));
    EXPECT_EQ(requirements.requirements.at(1).alignment, 1);
}

TEST(StorageRequirementsTest, KeepsOwnerLengthTableLifetimeWithoutAliases)
{
    // This fails if an alias extends its owner's string-length table, which
    // the alias never reads, along with the owner's data.
    DecodePlan plan;
    const PlannedCodecRunIndex source = addCodecRun(plan, {});
    const PlannedStreamIndex owner    = addStream(
            plan,
            StorageClass::StreamArena,
            source,
            90,
            1,
            40,
            std::nullopt,
            ZL_Type_string);
    setOutputs(plan, source, { owner });

    const PlannedCodecRunIndex view = addCodecRun(plan, { source });
    const PlannedStreamIndex alias =
            addStream(plan, StorageClass::StreamRef, view, 90, 1, 0, owner);
    setOutputs(plan, view, { alias });
    consume(plan, view, owner);

    const PlannedCodecRunIndex consumer = addCodecRun(plan, { view });
    setOutputs(
            plan,
            consumer,
            { addStream(plan, StorageClass::StreamArena, consumer, 90) });
    consume(plan, consumer, alias);
    setChunk(plan, 0);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_GE(requirements.requirements.size(), 2);
    const StorageRequirement& data    = requirements.requirements.at(0);
    const StorageRequirement& lengths = requirements.requirements.at(1);
    ASSERT_EQ(data.region, StreamRegion::Data);
    ASSERT_EQ(lengths.region, StreamRegion::StringLengths);
    EXPECT_EQ(data.lifetime.lastUse, DecodeExecutionStage::codecRun(consumer));
    EXPECT_EQ(lengths.lifetime.lastUse, DecodeExecutionStage::codecRun(view));
}

TEST(StorageRequirementsTest, WritesFinalAliasLengthsToTheDestination)
{
    // This fails if a final string alias also gets a workspace length table,
    // which would hold memory for the whole decode only to be copied into the
    // destination length table at the end.
    DecodePlan plan;
    const PlannedCodecRunIndex source = addCodecRun(plan, {});
    const PlannedStreamIndex owner =
            addStream(plan, StorageClass::StreamArena, source, 90);
    setOutputs(plan, source, { owner });

    const PlannedCodecRunIndex view = addCodecRun(plan, { source });
    const PlannedStreamIndex output = addStream(
            plan,
            StorageClass::StreamRef,
            view,
            90,
            1,
            40,
            owner,
            ZL_Type_string);
    setOutputs(plan, view, { output });
    consume(plan, view, owner);
    setChunk(plan, 1);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    for (const std::optional<size_t> index :
         { requirementOf(requirements, output),
           requirementOf(requirements, output, StreamRegion::StringLengths) }) {
        if (index.has_value()) {
            EXPECT_NE(
                    requirements.requirements.at(*index).arena,
                    ArenaClass::StreamArena)
                    << "final alias has a workspace region";
        }
    }
    ASSERT_EQ(requirements.requirements.size(), 3);
    EXPECT_EQ(
            requirements.requirements.at(1).region,
            StreamRegion::StringLengths);
    EXPECT_EQ(requirements.requirements.at(1).arena, ArenaClass::Destination);
}

TEST(StorageRequirementsTest, KeepsReferencedFinalOutputBackingUntilDecodeEnd)
{
    // This fails if terminal-copy source storage can be reused before the
    // executor copies a referenced final output into its destination.
    DecodePlan plan;
    const PlannedCodecRunIndex source = addCodecRun(plan, {});
    const PlannedStreamIndex backing =
            addStream(plan, StorageClass::StreamArena, source, 100);
    setOutputs(plan, source, { backing });

    const PlannedCodecRunIndex view = addCodecRun(plan, { source });
    const PlannedStreamIndex output =
            addStream(plan, StorageClass::StreamRef, view, 100, 1, 0, backing);
    setOutputs(plan, view, { output });
    consume(plan, view, backing);
    setChunk(plan, 1);

    const ExecutionRequirements requirements = storageRequirementsOrThrow(plan);

    ASSERT_EQ(requirements.requirements.size(), 2);
    EXPECT_EQ(requirements.requirements.at(0).arena, ArenaClass::Destination);
    EXPECT_EQ(requirementOf(requirements, backing), 1);
    const StorageLifetime expected{
        .firstUse = DecodeExecutionStage::codecRun(source),
        .lastUse  = DecodeExecutionStage::decodeEnd(),
    };
    EXPECT_EQ(requirements.requirements.at(1).lifetime, expected);
}

} // namespace
} // namespace openzl::gpu
