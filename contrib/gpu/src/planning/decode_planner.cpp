// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "contrib/gpu/src/planning/decode_planner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <vector>

#include "contrib/gpu/src/planning/codec_decode_registry.hpp"
#include "openzl/common/wire_format.h"
#include "openzl/cpp/poly/Span.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/dict/dict_constants.h"
#include "openzl/shared/overflow.h"
#include "openzl/zl_data.h"
#include "openzl/zl_decompress.h"
#include "openzl/zl_errors.h"

namespace openzl::gpu {
namespace {

ZL_RESULT_DECLARE_TYPE(IndexRange);
ZL_RESULT_DECLARE_TYPE(ByteRange);

/**
 * Adds one prepared chunk to a batch-wide decode plan.
 *
 * The planner turns frame and chunk metadata into a graph that a GPU executor
 * can use without reading stream payloads or allocating device buffers. It
 * validates the frame's stream graph, asks each codec planner for its output
 * shape and storage size, and records the order and storage relationships
 * needed to run the decoders later.
 *
 * Terminology used here:
 * - A node is a decoder call described by the frame.
 * - A codec run is the plan's record of one node's decoder call. It identifies
 *   the codec, its inputs and outputs, and the codec runs that must finish
 *   first.
 * - A stream is data stored in the frame or produced by a node.
 * - A slot is a stream's position within one chunk. Slot numbering starts at
 *   zero for each chunk, so a slot is not a batch-wide index. Every slot has
 *   one entry in @c DecodePlan::streams.
 * - A producer is the codec run that writes a stream. Stored streams have no
 *   producing codec run.
 * - A consumer is the one codec run that reads a stream. Final outputs have no
 *   consumer.
 * - A dependency is a codec run that must finish because it produced one of
 *   another codec run's inputs.
 *
 * Streams keep two different kinds of size information. @c StreamShape
 * describes the logical data: its type, element count, and element width.
 * @c StreamStorageSize describes the required byte storage: the data bytes and,
 * for strings, the separate string-length table.
 *
 *
 * The plan uses flat arrays. A chunk's @c streams range selects its entries in
 * @c DecodePlan::streams. A codec run's @c inputs and @c outputs ranges select
 * stream indexes in @c DecodePlan::streamIndices. Its @c dependencies range
 * selects producer codec run indexes in @c DecodePlan::codecRunIndices.
 *
 * A chunk's final outputs are its last slots in reverse order: output zero is
 * the last slot, output one is the slot before it, and so on. An arena-backed
 * final output becomes @c StorageClass::Destination so its decoder writes
 * directly to the caller's output. A @c Stored or @c StreamRef final output
 * keeps its storage class and tells the executor which bytes it must copy.
 *
 * This planner describes the work. It does not run decoders, allocate their
 * buffers, or copy final outputs. Stored bytes remain owned by the prepared
 * decode context, and codec headers remain owned by the staged host buffer.
 */
class ChunkPlanner {
   public:
    /**
     * Creates a planner whose chunk, context, and destination plan must outlive
     * this object.
     */
    ChunkPlanner(
            size_t chunkIndex,
            const PreparedGpuChunkView& chunk,
            DecodePlan& plan)
            : chunkIndex_(chunkIndex),
              chunk_(chunk),
              dctx_(*chunk.dctx),
              header_(DCtx_getFrameHeader(&dctx_)),
              plan_(plan),
              numStreams_(ZL_DCtx_getNumStreams(&dctx_))
    {
    }

    /** Plans every node in a chunk and records the chunk's final outputs. */
    ZL_Report planChunk()
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(&dctx_);

        if (header_ == nullptr) {
            ZL_ERR(logicError);
        }
        const DFH_Struct& header = *header_;

        // Step 1: Validate the prepared chunk metadata and output range.
        ZL_TRY_LET_CONST(size_t, numOutputs, validateHeader(header));
        numOutputs_ = numOutputs;

        // Step 2: Reserve one stream record for every slot.
        ZL_ERR_IF_ERR(reserveChunkSlots());

        // Step 3: Plan every node in chunk execution order.
        for (size_t nodeIndex = 0; nodeIndex < VECTOR_SIZE(header.nodes);
             ++nodeIndex) {
            ZL_ERR_IF_ERR(
                    planNodeInOrder(header, static_cast<ZL_IDType>(nodeIndex)));
        }

        // Step 4: Record stored streams not seen as node inputs.
        for (size_t streamSlot = 0; streamSlot < numStreams_; ++streamSlot) {
            ZL_ERR_IF_ERR(
                    recordStreamIfNeeded(static_cast<ZL_IDType>(streamSlot)));
        }

        // Step 5: Mark final outputs as destinations or copy sources.
        ZL_ERR_IF_ERR(classifyFinalOutputs(numOutputs));

        plan_.chunks.push_back(
                {
                        .streams    = { .begin = chunkBase_,
                                        .count = numStreams_ },
                        .numOutputs = numOutputs,
                });
        return ZL_returnSuccess();
    }

   private:
    /**
     * Reserves this chunk's slot range at the end of @c plan_.streams.
     *
     * Each record starts as @c Unreached and is filled in place. This keeps a
     * stream at the index for its slot regardless of planning order.
     */
    ZL_Report reserveChunkSlots()
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(&dctx_);

        size_t end;
        // Core limits the streams of a chunk far below SIZE_MAX.
        ZL_ERR_IF(
                ZL_overflowAddST(plan_.streams.size(), numStreams_, &end),
                logicError);
        chunkBase_ = plan_.streams.size();
        plan_.streams.resize(end);
        return ZL_returnSuccess();
    }

    /// Dense index of chunk-local slot @p streamSlot, which must be in range.
    PlannedStreamIndex streamIndexOf(ZL_IDType streamSlot) const
    {
        return chunkBase_ + streamSlot;
    }

    /** Writes one planned stream into its chunk-local slot. */
    ZL_Report writeStream(ZL_IDType streamSlot, const PlannedStream& stream)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(&dctx_);

        // Every caller checks the slot against the chunk first.
        ZL_ERR_IF_GE(streamSlot, numStreams_, logicError);
        plan_.streams.at(streamIndexOf(streamSlot)) = stream;
        return ZL_returnSuccess();
    }

    /**
     * Validates the prepared chunk counts and final-output range.
     *
     * Reads node and output metadata from @p header and the prepared stream
     * count from @c numStreams_.
     *
     * @returns The validated output count.
     */
    ZL_Report validateHeader(const DFH_Struct& header) const
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(&dctx_);

        ZL_ERR_IF_GT(
                numStreams_,
                static_cast<size_t>(std::numeric_limits<ZL_IDType>::max()) + 1,
                temporaryLibraryLimitation);
        ZL_ERR_IF_GT(
                VECTOR_SIZE(header.nodes),
                static_cast<size_t>(std::numeric_limits<ZL_IDType>::max()) + 1,
                temporaryLibraryLimitation);
        ZL_TRY_LET_CONST(
                size_t,
                outputCount,
                ZL_FrameInfo_getNumOutputs(header.frameinfo));
        ZL_ERR_IF_GT(outputCount, numStreams_, corruption);
        return ZL_returnValue(outputCount);
    }

    /**
     * Classifies final outputs as direct destinations or copy sources.
     *
     * The frame's outputs are the last @p numOutputs slots, in reverse. A
     * @c StreamArena output can be written directly to the caller's buffer. A
     * @c Stored or @c StreamRef output keeps its class so the executor knows to
     * copy it after decoding.
     */
    ZL_Report classifyFinalOutputs(size_t numOutputs)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(&dctx_);

        for (size_t outputIndex = 0; outputIndex < numOutputs; ++outputIndex) {
            PlannedStream& stream = plan_.streams.at(streamIndexOf(
                    static_cast<ZL_IDType>(numStreams_ - 1 - outputIndex)));
            if (stream.storageClass == StorageClass::StreamArena) {
                stream.storageClass = StorageClass::Destination;
                continue;
            }
            // planChunk records every stream before this check.
            ZL_ERR_IF(
                    stream.storageClass != StorageClass::Stored
                            && stream.storageClass != StorageClass::StreamRef,
                    logicError);
        }
        return ZL_returnSuccess();
    }

    /**
     * Records a chunk-local stream if its slot is not already populated.
     *
     * Records a stored stream. A generated stream must already have been
     * recorded while planning its node.
     */
    ZL_Report recordStreamIfNeeded(ZL_IDType streamSlot)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(&dctx_);
        // Every caller checks the slot against the chunk first.
        ZL_ERR_IF_GE(streamSlot, numStreams_, logicError);
        // If the stream is already recorded, there is nothing to do.
        if (plan_.streams.at(streamIndexOf(streamSlot)).storageClass
            != StorageClass::Unreached) {
            return ZL_returnSuccess();
        }

        const ZL_IDType producer =
                DCTX_getStreamProducerNodeIdx(&dctx_, streamSlot);
        // An unrecorded generated stream means its producer was not planned.
        ZL_ERR_IF_NE(producer, ZL_PRODUCER_STORE, corruption);
        ZL_ERR_IF_ERR(recordStoredStream(streamSlot));
        return ZL_returnSuccess();
    }

    /**
     * Records the shape and storage requirements of a stored input stream.
     *
     * Reads the stream's @c ZL_Data from @c dctx_ and writes a stored
     * @c PlannedStream into slot @p streamSlot. This handles both node inputs
     * and stored streams found after all nodes are planned.
     */
    ZL_Report recordStoredStream(ZL_IDType streamSlot)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(&dctx_);

        const ZL_Data* const data = ZL_DCtx_getConstStream(&dctx_, streamSlot);
        ZL_ERR_IF_NULL(data, corruption);
        ZL_TRY_LET_CONST(size_t, storedOffset, storedOffsetOf(*data));
        size_t stringLengthsBytes = 0;
        if (ZL_Data_type(data) == ZL_Type_string) {
            ZL_ERR_IF(
                    ZL_overflowMulST(
                            ZL_Data_numElts(data),
                            sizeof(uint32_t),
                            &stringLengthsBytes),
                    integerOverflow);
        }
        return writeStream(
                streamSlot,
                PlannedStream{
                    .shape = {
                            .type     = ZL_Data_type(data),
                            .numElts  = ZL_Data_numElts(data),
                            .eltWidth = ZL_Data_eltWidth(data),
                    },
                    .storageSize = {
                            .dataBytes          = ZL_Data_contentSize(data),
                            .stringLengthsBytes = stringLengthsBytes,
                    },
                    .storageClass = StorageClass::Stored,
                    .storedOffset = storedOffset,
                });
    }

    /**
     * The offset of @p data's bytes from the start of the chunk. Core points
     * every stored stream into the chunk that the context was prepared from,
     * so an address before the chunk means the context is broken.
     */
    ZL_Report storedOffsetOf(const ZL_Data& data) const
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(&dctx_);
        if (ZL_Data_contentSize(&data) == 0) {
            return ZL_returnValue(0);
        }
        const auto start = reinterpret_cast<uintptr_t>(chunk_.chunkStart);
        const auto bytes = reinterpret_cast<uintptr_t>(ZL_Data_rPtr(&data));
        ZL_ERR_IF_LT(bytes, start, logicError);
        return ZL_returnValue(static_cast<size_t>(bytes - start));
    }

    /**
     * Plans one codec node after all earlier nodes in chunk execution order.
     *
     * Records the node's input and output streams, then adds one codec run to
     * @c plan_.
     */
    ZL_Report planNodeInOrder(const DFH_Struct& header, ZL_IDType nodeIndex)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(&dctx_);

        // Step 1: Check the node index, which planChunk takes from the node
        // vector.
        ZL_ERR_IF_GE(nodeIndex, VECTOR_SIZE(header.nodes), logicError);

        // Step 2: Find the codec planner for the node's transform.
        const DFH_NodeInfo* const nodes = VECTOR_DATA(header.nodes);
        if (nodes == nullptr) {
            ZL_ERR(logicError);
        }
        const DFH_NodeInfo& node = *(nodes + nodeIndex);
        if (node.dictIdx != ZL_DICT_INDEX_NONE) {
            ZL_ERR(temporaryLibraryLimitation,
                   "GPU decoding does not support dictionaries yet");
        }
        const DecodeCodecPlanner* const codecPlanner =
                findDecodeCodecPlanner(node.trpid, header.formatVersion);
        if (codecPlanner == nullptr) {
            ZL_ERR(temporaryLibraryLimitation);
        }

        // Step 3: Validate the range of streams entering the node.
        ZL_TRY_LET_CONST(size_t, inputEnd, validateNodeInputRange(node));
        // This node's codec run will be appended at this index.
        const auto codecRunIndex =
                static_cast<PlannedCodecRunIndex>(plan_.codecRuns.size());

        // Step 4: Collect inputs in decoder argument order.
        ZL_TRY_LET_CONST(
                IndexRange,
                inputs,
                collectInputProperties(node, codecRunIndex, inputEnd));

        // Step 5: Find and validate the node's output slots.
        ZL_ERR_IF_ERR(resolveOutputSlots(node, nodeIndex, inputEnd));

        // Step 6: Find the node's codec header in the staged headers.
        ZL_TRY_LET_CONST(ByteRange, codecHeader, resolveCodecHeader(node));

        // Step 7: Ask the codec planner for each output's properties.
        ZL_ERR_IF_ERR(planCodecOutputs(
                node,
                header.formatVersion,
                *codecPlanner->planOutputs,
                codecHeader));

        // Step 8: Validate and record the output streams.
        ZL_TRY_LET_CONST(
                IndexRange, outputs, writeOutputStreams(codecRunIndex, inputs));

        // Step 9: Record the codec runs that produced the inputs, then record
        // this codec run.
        ZL_ERR_IF_ERR(recordDependenciesAndCodecRun(
                nodeIndex, node.trpid, codecHeader, inputs, outputs));
        return ZL_returnSuccess();
    }

    /**
     * Validates the node's contiguous input-stream range.
     *
     * @returns The exclusive end slot.
     */
    ZL_Report validateNodeInputRange(const DFH_NodeInfo& node) const
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(&dctx_);

        const size_t inputBase = node.inputStreamBaseIdx;
        const size_t numInputs = node.numInputStreams;
        ZL_ERR_IF_GT(inputBase, numStreams_, corruption);
        ZL_ERR_IF_GT(numInputs, numStreams_ - inputBase, corruption);
        // Core rejects a graph in which a codec run reads a final output, with
        // graph_invalid. The GPU decoder calls the frame corrupt, because
        // graph_invalid also means a transform that core cannot find.
        ZL_ERR_IF_GT(
                inputBase + numInputs,
                numStreams_ - numOutputs_,
                corruption,
                "Graph inconsistency: Output stream depends on another output "
                "stream");
        return ZL_returnValue(inputBase + numInputs);
    }

    /// The planning bytes of the stream in @p streamSlot, if any.
    StreamPlanningBytes planningBytesOf(ZL_IDType streamSlot) const
    {
        if (streamSlot >= chunk_.streamPlanningBytes_h.size()) {
            return {};
        }
        return chunk_.streamPlanningBytes_h[streamSlot];
    }

    /**
     * Collects the node's stream inputs in decoder argument order.
     *
     * Records stored inputs when needed, marks @p consumingCodecRun as their
     * consumer, appends their indexes to @c plan_.streamIndices, and rebuilds
     * @c planningInputs_.
     *
     * @returns The new range in @c plan_.streamIndices.
     */
    ZL_RESULT_OF(IndexRange)
    collectInputProperties(
            const DFH_NodeInfo& node,
            PlannedCodecRunIndex consumingCodecRun,
            size_t inputEnd)
    {
        ZL_RESULT_DECLARE_SCOPE(IndexRange, &dctx_);

        const size_t numInputs = node.numInputStreams;
        planningInputs_.clear();
        planningInputs_.reserve(numInputs);
        IndexRange inputs{};
        inputs.begin = plan_.streamIndices.size();
        inputs.count = numInputs;
        for (size_t inputIndex = 0; inputIndex < numInputs; ++inputIndex) {
            // Slots run backward, while decoder arguments run forward.
            const auto streamSlot =
                    static_cast<ZL_IDType>(inputEnd - 1 - inputIndex);
            // Record a stored input if no earlier node recorded this slot.
            ZL_ERR_IF_ERR(recordStreamIfNeeded(streamSlot));
            const PlannedStreamIndex index = streamIndexOf(streamSlot);
            PlannedStream& planned         = plan_.streams.at(index);
            // Each stream can enter only one node.
            ZL_ERR_IF(planned.consumerCodecRun.has_value(), corruption);
            planned.consumerCodecRun = consumingCodecRun;
            plan_.streamIndices.push_back(index);
            const StreamPlanningBytes planningBytes =
                    planningBytesOf(streamSlot);
            planningInputs_.push_back(
                    {
                            .shape            = planned.shape,
                            .availableStorage = planned.storageSize,
                            .planningPrefix_h = planningBytes.prefix_h,
                            .planningSuffix_h = planningBytes.suffix_h,
                    });
        }
        return ZL_WRAP_VALUE(inputs);
    }

    /**
     * Finds and validates the node's output slots.
     *
     * Rebuilds @c outputSlots_ without writing the stream records.
     */
    ZL_Report resolveOutputSlots(
            const DFH_NodeInfo& node,
            ZL_IDType nodeIndex,
            size_t inputEnd)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(&dctx_);

        outputSlots_.clear();
        outputSlots_.reserve(node.nbRegens);
        if (node.nbRegens == 0) {
            return ZL_returnSuccess();
        }
        // Each distance is an output slot offset from inputEnd.
        // Core's parser stores a distance for each regenerated stream.
        const uint32_t* const regenDistances = node.regenDistances;
        if (regenDistances == nullptr) {
            ZL_ERR(logicError);
        }
        for (const uint32_t regenDistance :
             poly::span<const uint32_t>{ regenDistances, node.nbRegens }) {
            size_t streamSlot;
            ZL_ERR_IF(
                    ZL_overflowAddST(inputEnd, regenDistance, &streamSlot),
                    integerOverflow);
            ZL_ERR_IF_GE(streamSlot, numStreams_, corruption);
            const auto slot = static_cast<ZL_IDType>(streamSlot);
            ZL_ERR_IF_NE(
                    DCTX_getStreamProducerNodeIdx(&dctx_, slot),
                    nodeIndex,
                    corruption);
            ZL_ERR_IF(
                    std::find(outputSlots_.begin(), outputSlots_.end(), slot)
                            != outputSlots_.end(),
                    corruption);
            ZL_ERR_IF(
                    plan_.streams.at(streamIndexOf(slot)).storageClass
                            != StorageClass::Unreached,
                    corruption);
            outputSlots_.push_back(slot);
        }
        return ZL_returnSuccess();
    }

    /**
     * Finds the codec header for a node.
     *
     * Checks that the header fits in the staged headers and returns its offset
     * and size.
     */
    ZL_RESULT_OF(ByteRange) resolveCodecHeader(const DFH_NodeInfo& node) const
    {
        ZL_RESULT_DECLARE_SCOPE(ByteRange, &dctx_);

        size_t headerEnd;
        ZL_ERR_IF(
                ZL_overflowAddST(node.trhStart, node.trhSize, &headerEnd),
                integerOverflow);
        ZL_ERR_IF_GT(headerEnd, chunk_.transformHeaders_h.size(), corruption);
        const ByteRange codecHeader{
            .offset = node.trhStart,
            .size   = node.trhSize,
        };
        return ZL_WRAP_VALUE(codecHeader);
    }

    /**
     * Calls the codec planner for the node's outputs.
     *
     * Rebuilds @c outputPlans_ from @c planningInputs_ and the selected codec
     * header.
     */
    ZL_Report planCodecOutputs(
            const DFH_NodeInfo& node,
            uint32_t frameFormatVersion,
            CodecDecodePlanningFn& planOutputs,
            ByteRange codecHeader)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(&dctx_);

        outputPlans_.assign(node.nbRegens, CodecDecodeOutputPlan{});
        const CodecDecodePlanningContext context{
            .transform          = node.trpid,
            .frameFormatVersion = frameFormatVersion,
            .codecHeader_h      = chunk_.transformHeaders_h.subspan(
                    codecHeader.offset, codecHeader.size),
        };
        ZL_ERR_IF_ERR(planOutputs(
                context,
                planningInputs_,
                outputPlans_,
                ZL_GET_OPERATION_CONTEXT(&dctx_)));
        return ZL_returnSuccess();
    }

    /**
     * Validates and records the node's output streams.
     *
     * Sets @p codecRunIndex as each output's producer and appends the output
     * indexes to @c plan_.streamIndices.
     *
     * @returns The new range in @c plan_.streamIndices.
     */
    ZL_RESULT_OF(IndexRange)
    writeOutputStreams(PlannedCodecRunIndex codecRunIndex, IndexRange inputs)
    {
        ZL_RESULT_DECLARE_SCOPE(IndexRange, &dctx_);

        IndexRange outputs{};
        outputs.begin = plan_.streamIndices.size();
        outputs.count = outputSlots_.size();
        for (size_t outputIndex = 0; outputIndex < outputSlots_.size();
             ++outputIndex) {
            const ZL_IDType slot                = outputSlots_[outputIndex];
            const CodecDecodeOutputPlan& output = outputPlans_.at(outputIndex);

            std::optional<PlannedStreamIndex> aliasStream;
            size_t aliasOffset = 0;

            // Check that an alias fits in its input, then record the backing
            // stream and byte offset. Only a codec planner sets an alias,
            // after it checks its inputs, so a failure here is a bug.
            if (output.alias.has_value()) {
                const StreamInputAlias local = *output.alias;
                ZL_ERR_IF_GE(local.inputIndex, inputs.count, logicError);
                const size_t inputCapacity =
                        planningInputs_.at(local.inputIndex)
                                .availableStorage.dataBytes;
                ZL_ERR_IF_GT(local.offsetBytes, inputCapacity, logicError);
                size_t aliasEnd;
                ZL_ERR_IF(
                        ZL_overflowAddST(
                                local.offsetBytes,
                                output.storageSize.dataBytes,
                                &aliasEnd),
                        logicError);
                ZL_ERR_IF_GT(aliasEnd, inputCapacity, logicError);
                aliasStream =
                        plan_.streamIndices.at(inputs.begin + local.inputIndex);
                aliasOffset = local.offsetBytes;
            }

            ZL_ERR_IF_ERR(writeStream(
                    slot,
                    PlannedStream{
                            .shape            = output.shape,
                            .storageSize      = output.storageSize,
                            .storageClass     = aliasStream.has_value()
                                        ? StorageClass::StreamRef
                                        : StorageClass::StreamArena,
                            .producerCodecRun = codecRunIndex,
                            .aliasStream      = aliasStream,
                            .aliasOffset      = aliasOffset,
                    }));
            plan_.streamIndices.push_back(streamIndexOf(slot));
        }
        return ZL_WRAP_VALUE(outputs);
    }

    /**
     * Records the codec run after its input and output streams are written.
     *
     * Stored inputs have no producing codec run. When two inputs come from the
     * same codec run, the dependency list includes that codec run once.
     */
    ZL_Report recordDependenciesAndCodecRun(
            ZL_IDType nodeIndex,
            PublicTransformInfo transform,
            ByteRange codecHeader,
            IndexRange inputs,
            IndexRange outputs)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(&dctx_);

        // New dependencies start here in codecRunIndices.
        const size_t dependencyBegin = plan_.codecRunIndices.size();
        for (size_t offset = 0; offset < inputs.count; ++offset) {
            const PlannedStreamIndex input =
                    plan_.streamIndices.at(inputs.begin + offset);
            const std::optional<PlannedCodecRunIndex> producerCodecRun =
                    plan_.streams.at(input).producerCodecRun;
            // Add each codec run that produced an input once.
            if (producerCodecRun.has_value()
                && std::find(
                           plan_.codecRunIndices.begin() + dependencyBegin,
                           plan_.codecRunIndices.end(),
                           *producerCodecRun)
                        == plan_.codecRunIndices.end()) {
                plan_.codecRunIndices.push_back(*producerCodecRun);
            }
        }

        // Store this codec run's input, output, and dependency ranges.
        plan_.codecRuns.push_back(
                {
                        .chunkNode    = { .chunkIndex = chunkIndex_,
                                          .nodeIndex  = nodeIndex },
                        .transform    = transform,
                        .codecHeader  = codecHeader,
                        .inputs       = inputs,
                        .outputs      = outputs,
                        .dependencies = { .begin = dependencyBegin,
                                          .count = plan_.codecRunIndices.size()
                                                  - dependencyBegin },
                });
        return ZL_returnSuccess();
    }

    size_t chunkIndex_;
    const PreparedGpuChunkView& chunk_;
    ZL_DCtx& dctx_;
    const DFH_Struct* header_;
    DecodePlan& plan_;
    /// Number of wire slots this chunk declares.
    size_t numStreams_;
    size_t numOutputs_ = 0;
    /// Index in @c plan_.streams of this chunk's slot zero.
    size_t chunkBase_ = 0;
    // Reuse this scratch space for every node in the chunk.
    std::vector<StreamPlanningInput> planningInputs_;
    std::vector<ZL_IDType> outputSlots_;
    std::vector<CodecDecodeOutputPlan> outputPlans_;
};

/**
 * Checks that the frames of @p chunks come in increasing frame index, so the
 * chunks of each frame are adjacent.
 */
ZL_Report checkFrameOrder(poly::span<const PreparedGpuChunkView> chunks)
{
    ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
    for (size_t c = 1; c < chunks.size(); ++c) {
        ZL_ERR_IF_LT(
                chunks[c].frameIndex,
                chunks[c - 1].frameIndex,
                parameter_invalid,
                "planDecode: frames must come in increasing frame index");
    }
    return ZL_returnSuccess();
}

/// Groups the planned chunks of @p plan into frames by their frame index.
void planFrames(DecodePlan& plan, poly::span<const PreparedGpuChunkView> chunks)
{
    for (size_t c = 0; c < chunks.size(); ++c) {
        if (!plan.frames.empty()
            && plan.frames.back().frameIndex == chunks[c].frameIndex) {
            ++plan.frames.back().chunks.count;
            continue;
        }
        const size_t firstFinalOutput = plan.numFinalOutputs();
        plan.frames.push_back(
                { .chunks           = { .begin = c, .count = 1 },
                  .firstFinalOutput = firstFinalOutput,
                  .frameIndex       = chunks[c].frameIndex });
    }
}

/**
 * Checks one planned chunk's final outputs against its frame header, as core
 * does when it appends that chunk's output.
 *
 * Every chunk of the frame must have the same number of final outputs. Each
 * chunk's contribution must have the frame's output type and the same element
 * width as the first chunk's, a numeric output must have a width that core
 * accepts, and the contributions must not overflow @c size_t.
 */
struct FrameOutputValidator {
    size_t first      = 0;
    size_t numOutputs = 0;
    std::vector<size_t> expectedTypes;
    std::vector<size_t> declaredSizes;
    std::vector<size_t> eltWidths;
    std::vector<size_t> totalSizes;

    ZL_Report initFromFirstChunk(
            const DecodePlan& plan,
            size_t firstChunk,
            const ZL_FrameInfo* frameInfo)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        first      = firstChunk;
        numOutputs = plan.numFinalOutputsOf(firstChunk);
        expectedTypes.resize(numOutputs);
        declaredSizes.resize(numOutputs);
        eltWidths.resize(numOutputs);
        totalSizes.assign(numOutputs, 0);
        for (size_t o = 0; o < numOutputs; ++o) {
            const int outputId = static_cast<int>(o);
            ZL_TRY_LET_CONST(
                    size_t,
                    expectedType,
                    ZL_FrameInfo_getOutputType(frameInfo, outputId));
            ZL_TRY_LET_CONST(
                    size_t,
                    declaredSize,
                    ZL_FrameInfo_getDecompressedSize(frameInfo, outputId));
            expectedTypes[o] = expectedType;
            declaredSizes[o] = declaredSize;
            eltWidths[o] = plan.streams.at(plan.finalOutputOf(firstChunk, o))
                                   .shape.eltWidth;
        }
        return ZL_returnSuccess();
    }

    ZL_Report checkChunk(const DecodePlan& plan, size_t chunkIndex)
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        ZL_ERR_IF_NE(
                plan.chunks.at(chunkIndex).numOutputs,
                numOutputs,
                corruption,
                "Chunks disagree on the number of final outputs");
        for (size_t o = 0; o < numOutputs; ++o) {
            const PlannedStream& output =
                    plan.streams.at(plan.finalOutputOf(chunkIndex, o));
            ZL_ERR_IF_NE(
                    output.shape.type,
                    expectedTypes[o],
                    corruption,
                    "Final stream type mismatch");
            // Core checks the type of a final stream before its width, and
            // accepts only these widths for numeric streams.
            ZL_ERR_IF(
                    chunkIndex == first && expectedTypes[o] == ZL_Type_numeric
                            && eltWidths[o] != 1 && eltWidths[o] != 2
                            && eltWidths[o] != 4 && eltWidths[o] != 8,
                    streamParameter_invalid,
                    "Numeric must be width 1, 2, 4, or 8");
            ZL_ERR_IF_NE(
                    output.shape.eltWidth,
                    eltWidths[o],
                    corruption,
                    "Final stream element width mismatch");
            ZL_ERR_IF(
                    ZL_overflowAddST(
                            totalSizes[o],
                            output.storageSize.dataBytes,
                            &totalSizes[o]),
                    integerOverflow);
        }
        return ZL_returnSuccess();
    }

    ZL_Report checkFinalSizes() const
    {
        ZL_RESULT_DECLARE_SCOPE_REPORT(nullptr);
        for (size_t o = 0; o < numOutputs; ++o) {
            ZL_ERR_IF_NE(
                    totalSizes[o],
                    declaredSizes[o],
                    corruption,
                    "Regenerated size for an output is incorrect");
        }
        return ZL_returnSuccess();
    }
};

} // namespace

Result<DecodePlan> planDecode(
        poly::span<const PreparedGpuChunkView> chunks,
        size_t* failedChunk)
{
    if (failedChunk != nullptr) {
        *failedChunk = chunks.size();
    }
    ZL_DCtx* const dctx = chunks.empty() ? nullptr : chunks.front().dctx;
    ZL_RESULT_DECLARE_SCOPE_REPORT(dctx);
    ZL_ERR_IF(
            chunks.empty(), parameter_invalid, "planDecode: no chunks to plan");
    for (const PreparedGpuChunkView& chunk : chunks) {
        ZL_ERR_IF_NULL(chunk.dctx, parameter_invalid);
        ZL_ERR_IF_NULL(chunk.chunkStart, parameter_invalid);
    }
    // The frame checks run without a context, and their reports are returned
    // unchanged. Forwarding them would move their messages into the context,
    // which Result<T> drops.
    const ZL_Report frameOrder = checkFrameOrder(chunks);
    if (ZL_isError(frameOrder)) {
        return frameOrder;
    }
    try {
        DecodePlan result;
        result.chunks.reserve(chunks.size());

        // Plan and validate each frame in chunk order, matching core's
        // per-chunk decode-then-append sequence so failedChunk names the first
        // chunk where core would fail.
        for (size_t first = 0; first < chunks.size();) {
            size_t end = first + 1;
            while (end < chunks.size()
                   && chunks[end].frameIndex == chunks[first].frameIndex) {
                ++end;
            }
            const DFH_Struct* const header =
                    DCtx_getFrameHeader(chunks[first].dctx);
            if (header == nullptr) {
                ZL_ERR(logicError);
            }
            FrameOutputValidator validator;
            for (size_t chunkIndex = first; chunkIndex < end; ++chunkIndex) {
                ChunkPlanner planner{ chunkIndex, chunks[chunkIndex], result };
                const ZL_Report chunkPlan = planner.planChunk();
                if (ZL_isError(chunkPlan)) {
                    if (failedChunk != nullptr) {
                        *failedChunk = chunkIndex;
                    }
                    return chunkPlan;
                }
                if (chunkIndex == first) {
                    const ZL_Report initRes = validator.initFromFirstChunk(
                            result, first, header->frameinfo);
                    if (ZL_isError(initRes)) {
                        return initRes;
                    }
                }
                const ZL_Report chunkOut =
                        validator.checkChunk(result, chunkIndex);
                if (ZL_isError(chunkOut)) {
                    if (failedChunk != nullptr) {
                        *failedChunk = chunkIndex;
                    }
                    return chunkOut;
                }
            }
            const ZL_Report finalSizes = validator.checkFinalSizes();
            if (ZL_isError(finalSizes)) {
                if (failedChunk != nullptr) {
                    *failedChunk = end - 1;
                }
                return finalSizes;
            }
            first = end;
        }
        planFrames(result, chunks);
        return result;
    } catch (const std::bad_alloc&) {
        if (failedChunk != nullptr) {
            *failedChunk = chunks.size();
        }
        ZL_ERR(allocation);
    }
}

std::vector<StoredPlanningBytes> findStoredPlanningBytes(
        const ZL_DCtx& dctx,
        const void* chunkStart)
{
    std::vector<StoredPlanningBytes> found;
    const DFH_Struct* const header = DCtx_getFrameHeader(&dctx);
    if (header == nullptr) {
        return found;
    }
    const DFH_NodeInfo* const nodes = VECTOR_DATA(header->nodes);
    if (nodes == nullptr) {
        return found;
    }
    const size_t numStreams = ZL_DCtx_getNumStreams(&dctx);
    for (size_t n = 0; n < VECTOR_SIZE(header->nodes); ++n) {
        const DFH_NodeInfo& node = *(nodes + n);
        const DecodeCodecPlanner* const planner =
                findDecodeCodecPlanner(node.trpid, header->formatVersion);
        if (planner == nullptr
            || (planner->planningPrefixBytes == 0
                && planner->planningSuffixBytes == 0)) {
            continue;
        }
        const size_t begin = node.inputStreamBaseIdx;
        const size_t end   = begin + node.numInputStreams;
        for (size_t slot = begin; slot < end && slot < numStreams; ++slot) {
            const auto id = static_cast<ZL_IDType>(slot);
            if (DCTX_getStreamProducerNodeIdx(&dctx, id) != ZL_PRODUCER_STORE) {
                continue;
            }
            const ZL_Data* const data = ZL_DCtx_getConstStream(&dctx, id);
            if (data == nullptr) {
                continue;
            }
            const size_t size = ZL_Data_contentSize(data);
            const auto start  = reinterpret_cast<uintptr_t>(chunkStart);
            const auto bytes  = reinterpret_cast<uintptr_t>(ZL_Data_rPtr(data));
            if (size == 0 || bytes < start) {
                continue;
            }
            const size_t offset = bytes - start;
            const size_t prefix = std::min(planner->planningPrefixBytes, size);
            const size_t suffix = std::min(planner->planningSuffixBytes, size);
            found.push_back(
                    {
                            .slot   = id,
                            .prefix = { .offset = offset, .size = prefix },
                            .suffix = { .offset = offset + size - suffix,
                                        .size   = suffix },
                    });
        }
    }
    return found;
}

} // namespace openzl::gpu
