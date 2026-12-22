// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "contrib/gpu/src/codecs/bitpack/tests/bitpack_test_frames.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

#include "openzl/compress/private_nodes.h"
#include "openzl/cpp/FrameInfo.hpp"
#include "openzl/cpp/Input.hpp"
#include "openzl/decompress/dctx2.h"
#include "openzl/zl_data.h"

namespace openzl::gpu::test {
namespace {

void require(bool success, const char* message)
{
    if (!success) {
        throw std::runtime_error(message);
    }
}

template <typename T>
std::vector<T> makeValues(size_t count, unsigned bits, uint64_t seed)
{
    std::vector<T> values(count, 0);
    if (bits != 0) {
        const uint64_t mask = UINT64_MAX >> (64 - bits);
        std::mt19937_64 rng(seed);
        for (auto& value : values) {
            value = static_cast<T>(rng() & mask);
        }
        // EI_bitpack_typed chooses the width from the maximum input value.
        values.back() = static_cast<T>(mask);
    }
    return values;
}

} // namespace

BitpackFixtureEncoder::BitpackFixtureEncoder()
{
    compressor_.selectStartingGraph(ZL_GRAPH_BITPACK_SERIAL);
    cctx_.refCompressor(compressor_);
    cctx_.setParameter(CParam::StickyParameters, 1);
    // Keep the bitpack transform even for small or expanding inputs.
    cctx_.setParameter(CParam::StoreOnExpansion, ZL_TernaryParam_disable);
    cctx_.setParameter(CParam::MinStreamSize, -1);
}

BitpackCpuFixture BitpackFixtureEncoder::encode(
        bool serial,
        size_t width,
        size_t count,
        unsigned maxBits,
        uint64_t seed,
        int formatVersion)
{
    if ((width != 1 && width != 2 && width != 4 && width != 8)
        || (serial && width != 1) || count == 0 || maxBits > 8 * width
        || count > (std::numeric_limits<size_t>::max() - 7) / 64) {
        throw std::invalid_argument("invalid bitpack fixture shape");
    }
    const auto graph = serial ? ZL_GRAPH_BITPACK_SERIAL : ZL_GRAPH_BITPACK_INT;
    const auto transform = serial ? ZL_StandardTransformID_bitpack_serial
                                  : ZL_StandardTransformID_bitpack_int;
    cctx_.selectStartingGraph(graph);
    cctx_.setParameter(CParam::FormatVersion, formatVersion);
    std::string frame;
    const auto fromValues = [&](const auto& values) {
        const auto input   = serial
                  ? Input::refSerial(values.data(), values.size())
                  : Input::refNumeric(values.data(), values.size());
        frame              = cctx_.compressOne(input);
        const auto decoded = decoder_.decompressOne(frame);
        require(input == decoded, "bitpack CPU frame did not round-trip");
        const auto* begin = static_cast<const uint8_t*>(decoded.ptr());
        return std::vector<uint8_t>(begin, begin + decoded.contentSize());
    };
    std::vector<uint8_t> decoded;
    switch (width) {
        case 1:
            decoded = fromValues(makeValues<uint8_t>(count, maxBits, seed));
            break;
        case 2:
            decoded = fromValues(makeValues<uint16_t>(count, maxBits, seed));
            break;
        case 4:
            decoded = fromValues(makeValues<uint32_t>(count, maxBits, seed));
            break;
        default:
            decoded = fromValues(makeValues<uint64_t>(count, maxBits, seed));
    }

    // The standard bitpack -> store graph gives one node and one stored
    // stream. Read the actual header and payload with the CPU chunk reader.
    const FrameInfo info(frame);
    parser_.unwrap(DCTX_initFromFrameInfo(parser_.get(), info.get()));
    const size_t chunkStart =
            parser_.unwrap(ZL_getHeaderSize(frame.data(), frame.size()));
    const auto chunk      = parser_.unwrap(DCTX_prepareFrameChunk(
            parser_.get(), frame.data(), frame.size(), chunkStart));
    const size_t chunkEnd = chunkStart + chunk.chunkSize;
    const bool chunked    = info.formatVersion() >= ZL_CHUNK_VERSION_MIN;
    require(chunked ? chunkEnd == frame.size() - 1 && frame[chunkEnd] == '\0'
                    : chunkEnd == frame.size(),
            "expected exactly one CPU bitpack chunk");
    const auto* layout = DCtx_getFrameHeader(parser_.get());
    require(layout != nullptr && layout->nbDTransforms == 1
                    && layout->nbStoredStreams == 1,
            "expected one bitpack transform and one stored stream");
    const auto& node = VECTOR_AT(layout->nodes, 0);
    require(node.trpid.trt == trt_standard && node.trpid.trid == transform,
            "CPU frame contains the wrong transform");
    const size_t headerOffset =
            chunkStart + chunk.chunkHeaderSize + node.trhStart;
    const size_t headerSize = node.trhSize;
    require(headerOffset < frame.size()
                    && headerSize <= frame.size() - headerOffset
                    && headerSize >= 1 && headerSize <= 2,
            "invalid bitpack header extent");
    const auto* header =
            reinterpret_cast<const std::byte*>(frame.data() + headerOffset);
    const unsigned first = std::to_integer<unsigned>(header[0]);
    const unsigned bits  = (first & 0x3f) + 1;
    require(bits == std::max(1u, maxBits)
                    && (size_t{ 1 } << (first >> 6)) == width,
            "CPU encoder did not produce the requested bitpack shape");
    const auto* packed = ZL_DCtx_getConstStream(parser_.get(), 0);
    require(packed != nullptr && ZL_Data_type(packed) == ZL_Type_serial,
            "missing CPU-encoded bitpack payload");
    const auto* begin = static_cast<const uint8_t*>(ZL_Data_rPtr(packed));
    const size_t size = ZL_Data_contentSize(packed);
    require(begin != nullptr && size == (count * bits + 7) / 8,
            "unexpected CPU-encoded bitpack payload length");
    return {
        node.trpid,
        static_cast<uint32_t>(info.formatVersion()),
        { serial ? ZL_Type_serial : ZL_Type_numeric, count, width },
        bits,
        { header, header + headerSize },
        { begin, begin + size },
        std::move(decoded),
    };
}

std::vector<BitpackCpuFixture> makeBitpackCpuFixtures()
{
    BitpackFixtureEncoder encoder;
    std::vector<BitpackCpuFixture> fixtures;
    for (const bool serial : { true, false }) {
        for (const size_t width : { 1, 2, 4, 8 }) {
            if (serial && width != 1) {
                continue;
            }
            const auto full = static_cast<unsigned>(8 * width);
            const auto add  = [&](size_t count, unsigned bits, int format) {
                fixtures.push_back(encoder.encode(
                        serial,
                        width,
                        count,
                        bits,
                        fixtures.size() + 1,
                        format));
            };
            for (unsigned bits = 1; bits <= full; ++bits) {
                add(257, bits, ZL_MAX_FORMAT_VERSION);
            }
            for (const size_t count :
                 { 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 1025 }) {
                add(count, 1, ZL_MAX_FORMAT_VERSION);
                add(count, full - 1, ZL_MAX_FORMAT_VERSION);
            }
            const int oldest =
                    serial ? ZL_MIN_FORMAT_VERSION : ZL_TYPED_INPUT_VERSION_MIN;
            add(33, full, oldest);
            add(33, 0, oldest);
        }
    }
    return fixtures;
}

std::vector<BitpackBenchChunk> bitpackBenchChunks(
        size_t inputBytes,
        size_t minChunk,
        size_t maxChunk,
        unsigned bits)
{
    if (minChunk == 0 || minChunk > maxChunk || maxChunk > 32768 || bits == 0
        || bits > 64) {
        throw std::invalid_argument("invalid bitpack chunk range or bit width");
    }
    std::vector<BitpackBenchChunk> sizes;
    for (size_t bytes = minChunk; bytes <= maxChunk; ++bytes) {
        const size_t count = bytes * 8 / bits;
        if (count != 0 && (count * bits + 7) / 8 == bytes) {
            sizes.push_back({ bytes, count });
        }
    }
    if (sizes.empty() || sizes.front().encodedBytes > inputBytes) {
        throw std::invalid_argument(
                "no encodable chunk fits the range and budget");
    }

    // Find the least attainable total for each residue modulo the smallest
    // chunk. Every larger total in that residue is reachable by adding
    // smallest chunks. This avoids rounding Int17's ~power-of-two chunks
    // individually and leaving an unreachable remainder at the end.
    const size_t smallest = sizes.front().encodedBytes;
    std::vector<size_t> edgeByResidue(smallest);
    for (const auto size : sizes) {
        const size_t r = size.encodedBytes % smallest;
        if (r != 0 && edgeByResidue[r] == 0) {
            edgeByResidue[r] = size.encodedBytes;
        }
    }
    edgeByResidue.erase(
            std::remove(edgeByResidue.begin(), edgeByResidue.end(), 0),
            edgeByResidue.end());
    std::vector<size_t> cost(smallest, std::numeric_limits<size_t>::max());
    std::vector<size_t> last(smallest, smallest);
    using Visit = std::pair<size_t, size_t>;
    std::priority_queue<Visit, std::vector<Visit>, std::greater<Visit>> pending;
    cost.front() = 0;
    pending.emplace(0, 0);
    while (!pending.empty()) {
        const auto [bytes, r] = pending.top();
        pending.pop();
        if (cost[r] != bytes) {
            continue;
        }
        for (const auto edge : edgeByResidue) {
            const size_t next = bytes + edge;
            const size_t nr   = next % smallest;
            if (next < cost[nr]) {
                cost[nr] = next;
                last[nr] = edge;
                pending.emplace(next, nr);
            }
        }
    }
    const auto possible = [&](size_t bytes) {
        return cost[bytes % smallest] <= bytes;
    };

    // Sample powers of two (rounded down to an encodable size), including
    // both endpoints. Use the exact closing chunk only when necessary.
    std::vector<size_t> buckets{ smallest };
    for (size_t nominal = 1; nominal < maxChunk; nominal *= 2) {
        if (nominal < smallest) {
            continue;
        }
        const size_t count = nominal * 8 / bits;
        const size_t bytes = (count * bits + 7) / 8;
        if (bytes > buckets.back()) {
            buckets.push_back(bytes);
        }
    }
    if (sizes.back().encodedBytes > buckets.back()) {
        buckets.push_back(sizes.back().encodedBytes);
    }
    std::mt19937 rng(1234);
    std::vector<BitpackBenchChunk> chunks;
    size_t remaining = inputBytes;
    while (!possible(remaining)) {
        --remaining;
    }
    while (remaining != 0) {
        const size_t start = rng() % buckets.size();
        size_t bytes       = last[remaining % smallest];
        for (size_t i = 0; i < buckets.size(); ++i) {
            const auto candidate = buckets[(start + i) % buckets.size()];
            if (candidate <= remaining && possible(remaining - candidate)) {
                bytes = candidate;
                break;
            }
        }
        chunks.push_back({ bytes, bytes * 8 / bits });
        remaining -= bytes;
    }
    return chunks;
}

} // namespace openzl::gpu::test
