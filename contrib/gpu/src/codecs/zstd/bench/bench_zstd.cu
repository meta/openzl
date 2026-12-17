// Copyright (c) Meta Platforms, Inc. and affiliates.

// Throughput and latency of the CUDA zstd decoder.
//
// The decoder reads one device buffer. Frame i is magicless and starts 4
// bytes into an 8-byte-aligned slot, as an OpenZL stream starts after its
// varint. Timing uses CUDA events around the decode calls only: no
// allocation, no host-to-device copy. The result is the median of many runs
// after a warmup, as decompressed GB/s (1e9 bytes per second).

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "contrib/gpu/src/codecs/zstd/tests/zstd_corpus.h"
#include "contrib/gpu/src/codecs/zstd/zstd_decode_cuda.hpp"
#include "contrib/gpu/src/codecs/zstd/zstd_decode_kernels.cuh"
#include "contrib/gpu/src/common/cuda_error.cuh"
#include "contrib/gpu/src/common/cuda_raii.cuh"
#include "openzl/zl_version.h"

namespace {

using openzl::gpu::CudaEvent;
using openzl::gpu::deviceAlloc;
using openzl::gpu::DevicePtr;
using openzl::gpu::ZstdFrame;
using openzl::gpu::ZstdFrameStatus;
using openzl::gpu::ZstdScratchBudget;
using openzl::gpu::test::DataKind;
using openzl::gpu::test::HostFrame;

constexpr size_t kMiB = 1024 * 1024;

struct Options {
    size_t totalBytes  = 256 * kMiB; // decompressed bytes per measurement
    size_t uniqueBytes = 32 * kMiB;  // distinct content, then replicated
    std::string filter;              // run datasets whose name has this
    int minRuns       = 10;
    double maxSeconds = 1.0;
    bool latency      = true;
    bool throughput   = true;
    bool verify       = true;
    size_t maxFrames  = 0; // 0: no limit
    size_t firstFrame = 0;
    bool inspect      = false;
    size_t outSlack   = 0; // extra destination bytes per frame
    std::vector<int> levels{ 1, 3, 19 };
    std::vector<size_t> frameSizes{ 64 * 1024,
                                    256 * 1024,
                                    1024 * 1024,
                                    4096 * 1024 };
    std::vector<size_t> latencyBatches{ 1, 2, 8, 32, 128 };
    bool latencyAll = false; // latency rows for every selected dataset
    openzl::gpu::zstd::DecodePath path =
            openzl::gpu::zstd::DecodePath::automatic;
    openzl::gpu::ZstdMatchResolution matchResolution =
            openzl::gpu::ZstdMatchResolution::pointerJump;
    std::string cacheDir; // empty: no cache
};

/// Unique frames of one dataset; the batch repeats them up to the total size.
struct Dataset {
    std::string name;
    std::vector<HostFrame> frames;
    size_t copies = 1;
};

size_t checkedAdd(size_t a, size_t b, const char* what)
{
    if (b > std::numeric_limits<size_t>::max() - a) {
        fprintf(stderr, "%s overflows size_t\n", what);
        std::exit(1);
    }
    return a + b;
}

size_t align8(size_t v)
{
    return checkedAdd(v, 7, "aligned size") & ~size_t{ 7 };
}

// -----------------------------------------------------------------------------
// Dataset construction with an on-disk cache of the compressed frames.
// -----------------------------------------------------------------------------

/**
 * A cache directory that only the current user can write: zstd_gpu_bench in
 * $XDG_CACHE_HOME, or else in $HOME/.cache. A shared directory would let
 * another user plant a symlink or a crafted cache file.
 * @returns The directory, or an empty string, which turns the cache off.
 */
std::string privateCacheDir()
{
    const char* const xdg  = std::getenv("XDG_CACHE_HOME");
    const char* const home = std::getenv("HOME");
    std::filesystem::path base;
    if (xdg != nullptr && xdg[0] != '\0') {
        base = xdg;
    } else if (home != nullptr && home[0] != '\0') {
        base = std::filesystem::path(home) / ".cache";
    } else {
        return {};
    }
    const std::filesystem::path dir = base / "zstd_gpu_bench";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    struct stat st{};
    if (lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)
        || st.st_uid != geteuid()) {
        return {};
    }
    if ((st.st_mode & 077) != 0 && chmod(dir.c_str(), 0700) != 0) {
        return {};
    }
    return dir.string();
}

/// The cache file @p name, or an empty string if the cache is off. Includes
/// the OpenZL version and format version so corpus changes do not reuse stale
/// frames.
std::string cacheFile(const Options& opt, const std::string& name)
{
    if (opt.cacheDir.empty()) {
        return {};
    }
    return opt.cacheDir + "/v" + std::to_string(ZL_LIBRARY_VERSION_NUMBER)
            + "_f" + std::to_string(ZL_MAX_FORMAT_VERSION) + "_" + name;
}

/**
 * Reads the frames that storeCache wrote to @p path.
 * @returns false, and leaves @p frames empty, if @p path is empty, or the
 * file does not hold exactly one complete cache.
 */
bool loadCache(const std::string& path, std::vector<HostFrame>& frames)
{
    frames.clear();
    if (path.empty()) {
        return false;
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return false;
    }
    uint64_t left = static_cast<uint64_t>(in.tellg());
    in.seekg(0);
    const auto read = [&](void* dst, uint64_t size) {
        if (size > left
            || !in.read(
                    static_cast<char*>(dst),
                    static_cast<std::streamsize>(size))) {
            return false;
        }
        left -= size;
        return true;
    };
    uint64_t n = 0;
    if (!read(&n, sizeof(n))) {
        return false;
    }
    std::vector<HostFrame> loaded;
    for (uint64_t i = 0; i < n; ++i) {
        uint64_t sizes[2];
        // Checks the sizes before they size any allocation.
        if (!read(sizes, sizeof(sizes)) || sizes[0] > left
            || sizes[1] > left - sizes[0]) {
            return false;
        }
        HostFrame f;
        f.frame.resize(sizes[0]);
        f.content.resize(sizes[1]);
        if (!read(f.frame.data(), sizes[0])
            || !read(f.content.data(), sizes[1])) {
            return false;
        }
        f.magicless = true;
        loaded.push_back(std::move(f));
    }
    if (left != 0) {
        return false;
    }
    frames = std::move(loaded);
    return true;
}

/**
 * Writes @p frames to @p path through a new private temporary file, so a
 * failed or concurrent write never leaves a partial cache at @p path. Does
 * nothing if @p path is empty.
 */
void storeCache(const std::string& path, const std::vector<HostFrame>& frames)
{
    if (path.empty()) {
        return;
    }
    std::string tmp = path + ".XXXXXX";
    const int fd    = mkstemp(tmp.data());
    if (fd < 0) {
        return;
    }
    FILE* const out = fdopen(fd, "wb");
    if (out == nullptr) {
        close(fd);
        unlink(tmp.c_str());
        return;
    }
    const uint64_t n = frames.size();
    bool ok          = std::fwrite(&n, sizeof(n), 1, out) == 1;
    for (const HostFrame& f : frames) {
        const uint64_t sizes[2] = { f.frame.size(), f.content.size() };
        ok = ok && std::fwrite(sizes, sizeof(sizes), 1, out) == 1
                && std::fwrite(f.frame.data(), 1, f.frame.size(), out)
                        == f.frame.size()
                && std::fwrite(f.content.data(), 1, f.content.size(), out)
                        == f.content.size();
    }
    ok = std::fclose(out) == 0 && ok;
    std::error_code ec;
    if (ok) {
        std::filesystem::rename(tmp, path, ec);
    }
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
    }
}

/// Runs @p fn(i) for i in [0, n) on all cores.
template <typename Fn>
void parallelFor(size_t n, Fn&& fn)
{
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    std::atomic<size_t> next{ 0 };
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            for (size_t i = next++; i < n; i = next++) {
                fn(i);
            }
        });
    }
    for (std::thread& t : pool) {
        t.join();
    }
}

std::string libzstdName(DataKind kind, size_t frameSize, int level)
{
    return std::string(openzl::gpu::test::dataKindName(kind)) + "/"
            + std::to_string(frameSize / 1024) + "K/L" + std::to_string(level);
}

std::string openzlName(const char* which, int level)
{
    return std::string("openzl-") + which + "/256K/L" + std::to_string(level);
}

Dataset
libzstdDataset(const Options& opt, DataKind kind, size_t frameSize, int level)
{
    Dataset d;
    d.name              = libzstdName(kind, frameSize, level);
    const size_t unique = std::max<size_t>(1, opt.uniqueBytes / frameSize);
    d.copies = std::max<size_t>(1, opt.totalBytes / (unique * frameSize));
    const std::string path = cacheFile(
            opt,
            std::to_string((int)kind) + "_" + std::to_string(frameSize) + "_"
                    + std::to_string(level) + "_" + std::to_string(unique)
                    + ".bin");
    if (loadCache(path, d.frames)) {
        return d;
    }
    d.frames.resize(unique);
    parallelFor(unique, [&](size_t i) {
        HostFrame& f = d.frames[i];
        f.content    = openzl::gpu::test::makeData(kind, frameSize, 1000 + i);
        openzl::gpu::test::LibzstdParams p;
        p.level = level;
        f.frame = openzl::gpu::test::compressLibzstd(
                f.content.data(), f.content.size(), p);
        f.magicless = true;
    });
    storeCache(path, d.frames);
    return d;
}

Dataset openzlDataset(const Options& opt, const char* which, int level)
{
    constexpr size_t kInputSize = 256 * 1024;
    Dataset d;
    d.name                 = openzlName(which, level);
    const size_t inputs    = std::max<size_t>(1, opt.uniqueBytes / kInputSize);
    const std::string path = cacheFile(
            opt,
            std::string("openzl_") + which + "_" + std::to_string(level) + "_"
                    + std::to_string(inputs) + ".bin");
    if (!loadCache(path, d.frames)) {
        std::vector<std::vector<HostFrame>> parts(inputs);
        parallelFor(inputs, [&](size_t i) {
            const std::string w = which;
            if (w == "text") {
                parts[i] = openzl::gpu::test::openzlZstdFrames(
                        openzl::gpu::test::makeData(
                                DataKind::text, kInputSize, i),
                        1,
                        level);
            } else if (w == "ints") {
                parts[i] = openzl::gpu::test::openzlZstdFrames(
                        openzl::gpu::test::makeData(
                                DataKind::lowEntropyInts, kInputSize, i),
                        4,
                        level);
            } else {
                parts[i] = openzl::gpu::test::openzlBf16DeconstructZstdFrames(
                        openzl::gpu::test::makeData(
                                DataKind::bf16, kInputSize, i),
                        level);
            }
        });
        for (auto& p : parts) {
            for (HostFrame& f : p) {
                d.frames.push_back(std::move(f));
            }
        }
        storeCache(path, d.frames);
    }
    size_t unique = 0;
    for (const HostFrame& f : d.frames) {
        unique += f.content.size();
    }
    d.copies =
            std::max<size_t>(1, opt.totalBytes / std::max<size_t>(1, unique));
    return d;
}

// -----------------------------------------------------------------------------
// Device batch.
// -----------------------------------------------------------------------------

struct Batch {
    size_t numFrames = 0;
    size_t totalOut  = 0;
    size_t totalComp = 0;
    size_t maxOut    = 0;
    size_t outBytes  = 0;      // size of out_d
    DevicePtr<uint8_t> comp_d; // one frame per slot, 4 bytes in
    DevicePtr<uint8_t> out_d;
    std::vector<size_t> compOff;
    std::vector<size_t> outOff;
    std::vector<size_t> unique; // unique frame index of each frame
    DevicePtr<ZstdFrame> frames_d;
    DevicePtr<ZstdFrameStatus> statuses_d;
    /// The failure word of every decode of the batch, and the status of its
    /// one OpenZL frame: every bench frame has the frame index 0. The verify
    /// step reads the zstd statuses instead.
    DevicePtr<uint64_t> failure_d;
    DevicePtr<uint32_t> frameStatuses_d;
    DevicePtr<uint64_t> reports_d;
    DevicePtr<uint8_t> scratch_d;
    size_t scratchBytes = 0;
    ZstdScratchBudget budget; // sum of the budgets of the frames
};

template <typename T>
DevicePtr<T> upload(const std::vector<T>& values_h)
{
    DevicePtr<T> buffer_d =
            deviceAlloc<T>(std::max<size_t>(1, values_h.size()));
    ZL_CUDA_CHECK(cudaMemcpy(
            buffer_d.get(),
            values_h.data(),
            values_h.size() * sizeof(T),
            cudaMemcpyHostToDevice));
    return buffer_d;
}

/**
 * Builds a batch of @p count frames of the repeated dataset, from frame
 * @c opt.firstFrame, with @c opt.outSlack spare bytes after each output.
 */
Batch makeBatch(const Dataset& ds, size_t count, const Options& opt)
{
    Batch b;
    b.numFrames        = count;
    const size_t first = opt.firstFrame;
    size_t compBytes   = 0;
    for (size_t i = 0; i < count; ++i) {
        const HostFrame& f = ds.frames[(first + i) % ds.frames.size()];
        b.unique.push_back((first + i) % ds.frames.size());
        b.compOff.push_back(compBytes);
        b.outOff.push_back(b.outBytes);
        compBytes = checkedAdd(
                compBytes,
                align8(checkedAdd(4, f.frame.size(), "compressed slot")),
                "compressed batch bytes");
        b.outBytes = checkedAdd(
                b.outBytes,
                align8(checkedAdd(
                        f.content.size(), opt.outSlack, "output slot")),
                "output batch bytes");
        b.totalOut += f.content.size();
        b.totalComp += f.frame.size();
        b.maxOut = std::max(b.maxOut, f.content.size());
        b.budget += openzl::gpu::zstdFrameScratchBudget(
                f.content.size(),
                openzl::gpu::zstdJumpMinBytes(opt.matchResolution));
    }
    std::vector<uint8_t> comp_h(compBytes, 0);
    for (size_t i = 0; i < count; ++i) {
        const HostFrame& f = ds.frames[b.unique[i]];
        const size_t dstOff =
                checkedAdd(b.compOff[i], 4, "compressed frame offset");
        if (checkedAdd(dstOff, f.frame.size(), "compressed frame end")
            > comp_h.size()) {
            fprintf(stderr, "compressed batch buffer overflow\n");
            std::exit(1);
        }
        std::copy(
                f.frame.begin(),
                f.frame.end(),
                comp_h.begin() + static_cast<std::ptrdiff_t>(dstOff));
    }
    b.comp_d = upload(comp_h);
    b.out_d  = deviceAlloc<uint8_t>(std::max<size_t>(1, b.outBytes));

    std::vector<ZstdFrame> frames_h;
    for (size_t i = 0; i < count; ++i) {
        const HostFrame& f    = ds.frames[b.unique[i]];
        uint8_t* const slot_d = b.comp_d.get() + b.compOff[i];
        uint8_t* const dst_d  = b.out_d.get() + b.outOff[i];
        frames_h.push_back(
                ZstdFrame{ slot_d + 4,
                           f.frame.size(),
                           dst_d,
                           f.content.size(),
                           true });
    }
    b.frames_d        = upload(frames_h);
    b.statuses_d      = deviceAlloc<ZstdFrameStatus>(count);
    b.failure_d       = deviceAlloc<uint64_t>(1);
    b.frameStatuses_d = deviceAlloc<uint32_t>(1);
    b.reports_d       = deviceAlloc<uint64_t>(openzl::gpu::reportsWordsOf(1));
    ZL_CUDA_CHECK(cudaMemset(b.failure_d.get(), 0, sizeof(uint64_t)));
    ZL_CUDA_CHECK(cudaMemset(b.frameStatuses_d.get(), 0, sizeof(uint32_t)));
    ZL_CUDA_CHECK(cudaMemset(
            b.reports_d.get(),
            0xFF,
            openzl::gpu::reportsWordsOf(1) * sizeof(uint64_t)));
    b.scratchBytes = openzl::gpu::zstdDecodeDeviceScratchBytes(count, b.budget);
    b.scratch_d = deviceAlloc<uint8_t>(std::max<size_t>(256, b.scratchBytes));
    return b;
}

void runDecode(const Options& opt, Batch& b, cudaStream_t s)
{
    const ZL_Report r = openzl::gpu::decodeZstdFramesDeviceCuda(
            b.frames_d.get(),
            b.numFrames,
            b.maxOut,
            b.budget,
            b.statuses_d.get(),
            openzl::gpu::FailureOutputs{ .word_d = b.failure_d.get(),
                                         .frameStatuses_d =
                                                 b.frameStatuses_d.get(),
                                         .reports_d = b.reports_d.get() },
            b.scratch_d.get(),
            b.scratchBytes,
            s,
            openzl::gpu::zstdJumpMinBytes(opt.matchResolution));
    if (ZL_isError(r)) {
        fprintf(stderr, "decodeZstdFramesDeviceCuda failed\n");
        std::exit(1);
    }
}

/// Median milliseconds of @p launch over many runs after a warmup.
template <typename Launch>
double medianMs(const Options& opt, cudaStream_t s, Launch&& launch)
{
    for (int i = 0; i < 3; ++i) {
        launch();
    }
    ZL_CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<double> times;
    double total = 0;
    CudaEvent start, stop;
    while ((int)times.size() < opt.minRuns
           || (total < opt.maxSeconds * 1e3 && times.size() < 500)) {
        start.record(s);
        launch();
        stop.record(s);
        ZL_CUDA_CHECK(cudaStreamSynchronize(s));
        const double ms = stop.elapsedMsSince(start);
        times.push_back(ms);
        total += ms;
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

/// Decodes @p b on @p s, then checks every frame's status and output.
/// @returns The number of bad frames.
size_t
verifyOutputs(const Options& opt, const Dataset& ds, Batch& b, cudaStream_t s)
{
    std::vector<uint8_t> out_h(b.outBytes);
    ZL_CUDA_CHECK(cudaMemset(b.out_d.get(), 0xA5, out_h.size()));
    runDecode(opt, b, s);
    ZL_CUDA_CHECK(cudaStreamSynchronize(s));
    ZL_CUDA_CHECK(cudaMemcpy(
            out_h.data(), b.out_d.get(), out_h.size(), cudaMemcpyDeviceToHost));
    std::vector<ZstdFrameStatus> statuses_h(b.numFrames);
    ZL_CUDA_CHECK(cudaMemcpy(
            statuses_h.data(),
            b.statuses_d.get(),
            statuses_h.size() * sizeof(ZstdFrameStatus),
            cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < b.numFrames; ++i) {
        const HostFrame& f = ds.frames[b.unique[i]];
        if (statuses_h[i] != ZstdFrameStatus::ok
            || checkedAdd(b.outOff[i], f.content.size(), "output frame end")
                    > out_h.size()
            || !std::equal(
                    f.content.begin(),
                    f.content.end(),
                    out_h.begin() + static_cast<std::ptrdiff_t>(b.outOff[i]))) {
            ++bad;
        }
    }
    return bad;
}

/// Prints the throughput row of @p ds. @returns The number of bad frames.
size_t throughputRow(const Options& opt, const Dataset& ds)
{
    size_t count = ds.frames.size() * ds.copies;
    if (opt.maxFrames != 0) {
        count = std::min(count, opt.maxFrames);
    }
    Batch b                = makeBatch(ds, count, opt);
    const cudaStream_t s   = 0;
    const size_t badFrames = opt.verify ? verifyOutputs(opt, ds, b, s) : 0;
    const std::string bad =
            badFrames == 0 ? "" : " BAD " + std::to_string(badFrames);
    const double ms = medianMs(opt, s, [&] { runDecode(opt, b, s); });
    printf("| %-28s | %6zu | %6.2f | %8.2f |%s\n",
           ds.name.c_str(),
           count,
           (double)b.totalOut / (double)b.totalComp,
           (double)b.totalOut / 1e9 / (ms / 1e3),
           bad.c_str());
    fflush(stdout);
    return badFrames;
}

size_t latencyRows(const Options& opt, const Dataset& ds)
{
    size_t badTotal = 0;
    for (const size_t count : opt.latencyBatches) {
        if (count > ds.frames.size() * ds.copies) {
            continue;
        }
        Batch b                = makeBatch(ds, count, opt);
        const cudaStream_t s   = 0;
        const size_t badFrames = opt.verify ? verifyOutputs(opt, ds, b, s) : 0;
        badTotal += badFrames;
        const std::string bad =
                badFrames == 0 ? "" : " BAD " + std::to_string(badFrames);
        const double ms = medianMs(opt, s, [&] { runDecode(opt, b, s); });
        printf("| %-28s | %5zu | %9.1f |%s\n",
               ds.name.c_str(),
               count,
               ms * 1e3,
               bad.c_str());
        fflush(stdout);
    }
    return badTotal;
}

bool selected(const Options& opt, const std::string& name)
{
    return opt.filter.empty() || name.find(opt.filter) != std::string::npos;
}

size_t parseSize(
        const std::string& raw,
        const char* flag,
        size_t scale   = 1,
        bool allowZero = true)
{
    if (raw.empty() || raw[0] < '0' || raw[0] > '9') {
        fprintf(stderr,
                "%s takes an unsigned integer: %s\n",
                flag,
                raw.c_str());
        std::exit(1);
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(raw.c_str(), &end, 10);
    if (errno == ERANGE || end == raw.c_str() || *end != '\0'
        || value > std::numeric_limits<size_t>::max() / scale
        || (!allowZero && value == 0)) {
        fprintf(stderr, "%s value out of range: %s\n", flag, raw.c_str());
        std::exit(1);
    }
    return static_cast<size_t>(value) * scale;
}

int parseSignedInt(const std::string& raw, const char* flag)
{
    if (raw.empty() || raw[0] == ' ' || raw[0] == '\t') {
        fprintf(stderr, "%s takes a signed integer: %s\n", flag, raw.c_str());
        std::exit(1);
    }
    errno                 = 0;
    char* end             = nullptr;
    const long long value = std::strtoll(raw.c_str(), &end, 10);
    if (errno == ERANGE || end == raw.c_str() || *end != '\0'
        || value < std::numeric_limits<int>::min()
        || value > std::numeric_limits<int>::max()) {
        fprintf(stderr, "%s value out of range: %s\n", flag, raw.c_str());
        std::exit(1);
    }
    return static_cast<int>(value);
}

double parseNonNegativeDouble(const std::string& raw, const char* flag)
{
    if (raw.empty() || raw[0] == ' ' || raw[0] == '\t') {
        fprintf(stderr,
                "%s takes a non-negative number: %s\n",
                flag,
                raw.c_str());
        std::exit(1);
    }
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(raw.c_str(), &end);
    if (errno == ERANGE || end == raw.c_str() || *end != '\0'
        || !std::isfinite(value) || value < 0.0) {
        fprintf(stderr, "%s value out of range: %s\n", flag, raw.c_str());
        std::exit(1);
    }
    return value;
}

/// Splits a non-empty comma-separated list, rejecting empty items.
std::vector<std::string> splitList(const std::string& v, const char* flag)
{
    if (v.empty()) {
        fprintf(stderr, "%s takes a non-empty comma-separated list\n", flag);
        std::exit(1);
    }
    std::vector<std::string> tokens;
    size_t p = 0;
    for (;;) {
        const size_t q = v.find(',', p);
        const std::string tok =
                q == std::string::npos ? v.substr(p) : v.substr(p, q - p);
        if (tok.empty()) {
            fprintf(stderr, "%s contains an empty item: %s\n", flag, v.c_str());
            std::exit(1);
        }
        tokens.push_back(tok);
        if (q == std::string::npos) {
            break;
        }
        p = q + 1;
    }
    return tokens;
}

/// Parses a comma-separated list of signed zstd levels (may be negative).
std::vector<int> parseSignedList(const std::string& v, const char* flag)
{
    const std::vector<std::string> tokens = splitList(v, flag);
    std::vector<int> out;
    out.reserve(tokens.size());
    for (const std::string& tok : tokens) {
        out.push_back(parseSignedInt(tok, flag));
    }
    return out;
}

/// Parses a comma-separated list of positive unsigned sizes.
std::vector<size_t> parseSizeList(
        const std::string& v,
        const char* flag,
        size_t scale   = 1,
        bool allowZero = false)
{
    const std::vector<std::string> tokens = splitList(v, flag);
    std::vector<size_t> out;
    out.reserve(tokens.size());
    for (const std::string& tok : tokens) {
        out.push_back(parseSize(tok, flag, scale, allowZero));
    }
    return out;
}

Options parseArgs(int argc, char** argv)
{
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto requireArg     = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s requires a value\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--filter") {
            opt.filter = requireArg("--filter");
        } else if (a == "--cache") {
            opt.cacheDir = privateCacheDir();
        } else if (a == "--no-cache") {
            opt.cacheDir.clear();
        } else if (a == "--total-mib") {
            opt.totalBytes = parseSize(
                    requireArg("--total-mib"), "--total-mib", kMiB, false);
        } else if (a == "--unique-mib") {
            opt.uniqueBytes = parseSize(
                    requireArg("--unique-mib"), "--unique-mib", kMiB, false);
        } else if (a == "--no-latency") {
            opt.latency = false;
        } else if (a == "--no-throughput") {
            opt.throughput = false;
        } else if (a == "--no-verify") {
            opt.verify = false;
        } else if (a == "--max-frames") {
            opt.maxFrames =
                    parseSize(requireArg("--max-frames"), "--max-frames");
        } else if (a == "--first-frame") {
            opt.firstFrame =
                    parseSize(requireArg("--first-frame"), "--first-frame");
        } else if (a == "--levels") {
            opt.levels = parseSignedList(requireArg("--levels"), "--levels");
        } else if (a == "--sizes-kib") {
            opt.frameSizes = parseSizeList(
                    requireArg("--sizes-kib"), "--sizes-kib", 1024, false);
        } else if (a == "--latency-batches") {
            opt.latencyBatches = parseSizeList(
                    requireArg("--latency-batches"),
                    "--latency-batches",
                    1,
                    false);
        } else if (a == "--latency-all") {
            opt.latencyAll = true;
        } else if (a == "--path") {
            using openzl::gpu::zstd::DecodePath;
            const std::string v = requireArg("--path");
            if (v == "pipeline") {
                opt.path = DecodePath::pipeline;
            } else if (v == "twowarp") {
                opt.path = DecodePath::twoWarp;
            } else if (v == "warp") {
                opt.path = DecodePath::warpPerFrame;
            } else if (v == "auto") {
                opt.path = DecodePath::automatic;
            } else {
                fprintf(stderr, "unknown --path: %s\n", v.c_str());
                std::exit(1);
            }
        } else if (a == "--match-resolution") {
            const std::string v = requireArg("--match-resolution");
            if (v == "default" || v == "pointer-jump") {
                opt.matchResolution =
                        openzl::gpu::ZstdMatchResolution::pointerJump;
            } else if (v == "serial") {
                opt.matchResolution = openzl::gpu::ZstdMatchResolution::serial;
            } else {
                fprintf(stderr, "unknown --match-resolution: %s\n", v.c_str());
                std::exit(1);
            }
        } else if (a == "--out-slack") {
            opt.outSlack = parseSize(requireArg("--out-slack"), "--out-slack");
        } else if (a == "--inspect") {
            opt.inspect = true;
        } else if (a == "--max-seconds") {
            opt.maxSeconds = parseNonNegativeDouble(
                    requireArg("--max-seconds"), "--max-seconds");
        } else {
            fprintf(stderr, "unknown flag: %s\n", a.c_str());
            std::exit(1);
        }
    }
    return opt;
}

} // namespace

int main(int argc, char** argv)
{
    const Options opt = parseArgs(argc, argv);
    openzl::gpu::zstd::setDecodePathForTesting(opt.path);
    cudaDeviceProp prop;
    ZL_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s, %d SMs. Total %zu MiB per measurement, %zu MiB unique.\n\n",
           prop.name,
           prop.multiProcessorCount,
           opt.totalBytes / kMiB,
           opt.uniqueBytes / kMiB);

    std::vector<Dataset> datasets;
    const DataKind kinds[] = { DataKind::lowEntropyInts,
                               DataKind::text,
                               DataKind::bf16,
                               DataKind::highlyCompressible,
                               DataKind::nearIncompressible };
    for (const DataKind kind : kinds) {
        for (const size_t frameSize : opt.frameSizes) {
            for (const int level : opt.levels) {
                if (selected(opt, libzstdName(kind, frameSize, level))) {
                    datasets.push_back(
                            libzstdDataset(opt, kind, frameSize, level));
                }
            }
        }
    }
    constexpr int kOpenzlLevel = 3;
    for (const char* which : { "text", "ints", "bf16" }) {
        if (selected(opt, openzlName(which, kOpenzlLevel))) {
            datasets.push_back(openzlDataset(opt, which, kOpenzlLevel));
        }
    }

    if (opt.inspect) {
        printf("| dataset | frames | blocks raw/rle/cmp | lits raw/rle/huf1/huf4/treeless | seq modes pre/rle/fse/rep | 0-seq blocks | bytes per seq | max blocks |\n");
        printf("|---|---|---|---|---|---|---|---|\n");
        for (const Dataset& ds : datasets) {
            openzl::gpu::test::FrameFeatures f;
            size_t content = 0;
            for (size_t i = opt.firstFrame; i < ds.frames.size()
                 && (opt.maxFrames == 0 || i < opt.firstFrame + opt.maxFrames);
                 ++i) {
                openzl::gpu::test::inspectFrame(
                        ds.frames[i].frame.data(),
                        ds.frames[i].frame.size(),
                        true,
                        f);
                content += ds.frames[i].content.size();
            }
            printf("| %s | %llu | %llu/%llu/%llu | %llu/%llu/%llu/%llu/%llu | %llu/%llu/%llu/%llu | %llu | %.1f | %llu |\n",
                   ds.name.c_str(),
                   (unsigned long long)f.frames,
                   (unsigned long long)f.rawBlocks,
                   (unsigned long long)f.rleBlocks,
                   (unsigned long long)f.compressedBlocks,
                   (unsigned long long)f.rawLiterals,
                   (unsigned long long)f.rleLiterals,
                   (unsigned long long)f.huf1Stream,
                   (unsigned long long)f.huf4Streams,
                   (unsigned long long)f.treeless,
                   (unsigned long long)f.seqMode[0],
                   (unsigned long long)f.seqMode[1],
                   (unsigned long long)f.seqMode[2],
                   (unsigned long long)f.seqMode[3],
                   (unsigned long long)f.zeroSeqBlocks,
                   f.sequences ? (double)content / (double)f.sequences : 0.0,
                   (unsigned long long)f.maxBlocksInFrame);
        }
        return 0;
    }
    size_t badFrames = 0;
    if (opt.throughput) {
        printf("| dataset | frames | ratio | GB/s |\n|---|---|---|---|\n");
        for (const Dataset& ds : datasets) {
            badFrames += throughputRow(opt, ds);
        }
    }
    if (opt.latency) {
        printf("\n| dataset | batch | us |\n|---|---|---|\n");
        for (const Dataset& ds : datasets) {
            if (opt.latencyAll
                || ds.name.find("text/64K/L3") != std::string::npos
                || ds.name.find("text/1024K/L3") != std::string::npos) {
                badFrames += latencyRows(opt, ds);
            }
        }
    }
    if (badFrames != 0) {
        fprintf(stderr, "%zu frames failed verification\n", badFrames);
        return 1;
    }
    return 0;
}
