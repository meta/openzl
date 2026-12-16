// Copyright (c) Meta Platforms, Inc. and affiliates.

// Decodes the OpenZL frames of testkit's workloads on a pool of CPU threads,
// as concurrent Nimble readers decompress their leaf streams. Each thread
// decodes its own frames with decompressSerial(), with a new openzl::DCtx for
// every frame (--dctx frame), one DCtx per thread (--dctx thread), or a DCtx
// that it takes from a pool shared by every thread and returns after the frame
// (--dctx pool, one row for each of --pool-slots). Each pool slot caches one
// DCtx for a block of the host's CPUs, so threads that run on a few CPUs use
// only the slots of those CPUs.
//
// A row builds a few distinct frames of one workload with compressStep(), so
// no selector chooses the graph, and copies them until the row holds
// --total-mib of decoded data. Each frame holds the workload's own frame size,
// or --frame-size if it is set. With --mixed, a row instead decodes
// --mixed-copies copies of a mixed workload from testkit, whose frames mix
// workloads and sizes. --pivco huffman, fse, or both writes pivco_huffman in
// place of the graph's Huffman codecs, FSE codecs, or both, and adds
// "+pivco-<item>" to the workload name of its rows. --pivco none keeps the
// graph and the name. With --profile, a row decodes --mixed-copies copies of
// the frames that testkit's makeProfileFrames() makes from a profile file (a
// table of decode graphs and frame sizes), and --profile-report writes the
// result of each profile row as a TSV file. Each thread decodes a run of frames
// that holds about the same number of decoded bytes. Thread t always runs on
// the same CPU and writes its own buffers before the timed runs, so on a host
// with several sockets their pages sit in that CPU's local memory, as a
// reader's buffers would. Every timed run checks its output against the input.

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "contrib/gpu/testkit/f32_ladder.h"
#include "contrib/gpu/testkit/graph_text.h"
#include "contrib/gpu/testkit/mixed_workload.h"
#include "contrib/gpu/testkit/nimble_workloads.h"
#include "contrib/gpu/testkit/profile_workload.h"
#include "openzl/openzl.hpp"
#include "tools/arg/arg_parser.h"

namespace openzl::gpu::bench {
namespace {

constexpr size_t kKiB = size_t{ 1 } << 10;
constexpr size_t kMiB = size_t{ 1 } << 20;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
// The other frames of a row copy these.
constexpr size_t kDistinctFrames = 16;

enum class DCtxLifetime { frame, thread, pool };

// One --pivco item.
struct EntropyChoice {
    // Added to the workload name of the item's rows.
    std::string suffix;
    testkit::EntropyCodecs codecs;
};

struct Options {
    // Workload numbers in testkit::allWorkloads(), starting at 1.
    std::vector<size_t> steps;
    // Decoded MiB per row.
    size_t totalMiB = 256;
    // Decoded bytes per frame for every workload, instead of its own frame
    // size.
    std::optional<size_t> frameBytes;
    std::vector<size_t> threads        = { 1, 2, 4, 8, 16, 32, 64, 128 };
    size_t iterations                  = 5;
    std::vector<DCtxLifetime> dctx     = { DCtxLifetime::frame,
                                           DCtxLifetime::thread };
    std::vector<size_t> poolSlots      = { 1, 4, 16, 64 };
    std::vector<EntropyChoice> entropy = { {} };
    // With a mixed workload, the rows decode it instead of single workloads.
    const testkit::MixedWorkload* mixed = nullptr;
    // Copies of the mixed workload or the profile frames per row.
    size_t mixedCopies = 1;
    // With a profile, the rows decode its frames instead of single workloads.
    std::optional<std::string> profile;
    std::optional<std::string> profileReport;
};

// Parses a positive decimal integer. std::stoull would accept "4x" and "-1".
size_t parseSize(const std::string& text)
{
    size_t value         = 0;
    const char* end      = text.data() + text.size();
    const auto [at, err] = std::from_chars(text.data(), end, value);
    if (err != std::errc{} || at != end || value == 0) {
        throw std::invalid_argument("not a positive number: \"" + text + "\"");
    }
    return value;
}

// Parses a positive byte count with an optional K (KiB) or M (MiB) suffix.
size_t parseByteSize(const std::string& text)
{
    size_t value         = 0;
    const char* end      = text.data() + text.size();
    const auto [at, err] = std::from_chars(text.data(), end, value);
    const std::string_view suffix{ at, static_cast<size_t>(end - at) };
    size_t unit = 0;
    if (suffix.empty()) {
        unit = 1;
    } else if (suffix == "K") {
        unit = kKiB;
    } else if (suffix == "M") {
        unit = kMiB;
    }
    if (err != std::errc{} || unit == 0 || value == 0
        || value > std::numeric_limits<size_t>::max() / unit) {
        throw std::invalid_argument(
                "not a positive size in bytes, with an optional K or M "
                "suffix: \""
                + text + "\"");
    }
    return value * unit;
}

std::vector<std::string> splitList(const std::string& list)
{
    std::vector<std::string> items;
    size_t begin = 0;
    while (begin <= list.size()) {
        const size_t end = std::min(list.find(',', begin), list.size());
        items.push_back(list.substr(begin, end - begin));
        begin = end + 1;
    }
    return items;
}

std::vector<size_t> parseSizes(const std::string& list)
{
    std::vector<size_t> values;
    for (const std::string& item : splitList(list)) {
        values.push_back(parseSize(item));
    }
    return values;
}

std::vector<DCtxLifetime> parseLifetimes(const std::string& list)
{
    std::vector<DCtxLifetime> lifetimes;
    for (const std::string& item : splitList(list)) {
        if (item == "frame") {
            lifetimes.push_back(DCtxLifetime::frame);
        } else if (item == "thread") {
            lifetimes.push_back(DCtxLifetime::thread);
        } else if (item == "pool") {
            lifetimes.push_back(DCtxLifetime::pool);
        } else {
            throw std::invalid_argument(
                    "unknown DCtx lifetime: \"" + item + "\"");
        }
    }
    return lifetimes;
}

std::vector<EntropyChoice> parseEntropy(const std::string& list)
{
    std::vector<EntropyChoice> choices;
    for (const std::string& item : splitList(list)) {
        if (item == "none") {
            choices.push_back({});
        } else if (item == "huffman") {
            choices.push_back(
                    { "+pivco-huffman", { .pivcoForHuffman = true } });
        } else if (item == "fse") {
            choices.push_back({ "+pivco-fse", { .pivcoForFse = true } });
        } else if (item == "both") {
            choices.push_back(
                    { "+pivco-both",
                      { .pivcoForHuffman = true, .pivcoForFse = true } });
        } else {
            throw std::invalid_argument(
                    "unknown --pivco item: \"" + item + "\"");
        }
    }
    return choices;
}

Options parseOptions(int argc, char** argv)
{
    arg::ArgParser parser;
    parser.addGlobalFlag(
            "steps",
            's',
            true,
            "Comma-separated workload numbers (ladder steps, then extra "
            "workloads, zstd workloads, and 64-bit workloads), or \"all\"");
    parser.addGlobalFlag("total-mib", 'm', true, "Decoded MiB per row");
    parser.addGlobalFlag(
            "frame-size",
            'f',
            true,
            "Decoded bytes per frame for every workload, instead of its own "
            "frame size, with an optional K or M suffix (4K, 128M)");
    parser.addGlobalFlag(
            "threads", 't', true, "Comma-separated CPU thread counts");
    parser.addGlobalFlag("iterations", 'i', true, "Timed runs per row");
    parser.addGlobalFlag(
            "dctx",
            'd',
            true,
            "Comma-separated DCtx lifetimes: frame, thread, pool");
    parser.addGlobalFlag(
            "pool-slots",
            'p',
            true,
            "Comma-separated slot counts for --dctx pool");
    parser.addGlobalFlag(
            "pivco",
            'c',
            true,
            "Comma-separated items: none (keep the graph), or huffman, "
            "fse, or both (the codecs that pivco_huffman replaces)");
    parser.addGlobalFlag(
            "mixed",
            'x',
            true,
            "Decode this mixed workload instead of single workloads: "
            "f32-u64-zstd. It does not use --steps, --total-mib, or "
            "--frame-size, but they must still be valid");
    parser.addGlobalFlag(
            "mixed-copies",
            'n',
            true,
            "Copies of the mixed workload or the profile frames that each row "
            "decodes");
    parser.addGlobalFlag(
            "profile",
            'r',
            true,
            "Decode the frames of this profile file instead of single "
            "workloads: a TSV or CSV table with the columns graph and "
            "decoded_bytes, and optionally frame_bytes, count, workload, and "
            "the hint columns (see profile_workload.h)");
    parser.addGlobalFlag(
            "profile-report",
            'o',
            true,
            "Write the result of each profile row to this TSV file. With "
            "--pivco, each choice adds its suffix (such as +pivco-both) to "
            "the path");
    const arg::ParsedArgs args = parser.parse(argc, argv);

    Options options;
    const auto steps = args.globalFlag("steps");
    if (steps && *steps != "all") {
        options.steps = parseSizes(*steps);
    } else {
        for (size_t step = 1; step <= testkit::allWorkloads().size(); ++step) {
            options.steps.push_back(step);
        }
    }
    if (const auto value = args.globalFlag("total-mib")) {
        options.totalMiB = parseSize(*value);
    }
    if (const auto value = args.globalFlag("frame-size")) {
        options.frameBytes = parseByteSize(*value);
    }
    if (const auto value = args.globalFlag("threads")) {
        options.threads = parseSizes(*value);
    }
    if (const auto value = args.globalFlag("iterations")) {
        options.iterations = parseSize(*value);
    }
    if (const auto value = args.globalFlag("dctx")) {
        options.dctx = parseLifetimes(*value);
    }
    if (const auto value = args.globalFlag("pool-slots")) {
        options.poolSlots = parseSizes(*value);
    }
    if (const auto value = args.globalFlag("pivco")) {
        options.entropy = parseEntropy(*value);
    }
    if (const auto value = args.globalFlag("mixed")) {
        if (*value != "f32-u64-zstd") {
            throw std::invalid_argument(
                    "unknown mixed workload: \"" + *value + "\"");
        }
        options.mixed = &testkit::f32U64ZstdMixedWorkload();
    }
    if (const auto value = args.globalFlag("mixed-copies")) {
        options.mixedCopies = parseSize(*value);
    }
    options.profile       = args.globalFlag("profile");
    options.profileReport = args.globalFlag("profile-report");
    if (options.profile && options.mixed) {
        throw std::invalid_argument("--profile and --mixed exclude each other");
    }
    if (options.profileReport && !options.profile) {
        throw std::invalid_argument("--profile-report needs --profile");
    }
    const size_t last =
            *std::max_element(options.steps.begin(), options.steps.end());
    if (last > testkit::allWorkloads().size()) {
        throw std::invalid_argument(
                "steps must be 1 to "
                + std::to_string(testkit::allWorkloads().size()));
    }
    return options;
}

// The CPUs that this process may run on, in increasing order.
const std::vector<int>& allowedCpus()
{
    static const std::vector<int> cpus = [] {
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof(set), &set) != 0) {
            throw std::system_error(
                    errno, std::generic_category(), "sched_getaffinity");
        }
        std::vector<int> list;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &set)) {
                list.push_back(cpu);
            }
        }
        return list;
    }();
    return cpus;
}

// The CPU that thread t of every runPerThread() call runs on.
int cpuOfThread(size_t t)
{
    const std::vector<int>& cpus = allowedCpus();
    return cpus[t % cpus.size()];
}

void pinCallingThread(int cpu)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    const int error = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    if (error != 0) {
        throw std::system_error(
                error, std::generic_category(), "pthread_setaffinity_np");
    }
}

// Runs work(t) on threads 0 to threads - 1 and returns the wall time. Thread t
// runs on cpuOfThread(t) in every call, so it reads the pages that thread t of
// an earlier call wrote from that CPU's local memory. The clock starts after
// all threads exist, so the timing excludes thread creation. If work throws,
// the exception of the lowest thread that threw is rethrown after all threads
// finish.
template <typename Work>
double runPerThread(size_t threads, const Work& work)
{
    std::atomic<bool> go{ false };
    // An exception that leaves a std::thread calls std::terminate.
    std::vector<std::exception_ptr> errors(threads);
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (size_t t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            try {
                pinCallingThread(cpuOfThread(t));
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                work(t);
            } catch (...) {
                errors[t] = std::current_exception();
            }
        });
    }
    const auto start = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    for (std::thread& thread : pool) {
        thread.join();
    }
    const double seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
    for (const std::exception_ptr& error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
    return seconds;
}

// The distinct frames of one row. Frame i of the row is distinct frame
// i % raw.size(). A workload's frames all hold its frame size, and a mixed
// workload's frames hold the sizes of their parts.
struct FrameSet {
    std::vector<std::string> raw;
    std::vector<std::string> compressed;
    size_t count = 0;

    size_t rawBytes(size_t i) const
    {
        return raw[i % raw.size()].size();
    }

    size_t decodedBytes() const
    {
        size_t distinctBytes = 0;
        size_t headBytes     = 0;
        for (size_t i = 0; i < raw.size(); ++i) {
            distinctBytes += raw[i].size();
            headBytes += i < count % raw.size() ? raw[i].size() : 0;
        }
        return count / raw.size() * distinctBytes + headBytes;
    }
};

FrameSet makeFrameSet(
        const testkit::LadderStep& step,
        const testkit::EntropyCodecs& codecs,
        size_t totalMiB,
        size_t maxThreads)
{
    FrameSet set;
    set.count = std::max<size_t>(1, totalMiB * kMiB / step.frameBytes);
    const size_t distinct = std::min(set.count, kDistinctFrames);
    set.raw.resize(distinct);
    set.compressed.resize(distinct);
    const size_t builders = std::min(distinct, maxThreads);
    runPerThread(builders, [&](size_t t) {
        for (size_t i = t; i < distinct; i += builders) {
            set.raw[i] = testkit::generateFrame(step.spec, step.frameBytes, i);
            set.compressed[i] = testkit::compressStep(step, set.raw[i], codecs);
        }
    });
    return set;
}

// The frames that one thread decodes: frames first to first + frames - 1 of
// the row. Frame k starts at compressedOffsets[k] in `compressed` and at
// outputOffsets[k] in `outputs`.
struct ThreadFrames {
    size_t first = 0;
    std::vector<char> compressed;
    std::vector<size_t> compressedOffsets;
    std::vector<char> outputs;
    std::vector<size_t> outputOffsets;
    // Used by DCtxLifetime::thread.
    std::optional<openzl::DCtx> dctx;

    size_t frames() const
    {
        return compressedOffsets.size() - 1;
    }

    std::string_view frame(size_t k) const
    {
        return { compressed.data() + compressedOffsets[k],
                 compressedOffsets[k + 1] - compressedOffsets[k] };
    }

    poly::span<char> output(size_t k)
    {
        return { outputs.data() + outputOffsets[k],
                 outputOffsets[k + 1] - outputOffsets[k] };
    }
};

// Splits the row's frames over `threads` threads, in order, so that each
// thread decodes about the same number of bytes. A thread gets no frames when
// a frame is larger than a thread's share of the bytes. Each thread allocates
// and writes its own buffers, so it touches their pages first.
std::vector<ThreadFrames> placeFrames(const FrameSet& set, size_t threads)
{
    std::vector<size_t> decodedBefore(set.count + 1, 0);
    for (size_t i = 0; i < set.count; ++i) {
        decodedBefore[i + 1] = decodedBefore[i] + set.rawBytes(i);
    }
    // The first frame of thread t: the first frame that starts at or after t
    // threads' share of the bytes.
    const auto firstFrameOf = [&](size_t t) {
        const size_t bytes = static_cast<size_t>(
                static_cast<double>(decodedBefore.back()) * t / threads);
        return static_cast<size_t>(
                std::lower_bound(
                        decodedBefore.begin(), decodedBefore.end() - 1, bytes)
                - decodedBefore.begin());
    };
    std::vector<ThreadFrames> placed(threads);
    runPerThread(threads, [&](size_t t) {
        ThreadFrames& mine = placed[t];
        mine.first         = firstFrameOf(t);
        const size_t end   = t + 1 == threads ? set.count : firstFrameOf(t + 1);
        mine.compressedOffsets.push_back(0);
        mine.outputOffsets.push_back(0);
        for (size_t i = mine.first; i < end; ++i) {
            mine.compressedOffsets.push_back(
                    mine.compressedOffsets.back()
                    + set.compressed[i % set.compressed.size()].size());
            mine.outputOffsets.push_back(
                    mine.outputOffsets.back() + set.rawBytes(i));
        }
        mine.compressed.reserve(mine.compressedOffsets.back());
        for (size_t i = mine.first; i < end; ++i) {
            const std::string& frame =
                    set.compressed[i % set.compressed.size()];
            mine.compressed.insert(
                    mine.compressed.end(), frame.begin(), frame.end());
        }
        mine.outputs.assign(mine.outputOffsets.back(), '\0');
        mine.dctx.emplace();
    });
    return placed;
}

// The number in a sysfs file, if it can be read.
std::optional<size_t> readSysfsNumber(const std::string& path)
{
    std::ifstream file{ path };
    size_t value = 0;
    if (!(file >> value)) {
        return std::nullopt;
    }
    return value;
}

// The rank of each CPU of the host when the CPUs are sorted by package, then
// by core, then by CPU number, so the hardware threads of one core get
// adjacent ranks. Without a sysfs topology, the rank of a CPU is its number.
const std::vector<size_t>& cpuRanks()
{
    static const std::vector<size_t> ranks = [] {
        // (package, core, CPU) of every CPU.
        std::vector<std::tuple<size_t, size_t, size_t>> cpus;
        for (size_t cpu = 0;; ++cpu) {
            const std::string topology = "/sys/devices/system/cpu/cpu"
                    + std::to_string(cpu) + "/topology/";
            const auto package =
                    readSysfsNumber(topology + "physical_package_id");
            const auto core = readSysfsNumber(topology + "core_id");
            if (!package || !core) {
                break;
            }
            cpus.emplace_back(*package, *core, cpu);
        }
        std::sort(cpus.begin(), cpus.end());
        std::vector<size_t> byCpu(cpus.size());
        for (size_t rank = 0; rank < cpus.size(); ++rank) {
            byCpu[std::get<2>(cpus[rank])] = rank;
        }
        if (byCpu.empty()) {
            byCpu.resize(
                    static_cast<size_t>(
                            std::max(sysconf(_SC_NPROCESSORS_CONF), 1L)));
            std::iota(byCpu.begin(), byCpu.end(), size_t{ 0 });
        }
        return byCpu;
    }();
    return ranks;
}

// The pool slot of a CPU: the host's CPUs, in rank order, split into `slots`
// equal blocks. CPU c uses the slot of CPU c % 256, as folly's AccessSpreader
// does, because its stripe table covers 256 CPUs.
size_t poolSlotOf(int cpu, size_t slots)
{
    constexpr size_t kStripeTableCpus = 256;
    const std::vector<size_t>& ranks  = cpuRanks();
    const size_t rank =
            ranks[static_cast<size_t>(cpu) % kStripeTableCpus % ranks.size()];
    return rank * slots / ranks.size();
}

// DCtx objects shared by the threads of a row. Each slot caches one DCtx, and
// a thread uses the poolSlotOf() slot of the CPU that it runs on. If the slot
// is empty, a thread takes a DCtx from the backing stack, which one mutex
// guards, or makes a new one. A returned DCtx goes to the slot, and the DCtx
// that it replaces goes to the stack.
class DCtxPool {
   public:
    explicit DCtxPool(size_t slots) : slots_(slots) {}

    DCtxPool(const DCtxPool&)            = delete;
    DCtxPool& operator=(const DCtxPool&) = delete;

    ~DCtxPool()
    {
        for (Slot& slot : slots_) {
            delete slot.dctx.load();
        }
    }

    std::unique_ptr<openzl::DCtx> take(size_t slot)
    {
        std::unique_ptr<openzl::DCtx> dctx{ slots_[slot].dctx.exchange(
                nullptr) };
        if (dctx) {
            return dctx;
        }
        {
            const std::lock_guard<std::mutex> lock{ mutex_ };
            if (!stack_.empty()) {
                dctx = std::move(stack_.back());
                stack_.pop_back();
                return dctx;
            }
        }
        return std::make_unique<openzl::DCtx>();
    }

    void give(size_t slot, std::unique_ptr<openzl::DCtx> dctx)
    {
        std::unique_ptr<openzl::DCtx> replaced{ slots_[slot].dctx.exchange(
                dctx.release()) };
        if (replaced) {
            const std::lock_guard<std::mutex> lock{ mutex_ };
            stack_.push_back(std::move(replaced));
        }
    }

   private:
    // One slot per cache line, so that threads on different slots do not
    // write to the same line.
    struct alignas(64) Slot {
        std::atomic<openzl::DCtx*> dctx{ nullptr };
    };

    std::vector<Slot> slots_;
    std::mutex mutex_;
    std::vector<std::unique_ptr<openzl::DCtx>> stack_;
};

void decodeFrames(ThreadFrames& mine, DCtxLifetime lifetime)
{
    for (size_t k = 0; k < mine.frames(); ++k) {
        if (lifetime == DCtxLifetime::frame) {
            openzl::DCtx dctx;
            dctx.decompressSerial(mine.output(k), mine.frame(k));
        } else {
            mine.dctx->decompressSerial(mine.output(k), mine.frame(k));
        }
    }
}

void decodeFramesWithPool(ThreadFrames& mine, DCtxPool& pool, size_t slot)
{
    for (size_t k = 0; k < mine.frames(); ++k) {
        std::unique_ptr<openzl::DCtx> dctx = pool.take(slot);
        dctx->decompressSerial(mine.output(k), mine.frame(k));
        pool.give(slot, std::move(dctx));
    }
}

// Throws unless every output holds its raw frame, then zeroes the outputs so
// that the next run cannot pass on this run's bytes.
void checkAndClearOutputs(
        const std::string& name,
        const FrameSet& set,
        std::vector<ThreadFrames>& placed)
{
    for (ThreadFrames& mine : placed) {
        for (size_t k = 0; k < mine.frames(); ++k) {
            const std::string& raw = set.raw[(mine.first + k) % set.raw.size()];
            if (!std::equal(
                        raw.begin(),
                        raw.end(),
                        mine.outputs.begin() + mine.outputOffsets[k])) {
                throw std::runtime_error(
                        "frame " + std::to_string(mine.first + k) + " of "
                        + name + " decoded to different bytes");
            }
        }
        std::fill(mine.outputs.begin(), mine.outputs.end(), '\0');
    }
}

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    return values.size() % 2 == 1 ? values[middle]
                                  : (values[middle - 1] + values[middle]) / 2;
}

// frame_bytes is the mean decoded size of the row's frames.
void printRow(
        const char* backend,
        const char* dctx,
        const std::string& name,
        const FrameSet& set,
        size_t parallelism,
        std::vector<double> seconds)
{
    const size_t decodedBytes  = set.decodedBytes();
    const double medianSeconds = median(std::move(seconds));
    std::printf(
            "%s\t%s\t%s\t%zu\t%zu\t%zu\t%.4f\t%.2f\n",
            backend,
            dctx,
            name.c_str(),
            set.count,
            decodedBytes / set.count,
            parallelism,
            medianSeconds,
            static_cast<double>(decodedBytes) / kGiB / medianSeconds);
    std::fflush(stdout);
}

// Times and prints the CPU rows of one thread count: one row for each DCtx
// lifetime, with one pool row for each slot count.
void timeCpu(
        const Options& options,
        const std::string& name,
        const FrameSet& set,
        std::vector<ThreadFrames>& placed,
        size_t threads)
{
    const auto timeRow = [&](const std::string& dctx, const auto& decode) {
        std::vector<double> seconds;
        for (size_t i = 0; i < options.iterations; ++i) {
            seconds.push_back(runPerThread(threads, decode));
            checkAndClearOutputs(name, set, placed);
        }
        printRow("cpu", dctx.c_str(), name, set, threads, std::move(seconds));
    };
    for (const DCtxLifetime lifetime : options.dctx) {
        if (lifetime != DCtxLifetime::pool) {
            timeRow(lifetime == DCtxLifetime::frame ? "frame" : "thread",
                    [&](size_t t) { decodeFrames(placed[t], lifetime); });
            continue;
        }
        for (const size_t slots : options.poolSlots) {
            std::vector<size_t> slotOfThread(threads);
            for (size_t t = 0; t < threads; ++t) {
                slotOfThread[t] = poolSlotOf(cpuOfThread(t), slots);
            }
            DCtxPool pool{ slots };
            timeRow("pool-" + std::to_string(slots), [&](size_t t) {
                decodeFramesWithPool(placed[t], pool, slotOfThread[t]);
            });
        }
    }
}

// Warns when some threads get no frames, then times the row for `threads`
// threads.
void timeRows(
        const Options& options,
        const std::string& name,
        const FrameSet& set,
        size_t threads)
{
    std::vector<ThreadFrames> placed = placeFrames(set, threads);
    const auto busy                  = static_cast<size_t>(std::count_if(
            placed.begin(), placed.end(), [](const ThreadFrames& t) {
                return t.frames() > 0;
            }));
    if (busy < threads) {
        std::fprintf(
                stderr,
                "warning: only %zu of %zu threads have frames of %s\n",
                busy,
                threads,
                name.c_str());
    }
    timeCpu(options, name, set, placed, threads);
}

// Builds the frames of one workload and times its rows for every thread count.
void runStep(
        const Options& options,
        const testkit::LadderStep& step,
        const testkit::EntropyCodecs& codecs,
        size_t maxThreads)
{
    FrameSet set;
    try {
        set = makeFrameSet(step, codecs, options.totalMiB, maxThreads);
    } catch (const std::exception& e) {
        if (!options.frameBytes) {
            throw;
        }
        std::fprintf(
                stderr,
                "note: skipped %s, which cannot make frames of %zu "
                "bytes: %s\n",
                step.name.c_str(),
                step.frameBytes,
                e.what());
        return;
    }
    for (const size_t threads : options.threads) {
        timeRows(options, step.name, set, threads);
    }
}

// The frames of `frames`, repeated `copies` times. Throws
// std::invalid_argument if the frame count or the decoded or compressed
// bytes of all copies overflow size_t.
template <typename Frames>
FrameSet repeatedFrames(Frames& frames, size_t copies)
{
    const auto bytes = [](const auto& list) {
        size_t sum = 0;
        for (const auto& f : list) {
            sum += f.size();
        }
        return sum;
    };
    const size_t rawBytes        = bytes(frames.raw);
    const size_t compressedBytes = bytes(frames.compressed);
    if (copies > (SIZE_MAX - 1) / frames.raw.size()
        || (rawBytes > 0 && copies > SIZE_MAX / rawBytes)
        || (compressedBytes > 0 && copies > SIZE_MAX / compressedBytes)) {
        throw std::invalid_argument("--mixed-copies is too large");
    }
    FrameSet set;
    set.count      = frames.raw.size() * copies;
    set.raw        = std::move(frames.raw);
    set.compressed = std::move(frames.compressed);
    return set;
}

// Builds the frames of a mixed workload and times --mixed-copies copies of
// them for every thread count.
void runMixed(
        const Options& options,
        const testkit::MixedWorkload& mix,
        const EntropyChoice& entropy,
        size_t maxThreads)
{
    testkit::MixedFrames frames = testkit::makeMixedFrames(
            mix, /* seed */ 1, maxThreads, entropy.codecs);
    FrameSet set = repeatedFrames(frames, options.mixedCopies);
    for (const size_t threads : options.threads) {
        timeRows(options, mix.name + entropy.suffix, set, threads);
    }
}

// Errors from OpenZL span several lines, and a TSV field cannot.
std::string oneLine(std::string text)
{
    std::replace_if(
            text.begin(),
            text.end(),
            [](char c) { return c == '\n' || c == '\t' || c == '\r'; },
            ' ');
    return text;
}

// Writes one line for each profile row: its graph and sizes, the frames it
// got, and its error if it has none. total_frame_bytes adds up the row's
// frames, and target_frame_bytes is the size of one frame.
void writeProfileReport(
        const std::string& path,
        const std::vector<testkit::ProfileRow>& rows,
        const std::vector<testkit::ProfileRowResult>& results)
{
    std::ofstream out{ path };
    out << "row\tgraph\tdecoded_bytes\ttarget_frame_bytes\tframes\t"
           "total_frame_bytes\tentropy\tother_entropy_frames\t"
           "hint_fallback_frames\terror\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const testkit::ProfileRowResult& r = results.at(i);
        out << i << '\t' << oneLine(rows[i].graph) << '\t'
            << rows[i].decodedBytes << '\t'
            << (rows[i].frameBytes ? std::to_string(*rows[i].frameBytes) : "")
            << '\t' << r.frames << '\t' << r.frameBytes << '\t' << r.entropy
            << '\t' << r.otherEntropyFrames << '\t' << r.hintFallbackFrames
            << '\t' << oneLine(r.error) << '\n';
    }
    out.close();
    if (!out) {
        throw std::runtime_error("cannot write " + path);
    }
}

// Builds the frames of the profile and times --mixed-copies copies of them
// for every thread count. A row whose graph text does not parse, or whose
// root stream is typed, gets no frames and its reason in the report.
void runProfile(
        const Options& options,
        const std::vector<testkit::ProfileRow>& rows,
        const EntropyChoice& entropy,
        size_t maxThreads)
{
    std::vector<testkit::ProfileRowResult> results(rows.size());
    std::vector<testkit::ProfileRow> kept;
    std::vector<size_t> keptIndex;
    for (size_t i = 0; i < rows.size(); ++i) {
        try {
            // The timing loop decodes serial roots only.
            if (testkit::parseGraphText(rows[i].graph).type != 'b') {
                results[i].error =
                        "the root stream is typed; the benchmark decodes "
                        "serial roots only";
                continue;
            }
        } catch (const std::invalid_argument& e) {
            results[i].error = e.what();
            continue;
        }
        kept.push_back(rows[i]);
        keptIndex.push_back(i);
    }
    testkit::ProfileFrames frames = testkit::makeProfileFrames(
            kept, { .threads = maxThreads, .codecs = entropy.codecs });
    for (size_t k = 0; k < kept.size(); ++k) {
        results[keptIndex[k]] = frames.rows.at(k);
    }
    size_t failed = 0;
    for (const testkit::ProfileRowResult& r : results) {
        failed += r.error.empty() ? 0 : 1;
    }
    std::fprintf(
            stderr,
            "note: profile%s: %zu frames from %zu of %zu profile rows\n",
            entropy.suffix.c_str(),
            frames.compressed.size(),
            rows.size() - failed,
            rows.size());
    if (options.profileReport) {
        writeProfileReport(
                *options.profileReport + entropy.suffix, rows, results);
    }
    if (frames.compressed.empty()) {
        throw std::runtime_error("the profile has no frames");
    }
    FrameSet set = repeatedFrames(frames, options.mixedCopies);
    for (const size_t threads : options.threads) {
        timeRows(options, "profile" + entropy.suffix, set, threads);
    }
}

int run(const Options& options)
{
    std::printf(
            "backend\tdctx\tworkload\tframes\tframe_bytes\tparallelism\t"
            "median_s\tgib_per_s\n");
    const size_t maxThreads =
            *std::max_element(options.threads.begin(), options.threads.end());
    if (options.mixed) {
        for (const EntropyChoice& entropy : options.entropy) {
            runMixed(options, *options.mixed, entropy, maxThreads);
        }
        return 0;
    }
    if (options.profile) {
        const std::vector<testkit::ProfileRow> rows =
                testkit::readProfile(*options.profile);
        for (const EntropyChoice& entropy : options.entropy) {
            runProfile(options, rows, entropy, maxThreads);
        }
        return 0;
    }
    for (const size_t number : options.steps) {
        for (const EntropyChoice& entropy : options.entropy) {
            testkit::LadderStep step = testkit::allWorkloads()[number - 1];
            step.name += entropy.suffix;
            if (options.frameBytes) {
                step.frameBytes = *options.frameBytes;
            }
            runStep(options, step, entropy.codecs, maxThreads);
        }
    }
    return 0;
}

} // namespace
} // namespace openzl::gpu::bench

int main(int argc, char** argv)
{
    try {
        return openzl::gpu::bench::run(
                openzl::gpu::bench::parseOptions(argc, argv));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bench_nimble_frames: %s\n", e.what());
        return 1;
    }
}
