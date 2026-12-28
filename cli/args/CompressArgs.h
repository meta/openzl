// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <memory>
#include <optional>
#include <string>

#include "openzl/cpp/Compressor.hpp"

#include "tools/io/Input.h"
#include "tools/io/Output.h"

#include "cli/args/ArgsUtils.h"
#include "cli/args/GlobalArgs.h"
#include "cli/utils/util.h"
#include "tools/io/InputFile.h"
#include "tools/io/OutputFile.h"

namespace openzl::cli {

struct CompressArgs : public GlobalArgs, public ProfileArgs {
    static void addArgs(arg::ArgParser& parser)
    {
        // Add the command
        parser.addCommand(Cmd::COMPRESS, "compress", 'c');

        // Add the args
        parser.addCommandPositional(cmd(), kInput, "Input file path.");
        parser.addCommandFlag(cmd(), kOutput, 'o', true, "Output file path.");
        parser.addCommandFlag(
                cmd(), kForce, 'f', false, "Overwrite output file.");
        parser.addCommandFlag(
                cmd(),
                kCompressor,
                'c',
                true,
                "Compress with the given serialized compressor file.");
        parser.addCommandFlag(
                cmd(),
                kLevel,
                'l',
                true,
                "Compression level (default: 6; higher favors compression "
                "ratio).");
        parser.addCommandFlag(
                cmd(),
                kTrainInline,
                0,
                false,
                "Train the compressor on the input file before compressing.");
        parser.addCommandFlag(
                cmd(),
                kTrainInlineTestLimit,
                0,
                true,
                // "Lime limit spent on inline training, in seconds, for
                // testing."
                "");
        parser.addCommandFlag(
                cmd(),
                kTrace,
                0,
                true,
                "Record a trace of the compression to be visualized with streamdump. Writes a CBOR file to the provided path.");
        parser.addCommandFlag(
                cmd(),
                kTraceStreamsDir,
                0,
                true,
                "Directory to write trace streamdump to.");
        parser.addCommandFlag(
                cmd(),
                kStrict,
                0,
                false,
                "Enforce strict mode compression. Fail on errors instead of falling back to generic compression.");
        parser.addCommandFlag(
                cmd(),
                kNoStreamPreview,
                0,
                false,
                "Omit stream preview data from the trace CBOR output. Requires --trace.");
        parser.addCommandFlag(
                cmd(),
                kStoreOnExpansion,
                0,
                false,
                "Enable anti-inflation guard (replace expanding chunks with STORE). This is the default.");
        parser.addCommandFlag(
                cmd(),
                kNoStoreOnExpansion,
                0,
                false,
                "Disable anti-inflation guard (do not replace expanding chunks with STORE).");
        parser.addCommandFlag(
                cmd(),
                kDictBundle,
                'D',
                true,
                "Path to a fat dict bundle (.zd) file to load for compression.");
    }

    explicit CompressArgs(const arg::ParsedArgs& parsed)
            : GlobalArgs(parsed), ProfileArgs(parsed)
    {
        // Create the compressor
        auto bundlePath = parsed.cmdFlag(cmd(), kDictBundle);
        if (bundlePath) {
            tools::io::InputFile bundleInput(bundlePath.value());
            dictBundleData = bundleInput.contents();
        }
        setVerbosityLevel(verbosity);
        const auto levelArg = parsed.cmdFlag(cmd(), kLevel);
        if (levelArg) {
            compressionLevel = util::checkedstoiExact(levelArg.value());
            setRequestedCompressionLevel(compressionLevel.value());
        }
        setCompressor(createCompressorFromArgs(
                *this, parsed.cmdFlag(cmd(), kCompressor), dictBundleData));

        // Get the input and output files
        auto inputPath = parsed.cmdPositional(cmd(), kInput);
        auto outputPath =
                parsed.cmdFlag(cmd(), kOutput).value_or(inputPath + ".zl");
        checkOutput(outputPath, parsed.cmdHasFlag(cmd(), kForce));
        input  = std::make_unique<tools::io::InputFile>(std::move(inputPath));
        output = std::make_unique<tools::io::OutputFile>(std::move(outputPath));

        trainInline = parsed.cmdHasFlag(cmd(), kTrainInline);
        if (parsed.cmdHasFlag(cmd(), kTrainInlineTestLimit)) {
            trainInlineTestLimit = util::checkedstoul(
                    parsed.cmdFlag(cmd(), kTrainInlineTestLimit).value());
        }

        if (parsed.cmdHasFlag(cmd(), kTrace)) {
            auto path = parsed.cmdFlag(cmd(), kTrace).value();
            checkTraceOutput(
                    path,
                    std::string(input->name()),
                    std::string(output->name()));
            traceOutput = std::make_shared<tools::io::OutputFile>(path);
        }

        traceStreamsDir = parsed.cmdFlag(cmd(), kTraceStreamsDir);
        strict          = parsed.cmdHasFlag(cmd(), kStrict);
        streamPreview   = !parsed.cmdHasFlag(cmd(), kNoStreamPreview);

        if (!streamPreview && !traceOutput) {
            throw InvalidArgsException(
                    "--no-stream-preview requires --trace to be specified.");
        }
        if (parsed.cmdHasFlag(cmd(), kNoStoreOnExpansion)) {
            storeOnExpansion = false;
        } else if (parsed.cmdHasFlag(cmd(), kStoreOnExpansion)) {
            storeOnExpansion = true;
        }
    }

    static Cmd cmd()
    {
        return Cmd::COMPRESS;
    }

    std::shared_ptr<tools::io::Input> input;
    std::shared_ptr<tools::io::Output> output;

    bool trainInline{};
    poly::optional<size_t> trainInlineTestLimit;

    std::shared_ptr<tools::io::Output> traceOutput;
    std::optional<std::string> traceStreamsDir;
    bool strict           = false;
    bool streamPreview    = true;
    bool storeOnExpansion = true;
    std::optional<int> compressionLevel;
    std::string dictBundleData;

   private:
    inline static const std::string kInput      = "input";
    inline static const std::string kOutput     = "output";
    inline static const std::string kForce      = "force";
    inline static const std::string kCompressor = "compressor";
    inline static const std::string kLevel      = "level";

    inline static const std::string kVerbose     = "verbose";
    inline static const std::string kRecursive   = "recursive";
    inline static const std::string kTrainInline = "train-inline";
    inline static const std::string kTrainInlineTestLimit =
            "train-inline-test-limit";
    inline static const std::string kTrace            = "trace";
    inline static const std::string kTraceStreamsDir  = "trace-streams-dir";
    inline static const std::string kStrict           = "strict";
    inline static const std::string kNoStreamPreview  = "no-stream-preview";
    inline static const std::string kStoreOnExpansion = "store-on-expansion";
    inline static const std::string kNoStoreOnExpansion =
            "no-store-on-expansion";
    inline static const std::string kDictBundle = "dict-bundle";
};

} // namespace openzl::cli
