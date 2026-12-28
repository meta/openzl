// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <filesystem>

#include "cli/args/ArgsUtils.h"
#include "cli/utils/util.h"

#include "custom_parsers/dependency_registration.h"

#include "tools/io/InputFile.h"
#include "tools/logger/Logger.h"

namespace openzl {
namespace cli {

using std::filesystem::file_type;
using namespace openzl::tools::logger;

void checkOutput(const std::string& path, bool force)
{
    const auto filetype = std::filesystem::status(path).type();
    if (filetype == file_type::none) {
        std::string msg = "Could not stat output file '" + path + "'";
        throw InvalidArgsException(msg);
    }
    bool shouldAllowOverwriting = filetype == file_type::block
            || filetype == file_type::character || filetype == file_type::fifo
            || filetype == file_type::socket;

    if (filetype != file_type::not_found && !shouldAllowOverwriting && !force) {
        throw InvalidArgsException(
                "Output file already exists. Use --force to overwrite.");
    }
}

namespace {
bool isSameFile(const std::string& a, const std::string& b)
{
    std::error_code ec;
    if (std::filesystem::equivalent(a, b, ec)) {
        return true;
    }
    // equivalent() fails when a path doesn't exist yet (e.g. the output).
    const auto ca = std::filesystem::weakly_canonical(a, ec);
    if (ec) {
        return false;
    }
    const auto cb = std::filesystem::weakly_canonical(b, ec);
    return !ec && ca == cb;
}
} // namespace

void checkTraceOutput(
        const std::string& tracePath,
        const std::string& inputPath,
        const std::string& outputPath)
{
    // Devices such as /dev/null can be named more than once.
    std::error_code ec;
    const auto type = std::filesystem::status(tracePath, ec).type();
    if (!ec && type != file_type::regular && type != file_type::not_found) {
        return;
    }
    if (isSameFile(tracePath, inputPath)) {
        throw InvalidArgsException(
                "--trace must not name the input file '" + inputPath + "'");
    }
    if (isSameFile(tracePath, outputPath)) {
        throw InvalidArgsException(
                "--trace must not name the output file '" + outputPath + "'");
    }
}

std::unique_ptr<Compressor> createCompressorFromArgs(
        const ProfileArgs& profileArgs,
        const std::optional<std::string>& compressorPath,
        poly::string_view bundleData)
{
    if (profileArgs.name() && compressorPath) {
        throw InvalidArgsException(
                "Both compressor profile and serialized compressor specified. Please provide only one.");
    }

    std::unique_ptr<Compressor> compressor;
    if (profileArgs.name()) {
        if (profileArgs.chunkSize()) {
            const auto profileName = profileArgs.name().value();
            const auto profile     = compressProfiles().find(profileName);
            if (profile != compressProfiles().end()
                && !profile->second->supportsChunkSize) {
                Logger::log(
                        INFO,
                        "Profile '" + profileName
                                + "' does not support --chunk-size; ignoring the flag.");
            }
        }
        compressor = util::createCompressorFromProfile(profileArgs);
    } else if (compressorPath) {
        auto compressorInput =
                std::make_shared<tools::io::InputFile>(compressorPath.value());
        compressor = custom_parsers::createCompressorFromSerialized(
                compressorInput->contents(), bundleData);
    } else {
        throw InvalidArgsException(
                "No compressor profile or serialized compressor specified.");
    }

    /* Apply the command-line level after profile creation so it overrides the
     * profile's compression level. */
    if (profileArgs.requestedCompressionLevel()) {
        compressor->setParameter(
                CParam::CompressionLevel,
                profileArgs.requestedCompressionLevel().value());
    }
    return compressor;
}
} // namespace cli
} // namespace openzl
