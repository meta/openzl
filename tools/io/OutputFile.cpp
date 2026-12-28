// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "tools/io/OutputFile.h"
#include "tools/io/IOException.h"
#include "tools/logger/Logger.h"

#include <cerrno>
#include <fstream>
#include <string>
#include <system_error>

namespace openzl::tools::io {

using namespace openzl::tools::logger;

namespace {
// err.code().message() only says "iostream error"; errno, when the failed
// system call set it, says what went wrong (e.g. "No space left on device").
std::string errorMessage(const std::system_error& err)
{
    if (errno != 0) {
        return std::system_category().message(errno);
    }
    return err.code().message();
}
} // namespace

OutputFile::OutputFile(std::string filename) : filename_(std::move(filename)) {}

poly::string_view OutputFile::name() const
{
    return filename_;
}

void OutputFile::open()
{
    static constexpr auto bits = std::ofstream::badbit | std::ofstream::failbit
            | std::ofstream::eofbit;
    os_.emplace();
    os_->exceptions(bits);
    try {
        os_->open(filename_, std::ios::binary);
    } catch (const std::system_error&) {
        os_.reset();
        throw IOException(
                "Failed to open output file '" + filename_
                + "': " + std::system_category().message(errno));
    }
}

void OutputFile::close()
{
    if (!os_) {
        return;
    }
    // Close explicitly: the ofstream destructor swallows the error from
    // flushing buffered bytes, so a failed final write would go unnoticed.
    errno = 0;
    try {
        os_->close();
    } catch (const std::system_error& err) {
        const auto message = errorMessage(err);
        os_.reset();
        throw IOException(
                "Failed to close output file '" + filename_ + "': " + message);
    }
    os_.reset();
}

void OutputFile::write(poly::string_view contents)
{
    Logger::log_c(VERBOSE1, "Writing to output file '%s'", filename_.c_str());
    if (!os_) {
        open();
    }

    errno = 0;
    try {
        os_->write(contents.data(), contents.size());
        // Flush so a write error is reported here, also for callers that
        // never call close() and leave the stream to its destructor.
        os_->flush();
    } catch (const std::system_error& err) {
        throw IOException(
                "Failed to write to output file '" + filename_
                + "': " + errorMessage(err));
    }
}

std::ostream& OutputFile::get_ostream()
{
    return os_.value();
}

} // namespace openzl::tools::io
