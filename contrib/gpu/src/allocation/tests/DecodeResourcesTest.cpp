// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "contrib/gpu/src/allocation/decode_resources.hpp"
#include "openzl/common/assertion.h"

namespace openzl::gpu {
namespace {

/// One output arena of 8 bytes and two workspace arenas, with a requirement in
/// each and a second one in the output.
AllocationLayout makeLayout(size_t outputAlignment = 1)
{
    return {
        .arenas = {
                { .arenaClass  = ArenaClass::Destination,
                  .finalOutput = 0,
                  .size        = 8,
                  .alignment   = outputAlignment },
                { .arenaClass = ArenaClass::StreamArena,
                  .size       = 64,
                  .alignment  = 256 },
                { .arenaClass = ArenaClass::StreamArena,
                  .size       = 32,
                  .alignment  = 256 },
        },
        .placements = {
                { .arenaIndex = 0, .offset = 0 },
                { .arenaIndex = 1, .offset = 0 },
                { .arenaIndex = 2, .offset = 0 },
                { .arenaIndex = 0, .offset = 4 },
        },
    };
}

/// Bytes that the workspace arenas of @c makeLayout take: the second one
/// starts at the first multiple of 256 after the 64 bytes of the first one.
constexpr size_t kWorkspaceSize = 256 + 32;

/// A workspace buffer for @c makeLayout. A variable of this type must be
/// declared with `alignas(256)`.
using Workspace = std::array<std::byte, kWorkspaceSize>;

/// The buffers of a decode with one final output in @p output, and the
/// workspace arenas in @p workspace_d.
DecodeBuffers buffersOf(
        const poly::span<std::byte>& output,
        poly::span<std::byte> workspace_d)
{
    return { .outputs = { &output, 1 }, .workspace_d = workspace_d };
}

template <typename T>
T valueOf(Result<T> result)
{
    EXPECT_FALSE(result.isError());
    return std::move(result).value();
}

TEST(DecodeResourcesTest, PlacesEachOutputInTheCallerBuffer)
{
    // This fails if a requirement in the output arena does not use the
    // caller's buffer at its offset.
    const AllocationLayout layout = makeLayout();
    std::vector<std::byte> output(8);
    alignas(256) Workspace workspace{};

    const DecodeResources resources =
            valueOf(DecodeResources::create(
                    layout,
                    buffersOf(
                            { output.data(), output.size() },
                            { workspace.data(), workspace.size() })));

    const ArenaAddresses addresses = resources.addresses();
    EXPECT_EQ(addresses.addressOf(0), output.data());
    EXPECT_EQ(addresses.addressOf(3), output.data() + 4);
}

TEST(DecodeResourcesTest, PlacesEachWorkspaceArenaInTheCallersWorkspace)
{
    // This fails if a workspace arena is outside the caller's workspace, or
    // if the two arenas overlap.
    const AllocationLayout layout = makeLayout();
    std::vector<std::byte> output(8);
    alignas(256) Workspace workspace{};

    const DecodeResources resources =
            valueOf(DecodeResources::create(
                    layout,
                    buffersOf(
                            { output.data(), output.size() },
                            { workspace.data(), workspace.size() })));

    const ArenaAddresses addresses = resources.addresses();
    EXPECT_EQ(addresses.addressOf(1), workspace.data());
    EXPECT_EQ(addresses.addressOf(2), workspace.data() + 256);
}

TEST(DecodeResourcesTest, RejectsAWorkspaceThatIsTooSmall)
{
    // This fails if create places the second arena past the end of the
    // workspace.
    const AllocationLayout layout = makeLayout();
    std::vector<std::byte> output(8);
    alignas(256) std::array<std::byte, kWorkspaceSize - 1> workspace{};

    const Result<DecodeResources> resources = DecodeResources::create(
            layout,
            buffersOf(
                    { output.data(), output.size() },
                    { workspace.data(), workspace.size() }));

    EXPECT_EQ(ZL_errorCode(resources.report()), ZL_ErrorCode_parameter_invalid);
}

TEST(DecodeResourcesTest, RejectsANullWorkspace)
{
    // A null workspace of the right size passes the size and alignment checks.
    // This fails if create accepts it and a kernel later writes through it.
    const AllocationLayout layout = makeLayout();
    std::vector<std::byte> output(8);

    const Result<DecodeResources> resources = DecodeResources::create(
            layout,
            buffersOf(
                    { output.data(), output.size() },
                    { static_cast<std::byte*>(nullptr), kWorkspaceSize }));

    EXPECT_EQ(ZL_errorCode(resources.report()), ZL_ErrorCode_parameter_invalid);
}

TEST(DecodeResourcesTest, RejectsAMisalignedWorkspace)
{
    // The workspace arenas of makeLayout need 256-byte alignment. This fails
    // if create accepts a workspace that starts one byte after such a
    // boundary.
    const AllocationLayout layout = makeLayout();
    std::vector<std::byte> output(8);
    alignas(256) std::array<std::byte, kWorkspaceSize + 1> storage{};

    const Result<DecodeResources> resources = DecodeResources::create(
            layout,
            buffersOf(
                    { output.data(), output.size() },
                    { storage.data() + 1, kWorkspaceSize }));

    EXPECT_EQ(ZL_errorCode(resources.report()), ZL_ErrorCode_parameter_invalid);
}

TEST(DecodeResourcesTest, AcceptsNoWorkspaceForALayoutWithoutWorkspaceArenas)
{
    // A decode whose streams all go to caller buffers needs no workspace, and
    // its caller passes an empty buffer with no address. This fails if create
    // rejects that buffer.
    const AllocationLayout full = makeLayout();
    const AllocationLayout layout{
        .arenas     = { full.arenas[0] },
        .placements = { { .arenaIndex = 0, .offset = 0 } },
    };
    std::vector<std::byte> output(8);

    const DecodeResources resources =
            valueOf(DecodeResources::create(
                    layout,
                    buffersOf(
                            { output.data(), output.size() },
                            { static_cast<std::byte*>(nullptr),
                              size_t{ 0 } })));

    EXPECT_EQ(resources.addresses().addressOf(0), output.data());
}

TEST(DecodeResourcesTest, KeepsItsAddressesAcrossAMove)
{
    // ASan fails this if a view still points into the moved-from object, as it
    // would if the addresses used inline storage.
    const AllocationLayout layout = makeLayout();
    std::vector<std::byte> output(8);
    alignas(256) Workspace workspace{};
    auto source = std::make_unique<DecodeResources>(
            valueOf(DecodeResources::create(
                    layout,
                    buffersOf(
                            { output.data(), output.size() },
                            { workspace.data(), workspace.size() }))));
    const ArenaAddresses view = source->addresses();

    const DecodeResources moved{ std::move(*source) };
    source.reset();

    const ArenaAddresses expected = moved.addresses();
    for (size_t i = 0; i < layout.placements.size(); ++i) {
        EXPECT_EQ(view.addressOf(i), expected.addressOf(i))
                << "placement " << i;
    }
}

TEST(DecodeResourcesTest, RejectsAnOutputThatIsTooSmall)
{
    const AllocationLayout layout = makeLayout();
    std::vector<std::byte> output(7);
    alignas(256) Workspace workspace{};

    const Result<DecodeResources> resources = DecodeResources::create(
            layout,
            buffersOf(
                    { output.data(), output.size() },
                    { workspace.data(), workspace.size() }));

    EXPECT_EQ(
            ZL_errorCode(resources.report()),
            ZL_ErrorCode_dstCapacity_tooSmall);
}

TEST(DecodeResourcesTest, RejectsAMisalignedOutput)
{
    const AllocationLayout layout = makeLayout(4);
    std::vector<std::byte> output(16);
    std::byte* const misaligned = output.data() + 1;
    alignas(256) Workspace workspace{};

    const Result<DecodeResources> resources = DecodeResources::create(
            layout,
            buffersOf(
                    { misaligned, 8 }, { workspace.data(), workspace.size() }));

    EXPECT_EQ(ZL_errorCode(resources.report()), ZL_ErrorCode_parameter_invalid);
}

TEST(DecodeResourcesTest, RejectsANullOutput)
{
    // A null address passes the alignment check. This fails if create accepts
    // it and a kernel later writes through it.
    const AllocationLayout layout = makeLayout();
    alignas(256) Workspace workspace{};

    const Result<DecodeResources> resources = DecodeResources::create(
            layout,
            buffersOf(
                    { static_cast<std::byte*>(nullptr), 8 },
                    { workspace.data(), workspace.size() }));

    EXPECT_EQ(ZL_errorCode(resources.report()), ZL_ErrorCode_parameter_invalid);
}

TEST(DecodeResourcesTest, PlacesEachFinalOutputInItsOwnBuffer)
{
    // A decode of several frames has one final output per frame. This fails if
    // a second output arena gets the first caller buffer.
    AllocationLayout layout = makeLayout();
    layout.arenas.push_back(
            { .arenaClass  = ArenaClass::Destination,
              .finalOutput = 1,
              .size        = 4 });
    layout.placements.push_back({ .arenaIndex = 3, .offset = 0 });
    std::vector<std::byte> first(8);
    std::vector<std::byte> second(4);
    const poly::span<std::byte> outputs[] = {
        { first.data(), first.size() },
        { second.data(), second.size() },
    };
    alignas(256) Workspace workspace{};

    const DecodeResources resources =
            valueOf(DecodeResources::create(
                    layout,
                    { .outputs     = outputs,
                      .workspace_d = { workspace.data(), workspace.size() } }));

    const ArenaAddresses addresses = resources.addresses();
    EXPECT_EQ(addresses.addressOf(0), first.data());
    EXPECT_EQ(addresses.addressOf(4), second.data());
}

TEST(DecodeResourcesTest, RejectsAFinalOutputWithoutABuffer)
{
    // Without this check, the second output arena gets no address, and the
    // error appears later, when a kernel writes through it.
    AllocationLayout layout = makeLayout();
    layout.arenas.push_back(
            { .arenaClass  = ArenaClass::Destination,
              .finalOutput = 1,
              .size        = 4 });
    std::vector<std::byte> output(8);
    alignas(256) Workspace workspace{};

    const Result<DecodeResources> resources = DecodeResources::create(
            layout,
            buffersOf(
                    { output.data(), output.size() },
                    { workspace.data(), workspace.size() }));

    EXPECT_EQ(ZL_errorCode(resources.report()), ZL_ErrorCode_parameter_invalid);
}

TEST(DecodeResourcesTest, RejectsStringLengthsInACallerBuffer)
{
    // DecodeBuffers holds the data of each final output only.
    AllocationLayout layout = makeLayout();
    layout.arenas.push_back(
            { .arenaClass  = ArenaClass::Destination,
              .finalOutput = 0,
              .region      = StreamRegion::StringLengths,
              .size        = 4 });
    std::vector<std::byte> output(8);
    alignas(256) Workspace workspace{};

    const Result<DecodeResources> resources = DecodeResources::create(
            layout,
            buffersOf(
                    { output.data(), output.size() },
                    { workspace.data(), workspace.size() }));

    EXPECT_EQ(
            ZL_errorCode(resources.report()),
            ZL_ErrorCode_temporaryLibraryLimitation);
}

TEST(PlaceAlignedTest, PlacesTheBytesAtTheNextMultipleOfTheAlignment)
{
    // This fails if placeAligned pads an offset that is already aligned, or
    // moves the end to the start of the bytes instead of past them.
    size_t end = 10;
    EXPECT_EQ(ZL_validResult(placeAligned(4, 8, end)), 16);
    EXPECT_EQ(end, 20);
    EXPECT_EQ(ZL_validResult(placeAligned(8, 4, end)), 20);
    EXPECT_EQ(end, 28);
}

TEST(PlaceAlignedTest, RejectsAnEndThatDoesNotFitInSizeT)
{
    // The padding overflows in the first case and the bytes in the second.
    // This fails if an overflow returns success, or changes the end.
    size_t end = std::numeric_limits<size_t>::max();
    EXPECT_EQ(
            ZL_errorCode(placeAligned(0, 8, end)),
            ZL_ErrorCode_integerOverflow);
    EXPECT_EQ(end, std::numeric_limits<size_t>::max());
    end = std::numeric_limits<size_t>::max() - 2;
    EXPECT_EQ(
            ZL_errorCode(placeAligned(4, 1, end)),
            ZL_ErrorCode_integerOverflow);
    EXPECT_EQ(end, std::numeric_limits<size_t>::max() - 2);
}

TEST(PlaceAlignedTest, RejectsAnAlignmentThatIsNotAPowerOfTwo)
{
    // The alignments come from the decoder's own layouts, so a bad one is a
    // library bug. Core aborts on a logicError in builds with asserts and
    // returns it in other builds. This fails if placeAligned accepts an
    // alignment of 0 or one that is not a power of two, which computes a wrong
    // offset, or if it changes the end after the error.
    size_t end = 10;
#if ZL_ENABLE_ASSERT
    EXPECT_DEATH((void)placeAligned(4, 0, end), "not a power of two");
    EXPECT_DEATH((void)placeAligned(4, 6, end), "not a power of two");
#else
    EXPECT_EQ(ZL_errorCode(placeAligned(4, 0, end)), ZL_ErrorCode_logicError);
    EXPECT_EQ(ZL_errorCode(placeAligned(4, 6, end)), ZL_ErrorCode_logicError);
    EXPECT_EQ(end, 10);
#endif
}

TEST(WorkspaceSizeTest, SizesOnlyTheWorkspaceArenas)
{
    // The output arena of makeLayout asks for 512-byte alignment here. This
    // fails if the size or the alignment of the workspace counts it, or if a
    // layout without workspace arenas needs a workspace.
    const AllocationLayout layout = makeLayout(512);
    const AllocationLayout outputOnly{
        .arenas     = { layout.arenas[0] },
        .placements = { { .arenaIndex = 0, .offset = 0 } },
    };

    EXPECT_EQ(ZL_validResult(workspaceSizeOf(layout)), kWorkspaceSize);
    EXPECT_EQ(workspaceAlignmentOf(layout), 256u);
    EXPECT_EQ(ZL_validResult(workspaceSizeOf(outputOnly)), 0u);
    EXPECT_EQ(workspaceAlignmentOf(outputOnly), 1u);
}

} // namespace
} // namespace openzl::gpu
