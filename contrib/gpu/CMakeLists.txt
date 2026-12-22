# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.

# openzl_gpu plans and runs decodes against the Device interface and needs no
# GPU toolkit. Each runtime backend is an optional library on top of it.
include(CheckLanguage)
check_language(CUDA)
if (CMAKE_CUDA_COMPILER)
    set(openzl_gpu_cuda_default ON)
else()
    set(openzl_gpu_cuda_default OFF)
endif()
option(OPENZL_GPU_CUDA "Build the CUDA backend of the GPU decoder"
    ${openzl_gpu_cuda_default})

# Every source under src/ joins a library, except sources in a tests/
# directory (they go into a test binary) or a bench/ directory (each
# benchmark has its own main() and needs its own add_executable).
# RELATIVE keeps the checkout path out of the filters below.
file(GLOB_RECURSE gpu_all_sources CONFIGURE_DEPENDS
    RELATIVE "${CMAKE_CURRENT_LIST_DIR}"
    "${CMAKE_CURRENT_LIST_DIR}/src/*.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/*.cu")

# CUDA backend sources are .cu files and files named cuda_* or *_cuda.*.
set(gpu_cuda_source_regex "(\\.cu$|/cuda_[^/]*$|_cuda\\.[^/]*$)")
# A test needs the CUDA backend if it is a .cu file, or if it includes a CUDA
# header, a .cuh header, or a backend header named like the sources above.
set(gpu_cuda_include_regex
    "#include [<\"]([^>\"]*/)?(cuda[^>\"/]*|[^>\"/]*_cuda\\.[a-z]+|[^>\"]*\\.cuh)[>\"]")

set(gpu_sources ${gpu_all_sources})
list(FILTER gpu_sources EXCLUDE REGEX "/(tests|bench)/")
set(gpu_core_sources ${gpu_sources})
list(FILTER gpu_core_sources EXCLUDE REGEX "${gpu_cuda_source_regex}")
add_library(openzl_gpu ${gpu_core_sources})
target_link_libraries(openzl_gpu PUBLIC openzl openzl_cpp)
apply_openzl_compile_options_to_target(openzl_gpu)

if (OPENZL_GPU_CUDA)
    # CMake picks the oldest architecture that nvcc supports when this is
    # unset. The BF16 kernels need sm_80 or newer. This default builds the
    # portable tokenize path; pass -DCMAKE_CUDA_ARCHITECTURES=100 (or a list
    # containing 100, such as "80;100") with CUDA 13 or newer to include the
    # Blackwell sector-store tokenize kernels.
    if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 80)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    # The CUDA device calls cudaStreamGetDevice, which CUDA 12.8 added.
    find_package(CUDAToolkit 12.8 REQUIRED)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

    set(gpu_cuda_sources ${gpu_sources})
    list(FILTER gpu_cuda_sources INCLUDE REGEX "${gpu_cuda_source_regex}")
    add_library(openzl_gpu_cuda ${gpu_cuda_sources})
    # CMake links the static CUDA runtime into every target with .cu sources,
    # so openzl_gpu_cuda must use the same one. Two runtimes in one binary do
    # not share kernel registrations or device state.
    target_link_libraries(openzl_gpu_cuda
        PUBLIC openzl_gpu CUDA::cudart_static)
    apply_openzl_compile_options_to_target(openzl_gpu_cuda)

    add_executable(bench_decode_bf16
        src/codecs/float_deconstruct/bench/bench_decode_bf16.cu
    )
    target_link_libraries(bench_decode_bf16 PRIVATE openzl_gpu_cuda)

    add_executable(bench_decode_tokenize
        src/codecs/tokenize/bench/bench_decode_tokenize.cu
    )
    target_link_libraries(bench_decode_tokenize PRIVATE openzl_gpu_cuda)

    if (OPENZL_BUILD_BENCHMARKS)
        add_executable(bench_decode_transpose_split
            src/codecs/transpose_split/bench/bench_decode_transpose_split.cu
        )
        target_link_libraries(bench_decode_transpose_split PRIVATE openzl_gpu_cuda)
    endif()

    add_executable(bench_decode_bitpack EXCLUDE_FROM_ALL
        src/codecs/bitpack/bench/bench_decode_bitpack.cu
        src/codecs/bitpack/tests/bitpack_test_frames.cpp
    )
    target_link_libraries(bench_decode_bitpack PRIVATE openzl_gpu_cuda)
    apply_openzl_compile_options_to_target(bench_decode_bitpack)
endif()

# The Nimble frame benchmark makes its frames with testkit, which links the
# OpenZL test support library. That library exists only when tests are on.
if (OPENZL_BUILD_BENCHMARKS AND TARGET openzl_test_support AND TARGET arg)
    find_package(Threads REQUIRED)
    file(GLOB testkit_library_sources CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_LIST_DIR}/testkit/*.cpp")
    add_executable(bench_nimble_frames
        src/decompress/bench/bench_nimble_frames.cpp
        ${testkit_library_sources}
    )
    target_link_libraries(bench_nimble_frames
        PRIVATE openzl_gpu openzl openzl_cpp openzl_test_support arg libzstd
            Threads::Threads
    )
    apply_openzl_compile_options_to_target(bench_nimble_frames)
endif()

if (OPENZL_BUILD_TESTS)
    set(gpu_test_sources ${gpu_all_sources})
    list(FILTER gpu_test_sources INCLUDE REGEX "/tests/")
    # Buck-only: an NVRTC test embeds headers with #embed and links NVRTC,
    # which this build provides for neither test binary.
    list(FILTER gpu_test_sources EXCLUDE REGEX "NvrtcTest\\.cpp$")
    # A file in tests/ without a TEST of its own is a helper, such as a frame
    # factory, and joins both test binaries unless it needs CUDA.
    set(gpu_core_test_sources)
    set(gpu_cuda_test_sources)
    set(gpu_shared_test_sources)
    foreach(test_source IN LISTS gpu_test_sources)
        set(needs_cuda OFF)
        if (test_source MATCHES "\\.cu$")
            set(needs_cuda ON)
        else()
            file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/${test_source}"
                cuda_includes REGEX "${gpu_cuda_include_regex}")
            if (cuda_includes)
                set(needs_cuda ON)
            endif()
        endif()
        file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/${test_source}"
            test_cases REGEX "^TEST(_F|_P)?\\(")
        if (needs_cuda)
            list(APPEND gpu_cuda_test_sources ${test_source})
        elseif (test_cases)
            list(APPEND gpu_core_test_sources ${test_source})
        else()
            list(APPEND gpu_shared_test_sources ${test_source})
        endif()
    endforeach()

    file(GLOB testkit_sources CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_LIST_DIR}/testkit/*.cpp")
    file(GLOB testkit_test_sources CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_LIST_DIR}/testkit/tests/*.cpp")
    add_executable(test_openzl_gpu
        ${gpu_core_test_sources} ${gpu_shared_test_sources}
        ${testkit_sources} ${testkit_test_sources})
    target_link_libraries(test_openzl_gpu
        PRIVATE openzl_gpu openzl_test_support libzstd GTest::gtest_main
    )
    apply_openzl_compile_options_to_target(test_openzl_gpu)
    gtest_discover_tests(test_openzl_gpu)

    if (OPENZL_GPU_CUDA)
        add_executable(test_openzl_gpu_cuda
            ${gpu_cuda_test_sources} ${gpu_shared_test_sources}
            ${testkit_sources})
        target_link_libraries(test_openzl_gpu_cuda
            PRIVATE openzl_gpu_cuda openzl_test_support libzstd GTest::gtest_main
        )
        apply_openzl_compile_options_to_target(test_openzl_gpu_cuda)
        # These tests need a GPU, so the label lets a machine without one skip
        # them with ctest -LE cuda.
        gtest_discover_tests(test_openzl_gpu_cuda PROPERTIES LABELS cuda)
    endif()
endif()
