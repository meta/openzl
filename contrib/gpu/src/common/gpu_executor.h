// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <stddef.h>

#include "openzl/zl_portability.h" // ZL_NOEXCEPT_FUNC_PTR

#ifdef __cplusplus
extern "C" {
#endif

/** One task of a parallel loop, called once for each task index. */
typedef void (*ZL_GPU_Task)(void* taskState, size_t taskIndex)
        ZL_NOEXCEPT_FUNC_PTR;

/**
 * Runs the independent host work of a GPU decompression on the caller's
 * threads.
 *
 * `parallelFor` must call `task(taskState, i)` exactly once for each `i` below
 * `numTasks`, and return after every call has returned. It can run the calls
 * on any threads, in any order, and at the same time. A task does not throw
 * and does not wait for another task.
 */
typedef struct {
    /// Passed back to `parallelFor`.
    void* opaque;
    void (*parallelFor)(
            void* opaque,
            ZL_GPU_Task task,
            void* taskState,
            size_t numTasks);
} ZL_GPU_Executor;

#ifdef __cplusplus
}
#endif
