// Copyright (c) Meta Platforms, Inc. and affiliates.

import sample from './bundledSample.json';

/**
 * Represents the desktop app's bundled sample so UI can display it like
 * any other file. The backend reads the sample directly, so this placeholder
 * has no contents. Its `size` is overridden to match the installed file.
 *
 * Always pass this exact object. `inputForFile` recognizes it with `===`
 * and treats a copy as an ordinary file.
 */
export const BUNDLED_SAMPLE_PLACEHOLDER = new File([], sample.name);
Object.defineProperty(BUNDLED_SAMPLE_PLACEHOLDER, 'size', {value: sample.size});
