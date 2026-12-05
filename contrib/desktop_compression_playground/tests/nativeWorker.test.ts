// Copyright (c) Meta Platforms, Inc. and affiliates.

// @vitest-environment node

import {mkdtempSync, rmSync, truncateSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {afterEach, describe, expect, it} from 'vitest';
import type {RunMessage} from '../../../tools/web/compression_playground/src/benchmarkTypes.ts';
import {planJobs, run} from '../electron/native-worker.cjs';
import {
  FAKE_ZSTD_BENCHMARK,
  fakeZli,
  inputFile as fakeInput,
  removeFakeZlis,
  UNORDERED_CANDIDATES_ZLI,
} from './fakeZli.ts';

const zstdBenchmark = () => fakeZli(FAKE_ZSTD_BENCHMARK, 'zstd-benchmark');

let workDirectory: string | undefined;

afterEach(() => {
  removeFakeZlis();
  if (workDirectory !== undefined) {
    rmSync(workDirectory, {recursive: true, force: true});
    workDirectory = undefined;
  }
});

function inputFile(): string {
  workDirectory = mkdtempSync(join(tmpdir(), 'native-worker-test-'));
  const inputPath = join(workDirectory, 'input.bin');
  writeFileSync(inputPath, 'OpenZL compression playground sample data\n'.repeat(100));
  return inputPath;
}

type ResolvedRunConfig = Parameters<typeof planJobs>[0];

function config(compressors: ResolvedRunConfig['compressors'], path = '/tmp/sample.bin'): ResolvedRunConfig {
  return {input: {path}, iterations: 2, compressors};
}

describe('planJobs', () => {
  it('splits each row into one job per level, with the browser job ids', () => {
    const {jobs, rejected} = planJobs(
      config([
        {
          rowId: 1,
          compressor: 'OpenZL',
          levels: [6],
          profile: 'csv',
          training: {paretoFrontier: true, candidates: 10},
        },
        {rowId: 2, compressor: 'zstd', levels: [1, 3]},
      ]),
      4200,
    );

    expect(rejected).toEqual([]);
    expect(jobs).toEqual([
      {
        id: '1-OpenZL-6',
        rowId: 1,
        level: 6,
        iterations: 2,
        compressor: 'OpenZL',
        profile: 'csv',
        training: {paretoFrontier: true, candidates: 10},
      },
      {id: '2-zstd-1', rowId: 2, level: 1, iterations: 2, compressor: 'zstd'},
      {id: '2-zstd-3', rowId: 2, level: 3, iterations: 2, compressor: 'zstd'},
    ]);
  });

  it('rejects a row with no levels rather than dropping it', () => {
    const {jobs, rejected} = planJobs(config([{rowId: 4, compressor: 'gzip', levels: []}]), 4200);

    expect(jobs).toEqual([]);
    expect(rejected).toEqual([{rowId: 4, message: 'No levels selected'}]);
  });

  it('rejects a gzip row for an input of 2 GiB or more, and keeps the other rows', () => {
    const rows = config([
      {rowId: 1, compressor: 'gzip', levels: [1, 6]},
      {rowId: 2, compressor: 'zstd', levels: [3]},
    ]);

    expect(planJobs(rows, 2 ** 31 - 1).jobs.map((job) => job.id)).toEqual(['1-gzip-1', '1-gzip-6', '2-zstd-3']);
    const {jobs, rejected} = planJobs(rows, 2 ** 31);
    expect(jobs.map((job) => job.id)).toEqual(['2-zstd-3']);
    expect(rejected).toEqual([{rowId: 1, message: 'gzip can only benchmark an input smaller than 2 GiB'}]);
  });
});

describe('run', () => {
  it("posts the browser worker's messages in its order, and goes on past a job that fails", async () => {
    const messages: RunMessage[] = [];

    await run(
      {
        zliPath: join(tmpdir(), 'no-such-zli'),
        zstdBenchmarkPath: zstdBenchmark(),
        config: config(
          [
            {rowId: 1, compressor: 'OpenZL', levels: [6], profile: 'serial', training: null},
            {rowId: 2, compressor: 'zstd', levels: [3]},
            {rowId: 3, compressor: 'gzip', levels: [6]},
          ],
          inputFile(),
        ),
      },
      (message) => messages.push(message),
    );

    expect(messages.map((message) => message.type)).toEqual([
      'loading',
      'started',
      'failure',
      'result',
      'result',
      'finished',
    ]);
    expect(messages[1]).toEqual({type: 'started', totalJobs: 3, rejected: []});
    const failure = messages[2];
    expect(failure.type === 'failure' && failure.failure).toMatchObject({
      job: {id: '1-OpenZL-6'},
      candidate: null,
      message: expect.stringContaining('ENOENT'),
    });
    for (const message of messages.slice(3, 5)) {
      expect(message.type === 'result' && message.result).toMatchObject({
        candidate: null,
        iterations: 2,
        srcSize: 4200,
        ratio: expect.any(Number),
        compressMBps: expect.any(Number),
        decompressMBps: expect.any(Number),
      });
    }
  });

  it('steps through training, then sends each measurement as soon as it is made', async () => {
    const messages: RunMessage[] = [];
    await run(
      {
        zliPath: fakeZli(),
        zstdBenchmarkPath: zstdBenchmark(),
        config: config(
          [
            {
              rowId: 1,
              compressor: 'OpenZL',
              levels: [6],
              profile: 'serial',
              training: {paretoFrontier: true, candidates: 10},
            },
            {rowId: 2, compressor: 'gzip', levels: [5]},
          ],
          fakeInput('OpenZL '.repeat(1000)),
        ),
      },
      (message) => messages.push(message),
    );

    expect(
      messages.map((message) =>
        message.type === 'result' ? {result: message.result.job.id, candidate: message.result.candidate} : message,
      ),
    ).toEqual([
      {type: 'loading'},
      {type: 'started', totalJobs: 2, rejected: []},
      // The job's own progress through training, as zli's bar shows it.
      {type: 'step', fraction: 0},
      {type: 'step', fraction: 0.5},
      {type: 'step', fraction: 1},
      {result: '1-OpenZL-6', candidate: {index: 1, total: 1}},
      {result: '2-gzip-5', candidate: null},
      {type: 'finished'},
    ]);
  });

  it("sends each trained candidate's result in turn, best ratio first", async () => {
    const messages: RunMessage[] = [];
    await run(
      {
        zliPath: fakeZli(UNORDERED_CANDIDATES_ZLI),
        zstdBenchmarkPath: zstdBenchmark(),
        config: config(
          [
            {
              rowId: 1,
              compressor: 'OpenZL',
              levels: [1],
              profile: 'serial',
              training: {paretoFrontier: true, candidates: 10},
            },
          ],
          fakeInput(),
        ),
      },
      (message) => messages.push(message),
    );

    const results = messages.flatMap((message) => (message.type === 'result' ? [message.result] : []));
    expect(results.map(({candidate}) => candidate)).toEqual([1, 2, 3, 4].map((index) => ({index, total: 4})));
    expect(results.map(({serializedCompressor}) => serializedCompressor)).toEqual(
      ['1', '2', '3', '11'].map((bytes) => new TextEncoder().encode(bytes)),
    );
  });

  it('stops at a cancel rather than reporting it as a failed job', async () => {
    const controller = new AbortController();
    controller.abort(new Error('Benchmark cancelled'));
    const messages: RunMessage[] = [];

    await expect(
      run(
        {
          zliPath: fakeZli(),
          zstdBenchmarkPath: zstdBenchmark(),
          config: config([{rowId: 1, compressor: 'gzip', levels: [5]}], fakeInput()),
        },
        (message) => messages.push(message),
        {signal: controller.signal},
      ),
    ).rejects.toThrow('Benchmark cancelled');
    expect(messages.map((message) => message.type)).toEqual(['loading', 'started']);
  });

  it('rejects gzip for an input of 2 GiB or more before any job runs', async () => {
    const inputPath = inputFile();
    // Sparse, so the test does not write 2 GiB.
    truncateSync(inputPath, 2 ** 31);
    const messages: RunMessage[] = [];

    await run(
      {
        zliPath: fakeZli(),
        zstdBenchmarkPath: zstdBenchmark(),
        config: config([{rowId: 1, compressor: 'gzip', levels: [5]}], inputPath),
      },
      (message) => messages.push(message),
    );

    expect(messages).toEqual([
      {type: 'loading'},
      {
        type: 'started',
        totalJobs: 0,
        rejected: [{rowId: 1, message: 'gzip can only benchmark an input smaller than 2 GiB'}],
      },
      {type: 'finished'},
    ]);
  });

  it('measures zstd with zstd-benchmark and derives throughput from its timings', async () => {
    const messages: RunMessage[] = [];
    await run(
      {
        zliPath: fakeZli(),
        zstdBenchmarkPath: zstdBenchmark(),
        config: {
          input: {path: fakeInput(new Uint8Array(4000))},
          iterations: 5,
          compressors: [{rowId: 1, compressor: 'zstd', levels: [9]}],
        },
      },
      (message) => messages.push(message),
    );

    // 4000 bytes, 5 times: 20 kB in 2 ms to compress and 1 ms to decompress.
    const result = messages.find((message) => message.type === 'result');
    expect(result?.type === 'result' && result.result).toMatchObject({
      job: {id: '1-zstd-9'},
      srcSize: 4000,
      compressedSize: 9,
      ratio: 4000 / 9,
      compressMBps: 10,
      decompressMBps: 20,
    });
  });
});
