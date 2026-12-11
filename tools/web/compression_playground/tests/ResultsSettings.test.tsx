// Copyright (c) Meta Platforms, Inc. and affiliates.

// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import {afterEach, beforeAll, describe, expect, it} from 'vitest';
import {cleanup, fireEvent, render, screen, waitFor} from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import {ChakraProvider} from '@chakra-ui/react';
import ResultsPanel from '../src/components/ResultsPanel.tsx';
import {playgroundSystem} from '../src/theme.ts';
import type {BenchmarkJob, JobResult, RunState} from '../src/benchmarkTypes.ts';

/** jsdom reports every element as 0x0, and recharts plots nothing into that. */
beforeAll(() => {
  Object.defineProperty(HTMLElement.prototype, 'clientWidth', {configurable: true, value: 400});
  Object.defineProperty(HTMLElement.prototype, 'clientHeight', {configurable: true, value: 200});
  Object.defineProperty(HTMLElement.prototype, 'getBoundingClientRect', {
    configurable: true,
    value: () => ({width: 400, height: 200, top: 0, left: 0, bottom: 200, right: 400, x: 0, y: 0}),
  });
});

afterEach(cleanup);

const results: JobResult[] = [
  {
    iterations: 1,
    srcSize: 1000,
    compressedSize: 100,
    ratio: 10,
    compressMs: 1,
    decompressMs: 1,
    compressMBps: 100,
    decompressMBps: 200,
    candidate: null,
    job: {id: 'zstd-1', rowId: 1, compressor: 'zstd', level: 1, iterations: 1},
  },
];

function result(job: Partial<BenchmarkJob> & Pick<BenchmarkJob, 'compressor'>, metrics: Partial<JobResult>): JobResult {
  return {
    iterations: 1,
    srcSize: 5_000_000,
    compressedSize: 100,
    ratio: 10,
    compressMs: 1,
    decompressMs: 1,
    compressMBps: 100,
    decompressMBps: 200,
    candidate: null,
    ...metrics,
    job: {
      id: `${job.compressor}-${String(job.level ?? 1)}`,
      rowId: 1,
      level: 1,
      iterations: 1,
      profile: 'serial',
      training: null,
      ...job,
    } as BenchmarkJob,
  };
}

const TRAINED_JOB = {
  id: 'trained-1',
  compressor: 'OpenZL',
  rowId: 1,
  training: {paretoFrontier: true, candidates: 6},
} as const;

const RESULTS = [
  result(TRAINED_JOB, {candidate: {index: 1, total: 3}, ratio: 20, compressMBps: 30, decompressMBps: 300}),
  result(TRAINED_JOB, {candidate: {index: 2, total: 3}, ratio: 12, compressMBps: 90, decompressMBps: 500}),
  result(TRAINED_JOB, {candidate: {index: 3, total: 3}, ratio: 6, compressMBps: 250, decompressMBps: 900}),
  result({compressor: 'zstd', rowId: 2, level: 3}, {ratio: 4, compressMBps: 400, decompressMBps: 1200}),
  result({compressor: 'gzip', rowId: 3, level: 3}, {ratio: 11, compressMBps: 60, decompressMBps: 550}),
  result({compressor: 'OpenZL', rowId: 4}, {ratio: 5, compressMBps: 300, decompressMBps: 1000}),
];

function renderPanel(runState: RunState = {status: 'completed', results, failures: []}) {
  return render(
    <ChakraProvider value={playgroundSystem}>
      <ResultsPanel runState={runState} />
    </ChakraProvider>,
  );
}

async function renderPlotted(results: readonly JobResult[] = RESULTS) {
  const rendered = renderPanel({status: 'completed', results, failures: []});
  await waitFor(() => {
    expect(rendered.container.querySelectorAll('.recharts-scatter-symbol').length).toBeGreaterThan(0);
  });
  return rendered;
}

const RATIO = 'Minimum compression ratio (×)';
const COMPRESS = 'Minimum compression speed (MB/s)';
const DECOMPRESS = 'Minimum decompression speed (MB/s)';

async function openSettings() {
  await userEvent.click(screen.getByRole('button', {name: 'Settings'}));
  await screen.findByRole('dialog', {name: /settings/i});
}

function trainedRows() {
  return screen.queryAllByRole('row', {name: /trained · serial/});
}

describe('ResultsSettings', () => {
  it('defaults to semi-log and keeps the display control in Settings', async () => {
    renderPanel();
    expect(screen.queryByRole('combobox', {name: 'Chart axes'})).not.toBeInTheDocument();
    expect(screen.getAllByText('Compression ratio (linear)')).toHaveLength(2);
    expect(screen.getByText('Compress MB/s (log)')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', {name: 'Settings'}));
    const axes = await screen.findByRole('combobox', {name: 'Chart axes'});
    expect(screen.getAllByRole('spinbutton')).toHaveLength(3);
    expect(axes).toHaveTextContent('Semi-log');
    fireEvent.click(axes);
    expect((await screen.findAllByRole('option')).map((option) => option.textContent)).toEqual([
      'Log-log',
      'Linear',
      'Semi-log',
    ]);
    fireEvent.click(screen.getByRole('option', {name: 'Linear'}));
    await waitFor(() => expect(axes).toHaveTextContent('Linear'));
    expect(screen.getByText('Compress MB/s (linear)')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', {name: 'Reset'}));
    await waitFor(() => expect(axes).toHaveTextContent('Semi-log'));
    expect(screen.getByText('Compress MB/s (log)')).toBeInTheDocument();
    expect(screen.getAllByText('Compression ratio (linear)')).toHaveLength(2);
    fireEvent.click(screen.getByRole('button', {name: 'Close settings'}));
    await waitFor(() => expect(axes).not.toBeVisible());
    expect(screen.getByRole('button', {name: 'Settings'})).toHaveFocus();
  });

  it('supports keyboard selection and Escape without changing measurements', async () => {
    const user = userEvent.setup();
    renderPanel();
    const settings = screen.getByRole('button', {name: 'Settings'});
    settings.focus();
    await user.keyboard('{Enter}');
    const axes = await screen.findByRole('combobox', {name: 'Chart axes'});
    await user.click(axes);
    const listbox = await screen.findByRole('listbox');
    await waitFor(() => expect(listbox).toHaveFocus());
    await user.keyboard('{Home}{Enter}');
    await waitFor(() => expect(axes).toHaveTextContent('Log-log'));
    expect(screen.getAllByText('Compression ratio (log)')).toHaveLength(2);
    expect(screen.getByRole('row', {name: /zstd/})).toBeInTheDocument();
    await user.keyboard('{Escape}');
    await waitFor(() => expect(settings).toHaveFocus());
  });
});

describe('measurement filters', () => {
  it('updates the table and both charts as each minimum is set', async () => {
    const {container} = await renderPlotted();
    const charts = [...container.querySelectorAll('.recharts-wrapper')];
    const segments = (chart: Element) => [...chart.querySelectorAll('.recharts-scatter-line path')];
    const grey = (chart: Element) => chart.querySelectorAll('.recharts-scatter-symbol path[fill-opacity="0.35"]');

    fireEvent.mouseEnter(screen.getByRole('row', {name: /#3/}));
    await waitFor(() => expect(container.querySelectorAll('.highlighted-point')).toHaveLength(2));
    await openSettings();
    expect(screen.getByRole('spinbutton', {name: RATIO})).toHaveValue(null);
    fireEvent.change(screen.getByRole('spinbutton', {name: RATIO}), {target: {value: '10'}});
    expect(trainedRows()).toHaveLength(2);
    expect(screen.queryByRole('row', {name: /zstd/})).not.toBeInTheDocument();
    expect(screen.getByRole('row', {name: /gzip/})).toBeInTheDocument();
    expect(screen.getAllByRole('row', {name: /OpenZL/})).toHaveLength(2);
    expect(container.querySelectorAll('.highlighted-point')).toHaveLength(0);
    await waitFor(() => {
      for (const chart of charts) {
        expect(grey(chart)).toHaveLength(3);
        expect(chart.querySelectorAll('.recharts-reference-line')).toHaveLength(1);
      }
      const [solid, dashed] = segments(charts[0]);
      expect(solid).not.toHaveAttribute('stroke-dasharray');
      expect(dashed).toHaveAttribute('stroke-dasharray', '4 3');
      expect(dashed.getAttribute('d')?.split('L')[0]).toBe(`M${solid.getAttribute('d')?.split('L')[1]}`);
    });

    fireEvent.change(screen.getByRole('spinbutton', {name: COMPRESS}), {target: {value: '50'}});
    expect(trainedRows()).toHaveLength(1);
    expect(screen.getByRole('row', {name: /#2/})).toBeInTheDocument();
    await waitFor(() => {
      expect(charts[0].querySelectorAll('.recharts-reference-line')).toHaveLength(2);
      expect(charts[1].querySelectorAll('.recharts-reference-line')).toHaveLength(1);
    });

    fireEvent.change(screen.getByRole('spinbutton', {name: DECOMPRESS}), {target: {value: '600'}});
    expect(trainedRows()).toHaveLength(0);
    expect(screen.queryByRole('row', {name: /gzip/})).not.toBeInTheDocument();
    await waitFor(() => {
      for (const chart of charts) {
        expect(grey(chart)).toHaveLength(6);
        expect(chart.querySelectorAll('.recharts-reference-line')).toHaveLength(2);
        expect(segments(chart)).toHaveLength(2);
        for (const segment of segments(chart)) {
          expect(segment).toHaveAttribute('stroke-dasharray', '4 3');
        }
      }
    });
  });

  it('clears all three minimums and restores the default chart axes on Reset', async () => {
    await renderPlotted();
    await openSettings();
    const axis = screen.getByRole('combobox', {name: 'Chart axes'});
    const inputs = [RATIO, COMPRESS, DECOMPRESS].map((name) => screen.getByRole('spinbutton', {name}));
    for (const [index, value] of ['10', '50', '400'].entries()) {
      fireEvent.change(inputs[index], {target: {value}});
    }
    await userEvent.click(axis);
    await userEvent.click(await screen.findByRole('option', {name: 'Linear'}));
    expect(await screen.findByText('Compress MB/s (linear)')).toBeInTheDocument();
    expect(trainedRows()).toHaveLength(1);

    fireEvent.click(screen.getByRole('button', {name: 'Reset'}));
    expect(axis).toHaveTextContent('Semi-log');
    for (const input of inputs) {
      expect(input).toHaveValue(null);
    }
    expect(trainedRows()).toHaveLength(3);
  });

  it('greys cut measurements out and lets a zero-count codec hide its points', async () => {
    const {container} = await renderPlotted();
    await openSettings();
    fireEvent.change(screen.getByRole('spinbutton', {name: RATIO}), {target: {value: '10'}});

    await waitFor(() => {
      expect(container.querySelectorAll('.recharts-scatter-symbol')).toHaveLength(12);
    });
    expect(screen.getByRole('button', {name: 'OpenZL, 2 points'})).toBeInTheDocument();
    expect(screen.getByRole('button', {name: 'gzip, 1 point'})).toBeInTheDocument();
    const zstd = screen.getByRole('button', {name: 'zstd, 0 points'});
    await userEvent.click(screen.getByRole('button', {name: 'Close settings'}));
    await userEvent.click(zstd);
    expect(zstd).toHaveAttribute('aria-pressed', 'false');
    await waitFor(() => expect(container.querySelectorAll('.recharts-scatter-symbol')).toHaveLength(10));
  });

  it('forgets the minimums once the next run clears the results', async () => {
    const {rerender} = renderPanel({status: 'completed', results: RESULTS, failures: []});
    await openSettings();
    fireEvent.change(screen.getByRole('spinbutton', {name: RATIO}), {target: {value: '10'}});
    expect(trainedRows()).toHaveLength(2);

    const panel = (runState: RunState) => (
      <ChakraProvider value={playgroundSystem}>
        <ResultsPanel runState={runState} />
      </ChakraProvider>
    );
    rerender(panel({status: 'loading'}));
    rerender(panel({status: 'completed', results: RESULTS, failures: []}));
    await openSettings();
    expect(screen.getByRole('spinbutton', {name: RATIO})).toHaveValue(null);
    expect(trainedRows()).toHaveLength(3);
  });
});
