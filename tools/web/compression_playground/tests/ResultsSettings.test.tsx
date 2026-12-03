// Copyright (c) Meta Platforms, Inc. and affiliates.

// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import {afterEach, describe, expect, it} from 'vitest';
import {cleanup, fireEvent, render, screen, waitFor} from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import {ChakraProvider} from '@chakra-ui/react';
import ResultsPanel from '../src/components/ResultsPanel.tsx';
import {playgroundSystem} from '../src/theme.ts';
import type {JobResult} from '../src/benchmarkTypes.ts';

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

function renderPanel() {
  return render(
    <ChakraProvider value={playgroundSystem}>
      <ResultsPanel runState={{status: 'completed', results, failures: []}} />
    </ChakraProvider>,
  );
}

describe('ResultsSettings', () => {
  it('defaults to semi-log and keeps the display control in Settings', async () => {
    renderPanel();
    expect(screen.queryByRole('combobox', {name: 'Chart axes'})).not.toBeInTheDocument();
    expect(screen.getAllByText('Compression ratio (linear)')).toHaveLength(2);
    expect(screen.getByText('Compress MB/s (log)')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', {name: 'Settings'}));
    const axes = await screen.findByRole('combobox', {name: 'Chart axes'});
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
