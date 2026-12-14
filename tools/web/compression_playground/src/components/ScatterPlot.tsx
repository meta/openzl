// Copyright (c) Meta Platforms, Inc. and affiliates.

import {useMemo, useState} from 'react';
import {Box, Text, chakra, useToken} from '@chakra-ui/react';
import {
  CartesianGrid,
  DefaultZIndexes,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type {CompressorName} from '../compressors.ts';
import type {Candidate, JobResult, OpenZlBenchmarkJob} from '../benchmarkTypes.ts';
import {
  buildAxis,
  buildSeries,
  chartAxisScales,
  formatRatioTick,
  formatSpeedTick,
  type ChartScale,
  type ChartPoint,
  type Series,
  type SpeedAxis,
} from '../charts.ts';
import {formatRatio, formatSpeed, measurementKey} from '../measurements.ts';
import {CODEC_COLOR} from '../theme.ts';

/**
 * recharts hands `fill` and `stroke` to SVG, which cannot resolve a token
 * name. A semantic token with dark variants resolves to its CSS variable
 * rather than to a value, though, and SVG does take one of those -- so the
 * charts still follow the scheme instead of carrying their own hex.
 */
function useChartColors() {
  const [openzl, zstd, gzip, line, label, surface] = useToken('colors', [
    CODEC_COLOR.OpenZL,
    CODEC_COLOR.zstd,
    CODEC_COLOR.gzip,
    'pg.border',
    'pg.faint',
    'pg.surface',
  ]);
  const codec = useMemo(
    () => ({OpenZL: openzl, zstd, gzip}) satisfies Record<CompressorName, string>,
    [openzl, zstd, gzip],
  );
  return {codec, line, label, surface};
}

/** Browsers start the download asynchronously after `click()`, so revoking immediately can cancel it. */
const REVOKE_DOWNLOAD_URL_DELAY_MS = 30_000;

function getTrainedCompressorFileName(job: OpenZlBenchmarkJob, candidate: Candidate): string {
  return `${job.profile}-trained-${String(candidate.index)}.zlc`;
}

function downloadCompressor(serializedCompressor: Uint8Array, job: OpenZlBenchmarkJob, candidate: Candidate) {
  const url = URL.createObjectURL(new Blob([new Uint8Array(serializedCompressor)]));
  const link = document.createElement('a');
  link.href = url;
  link.download = getTrainedCompressorFileName(job, candidate);
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), REVOKE_DOWNLOAD_URL_DELAY_MS);
}

/** The `zli compress` flags that reproduce a point: a trained candidate runs from its downloaded file. */
function getZliCommand(job: OpenZlBenchmarkJob, candidate: Candidate | null): string {
  const compressor = candidate === null ? `--profile ${job.profile}` : '--compressor <trained-compressor>';
  const level = candidate === null ? ` --level ${String(job.level)}` : ``;
  return `zli compress <input> ${compressor}${level}`;
}

function PointTooltip({
  active,
  payload,
  results,
  onPointerInside,
}: {
  active?: boolean;
  payload?: {payload: ChartPoint}[];
  results: readonly JobResult[];
  onPointerInside: (inside: boolean) => void;
}) {
  const point = payload?.[0]?.payload;
  if (active !== true || point === undefined) {
    return null;
  }
  const result = results.find((one) => measurementKey(one) === point.key);
  const job = result?.job.compressor === 'OpenZL' ? result.job : null;
  const candidate = result?.candidate ?? null;
  const serializedCompressor = result?.serializedCompressor;
  const downloadable = job !== null && candidate !== null && serializedCompressor !== undefined;
  return (
    <Box
      role="group"
      aria-label={point.label}
      bg="pg.surface"
      borderWidth="1px"
      borderColor="pg.border"
      borderRadius="6px"
      px="10px"
      py="6px"
      boxShadow="sm"
      onMouseEnter={() => {
        onPointerInside(true);
      }}
      onMouseLeave={() => {
        onPointerInside(false);
      }}>
      <Text fontSize="12px" fontWeight="bold" color="pg.ink" m={0}>
        {point.label}
      </Text>
      <Text fontSize="12px" color="pg.secondary" m={0} whiteSpace="nowrap">
        {formatRatio(point.y)} at {formatSpeed(point.x)}
      </Text>
      {job !== null && (candidate === null || downloadable) && (
        <Text
          fontSize="12px"
          fontFamily="mono"
          color="pg.secondary"
          m={0}
          mt="4px"
          whiteSpace="nowrap"
          userSelect="text">
          {getZliCommand(job, candidate)}
        </Text>
      )}
      {downloadable && (
        <chakra.button
          type="button"
          mt="4px"
          fontSize="12px"
          color="pg.accent"
          textDecoration="underline"
          cursor="pointer"
          onClick={() => {
            downloadCompressor(serializedCompressor, job, candidate);
          }}>
          Download compressor
        </chakra.button>
      )}
    </Box>
  );
}

/** The point for `key` and the codec whose colour it takes, if it is plotted. */
function findPoint(
  series: ReadonlyMap<string, Series>,
  key: string | null,
): {point: ChartPoint; compressor: CompressorName} | null {
  for (const one of series.values()) {
    const point = one.points.find((candidate) => candidate.key === key);
    if (point !== undefined) {
      return {point, compressor: one.compressor};
    }
  }
  return null;
}

/**
 * The plot itself, and the only part of the charts that needs recharts.
 * `highlighted` is the `measurementKey` of the table row or chart point under
 * the pointer. `onHighlight` hears the key of the point under the pointer, or
 * null once it leaves. `hidden` holds the codecs switched off in the legend.
 */
export default function ScatterPlot({
  results,
  axis,
  highlighted,
  onHighlight,
  hidden,
  scale,
}: {
  results: readonly JobResult[];
  axis: SpeedAxis;
  highlighted: string | null;
  onHighlight?: (key: string | null) => void;
  hidden: ReadonlySet<CompressorName>;
  scale: ChartScale;
}) {
  const {codec, line, label, surface} = useChartColors();
  const [pointerInTooltip, setPointerInTooltip] = useState(false);
  // recharts remounts a series' points whenever the series renders again, and
  // a point swapped out under the pointer never hears it leave. A highlight
  // only adds to what is drawn, so the series do not render again for one.
  const {series, layers} = useMemo(() => {
    const tickStyle = {fill: label, fontSize: 11};
    const shown = results.filter((result) => !hidden.has(result.job.compressor));
    const series = buildSeries(shown, axis);
    const {x: xScale, y: yScale} = chartAxisScales(scale);
    const points = [...series.values()].flatMap((one) => one.points);
    const xAxis = buildAxis(
      points.map((point) => point.x),
      xScale,
    );
    const yAxis = buildAxis(
      points.map((point) => point.y),
      yScale,
    );
    const layers = (
      <>
        <CartesianGrid stroke={line} strokeDasharray="3 3" />
        <XAxis
          type="number"
          dataKey="x"
          scale={xScale}
          domain={[...xAxis.domain]}
          ticks={[...xAxis.ticks]}
          tickFormatter={formatSpeedTick}
          tick={tickStyle}
          stroke={line}
        />
        <YAxis
          type="number"
          dataKey="y"
          scale={yScale}
          domain={[...yAxis.domain]}
          ticks={[...yAxis.ticks]}
          tickFormatter={formatRatioTick}
          tick={tickStyle}
          stroke={line}
          width={44}
        />
        {[...series.entries()].map(([key, one]) => (
          <Scatter
            key={key}
            name={one.compressor}
            data={[...one.points]}
            fill={codec[one.compressor]}
            line={one.points.length > 1 ? {stroke: codec[one.compressor], strokeWidth: 1.5} : false}
            onMouseEnter={(item) => onHighlight?.((item.payload as ChartPoint).key)}
            onMouseLeave={() => onHighlight?.(null)}
          />
        ))}
      </>
    );
    return {series, layers};
  }, [results, axis, hidden, onHighlight, codec, line, label, scale]);
  const spot = findPoint(series, highlighted);

  return (
    <ResponsiveContainer width="100%" height="100%">
      <ScatterChart
        margin={{top: 8, right: 12, bottom: 4, left: 0}}
        onMouseLeave={() => {
          setPointerInTooltip(false);
        }}>
        {layers}
        <Tooltip
          content={<PointTooltip results={results} onPointerInside={setPointerInTooltip} />}
          cursor={false}
          active={pointerInTooltip || undefined}
          offset={0}
          wrapperStyle={{pointerEvents: 'auto', zIndex: 1}}
        />
        {spot !== null && <ReferenceLine x={spot.point.x} strokeDasharray="3 3" />}
        {spot !== null && <ReferenceLine y={spot.point.y} strokeDasharray="3 3" />}
        {/* Drawn again on top of every series, so a point under its neighbours
            still shows. The ring is the card's colour, to part it from them.
            A reference dot, unlike another series, leaves the others' points
            alone, and it lets the pointer through to the point beneath, which
            would otherwise hear a leave as soon as the ring covers it. */}
        {spot !== null && (
          <ReferenceDot
            x={spot.point.x}
            y={spot.point.y}
            zIndex={DefaultZIndexes.scatter + 1}
            shape={({cx, cy}) => (
              <circle
                className="highlighted-point"
                cx={cx}
                cy={cy}
                r={7}
                fill={codec[spot.compressor]}
                stroke={surface}
                strokeWidth={2.5}
                pointerEvents="none"
              />
            )}
          />
        )}
      </ScatterChart>
    </ResponsiveContainer>
  );
}
