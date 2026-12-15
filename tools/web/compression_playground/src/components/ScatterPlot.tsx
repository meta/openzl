// Copyright (c) Meta Platforms, Inc. and affiliates.

import {Fragment, useMemo, useState} from 'react';
import {Box, HStack, Text, chakra, useToken} from '@chakra-ui/react';
import {LuDownload} from 'react-icons/lu';
import {
  CartesianGrid,
  Cell,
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
  type AxisScale,
  type ChartScale,
  type ChartPoint,
  type Series,
  type SpeedAxis,
} from '../charts.ts';
import {formatRatio, formatSpeed, measurementKey, type CandidateMinimums} from '../measurements.ts';
import {CODEC_COLOR} from '../theme.ts';

/**
 * recharts hands `fill` and `stroke` to SVG, which cannot resolve a token
 * name. A semantic token with dark variants resolves to its CSS variable
 * rather than to a value, though, and SVG does take one of those -- so the
 * charts still follow the scheme instead of carrying their own hex.
 */
function useChartColors() {
  const [openzl, zstd, gzip, line, label, surface, cut] = useToken('colors', [
    CODEC_COLOR.OpenZL,
    CODEC_COLOR.zstd,
    CODEC_COLOR.gzip,
    'pg.border',
    'pg.faint',
    'pg.surface',
    'pg.muted',
  ]);
  const codec = useMemo(
    () => ({OpenZL: openzl, zstd, gzip}) satisfies Record<CompressorName, string>,
    [openzl, zstd, gzip],
  );
  return {codec, line, label, surface, cut};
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

/** A log axis's midpoint is the geometric mean of its ends. */
function axisMidpoint([low, high]: readonly [number, number], scale: AxisScale): number {
  return scale === 'log' ? Math.sqrt(low * high) : (low + high) / 2;
}

function PointTooltip({
  active,
  payload,
  results,
  xDomain,
  yDomain,
  xScale,
  yScale,
  onPointerInside,
}: {
  active?: boolean;
  payload?: {payload: ChartPoint}[];
  results: readonly JobResult[];
  xDomain: readonly [number, number];
  yDomain: readonly [number, number];
  xScale: AxisScale;
  yScale: AxisScale;
  onPointerInside: (inside: boolean) => void;
}) {
  const point = payload?.[0]?.payload;
  if (active !== true || point === undefined) {
    return null;
  }
  const measured = results.find((one) => measurementKey(one) === point.key);
  if (measured === undefined) {
    return null;
  }
  const job = measured.job.compressor === 'OpenZL' ? measured.job : null;
  const candidate = measured.candidate;
  const serializedCompressor = measured.serializedCompressor;
  const downloadable = job !== null && candidate !== null && serializedCompressor !== undefined;
  const metrics = [
    ['Ratio', formatRatio(measured.ratio)],
    ['Compress speed', formatSpeed(measured.compressMBps)],
    ['Decompress speed', formatSpeed(measured.decompressMBps)],
  ];
  // Opens away from the middle vertically, so it covers the edge rather than
  // other points, and toward it horizontally, so it stays inside the plot.
  // The caret is 10px wide and inset 12px, so shifting the card 17px puts the caret on the point.
  const above = point.y >= axisMidpoint(yDomain, yScale);
  const right = point.x < axisMidpoint(xDomain, xScale);
  return (
    <Box
      role="group"
      aria-label={point.label}
      data-placement={above ? 'above' : 'below'}
      data-align={right ? 'start' : 'end'}
      display="flex"
      flexDirection={above ? 'column' : 'column-reverse'}
      transform={`translate(${right ? '-17px' : 'calc(-100% + 17px)'}, ${above ? '-100%' : '0'})`}
      pointerEvents="auto"
      onMouseEnter={() => {
        onPointerInside(true);
      }}
      onMouseLeave={() => {
        onPointerInside(false);
      }}>
      <Box
        bg="pg.surface"
        borderWidth="1px"
        borderColor="pg.border"
        borderRadius="6px"
        boxShadow="sm"
        fontSize="12px"
        maxW="220px">
        <HStack gap="6px" px="10px" py="6px">
          <Box
            boxSize="8px"
            flexShrink={0}
            borderRadius="full"
            bg={CODEC_COLOR[measured.job.compressor]}
            aria-hidden="true"
          />
          <Text fontWeight="bold" color="pg.ink" m={0}>
            {point.label}
          </Text>
        </HStack>
        <Box borderTopWidth="1px" borderColor="pg.border" px="10px" py="6px">
          {metrics.map(([label, value]) => (
            <HStack key={label} justify="space-between" gap="16px">
              <Text color="pg.secondary" m={0}>
                {label}
              </Text>
              <Text fontWeight="bold" color="pg.ink" m={0}>
                {value}
              </Text>
            </HStack>
          ))}
          {point.belowMinimums && (
            <Text color="pg.muted" m={0} mt="4px">
              Below the minimums
            </Text>
          )}
        </Box>
        {downloadable && (
          <Box borderTopWidth="1px" borderColor="pg.border" px="10px" py="6px">
            <chakra.button
              type="button"
              display="inline-flex"
              alignItems="center"
              gap="4px"
              color="pg.accent"
              textDecoration="underline"
              cursor="pointer"
              onClick={() => {
                downloadCompressor(serializedCompressor, job, candidate);
              }}>
              <LuDownload aria-hidden />
              Download trained compressor
            </chakra.button>
          </Box>
        )}
        {job !== null && (candidate === null || downloadable) && (
          <Box borderTopWidth="1px" borderColor="pg.border" px="10px" py="6px">
            <Text
              color="pg.muted"
              fontSize="11px"
              fontWeight="bold"
              textTransform="uppercase"
              letterSpacing="0.04em"
              m={0}
              mb="4px">
              Run this yourself
            </Text>
            <Text
              fontFamily="mono"
              color="pg.ink"
              bg="pg.canvas"
              borderRadius="4px"
              px="8px"
              py="6px"
              m={0}
              userSelect="text">
              {getZliCommand(job, candidate)
                .split(' ')
                .map((part, index) => (
                  <Fragment key={index}>
                    {index > 0 && ' '}
                    <chakra.span whiteSpace="nowrap">{part}</chakra.span>
                  </Fragment>
                ))}
            </Text>
          </Box>
        )}
      </Box>
      <Box
        boxSize="10px"
        mx="12px"
        alignSelf={right ? 'flex-start' : 'flex-end'}
        {...(above
          ? {mt: '-6px', borderRightWidth: '1px', borderBottomWidth: '1px'}
          : {mb: '-6px', borderLeftWidth: '1px', borderTopWidth: '1px'})}
        bg="pg.surface"
        borderColor="pg.border"
        transform="rotate(45deg)"
      />
    </Box>
  );
}

interface LinePoint {
  x: number | null;
  y: number | null;
}

function CodecLine({
  points = [],
  measurements,
  color,
}: {
  points?: readonly LinePoint[];
  measurements: readonly ChartPoint[];
  color: string;
}) {
  return (
    <g fill="none" stroke={color} strokeWidth={1.5} pointerEvents="none">
      {measurements.slice(1).map((end, index) => {
        const start = measurements[index];
        const a = points[index];
        const b = points[index + 1];
        if (a?.x == null || a.y == null || b?.x == null || b.y == null) {
          return null;
        }
        return (
          <path
            key={end.key}
            d={`M${String(a.x)},${String(a.y)}L${String(b.x)},${String(b.y)}`}
            strokeDasharray={start.belowMinimums || end.belowMinimums ? '4 3' : undefined}
          />
        );
      })}
    </g>
  );
}

/** The point for `key` and the codec whose colour it takes, if it is plotted. */
function findPoint(
  series: ReadonlyMap<string, Series>,
  key: string | null,
): {point: ChartPoint; compressor: CompressorName} | null {
  for (const one of series.values()) {
    const point = one.points.find((candidate) => candidate.key === key && !candidate.belowMinimums);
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
 * Measurements below `minimums` are grey. A segment touching a filtered
 * point is dashed, and each minimum on an axis gets its own reference line.
 */
export default function ScatterPlot({
  results,
  axis,
  highlighted,
  onHighlight,
  hidden,
  minimums,
  scale,
}: {
  results: readonly JobResult[];
  axis: SpeedAxis;
  highlighted: string | null;
  onHighlight?: (key: string | null) => void;
  hidden: ReadonlySet<CompressorName>;
  minimums: CandidateMinimums;
  scale: ChartScale;
}) {
  const {codec, line, label, surface, cut} = useChartColors();
  const [pointerInTooltip, setPointerInTooltip] = useState(false);
  // recharts remounts a series' points whenever the series renders again, and
  // a point swapped out under the pointer never hears it leave. A highlight
  // only adds to what is drawn, so the series do not render again for one.
  const {series, layers, xDomain, yDomain, xScale, yScale} = useMemo(() => {
    const tickStyle = {fill: label, fontSize: 11};
    const shown = results.filter((result) => !hidden.has(result.job.compressor));
    const series = buildSeries(shown, axis, minimums);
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
        {minimums.ratio !== null && <ReferenceLine y={minimums.ratio} stroke={cut} strokeDasharray="6 4" />}
        {minimums[axis] !== null && <ReferenceLine x={minimums[axis]} stroke={cut} strokeDasharray="6 4" />}
        {[...series.entries()].map(([key, one]) => {
          const color = codec[one.compressor];
          const hasCutPoints = one.points.some((point) => point.belowMinimums);
          return (
            <Scatter
              key={key}
              name={one.compressor}
              data={[...one.points]}
              fill={color}
              line={
                one.points.length < 2
                  ? false
                  : hasCutPoints
                    ? ({points}: {points: readonly LinePoint[]}) => (
                        <CodecLine points={points} measurements={one.points} color={color} />
                      )
                    : {stroke: color, strokeWidth: 1.5}
              }
              onMouseEnter={(item) => {
                const point = item.payload as ChartPoint;
                onHighlight?.(point.belowMinimums ? null : point.key);
              }}
              onMouseLeave={() => onHighlight?.(null)}>
              {hasCutPoints &&
                one.points.map((point) => (
                  <Cell
                    key={point.key}
                    fill={point.belowMinimums ? cut : color}
                    fillOpacity={point.belowMinimums ? 0.35 : 1}
                  />
                ))}
            </Scatter>
          );
        })}
      </>
    );
    return {series, layers, xDomain: xAxis.domain, yDomain: yAxis.domain, xScale, yScale};
  }, [results, axis, scale, hidden, minimums, onHighlight, codec, line, label, cut]);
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
          content={
            <PointTooltip
              results={results}
              xDomain={xDomain}
              yDomain={yDomain}
              xScale={xScale}
              yScale={yScale}
              onPointerInside={setPointerInTooltip}
            />
          }
          cursor={false}
          active={pointerInTooltip || undefined}
          offset={0}
          wrapperStyle={{zIndex: 1}}
          allowEscapeViewBox={{x: true, y: true}}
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
