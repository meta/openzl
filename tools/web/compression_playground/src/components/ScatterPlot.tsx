// Copyright (c) Meta Platforms, Inc. and affiliates.

import {useMemo} from 'react';
import {Box, Text, useToken} from '@chakra-ui/react';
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
import type {JobResult} from '../benchmarkTypes.ts';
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
import {formatRatio, formatSpeed, type CandidateMinimums} from '../measurements.ts';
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

function PointTooltip({active, payload}: {active?: boolean; payload?: {payload: ChartPoint}[]}) {
  const point = payload?.[0]?.payload;
  if (active !== true || point === undefined) {
    return null;
  }
  return (
    <Box bg="pg.surface" borderWidth="1px" borderColor="pg.border" borderRadius="6px" px="10px" py="6px" boxShadow="sm">
      <Text fontSize="12px" fontWeight="bold" color="pg.ink" m={0}>
        {point.label}
      </Text>
      <Text fontSize="12px" color="pg.secondary" m={0} whiteSpace="nowrap">
        {formatRatio(point.y)} at {formatSpeed(point.x)}
      </Text>
      {point.belowMinimums && (
        <Text fontSize="12px" color="pg.muted" m={0} whiteSpace="nowrap">
          Below the minimums
        </Text>
      )}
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
  // recharts remounts a series' points whenever the series renders again, and
  // a point swapped out under the pointer never hears it leave. A highlight
  // only adds to what is drawn, so the series do not render again for one.
  const {series, layers} = useMemo(() => {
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
        <Tooltip content={<PointTooltip />} cursor={false} />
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
    return {series, layers};
  }, [results, axis, scale, hidden, minimums, onHighlight, codec, line, label, cut]);
  const spot = findPoint(series, highlighted);

  return (
    <ResponsiveContainer width="100%" height="100%">
      <ScatterChart margin={{top: 8, right: 12, bottom: 4, left: 0}}>
        {layers}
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
