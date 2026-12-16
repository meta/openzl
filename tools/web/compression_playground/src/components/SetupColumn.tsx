// Copyright (c) Meta Platforms, Inc. and affiliates.

import {VStack} from '@chakra-ui/react';
import {useState} from 'react';
import {getOpenZlProfiles} from '../compressors.ts';
import ConfigureRunCard from './ConfigureRunCard.tsx';
import DesktopCallout from './DesktopCallout.tsx';
import RunBenchmarkCard from './RunBenchmarkCard.tsx';
import UploadCard from './UploadCard.tsx';
import {isRunInProgress, type RunConfig, type RunState} from '../benchmarkTypes.ts';
import type {BackendSettings} from '../backend.ts';
import {resultsOf} from '../measurements.ts';
import type {CompressorRows} from '../useCompressorRows.ts';

interface SetupColumnProps {
  file: File | null;
  onFileChange: (file: File | null) => void;
  compressors: CompressorRows;
  iterations: number;
  onIterationsChange: (iterations: number) => void;
  runConfig: RunConfig | null;
  runState: RunState;
  onRun: ((config: RunConfig) => void) | null;
  onTrySample: (() => Promise<void>) | null;
  /** Set while the sample is in flight, so the file cannot change under it. */
  sampleLoading?: boolean;
  /** Set once the sample has been loading long enough to say so. */
  showSampleLoading?: boolean;
  runBlockers: readonly string[];
  /** What differs by build; see `Backend`. */
  settings?: BackendSettings;
  loadProfiles?: () => Promise<unknown>;
}

export default function SetupColumn({
  file,
  onFileChange,
  compressors,
  iterations,
  onIterationsChange,
  runConfig,
  runState,
  onRun,
  onTrySample,
  sampleLoading = false,
  showSampleLoading = false,
  runBlockers,
  settings = {},
  loadProfiles,
}: SetupColumnProps) {
  const [profilesReady, setProfilesReady] = useState(getOpenZlProfiles().length > 0);
  const {showDesktopCallout = true} = settings;
  return (
    <VStack gap="20px" width={{base: '100%', lg: '520px'}} flexShrink={0} align="stretch">
      <UploadCard
        file={file}
        onFileChange={onFileChange}
        onTrySample={onTrySample}
        sampleLoading={showSampleLoading}
        disabled={sampleLoading || isRunInProgress(runState)}
      />
      <ConfigureRunCard
        compressors={compressors}
        iterations={iterations}
        onIterationsChange={onIterationsChange}
        onProfilesReady={setProfilesReady}
        candidateCounts={settings.candidateCounts}
        unavailableHeading={settings.unavailableHeading}
        loadProfiles={loadProfiles}
      />
      <RunBenchmarkCard
        runConfig={runConfig}
        runState={runState}
        onRun={profilesReady || compressors.rows.every((row) => row.compressor !== 'OpenZL') ? onRun : null}
        runBlockers={runBlockers}
        sampleLoading={showSampleLoading}
      />
      {showDesktopCallout && resultsOf(runState).length > 0 && <DesktopCallout compact />}
    </VStack>
  );
}
