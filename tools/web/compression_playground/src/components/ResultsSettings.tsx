// Copyright (c) Meta Platforms, Inc. and affiliates.

import {
  Box,
  Button,
  IconButton,
  Popover,
  Portal,
  Select,
  Text,
  VStack,
  chakra,
  createListCollection,
} from '@chakra-ui/react';
import {LuSlidersHorizontal, LuX} from 'react-icons/lu';
import {DEFAULT_CHART_SCALE, type ChartScale} from '../charts.ts';
import type {MinimumKey} from '../measurements.ts';

const FIELDS = [
  {key: 'ratio', label: 'Compression ratio', unit: '×'},
  {key: 'compressMBps', label: 'Compression speed', unit: 'MB/s'},
  {key: 'decompressMBps', label: 'Decompression speed', unit: 'MB/s'},
] as const satisfies readonly {key: MinimumKey; label: string; unit: string}[];

export type MinimumsText = Readonly<Record<MinimumKey, string>>;

export const NO_MINIMUMS_TEXT: MinimumsText = {ratio: '', compressMBps: '', decompressMBps: ''};

const SCALES = createListCollection({
  items: [
    {label: 'Log-log', value: 'log-log'},
    {label: 'Linear', value: 'linear'},
    {label: 'Semi-log', value: 'semi-log'},
  ],
});

function SettingsSectionLabel({children}: {children: string}) {
  return (
    <Text fontSize="10px" fontWeight="semibold" color="pg.faint" textTransform="uppercase" m={0}>
      {children}
    </Text>
  );
}

export default function ResultsSettings({
  scale,
  onScaleChange,
  filters,
}: {
  scale: ChartScale;
  onScaleChange: (scale: ChartScale) => void;
  filters?: {
    minimums: MinimumsText;
    onMinimumChange: (key: MinimumKey, text: string) => void;
    onReset: () => void;
  };
}) {
  return (
    <Popover.Root positioning={{placement: 'bottom-end', gutter: 4}}>
      <Popover.Trigger asChild>
        <Button
          aria-label="Settings"
          variant="outline"
          height="30px"
          px="10px"
          gap="6px"
          borderRadius="5px"
          borderColor="pg.border"
          bg="pg.surface"
          color="pg.secondary"
          fontSize="12px"
          fontWeight="normal"
          _hover={{bg: 'pg.chip'}}>
          <LuSlidersHorizontal size={14} aria-hidden="true" />
          Settings
        </Button>
      </Popover.Trigger>
      <Portal>
        <Popover.Positioner>
          <Popover.Content
            width="300px"
            maxW="calc(100vw - 32px)"
            borderRadius="8px"
            borderWidth="1px"
            borderColor="pg.border"
            bg="pg.surface"
            boxShadow="md">
            <Box
              display="flex"
              alignItems="center"
              gap="12px"
              height="44px"
              pl="16px"
              pr="12px"
              borderBottomWidth="1px"
              borderColor="pg.border">
              <Popover.Title flex="1" fontSize="11px" fontWeight="semibold" color="pg.secondary" m={0}>
                SETTINGS
              </Popover.Title>
              <Button
                variant="plain"
                size="xs"
                color="pg.faint"
                fontSize="12px"
                fontWeight="normal"
                onClick={() => {
                  onScaleChange(DEFAULT_CHART_SCALE);
                  filters?.onReset();
                }}>
                Reset
              </Button>
              <Popover.CloseTrigger asChild>
                <IconButton aria-label="Close settings" variant="ghost" size="2xs" color="pg.faint">
                  <LuX aria-hidden="true" />
                </IconButton>
              </Popover.CloseTrigger>
            </Box>
            {filters && (
              <VStack align="stretch" gap="12px" px="16px" pt="16px">
                <SettingsSectionLabel>Filter</SettingsSectionLabel>
                {FIELDS.map(({key, label, unit}) => (
                  <chakra.label key={key} display="flex" alignItems="center" gap="6px" minH="34px">
                    <Text
                      as="span"
                      flex="1"
                      fontSize="13px"
                      lineHeight="1.2"
                      maxW={key === 'decompressMBps' ? '120px' : undefined}
                      mr="auto">
                      {label}
                    </Text>
                    <Text as="span" aria-hidden="true" color="pg.muted" fontSize="12px">
                      ≥
                    </Text>
                    <Box
                      display="flex"
                      alignItems="center"
                      gap="4px"
                      w="88px"
                      h="32px"
                      flexShrink={0}
                      px="8px"
                      borderWidth="1px"
                      borderColor="pg.border"
                      borderRadius="4px"
                      _focusWithin={{outline: '2px solid', outlineColor: 'pg.accent'}}>
                      <chakra.input
                        aria-label={`Minimum ${label.toLowerCase()} (${unit})`}
                        type="number"
                        inputMode="decimal"
                        min={0}
                        step="any"
                        placeholder="-.-"
                        fontSize="12px"
                        minW={0}
                        flex="1"
                        outline="none"
                        css={{
                          appearance: 'textfield',
                          '&::-webkit-inner-spin-button, &::-webkit-outer-spin-button': {appearance: 'none'},
                        }}
                        value={filters.minimums[key]}
                        onChange={(event) => {
                          filters.onMinimumChange(key, event.target.value);
                        }}
                      />
                      <Text as="span" aria-hidden="true" color="pg.muted" fontSize="12px" flexShrink={0}>
                        {unit}
                      </Text>
                    </Box>
                  </chakra.label>
                ))}
                <Box borderTopWidth="1px" borderColor="pg.border" />
              </VStack>
            )}
            <VStack align="stretch" gap="12px" p="16px">
              <SettingsSectionLabel>Display</SettingsSectionLabel>
              <Box display="flex" alignItems="center" justifyContent="space-between" gap="12px" minH="36px">
                <Select.Root
                  ids={{trigger: 'chart-axes-trigger'}}
                  collection={SCALES}
                  value={[scale]}
                  onValueChange={({value}) => {
                    const next = value[0];
                    if (next === 'log-log' || next === 'linear' || next === 'semi-log') onScaleChange(next);
                  }}
                  positioning={{placement: 'bottom-end', sameWidth: true, gutter: 4}}
                  display="flex"
                  flexDirection="row"
                  alignItems="center"
                  justifyContent="space-between"
                  gap="12px"
                  width="100%">
                  <Select.Label fontSize="13px" fontWeight="normal" color="pg.ink" m={0}>
                    Chart axes
                  </Select.Label>
                  <Select.Control width="88px" flexShrink={0}>
                    <Select.Trigger
                      height="32px"
                      px="8px"
                      borderRadius="4px"
                      borderColor="pg.border"
                      bg="pg.surface"
                      color="pg.ink"
                      fontSize="12px"
                      fontWeight="normal">
                      <Select.ValueText />
                    </Select.Trigger>
                    <Select.IndicatorGroup>
                      <Select.Indicator color="pg.faint" />
                    </Select.IndicatorGroup>
                  </Select.Control>
                  <Select.Positioner>
                    <Select.Content
                      p="4px 0"
                      borderRadius="4px"
                      borderWidth="1px"
                      borderColor="pg.border"
                      bg="pg.surface"
                      color="pg.ink"
                      boxShadow="sm">
                      {SCALES.items.map((item) => (
                        <Select.Item
                          key={item.value}
                          item={item}
                          minH="32px"
                          px="8px"
                          py={0}
                          fontSize="12px"
                          gap="4px"
                          whiteSpace="nowrap"
                          _highlighted={{bg: 'pg.chip'}}
                          _selected={{bg: 'pg.chip'}}>
                          <Select.ItemText>{item.label}</Select.ItemText>
                          <Select.ItemIndicator />
                        </Select.Item>
                      ))}
                    </Select.Content>
                  </Select.Positioner>
                </Select.Root>
              </Box>
            </VStack>
          </Popover.Content>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
}
