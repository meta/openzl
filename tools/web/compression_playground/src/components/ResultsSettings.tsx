// Copyright (c) Meta Platforms, Inc. and affiliates.

import {Box, Button, IconButton, Popover, Portal, Select, Text, createListCollection} from '@chakra-ui/react';
import {LuSlidersHorizontal, LuX} from 'react-icons/lu';
import {DEFAULT_CHART_SCALE, type ChartScale} from '../charts.ts';

const SCALES = createListCollection({
  items: [
    {label: 'Log-log', value: 'log-log'},
    {label: 'Linear', value: 'linear'},
    {label: 'Semi-log', value: 'semi-log'},
  ],
});

export default function ResultsSettings({
  scale,
  onScaleChange,
}: {
  scale: ChartScale;
  onScaleChange: (scale: ChartScale) => void;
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
                onClick={() => onScaleChange(DEFAULT_CHART_SCALE)}>
                Reset
              </Button>
              <Popover.CloseTrigger asChild>
                <IconButton aria-label="Close settings" variant="ghost" size="2xs" color="pg.faint">
                  <LuX aria-hidden="true" />
                </IconButton>
              </Popover.CloseTrigger>
            </Box>
            <Box p="16px">
              <Text fontSize="10px" fontWeight="semibold" color="pg.faint" m={0} mb="12px">
                DISPLAY
              </Text>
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
            </Box>
          </Popover.Content>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
}
