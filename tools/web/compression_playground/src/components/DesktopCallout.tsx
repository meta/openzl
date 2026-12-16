// Copyright (c) Meta Platforms, Inc. and affiliates.

import {Box, Heading, Link, Text, VStack} from '@chakra-ui/react';
import {LuArrowRight, LuMonitor} from 'react-icons/lu';

const DESKTOP_README = 'https://github.com/meta/openzl/blob/dev/contrib/desktop_compression_playground/README.md';

export default function DesktopCallout({compact = false}: {compact?: boolean}) {
  const buildLink = (
    <Link
      href={`${DESKTOP_README}#getting-started`}
      target="_blank"
      rel="noopener noreferrer"
      color="pg.accentFg"
      variant="underline"
      fontWeight="bold"
      gap="4px">
      Build the desktop app locally <LuArrowRight size={14} aria-hidden="true" />
    </Link>
  );

  if (compact) {
    return (
      <Box as="aside" aria-label="Desktop app recommendation" bg="pg.canvas" borderRadius="8px" px="16px" py="12px">
        <Text color="pg.secondary" fontSize="13px" lineHeight="1.5" m={0}>
          Benchmarking a large file? {buildLink}
        </Text>
      </Box>
    );
  }

  return (
    <Box as="aside" aria-label="Desktop app recommendation" bg="pg.callout" borderRadius="12px" p="24px">
      <VStack gap="12px" align="start">
        <Heading as="h3" display="flex" alignItems="center" gap="10px" color="pg.ink" fontSize="15px" fontWeight="bold">
          <Box as="span" flexShrink={0} aria-hidden="true">
            <LuMonitor size={18} />
          </Box>
          Got large files? Use the desktop app.
        </Heading>
        <Text color="pg.ink" fontSize="14px" lineHeight="1.5" m={0}>
          The <Text as="strong">OpenZL Playground desktop app</Text> reads files directly from disk, so it can benchmark
          larger inputs than the browser. Both versions keep your files and benchmark results on your machine.
        </Text>
        <Box fontSize="14px">{buildLink}</Box>
      </VStack>
    </Box>
  );
}
