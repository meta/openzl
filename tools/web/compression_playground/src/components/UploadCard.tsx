// Copyright (c) Meta Platforms, Inc. and affiliates.

import {useId, useRef, useState} from 'react';
import {Box, IconButton, Input, Link, Portal, Text, Tooltip, VStack, useRecipe, useSlotRecipe} from '@chakra-ui/react';
import {LuArrowRight, LuCloudUpload, LuX} from 'react-icons/lu';
import StepCard from './StepCard.tsx';
import {formatFileSize} from '../fileSize.ts';

/** What the sample is, and where it comes from. */
const SAMPLE_DESCRIPTION = 'Part of the SAO star catalog, from the';
const SAMPLE_CORPUS = 'Silesia compression corpus';
const SAMPLE_CORPUS_URL = 'https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia';

interface UploadCardProps {
  file: File | null;
  onFileChange: (file: File | null) => void;
  /** Chooses the sample as the file, rejecting if it cannot; null hides the link. */
  onTrySample?: (() => Promise<void>) | null;
  sampleLoading?: boolean;
  /** Set while a run or the sample is in flight, so the file cannot change under it. */
  disabled?: boolean;
}

export default function UploadCard({
  file,
  onFileChange,
  onTrySample = null,
  sampleLoading = false,
  disabled = false,
}: UploadCardProps) {
  const [isDragging, setIsDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const helperTooltip = useSlotRecipe({key: 'helperTooltip'})();
  const inlineLink = useRecipe({key: 'inlineLink'})();
  const sampleDescriptionId = useId();
  const [sampleError, setSampleError] = useState<string | null>(null);

  // The input holds onto the last file it picked, so a selection changed from
  // anywhere else has to clear it or re-picking that file fires no onChange.
  const selectFile = (next: File | null) => {
    setSampleError(null);
    onFileChange(next);
    if (inputRef.current) {
      inputRef.current.value = '';
    }
  };

  return (
    <StepCard
      number={1}
      title="Choose your data"
      subtitle="Choose data to compress, files are not uploaded to a server">
      {/* The drop target is this row rather than the label below it, so releasing
          over the remove button still lands a file instead of letting the browser
          navigate away from the page. */}
      <Box
        data-testid="upload-dropzone"
        // Exposed so the drag highlight, which is otherwise only themed
        // background and border colours, can be asserted in tests.
        data-dragging={isDragging ? 'true' : undefined}
        display="flex"
        alignItems="center"
        gap="8px"
        bg={isDragging ? 'pg.accentBg' : 'pg.canvas'}
        borderWidth="1px"
        borderStyle="dashed"
        borderColor={isDragging ? 'pg.accent' : 'pg.border'}
        borderRadius="8px"
        pr={file ? '12px' : '0'}
        opacity={disabled ? 0.6 : 1}
        transition="background-color 120ms ease, border-color 120ms ease"
        _hover={disabled ? undefined : {borderColor: 'pg.accent'}}
        _focusWithin={{outline: '2px solid', outlineColor: 'pg.accent', outlineOffset: '2px'}}
        // A disabled card still takes the drag events, only to refuse the file:
        // leaving them unhandled would let the browser navigate to it instead.
        onDragEnter={(event) => {
          event.preventDefault();
          setIsDragging(!disabled);
        }}
        onDragOver={(event) => {
          event.preventDefault();
          event.dataTransfer.dropEffect = disabled ? 'none' : 'copy';
        }}
        onDragLeave={(event) => {
          // Moving onto a child fires dragleave on this element too; only clear
          // the highlight once the pointer has actually left the row.
          if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
            setIsDragging(false);
          }
        }}
        onDrop={(event) => {
          event.preventDefault();
          setIsDragging(false);
          if (disabled) {
            return;
          }
          // Chrome hands over a dropped directory as a zero-byte File, so the
          // entry API is the only way to tell it from a genuinely empty file.
          const entry = event.dataTransfer.items?.[0]?.webkitGetAsEntry?.();
          if (entry != null && !entry.isFile) {
            return;
          }
          const dropped = event.dataTransfer.files?.[0];
          if (dropped) {
            selectFile(dropped);
          }
        }}>
        <VStack
          as="label"
          flex="1"
          minW={0}
          gap="8px"
          px="16px"
          py="32px"
          cursor={disabled ? 'not-allowed' : 'pointer'}>
          <Input
            ref={inputRef}
            type="file"
            name="sample-file"
            disabled={disabled}
            srOnly
            onChange={(event) => {
              setSampleError(null);
              onFileChange(event.target.files?.[0] ?? null);
            }}
          />
          <Box aria-hidden="true" color="pg.muted">
            <LuCloudUpload size={32} />
          </Box>
          <Text
            as="span"
            maxW="100%"
            color="pg.ink"
            fontSize="14px"
            fontWeight="semibold"
            lineHeight="1.4"
            overflowWrap="anywhere"
            m={0}>
            {file?.name ?? 'Drag & drop a file here'}
          </Text>
          <Text as="span" color="pg.secondary" fontSize="13px" lineHeight="1.4" m={0}>
            {file === null ? (
              <>
                or{' '}
                <Text as="span" css={inlineLink} textDecoration="underline" textUnderlinePosition="from-font">
                  browse your computer
                </Text>
              </>
            ) : (
              <>
                {formatFileSize(file.size)} ·{' '}
                <Text as="span" css={inlineLink} textDecoration="underline" textUnderlinePosition="from-font">
                  Choose another file
                </Text>
              </>
            )}
          </Text>
        </VStack>

        {file !== null && (
          <IconButton
            aria-label={`Remove ${file.name}`}
            variant="ghost"
            size="xs"
            flexShrink={0}
            color="pg.muted"
            disabled={disabled}
            _hover={{color: 'pg.accent'}}
            onClick={() => selectFile(null)}>
            <LuX />
          </IconButton>
        )}
      </Box>

      {onTrySample !== null && (
        <Text color="pg.secondary" fontSize="14px" m={0}>
          No file handy?{' '}
          <Tooltip.Root openDelay={200} interactive positioning={{placement: 'top', gutter: 8}}>
            <Tooltip.Trigger asChild>
              <Link asChild css={inlineLink} aria-disabled={disabled || undefined}>
                <button
                  type="button"
                  disabled={disabled}
                  aria-describedby={sampleDescriptionId}
                  style={{cursor: disabled ? 'not-allowed' : 'pointer'}}
                  onClick={() => {
                    setSampleError(null);
                    // The sample replaces the file from outside the input, as `selectFile` does.
                    if (inputRef.current) {
                      inputRef.current.value = '';
                    }
                    onTrySample().catch((error: unknown) => {
                      setSampleError(error instanceof Error ? error.message : String(error));
                    });
                  }}>
                  {sampleLoading ? 'Loading sample…' : 'Use a sample'}
                  {!sampleLoading && <LuArrowRight aria-hidden="true" />}
                </button>
              </Link>
            </Tooltip.Trigger>
            <Portal>
              <Tooltip.Positioner>
                <Tooltip.Content css={helperTooltip.content}>
                  <Tooltip.Arrow>
                    <Tooltip.ArrowTip css={helperTooltip.arrowTip} />
                  </Tooltip.Arrow>
                  {SAMPLE_DESCRIPTION}{' '}
                  <Link
                    href={SAMPLE_CORPUS_URL}
                    target="_blank"
                    rel="noreferrer"
                    color="inherit"
                    textDecoration="underline">
                    {SAMPLE_CORPUS}
                  </Link>
                </Tooltip.Content>
              </Tooltip.Positioner>
            </Portal>
          </Tooltip.Root>
          {/* The tooltip only opens on hover or focus, so what it says is also
              kept here for a screen reader to announce with the button. */}
          <Box as="span" id={sampleDescriptionId} srOnly>
            {`${SAMPLE_DESCRIPTION} ${SAMPLE_CORPUS}`}
          </Box>
          {sampleError !== null && (
            <Text as="span" role="alert" ml="8px" color="pg.danger" fontSize="13px" fontWeight="semibold">
              {sampleError}
            </Text>
          )}
        </Text>
      )}

      {/* Announced separately: a live region inside the label would compete with
          the label text for the file input's accessible name. */}
      <Box srOnly aria-live="polite">
        {file === null ? 'No file selected' : `${file.name}, ${formatFileSize(file.size)} selected`}
      </Box>
    </StepCard>
  );
}
