// Copyright (c) Meta Platforms, Inc. and affiliates.

import {describe, expect, it} from 'vitest';
import {playgroundSystem} from '../src/theme.ts';

const BASE = '&:where(html, .chakra-theme)';
const LIGHT = '@media (prefers-color-scheme: light)';
const DARK = '@media (prefers-color-scheme: dark)';

type Vars = Record<string, string>;

const rules = (playgroundSystem.getTokenCss() as Record<string, Record<string, unknown>>)['@layer tokens'] ?? {};
const base = (rules[BASE] ?? {}) as Vars;
const light = {...base, ...(rules[LIGHT] as Record<string, Vars> | undefined)?.[BASE]};
const dark = {...base, ...(rules[DARK] as Record<string, Vars> | undefined)?.[BASE]};

describe('theme colours in light and dark mode', () => {
  it('switches colours on the OS setting, never on a dark mode class', () => {
    expect(Object.keys(rules).sort()).toEqual([BASE, DARK, LIGHT].sort());
  });

  it('changes every playground colour between modes', () => {
    const pgVars = Object.keys(base).filter((name) => name.startsWith('--chakra-colors-pg-'));
    expect(pgVars.length).toBeGreaterThan(0);
    expect(pgVars.filter((name) => light[name] === dark[name])).toEqual([]);
  });
});
