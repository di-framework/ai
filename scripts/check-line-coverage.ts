#!/usr/bin/env bun
/**
 * Fail when any non-test source file in the LCOV report is below 100% lines.
 * Complements Bun's coverageThreshold, and names every uncovered line so a
 * failing gate can be fixed without re-reading the text report.
 */
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const lcovPath = resolve(process.cwd(), 'coverage/lcov.info');
if (!existsSync(lcovPath)) {
  console.error(`Missing ${lcovPath}. Run: bun test --coverage`);
  process.exit(1);
}

const isSource = (sf: string) => {
  const file = sf.replaceAll('\\', '/');
  if (!file.includes('packages/')) return false;
  if (file.includes('/tests/') || file.includes('/dist/') || file.includes('/scripts/')) {
    return false;
  }
  if (file.includes('/node_modules/') || file.includes('/examples/')) return false;
  if (file.endsWith('.test.ts') || file.endsWith('.test.js')) return false;
  return file.endsWith('.ts') || file.endsWith('.js') || file.endsWith('.tsx');
};

const misses: Array<{ file: string; uncovered: number[] }> = [];
for (const record of readFileSync(lcovPath, 'utf8').split('end_of_record')) {
  const lines = record.split('\n');
  const sfLine = lines.find((l) => l.startsWith('SF:'));
  if (!sfLine) continue;
  const file = sfLine.slice(3).trim();
  if (!isSource(file)) continue;
  const uncovered: number[] = [];
  for (const line of lines) {
    if (!line.startsWith('DA:')) continue;
    const [lineno, hits] = line.slice(3).split(',');
    if (Number(hits) === 0) uncovered.push(Number(lineno));
  }
  if (uncovered.length) misses.push({ file, uncovered });
}

if (misses.length === 0) {
  console.log('Line coverage check passed (100% on reported source files).');
  process.exit(0);
}

const verbose = process.argv.includes('--all');
console.error(`Line coverage check failed (${misses.length} file(s) below 100%):\n`);
for (const { file, uncovered } of misses) {
  const shown = verbose ? uncovered : uncovered.slice(0, 12);
  const more = uncovered.length > shown.length ? `…(+${uncovered.length - shown.length})` : '';
  console.error(`  ${file}: ${uncovered.length} uncovered line(s) [${shown.join(',')}${more}]`);
}
process.exit(1);
