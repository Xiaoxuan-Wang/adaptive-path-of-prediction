import assert from 'node:assert/strict';
import { test } from 'node:test';
import { chooseAction, randomStream, reconstructionInputs } from '../policy.js';

test('sampling uses the stored order and skips unavailable actions', () => {
  assert.equal(chooseAction([0.1, 0, 0.9], [1, 0, 1], () => 0.6), 2);
  assert.equal(randomStream(1)(), 270369 / 4294967296);
});

test('masked reconstruction groups only post-deletion notes', () => {
  const rows = [[0, 140, 480, 0, 1920, 4, 4], [240, 141, 60, 240, 1920, 4, 4], [720, 142, 30, 720, 1920, 4, 4]];
  const batch = reconstructionInputs(rows, [0, 2, 1], 0, 2, 64);
  assert.deepEqual([...batch.valid], [1, 1, 1, 1, 1, 0]);
  assert.deepEqual([...batch.target], [63n, 240n, 140n, 479n, 65n, 0n, 142n, 29n]);
  assert.deepEqual([...batch.context.slice(0, 7)], [240n, 315n, 0n, 240n, 1920n, 4n, 4n]);
});
