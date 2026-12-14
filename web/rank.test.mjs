// node web/rank.test.mjs — self-check for the ranking module, on the real exported vectors.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { unit, scores, topN, percentiles, ruleBased, hiddenGems, buildQueue, rng } from './rank.js';

const here = new URL('.', import.meta.url).pathname;
const meta = JSON.parse(fs.readFileSync(here + 'data/tracks.json'));
const dim = meta.dim, N = meta.tracks.length;
const V = new Float32Array(fs.readFileSync(here + 'data/vectors.bin').buffer.slice(0));
assert.equal(V.length, N * dim);
for (const r of [0, N - 1]) { let n = 0; for (let j = 0; j < dim; j++) n += V[r * dim + j] ** 2; assert.ok(Math.abs(n - 1) < 1e-3, 'unit rows'); }

// A track is its own nearest neighbour.
const s0 = scores(V, dim, V.subarray(0, dim));
assert.equal(topN(s0, 1)[0].row, 0);

// Percentiles: best = 1, worst = 0.
const p = percentiles(s0); assert.equal(p[0], 1); assert.equal(Math.min(...p), 0);

// Rule-based ordering: T=0 is plain top-k; T>0 stays inside the pool, has no duplicates, and is sorted.
const hits = topN(s0, 18, new Set([0]));
assert.deepEqual(ruleBased(hits, 6, 0).map(h => h.row), hits.slice(0, 6).map(h => h.row));
const rb = ruleBased(hits, 6, 0.03, rng(3));
assert.equal(new Set(rb.map(h => h.row)).size, 6);
assert.ok(rb.every(h => hits.some(x => x.row === h.row)));
assert.ok(rb.every((h, i) => i === 0 || rb[i - 1].score >= h.score));
// "Slight" randomization: over many draws the best hit is still chosen most of the time.
let firstWins = 0; const R = rng(9);
for (let i = 0; i < 400; i++) if (ruleBased(hits, 6, 0.03, R).some(h => h.row === hits[0].row)) firstWins++;
assert.ok(firstWins > 300, `best hit kept ${firstWins}/400`);

// Hidden gems returns k from the pool.
assert.equal(hiddenGems(hits, meta.tracks.map(t => t.listens), 6).length, 6);

// Queue: no repeats, never the seed, requested length.
const q = buildQueue(V, dim, 5, 10, { rand: rng(1) });
assert.equal(q.length, 10); assert.ok(!q.some(h => h.row === 5)); assert.equal(new Set(q.map(h => h.row)).size, 10);

// Example query embeddings are in the same space: "dark industrial noise" should favour Experimental/Rock over Folk.
const ex = JSON.parse(fs.readFileSync(here + 'data/examples.json')), E = new Float32Array(fs.readFileSync(here + 'data/examples.bin').buffer.slice(0));
const qi = ex.indexOf('dark industrial noise'), top = topN(scores(V, dim, unit(E.subarray(qi * dim, (qi + 1) * dim))), 10);
const g = top.map(h => meta.tracks[h.row].genre);
console.log('dark industrial noise →', g.join(', '));
assert.ok(g.filter(x => x === 'Experimental' || x === 'Rock' || x === 'Electronic').length >= 5);
console.log('rank.js: all checks pass');
