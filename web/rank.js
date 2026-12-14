// Audiorium ranking: the browser port of audiorium.py's Top N → Rule-Based Ordering → queue loop.
// Pure functions over a Float32Array of unit CLAP vectors (row-major, N x dim), so they run in Node for tests.

export const unit = v => { let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1; return Float32Array.from(v, x => x / n); };

export function scores(V, dim, q) {
  const N = V.length / dim, s = new Float32Array(N);
  for (let i = 0; i < N; i++) { let d = 0; const o = i * dim; for (let j = 0; j < dim; j++) d += V[o + j] * q[j]; s[i] = d; }
  return s;
}

// Top N songs: [{row, score}] best first.
export const topN = (s, n, exclude = new Set()) =>
  Array.from(s, (score, row) => ({ row, score })).filter(h => !exclude.has(h.row)).sort((a, b) => b.score - a.score).slice(0, n);

// Match % shown in the UI = the track's percentile in the whole library for this query (raw cosines sit in a
// narrow ~0.1–0.5 band, so printing them as % would read as "35% match" for the best song).
export function percentiles(s) {
  const order = Array.from(s.keys()).sort((a, b) => s[a] - s[b]), p = new Float32Array(s.length);
  order.forEach((row, rank) => { p[row] = s.length > 1 ? rank / (s.length - 1) : 1; });
  return p;
}

// Seeded RNG so a result list doesn't reshuffle on every re-render.
export function rng(seed = 1) { let t = seed >>> 0; return () => { t += 0x6d2b79f5; let r = Math.imul(t ^ (t >>> 15), 1 | t); r ^= r + Math.imul(r ^ (r >>> 7), 61 | r); return ((r ^ (r >>> 14)) >>> 0) / 4294967296; }; }

// Rule-Based Ordering (poster, Methods): draw k from the Top-N pool by softmax(score / T) without replacement,
// then re-sort by score. T = 0 → plain top-k ("Semantic Match").
export function ruleBased(hits, k, T = 0.03, rand = Math.random) {
  if (T <= 0 || hits.length <= k) return hits.slice(0, k);
  const pool = hits.slice(), out = [], max = pool[0].score;
  while (out.length < k && pool.length) {
    const w = pool.map(h => Math.exp((h.score - max) / T)), tot = w.reduce((a, b) => a + b, 0);
    let r = rand() * tot, i = 0; while (i < pool.length - 1 && (r -= w[i]) > 0) i++;
    out.push(pool.splice(i, 1)[0]);
  }
  return out.sort((a, b) => b.score - a.score);
}

// "Hidden gems": the same pool, nudged toward less-played tracks (FMA listen counts) — the poster's
// homogeneity argument made into an option. Adjusted score = cosine − λ·z(log listens).
export function hiddenGems(hits, listens, k, lambda = 0.02) {
  const L = hits.map(h => Math.log1p(listens[h.row] || 0)), m = L.reduce((a, b) => a + b, 0) / L.length;
  const sd = Math.sqrt(L.reduce((a, b) => a + (b - m) ** 2, 0) / L.length) || 1;
  return hits.map((h, i) => ({ ...h, adj: h.score - lambda * (L[i] - m) / sd })).sort((a, b) => b.adj - a.adj).slice(0, k);
}

// Queue path (red arrows): selected song → audio-to-audio KNN → Rule-Based Ordering → next song → repeat.
export function buildQueue(V, dim, seed, length = 10, { pool = 12, T = 0.03, rand = Math.random } = {}) {
  const visited = new Set([seed]), queue = []; let cur = seed;
  while (queue.length < length) {
    const q = V.subarray(cur * dim, (cur + 1) * dim);
    const next = ruleBased(topN(scores(V, dim, q), pool, visited), 1, T, rand)[0];
    if (!next) break;
    queue.push(next); visited.add(next.row); cur = next.row;
  }
  return queue;
}
