// Audiorium web app: search (text / photo), results, library, and the audio-to-audio queue, all client-side.
import { unit, scores, topN, percentiles, ruleBased, hiddenGems, buildQueue, rng } from './rank.js';

const TJS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const CLAP = 'Xenova/larger_clap_music_and_speech', CLIP = 'Xenova/clip-vit-base-patch32';
const K = 12, POOL = 3;                      // show K results drawn from a Top-(K·POOL) pool
const $ = id => document.getElementById(id);
const fmt = s => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---------------------------------------------------------------- data
const bin = async u => new Float32Array(await (await fetch(u)).arrayBuffer());
const [meta, V, PROMPTS, PROMPTS_CLIP, EX, EXV] = await Promise.all([
  fetch('data/tracks.json').then(r => r.json()), bin('data/vectors.bin'), bin('data/prompts.bin'),
  bin('data/prompts_clip.bin'), fetch('data/examples.json').then(r => r.json()), bin('data/examples.bin')]);
const T = meta.tracks, D = meta.dim, LISTENS = T.map(t => t.listens);
const row = (A, i) => A.subarray(i * D, (i + 1) * D);

// ---------------------------------------------------------------- models (loaded on first use, cached by the browser)
let tjs, clapText, clipVision;
const lib = async () => (tjs ??= await import(TJS));
function progress(label) {
  const files = {};
  return p => {
    if (p.status === 'progress' && p.total) files[p.file] = [p.loaded, p.total];
    const v = Object.values(files), done = v.reduce((a, [l]) => a + l, 0), tot = v.reduce((a, [, t]) => a + t, 0);
    if (tot) { $('bar').hidden = false; $('bar').firstElementChild.style.width = `${(100 * done / tot).toFixed(1)}%`;
               note(`${label}: ${(done / 1e6).toFixed(0)} of ${(tot / 1e6).toFixed(0)} MB (first time only)`); }
  };
}
async function getClapText() {
  return clapText ??= (async () => {
    const { AutoTokenizer, ClapTextModelWithProjection } = await lib();
    const cb = progress('Loading the CLAP text model');
    const [tok, model] = await Promise.all([AutoTokenizer.from_pretrained(CLAP),
      ClapTextModelWithProjection.from_pretrained(CLAP, { dtype: 'q8', progress_callback: cb })]);
    $('bar').hidden = true; return { tok, model };
  })().catch(e => { clapText = null; throw e; });
}
async function getClipVision() {
  return clipVision ??= (async () => {
    const { AutoProcessor, CLIPVisionModelWithProjection } = await lib();
    const cb = progress('Loading the CLIP image model');
    const [proc, model] = await Promise.all([AutoProcessor.from_pretrained(CLIP),
      CLIPVisionModelWithProjection.from_pretrained(CLIP, { dtype: 'q8', progress_callback: cb })]);
    $('bar').hidden = true; return { proc, model };
  })().catch(e => { clipVision = null; throw e; });
}

// Text → CLAP vector. One query per call (no padding), which matches the Python model exactly.
async function embedText(text) {
  const { tok, model } = await getClapText();
  const { text_embeds } = await model(tok([text], { truncation: true }));
  return unit(text_embeds.data);
}
// Photo → CLIP → softmax over mood prompts → weighted mix of the prompts' CLAP vectors (audiorium.embed_image).
async function embedImage(file) {
  const { RawImage } = await lib(), { proc, model } = await getClipVision();
  const { image_embeds } = await model(await proc(await RawImage.fromBlob(file)));
  const img = unit(image_embeds.data), P = meta.prompts.length;
  const logits = Array.from({ length: P }, (_, i) => 100 * row(PROMPTS_CLIP, i).reduce((a, x, j) => a + x * img[j], 0));
  const m = Math.max(...logits), e = logits.map(l => Math.exp(l - m)), z = e.reduce((a, b) => a + b, 0), p = e.map(x => x / z);
  const q = new Float32Array(D); p.forEach((w, i) => { const r = row(PROMPTS, i); for (let j = 0; j < D; j++) q[j] += w * r[j]; });
  const top = p.map((w, i) => [meta.prompts[i], w]).sort((a, b) => b[1] - a[1]).slice(0, 3);
  return { q: unit(q), top };
}

// ---------------------------------------------------------------- search state
let current = null;            // { q, label, seed }
let shown = [];                // rows currently listed in Results
const note = t => { $('note').textContent = t || ''; };

function rank(q, seed) {
  const s = scores(V, D, q), pct = percentiles(s), pool = topN(s, K * POOL), mode = $('mode').value;
  const hits = mode === 'semantic' ? pool.slice(0, K) : mode === 'gems' ? hiddenGems(pool, LISTENS, K) : ruleBased(pool, K, 0.03, rng(seed));
  return hits.map(h => ({ ...h, pct: pct[h.row] }));
}
function show(q, label, seed = Math.random() * 1e9 | 0) {
  current = { q, label, seed }; $('reshead').hidden = false;
  const hits = rank(q, seed); shown = hits.map(h => h.row);
  $('results').innerHTML = hits.map(h => trackRow(h.row, Math.round(100 * h.pct))).join('');
  markPlaying();
}
async function searchText(text) {
  text = text.trim(); if (!text) return;
  $('imagequery').classList.remove('on');
  const ex = EX.indexOf(text);
  if (ex >= 0) { show(unit(row(EXV, ex)), text); note(''); return; }
  note('Listening for that…');
  try { const q = await embedText(text); show(q, text); note(''); }
  catch (e) { console.error(e); note('Could not load the search model. Check your connection and try again.'); $('bar').hidden = true; }
}
async function searchImage(file) {
  const box = $('imagequery'); box.querySelector('img').src = URL.createObjectURL(file);
  box.querySelector('span').textContent = 'Reading the photo…'; box.classList.add('on'); note('');
  try {
    const { q, top } = await embedImage(file);
    box.querySelector('span').textContent = 'Heard as: ' + top.map(([l, w]) => `${l.replace(/ music$/, '')} ${Math.round(100 * w)}%`).join(' · ');
    $('q').value = ''; show(q, 'photo'); note('');
  } catch (e) { console.error(e); box.querySelector('span').textContent = 'Could not read that image.'; $('bar').hidden = true; }
}

// ---------------------------------------------------------------- rendering
const PLAY = '<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M7 4.5v15l12-7.5L7 4.5Z"/></svg>';
const PAUSE = '<svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4.5" width="4" height="15" rx="1.2"/><rect x="14" y="4.5" width="4" height="15" rx="1.2"/></svg>';
const PLAYBIG = '<svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor"><path d="M7 4.5v15l12-7.5L7 4.5Z"/></svg>';
function trackRow(r, pct) {
  const t = T[r];
  return `<div class="row" data-row="${r}">
    <img class="cover" src="covers/${t.id}.webp" alt="" loading="lazy" width="58" height="58">
    <div class="meta" data-play="${r}"><div class="t">${esc(t.title)}</div><div class="a">${esc(t.artist)}${pct == null ? ' · ' + esc(t.genre) : ''}</div></div>
    <div class="num">${pct == null ? '' : `<div class="pct">${pct}%</div>`}<div class="dur">${fmt(t.duration)}</div></div>
    <button class="play" data-play="${r}" aria-label="Play ${esc(t.title)}">${PLAY}</button></div>`;
}
function markPlaying() {
  document.querySelectorAll('.row').forEach(el => el.classList.toggle('playing', +el.dataset.row === nowRow));
}

// ---------------------------------------------------------------- player + queue (red path)
const audio = $('audio');
let nowRow = -1, queue = [];
const played = [];                          // recent history, kept out of the queue
function play(r) {
  nowRow = r; const t = T[r];
  played.push(r); if (played.length > 30) played.shift();
  // Each song that plays becomes the next seed (the red loop); skip anything heard recently.
  queue = buildQueue(V, D, r, 10 + played.length).map(h => h.row).filter(x => !played.includes(x)).slice(0, 10);
  audio.src = `audio/${t.id}.mp3`; audio.play().catch(() => {});
  $('mini').classList.add('on');
  $('m-cover').src = `covers/${t.id}.webp`; $('m-title').textContent = t.title; $('m-artist').textContent = t.artist;
  $('m-lic').innerHTML = `${esc(t.license)} · <a href="${esc(t.url)}" target="_blank" rel="noopener">Free Music Archive</a>`;
  upNext(); markPlaying();
  if ('mediaSession' in navigator) navigator.mediaSession.metadata = new MediaMetadata({ title: t.title, artist: t.artist, album: 'Audiorium', artwork: [{ src: `covers/${t.id}.webp`, sizes: '160x160', type: 'image/webp' }] });
}
const next = () => { if (queue.length) play(queue[0]); };
const upNext = () => { $('m-next-label').textContent = queue.length ? `Up next, by sound: ${T[queue[0]].title} — ${T[queue[0]].artist}` : ''; };
audio.addEventListener('play', () => { $('m-play').innerHTML = PAUSE; $('m-play').ariaLabel = 'Pause'; });
audio.addEventListener('pause', () => { $('m-play').innerHTML = PLAYBIG; $('m-play').ariaLabel = 'Play'; });
audio.addEventListener('timeupdate', () => { $('m-progress').firstElementChild.style.width = `${100 * audio.currentTime / (audio.duration || 30)}%`; });
audio.addEventListener('ended', next);
$('m-play').onclick = () => audio.paused ? audio.play() : audio.pause();
$('m-next').onclick = next;
$('m-progress').onclick = e => { const b = e.currentTarget.getBoundingClientRect(); if (audio.duration) audio.currentTime = audio.duration * (e.clientX - b.left) / b.width; };
if ('mediaSession' in navigator) navigator.mediaSession.setActionHandler('nexttrack', next);
document.addEventListener('click', e => {
  const el = e.target.closest('[data-play]'); if (!el) return;
  const r = +el.dataset.play;
  if (r === nowRow) audio.paused ? audio.play() : audio.pause(); else play(r);
});

// ---------------------------------------------------------------- controls
$('form').onsubmit = e => { e.preventDefault(); $('q').blur(); searchText($('q').value); };
$('imgbtn').onclick = () => $('file').click();
$('file').onchange = e => { const f = e.target.files[0]; if (f) searchImage(f); e.target.value = ''; };
$('mode').onchange = () => { $('modelabel').textContent = $('mode').selectedOptions[0].text; if (current) show(current.q, current.label, current.seed); };
$('examples').innerHTML = EX.map(x => `<button class="chip" type="button">${esc(x)}</button>`).join('');
$('examples').onclick = e => { const c = e.target.closest('.chip'); if (!c) return; $('q').value = c.textContent; searchText(c.textContent); };

document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => {
  document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('on', x === b));
  for (const v of ['search', 'library', 'about']) $('v-' + v).hidden = v !== b.dataset.tab;
  $('screen').scrollTop = 0;
});

// Library: every track, filterable by genre.
const GEN = ['All', ...[...new Set(T.map(t => t.genre))].sort()];
let gsel = 'All';
function renderLib() {
  const rows = T.map((t, i) => i).filter(i => gsel === 'All' || T[i].genre === gsel).sort((a, b) => T[a].title.localeCompare(T[b].title));
  $('libcount').textContent = `${rows.length} clips${gsel === 'All' ? '' : ' · ' + gsel}`;
  $('genres').innerHTML = GEN.map(g => `<button class="chip${g === gsel ? ' on' : ''}" data-g="${esc(g)}">${esc(g)}</button>`).join('');
  $('lib').innerHTML = rows.map(r => trackRow(r, null)).join(''); markPlaying();
}
$('genres').onclick = e => { const c = e.target.closest('[data-g]'); if (c) { gsel = c.dataset.g; renderLib(); } };
renderLib();

$('aboutcount').textContent = T.length;
$('credits').innerHTML = T.slice().sort((a, b) => a.artist.localeCompare(b.artist))
  .map(t => `<div><a href="${esc(t.url)}" target="_blank" rel="noopener">${esc(t.title)}</a> by ${esc(t.artist)} · ${esc(t.license)}</div>`).join('');

const tick = () => { $('clock').textContent = new Date().toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }).replace(/\s?[AP]M/i, ''); };
tick(); setInterval(tick, 20000);

// First screen: empty search; results appear after the first query.
$('reshead').hidden = true;

if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
