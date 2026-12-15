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
const [meta, V, PROMPTS, PROMPTS_CLIP, EX, EXV, PL, PLV] = await Promise.all([
  fetch('data/tracks.json').then(r => r.json()), bin('data/vectors.bin'), bin('data/prompts.bin'),
  bin('data/prompts_clip.bin'), fetch('data/examples.json').then(r => r.json()), bin('data/examples.bin'),
  fetch('data/playlists.json').then(r => r.json()), bin('data/playlists.bin')]);
const T = meta.tracks, D = meta.dim, LISTENS = T.map(t => t.listens);
const row = (A, i) => A.subarray(i * D, (i + 1) * D);
const BY_ID = new Map(T.map((t, i) => [t.id, i]));

// Likes and play history live in this browser (no accounts).
const store = (k, d) => { try { return JSON.parse(localStorage.getItem('aud.' + k)) ?? d; } catch { return d; } };
const save = (k, v) => { try { localStorage.setItem('aud.' + k, JSON.stringify(v)); } catch {} };
const liked = new Set(store('liked', []).filter(id => BY_ID.has(id)));
let recent = store('recent', []).filter(id => BY_ID.has(id));

// Playlists = mood queries run through CLAP over the library (top 24 by similarity).
const PL_ROWS = PL.map((p, i) => topN(scores(V, D, unit(row(PLV, i))), 40).map(h => h.row));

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
const HEART = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="M12 20s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.6-7 10-7 10Z"/></svg>';
const PLAYBIG = '<svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor"><path d="M7 4.5v15l12-7.5L7 4.5Z"/></svg>';
function trackRow(r, pct) {
  const t = T[r];
  return `<div class="row" data-row="${r}">
    <img class="cover" src="covers/${t.id}.webp" alt="" loading="lazy" width="58" height="58">
    <div class="meta" data-play="${r}"><div class="t">${esc(t.title)}</div><div class="a">${esc(t.artist)}${pct == null ? `<span class="ag"> · ${esc(t.genre)}</span>` : ''}</div></div>
    <div class="g">${esc(t.genre)}</div>
    <button class="like${liked.has(t.id) ? ' on' : ''}" data-like="${r}" aria-label="Save ${esc(t.title)}" aria-pressed="${liked.has(t.id)}">${HEART}</button>
    <div class="num">${pct == null ? '' : `<div class="pct">${pct}%</div>`}<div class="dur">${fmt(t.duration)}</div></div>
    <button class="play" data-play="${r}" aria-label="Play ${esc(t.title)}">${PLAY}</button></div>`;
}
function markPlaying() {
  document.querySelectorAll('.row').forEach(el => el.classList.toggle('playing', +el.dataset.row === nowRow));
}

// ---------------------------------------------------------------- player + queue (red path)
// Context decides what comes next: 'sound' = the paper's audio-to-audio loop (each song seeds the next);
// a list (playlist / liked) = play through that list.
const audio = $('audio');
let nowRow = -1, queue = [], ctx = { kind: 'sound' }, shuffle = false, repeat = 'off';
const history = [];
const shuffled = a => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.random() * (i + 1) | 0; [a[i], a[j]] = [a[j], a[i]]; } return a; };
function soundQueue(r) {
  const avoid = new Set([...history.slice(-30), r]);
  return buildQueue(V, D, r, 10 + avoid.size).map(h => h.row).filter(x => !avoid.has(x)).slice(0, 10);
}
function listQueue(r) {
  const rest = ctx.rows.slice(ctx.rows.indexOf(r) + 1).concat(ctx.rows.slice(0, Math.max(0, ctx.rows.indexOf(r))));
  return shuffle ? shuffled(rest) : rest;
}
function start(r) {
  nowRow = r; const t = T[r];
  audio.src = `audio/${t.id}.mp3`; audio.play().catch(() => {});
  recent = [t.id, ...recent.filter(x => x !== t.id)].slice(0, 12); save('recent', recent); renderRecent();
  const cover = `covers/${t.id}.webp`, lic = `${esc(t.license)} · <a href="${esc(t.url)}" target="_blank" rel="noopener">Free Music Archive</a>`;
  $('mini').classList.add('on');
  $('m-cover').src = cover; $('m-title').textContent = t.title; $('m-artist').textContent = t.artist; $('m-lic').innerHTML = lic;
  $('p-cover').src = cover; $('p-title').textContent = t.title; $('p-artist').textContent = t.artist; $('p-lic').innerHTML = lic;
  $('p-like').hidden = false; $('p-like').dataset.like = r; syncLikes();
  upNext(); markPlaying();
  if ('mediaSession' in navigator) navigator.mediaSession.metadata = new MediaMetadata({ title: t.title, artist: t.artist, album: 'Audiorium', artwork: [{ src: cover, sizes: '160x160', type: 'image/webp' }] });
}
function play(r, context = { kind: 'sound' }) {
  if (nowRow >= 0 && nowRow !== r) history.push(nowRow);
  ctx = context; queue = ctx.kind === 'sound' ? soundQueue(r) : listQueue(r);
  start(r);
}
function next() {
  if (!queue.length) {
    if (ctx.kind === 'list' && repeat === 'all') queue = shuffle ? shuffled(ctx.rows) : ctx.rows.slice();
    else if (ctx.kind === 'sound') queue = soundQueue(nowRow);
  }
  if (!queue.length) return;
  if (nowRow >= 0) history.push(nowRow);
  const r = queue.shift();
  if (ctx.kind === 'sound') queue = soundQueue(r);     // the loop: the new song seeds what follows
  start(r);
}
function prev() {
  if (audio.currentTime > 3 || !history.length) { audio.currentTime = 0; return; }
  queue.unshift(nowRow); start(history.pop());
}
const ctxLabel = () => ctx.kind === 'sound' ? 'by sound, from this song' : `from ${ctx.name}`;
function upNext() {
  $('m-next-label').textContent = queue.length ? `Up next, by sound: ${T[queue[0]].title} — ${T[queue[0]].artist}` : '';
  if (ctx.kind === 'list' && queue.length) $('m-next-label').textContent = `Up next from ${ctx.name}: ${T[queue[0]].title}`;
  $('q-ctx').textContent = ctxLabel();
  $('q-list').innerHTML = queue.length ? queue.slice(0, 15).map(r => trackRow(r, null)).join('') : '<div class="empty">Nothing queued.</div>';
}
function setPlayIcons() {
  const p = audio.paused;
  $('m-play').innerHTML = p ? PLAYBIG : PAUSE; $('m-play').ariaLabel = p ? 'Play' : 'Pause';
  $('p-play').innerHTML = p ? PLAYBIG : PAUSE; $('p-play').ariaLabel = p ? 'Play' : 'Pause';
}
audio.addEventListener('play', setPlayIcons);
audio.addEventListener('pause', setPlayIcons);
audio.addEventListener('timeupdate', () => {
  const f = audio.currentTime / (audio.duration || 30);
  $('m-progress').firstElementChild.style.width = $('p-seek').firstElementChild.style.width = `${100 * f}%`;
  $('p-cur').textContent = fmt(audio.currentTime); $('p-dur').textContent = fmt(audio.duration || 30);
});
audio.addEventListener('ended', () => { if (repeat === 'one') { audio.currentTime = 0; audio.play(); } else next(); });
const toggle = () => { if (nowRow < 0) return; audio.paused ? audio.play() : audio.pause(); };
$('m-play').onclick = $('p-play').onclick = toggle;
$('m-next').onclick = $('p-next').onclick = next;
$('p-prev').onclick = prev;
const seek = e => { const b = e.currentTarget.getBoundingClientRect(); if (audio.duration) audio.currentTime = audio.duration * (e.clientX - b.left) / b.width; };
$('m-progress').onclick = $('p-seek').onclick = seek;
$('p-shuffle').onclick = () => {
  shuffle = !shuffle; $('p-shuffle').classList.toggle('on', shuffle); $('p-shuffle').ariaPressed = shuffle;
  if (ctx.kind === 'list' && nowRow >= 0) { queue = listQueue(nowRow); upNext(); }
};
$('p-repeat').onclick = () => {
  repeat = { off: 'all', all: 'one', one: 'off' }[repeat];
  $('p-repeat').classList.toggle('on', repeat !== 'off'); $('p-repeat').classList.toggle('one', repeat === 'one');
  $('p-repeat').title = { off: 'Repeat', all: 'Repeat all', one: 'Repeat one' }[repeat];
};
$('p-vol').value = audio.volume = store('vol', 0.9);
$('p-vol').oninput = e => { audio.volume = +e.target.value; save('vol', audio.volume); };
$('p-queue').onclick = () => { $('qpanel').hidden = !$('qpanel').hidden; $('p-queue').classList.toggle('on', !$('qpanel').hidden); };
setPlayIcons();
if ('mediaSession' in navigator) { navigator.mediaSession.setActionHandler('nexttrack', next); navigator.mediaSession.setActionHandler('previoustrack', prev); }
document.addEventListener('keydown', e => {
  if (e.code !== 'Space' || /INPUT|TEXTAREA|SELECT|BUTTON/.test(document.activeElement?.tagName)) return;
  e.preventDefault(); toggle();
});

// Likes
function syncLikes() {
  document.querySelectorAll('[data-like]').forEach(el => {
    const on = liked.has(T[+el.dataset.like].id); el.classList.toggle('on', on); el.ariaPressed = on;
  });
}
function toggleLike(r) {
  const id = T[r].id; liked.has(id) ? liked.delete(id) : liked.add(id);
  save('liked', [...liked]); syncLikes(); renderSaved();
}

document.addEventListener('click', e => {
  const lk = e.target.closest('[data-like]'); if (lk) { toggleLike(+lk.dataset.like); return; }
  const el = e.target.closest('[data-play]'); if (!el) return;
  const r = +el.dataset.play;
  if (r === nowRow) { toggle(); return; }
  const box = el.closest('[data-ctx]');
  if (box?.dataset.ctx === 'liked') play(r, { kind: 'list', rows: likedRows(), name: 'Liked' });
  else if (box?.dataset.ctx?.startsWith('pl:')) { const i = +box.dataset.ctx.slice(3); play(r, { kind: 'list', rows: PL_ROWS[i], name: PL[i].name }); }
  else if (box?.dataset.ctx === 'queue') { const i = queue.indexOf(r); if (nowRow >= 0) history.push(nowRow); queue = queue.slice(i + 1); if (ctx.kind === 'sound') queue = soundQueue(r); start(r); }
  else play(r);
});

// ---------------------------------------------------------------- controls
$('form').onsubmit = e => { e.preventDefault(); $('q').blur(); searchText($('q').value); };
$('imgbtn').onclick = () => $('file').click();
$('file').onchange = e => { const f = e.target.files[0]; if (f) searchImage(f); e.target.value = ''; };
$('mode').onchange = () => { $('modelabel').textContent = $('mode').selectedOptions[0].text; if (current) show(current.q, current.label, current.seed); };
$('examples').innerHTML = EX.map(x => `<button class="chip" type="button">${esc(x)}</button>`).join('');
$('examples').onclick = e => { const c = e.target.closest('.chip'); if (!c) return; $('q').value = c.textContent; searchText(c.textContent); };

function go(tab) {
  document.querySelectorAll('.tabs button, .snav button').forEach(x => x.classList.toggle('on', x.dataset.tab === (tab === 'playlist' ? 'library' : tab)));
  for (const v of ['search', 'library', 'about', 'playlist']) $('v-' + v).hidden = v !== tab;
  $('screen').scrollTop = 0;
}
document.querySelectorAll('.tabs button, .snav button').forEach(b => b.onclick = () => go(b.dataset.tab));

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

// Library (web player): playlists, saved tracks, recent.
const mosaic = rows => rows.slice(0, 4).map(r => `<img src="covers/${T[r].id}.webp" alt="" loading="lazy">`).join('');
$('cards').innerHTML = PL.map((p, i) => `<button class="card" data-pl="${i}"><div class="mosaic">${mosaic(PL_ROWS[i])}</div>
  <div class="ct">${esc(p.name)}</div><div class="cs">${PL_ROWS[i].length} tracks</div></button>`).join('');
$('cards').onclick = e => { const c = e.target.closest('[data-pl]'); if (c) openPlaylist(+c.dataset.pl); };
function openPlaylist(i) {
  const rows = PL_ROWS[i];
  $('pl-mosaic').innerHTML = mosaic(rows); $('pl-name').textContent = PL[i].name;
  $('pl-sub').textContent = `CLAP search: “${PL[i].query}” · ${rows.length} tracks`;
  $('pl-tracks').dataset.ctx = 'pl:' + i;
  const s = scores(V, D, unit(row(PLV, i))), pct = percentiles(s);
  $('pl-tracks').innerHTML = rows.map(r => trackRow(r, Math.round(100 * pct[r]))).join('');
  $('pl-play').onclick = () => play(rows[0], { kind: 'list', rows, name: PL[i].name });
  go('playlist'); markPlaying();
}
const likedRows = () => [...liked].map(id => BY_ID.get(id)).reverse();
function renderSaved() {
  const rows = likedRows();
  $('savedcount').textContent = rows.length ? `${rows.length} track${rows.length > 1 ? 's' : ''}` : '';
  $('saved').innerHTML = rows.length ? rows.map(r => trackRow(r, null)).join('') : '<div class="empty">Tap the heart on any song to save it here.</div>';
  markPlaying();
}
function renderRecent() {
  $('recent').innerHTML = recent.length ? recent.slice(0, 6).map(id => trackRow(BY_ID.get(id), null)).join('') : '<div class="empty">Songs you play show up here.</div>';
  markPlaying();
}
document.getElementById('v-library').dataset.pill = 'home';
$('pills').onclick = e => {
  const p = e.target.closest('[data-pill]'); if (!p) return;
  document.querySelectorAll('.pill').forEach(x => x.classList.toggle('on', x === p));
  $('v-library').dataset.pill = p.dataset.pill;
};
renderSaved(); renderRecent();

$('aboutcount').textContent = $('sidecount').textContent = T.length.toLocaleString();
$('credits').innerHTML = T.slice().sort((a, b) => a.artist.localeCompare(b.artist))
  .map(t => `<div><a href="${esc(t.url)}" target="_blank" rel="noopener">${esc(t.title)}</a> by ${esc(t.artist)} · ${esc(t.license)}</div>`).join('');


// First screen: empty search; results appear after the first query.
$('reshead').hidden = true;

if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
