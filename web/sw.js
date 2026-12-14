// Offline shell: cache the app, data and covers so it opens like an app. Audio streams from the network
// (browsers need Range requests for seeking, which a simple cache doesn't serve).
const V = 'audiorium-v2';
const SHELL = ['./', 'index.html', 'app.js', 'rank.js', 'manifest.webmanifest', 'icon-192.png',
  'data/tracks.json', 'data/vectors.bin', 'data/prompts.bin', 'data/prompts_clip.bin', 'data/examples.json', 'data/examples.bin', 'data/playlists.json', 'data/playlists.bin'];
self.addEventListener('install', e => e.waitUntil(caches.open(V).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== V).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.origin !== location.origin || u.pathname.includes('/audio/')) return;
  // Network first so updates show up; fall back to cache when offline.
  e.respondWith(fetch(e.request).then(r => { if (r.ok) { const c = r.clone(); caches.open(V).then(x => x.put(e.request, c)); } return r; })
    .catch(() => caches.match(e.request)));
});
