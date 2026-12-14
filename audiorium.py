# Audiorium — Music Recommendation Engine
# Implements the Audiorium flow from the poster (Figure 1):
#   Search (blue): text prompt  → CLAP text-to-audio              → Top N → Rule-Based Ordering → recommendations
#   Search (blue): image upload → OpenCLIP image-to-audio (→ CLAP) → Top N → Rule-Based Ordering → top song
#   Queue  (red):  song selected → CLAP audio-to-audio KNN         → Top N → Rule-Based Ordering → auto-queue (loops)
#
# pip install -r requirements.txt   ·   python fetch_fma.py && python build_index.py   ·   python audiorium.py

import os, json, glob
import numpy as np

BASE_DIR     = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_DIR     = os.path.join(BASE_DIR, "data")
AUDIO_FOLDER = os.path.join(DATA_DIR, "audio")
INDEX_PATH   = os.path.join(DATA_DIR, "clap_vectors.npy")       # N x 512 unit CLAP audio vectors
META_PATH    = os.path.join(DATA_DIR, "tracks.json")   # one entry per index row: id, file, title, artist, genres, ...

CLAP_ID = "laion/larger_clap_music_and_speech"

# Mood/genre prompts that bridge an image into the audio space (OpenCLIP zero-shot → CLAP text).
MUSIC_PROMPTS = [
    "upbeat energetic music", "melancholic sad music", "aggressive heavy rock music",
    "calm relaxing ambient music", "romantic love music", "dance electronic music",
    "acoustic folk music", "smooth jazz music", "classical orchestral music",
    "hip hop urban music", "dramatic cinematic music", "dark moody atmospheric music",
    "happy cheerful pop music", "intense workout music", "dreamy ethereal music",
    "rainy lo-fi music", "experimental noise music", "world folk music with traditional instruments",
]

# ── Models (loaded lazily so importing this file is cheap) ─────────────────────

_m = {}

def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

def clap():
    if "clap" not in _m:
        from transformers import ClapModel, ClapProcessor
        _m["clap_proc"] = ClapProcessor.from_pretrained(CLAP_ID)
        _m["clap"] = ClapModel.from_pretrained(CLAP_ID).to(_device()).eval()
    return _m["clap"], _m["clap_proc"]

def openclip():
    if "clip" not in _m:
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        _m["clip"] = (model.to(_device()).eval(), preprocess, open_clip.get_tokenizer("ViT-B-32"))
    return _m["clip"]

def _feats(out):
    """transformers <5 returns the projected embedding tensor; 5.x wraps it (pooler_output). Accept both."""
    return (out if hasattr(out, "cpu") else out.pooler_output).cpu().numpy()

def _unit(v):
    v = np.asarray(v, dtype="float32")
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

# ── Embedding helpers ─────────────────────────────────────────────────────────

def embed_audio(path):
    """CLAP audio encoder: an audio file → unit vector in the CLAP latent space."""
    import torch, librosa
    model, proc = clap()
    wav, _ = librosa.load(path, sr=48000, mono=True)
    inputs = proc(audio=wav, sampling_rate=48000, return_tensors="pt").to(model.device)
    with torch.no_grad():
        return _unit(_feats(model.get_audio_features(**inputs))[0])

def embed_text(texts):
    """CLAP text encoder: list of strings → unit vectors in the CLAP latent space."""
    import torch
    model, proc = clap()
    inputs = proc(text=list(texts), return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        return _unit(_feats(model.get_text_features(**inputs)))

def embed_image(image):
    """
    OpenCLIP image-to-audio. CLAP has no image encoder, so the image reaches the audio space through words:
    OpenCLIP scores the image against MUSIC_PROMPTS, and the query is the score-weighted mix of those prompts'
    CLAP text embeddings (not just the single best label, which throws the rest of the picture away).
    image: path or PIL.Image.  Returns (clap_vector, [(label, prob), ...] top 3).
    """
    import torch
    from PIL import Image
    model, preprocess, tok = openclip()
    img = image if isinstance(image, Image.Image) else Image.open(image)
    x = preprocess(img.convert("RGB")).unsqueeze(0).to(_device())
    with torch.no_grad():
        f_img = model.encode_image(x); f_txt = model.encode_text(tok(MUSIC_PROMPTS).to(_device()))
        f_img = f_img / f_img.norm(dim=-1, keepdim=True); f_txt = f_txt / f_txt.norm(dim=-1, keepdim=True)
        p = (100.0 * f_img @ f_txt.T).softmax(dim=-1)[0].cpu().numpy()
    q = _unit(p @ embed_text(MUSIC_PROMPTS))
    top = np.argsort(-p)[:3]
    return q, [(MUSIC_PROMPTS[i], float(p[i])) for i in top]

# ── Index ─────────────────────────────────────────────────────────────────────

class Library:
    """Track vectors + per-row metadata. Exact cosine search (what FAISS IndexFlatIP computes) as one matrix
    multiply: FAISS was dropped because faiss-cpu and torch each bundle libomp and abort together on macOS.
    shortcut: brute force is instant up to ~100k tracks; past that, add an approximate index (e.g. FAISS HNSW)."""

    def __init__(self, vectors, tracks):
        self.vectors, self.tracks = np.asarray(vectors, dtype="float32"), tracks
        self.by_id = {t["id"]: i for i, t in enumerate(tracks)}

    @property
    def size(self):
        return len(self.vectors)

    @classmethod
    def load(cls, index_path=INDEX_PATH, meta_path=META_PATH):
        return cls(np.load(index_path), json.load(open(meta_path)))

    def vector(self, row):
        return self.vectors[int(row)]

    def top_n(self, q, n):
        """Top N songs: (row, accuracy score) pairs, best first."""
        s = self.vectors @ _unit(q)
        rows = np.argsort(-s)[:min(n, self.size)]
        return [(int(i), float(s[i])) for i in rows]

def build_index(audio_folder=AUDIO_FOLDER, meta=None):
    """Embed every track and save the index. meta: optional {file_basename: {title, artist, ...}}."""
    paths = sorted(glob.glob(os.path.join(audio_folder, "**", "*.mp3"), recursive=True) +
                   glob.glob(os.path.join(audio_folder, "**", "*.wav"), recursive=True))
    print(f"Found {len(paths)} audio files — embedding now...")
    vecs, tracks = [], []
    for i, path in enumerate(paths):
        try:
            vecs.append(embed_audio(path))
        except Exception as e:                      # one bad file must not sink the whole index
            print(f"  skipped {os.path.basename(path)}: {e}"); continue
        name = os.path.basename(path)
        t = {"id": os.path.splitext(name)[0], "file": os.path.relpath(path, audio_folder), "title": name}
        t.update((meta or {}).get(name, {}))
        tracks.append(t)
        print(f"  [{i+1}/{len(paths)}] {name}")
    emb = np.vstack(vecs).astype("float32")
    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    np.save(INDEX_PATH, emb)
    json.dump(tracks, open(META_PATH, "w"), indent=1)
    print(f"Index saved: {len(emb)} tracks → {INDEX_PATH}")
    return Library(emb, tracks)

# ── Rule-Based Ordering ───────────────────────────────────────────────────────

def rule_based_ordering(hits, k=5, temperature=0.03, rng=None, exclude=()):
    """
    From a wider candidate pool (the Top N hits), draw k tracks by score-weighted sampling without replacement,
    then re-sort by score. Cosine scores sit in a narrow band (~0.2–0.5), so the softmax needs a small
    temperature: 0.03 keeps the best matches most likely while letting near-ties trade places
    ("slight randomization"). temperature=0 → plain top-k (Semantic Match).
    hits: [(row, score)] best first.  Returns [(row, score)].
    """
    hits = [h for h in hits if h[0] not in exclude]
    if temperature <= 0 or len(hits) <= k:
        return hits[:k]
    rng = rng or np.random.default_rng()
    s = np.array([h[1] for h in hits])
    w = np.exp((s - s.max()) / temperature); w /= w.sum()
    chosen = rng.choice(len(hits), size=k, replace=False, p=w)
    return sorted((hits[i] for i in chosen), key=lambda h: -h[1])

# ── Search path (blue) ────────────────────────────────────────────────────────

def search_by_text(lib, prompt, k=6, pool_factor=3, temperature=0.03):
    """User prompt → CLAP text-to-audio → Top N → Rule-Based Ordering → recommendations."""
    return rule_based_ordering(lib.top_n(embed_text([prompt])[0], k * pool_factor), k, temperature)

def search_by_image(lib, image, k=6, pool_factor=3, temperature=0.03):
    """Uploaded image → OpenCLIP image-to-audio → Top N → Rule-Based Ordering. Returns (hits, mood labels)."""
    q, labels = embed_image(image)
    return rule_based_ordering(lib.top_n(q, k * pool_factor), k, temperature), labels

# ── Queue path (red) ──────────────────────────────────────────────────────────

def build_queue(lib, seed_row, queue_length=10, pool=18, temperature=0.03, rng=None):
    """
    User selects a song → CLAP audio-to-audio KNN → Top N → Rule-Based Ordering → next song; each queued song
    becomes the next seed (the loop in Figure 1). Uses the stored index vectors, so nothing is re-embedded.
    Returns [(row, score)] where score is the similarity to the song before it.
    """
    queue, visited, current = [], {seed_row}, seed_row
    while len(queue) < queue_length:
        nxt = rule_based_ordering(lib.top_n(lib.vector(current), pool), 1, temperature, rng, exclude=visited)
        if not nxt:
            break
        queue.append(nxt[0]); visited.add(nxt[0][0]); current = nxt[0][0]
    return queue

# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    lib = Library.load() if os.path.exists(INDEX_PATH) else build_index()
    name = lambda r: f"{lib.tracks[r].get('title')} — {lib.tracks[r].get('artist', '?')}"

    print("\n── Text Search ─────────────────────────────────────")
    for r, s in search_by_text(lib, "chill hip hop song with fat 808s"):
        print(f"  {s:.3f}  {name(r)}")

    print("\n── Auto Queue ──────────────────────────────────────")
    print(f"  seed: {name(0)}")
    for r, s in build_queue(lib, 0, queue_length=8):
        print(f"  {s:.3f}  {name(r)}")
