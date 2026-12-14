"""Embed the clips with CLAP and export everything the static web app needs.

    python build_index.py

Writes:
  data/clap_vectors.npy, data/tracks.json            (for audiorium.py in Python)
  web/data/vectors.bin   float32 [N x 512] unit CLAP audio vectors, row order = tracks.json
  web/data/prompts.bin   float32 [P x 512] unit CLAP text vectors of audiorium.MUSIC_PROMPTS (image bridge)
  web/data/tracks.json   credits, license, genre, duration, cover path
  web/audio/*.mp3        the clips;  web/covers/*.webp  mel-spectrogram covers
"""
import os, json, shutil
import numpy as np, librosa
from PIL import Image
import audiorium as A

WEB = os.path.join(A.BASE_DIR, "web")
meta = json.load(open(os.path.join(A.DATA_DIR, "fma_meta.json")))
lib = A.build_index(A.AUDIO_FOLDER, meta)

for d in ("data", "audio", "covers"):
    os.makedirs(os.path.join(WEB, d), exist_ok=True)

vecs = lib.vectors.astype("<f4")
vecs.tofile(os.path.join(WEB, "data", "vectors.bin"))
A.embed_text(A.MUSIC_PROMPTS).astype("<f4").tofile(os.path.join(WEB, "data", "prompts.bin"))

# Cover = the clip's own log-mel spectrogram, tinted toward a per-genre hue (FMA has no artwork).
TINT = {"Electronic": (120, 200, 190), "Experimental": (170, 150, 210), "Folk": (210, 180, 120), "Hip-Hop": (220, 140, 110),
        "Instrumental": (150, 200, 150), "International": (230, 190, 90), "Pop": (220, 150, 190), "Rock": (200, 110, 100)}

def cover(path, genre, out):
    y, sr = librosa.load(path, sr=22050, mono=True, offset=5, duration=12)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=96, hop_length=1024), ref=np.max)
    v = np.clip((S + 70) / 70, 0, 1)[::-1]                               # low notes at the bottom
    v = np.array(Image.fromarray((v * 255).astype("uint8")).resize((160, 160), Image.BICUBIC)) / 255.0
    base, tint = np.array([16, 26, 20]), np.array(TINT.get(genre, (150, 200, 150)))
    rgb = base + (tint - base) * (v[..., None] ** 1.6)
    Image.fromarray(rgb.clip(0, 255).astype("uint8")).save(out, quality=72)

web_tracks = []
for i, t in enumerate(lib.tracks):
    src = os.path.join(A.AUDIO_FOLDER, t["file"])
    shutil.copy2(src, os.path.join(WEB, "audio", t["id"] + ".mp3"))
    cover(src, t.get("genre"), os.path.join(WEB, "covers", t["id"] + ".webp"))
    web_tracks.append({k: t.get(k) for k in ("id", "title", "artist", "album", "genre", "genres", "listens",
                                             "url", "artist_url", "license", "released")}
                      | {"duration": round(librosa.get_duration(path=src), 1)})
json.dump({"model": A.CLAP_ID, "dim": int(vecs.shape[1]), "prompts": A.MUSIC_PROMPTS, "tracks": web_tracks},
          open(os.path.join(WEB, "data", "tracks.json"), "w"), separators=(",", ":"))
print(f"web export: {len(web_tracks)} tracks, vectors {vecs.shape}")

# Example queries embedded ahead of time, so the page shows real results before the browser model loads.
EXAMPLES = ["rainy, ambient, and a bit melancholic", "chill hip hop song with fat 808s", "sunny acoustic guitar by the sea",
            "dark industrial noise", "joyful brass and drums from far away", "late night synthwave drive"]
A.embed_text(EXAMPLES).astype("<f4").tofile(os.path.join(WEB, "data", "examples.bin"))
json.dump(EXAMPLES, open(os.path.join(WEB, "data", "examples.json"), "w"))

# Mood playlists for the Library: each is a CLAP query, so its tracks are a real search over the library.
PLAYLISTS = [("Rain Sessions", "rainy, ambient, and a bit melancholic"), ("Deep Focus", "calm instrumental music for deep focus"),
             ("Ambient Work", "soft ambient pads and drones, slow and spacious"), ("Late Night", "slow moody late night music"),
             ("Travel", "bright upbeat music with forward motion"), ("Nature Field", "organic acoustic guitar and natural sounds"),
             ("Head Nod", "laid back hip hop beat with boom bap drums"), ("Far Away", "traditional folk music from around the world")]
A.embed_text([q for _, q in PLAYLISTS]).astype("<f4").tofile(os.path.join(WEB, "data", "playlists.bin"))
json.dump([{"name": n, "query": q} for n, q in PLAYLISTS], open(os.path.join(WEB, "data", "playlists.json"), "w"))
