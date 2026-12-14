"""Pull a small, genre-diverse sample of FMA-small clips (Defferrard et al. 2017) for the web demo.

Reads only a few parquet row groups of the Hugging Face mirror over HTTP (about 86 MB each) instead of the
7.2 GB zip, picks N tracks spread across top-level genres with at most 2 per artist, and writes
data/audio/<id>.mp3 (re-encoded to 96 kbps for the web) plus data/fma_meta.json with full credits and license.

    python fetch_fma.py            # 200 tracks from 4 row groups
    python fetch_fma.py 300 6
"""
import json, os, sys, subprocess, collections, random
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
import imageio_ffmpeg

REPO = "datasets/benjamin-paine/free-music-archive-small/data"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
GROUPS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
LICENSE_NAMES = {}  # filled from dataset features when present

fs = HfFileSystem()
shards = sorted(fs.ls(REPO, detail=False))
first = pq.ParquetFile(fs.open(shards[0]))
feat = json.loads(first.schema_arrow.metadata[b"huggingface"])["info"]["features"]
GENRES = feat["genres"]["feature"]["names"]
if "names" in feat.get("license", {}):
    LICENSE_NAMES = dict(enumerate(feat["license"]["names"]))

# FMA-small's 8 balanced top-level genres; map each fine genre to one by name.
TOP = ["Electronic", "Experimental", "Folk", "Hip-Hop", "Instrumental", "International", "Pop", "Rock"]
HINTS = {"Hip-Hop": ["hip-hop", "rap", "trip-hop"], "Electronic": ["electro", "techno", "house", "ambient electronic",
         "dubstep", "drum & bass", "glitch", "idm", "downtempo", "chip", "breakbeat", "dance", "trance", "jungle"],
         "Folk": ["folk", "americana", "bluegrass", "singer-songwriter"], "Rock": ["rock", "punk", "metal", "grunge",
         "garage", "shoegaze", "psych", "noise-rock", "post-"], "Pop": ["pop", "synth-pop"],
         "International": ["african", "afrobeat", "balkan", "brazilian", "celtic", "cumbia", "latin", "indian",
         "asia", "middle east", "reggae", "dub", "polka", "bollywood", "flamenco", "klezmer", "french", "spanish"],
         "Instrumental": ["instrumental", "soundtrack", "ambient", "classical", "piano", "new age", "chamber"],
         "Experimental": ["experimental", "noise", "drone", "sound collage", "audio collage", "avant", "field",
         "musique", "improv", "sound art", "electroacoustic", "unclassifiable"]}

def top_genre(names):
    low = [n.lower() for n in names]
    for g in TOP:                                   # exact top-level name wins
        if g.lower() in low: return g
    for g, keys in HINTS.items():
        if any(k in n for n in low for k in keys): return g
    return "Experimental"

# Spread the row groups across the shards.
rng = random.Random(7)
picks = [(shards[int(i * len(shards) / GROUPS)], None) for i in range(GROUPS)]  # one row group per shard
rows = []
for shard, _ in picks:
    f = pq.ParquetFile(fs.open(shard))
    rg = rng.randrange(f.metadata.num_row_groups)
    print(f"reading {os.path.basename(shard)} row group {rg}…", flush=True)
    for r in f.read_row_group(rg).to_pylist():
        r["_shard"] = os.path.basename(shard); rows.append(r)
print(f"{len(rows)} candidates")

# Host only clips whose license allows sharing the whole recording (CC, CC0, Free Art, FMP); drop "FMA Sound
# Recording Common Law" and Sampling+ (sampling-only) tracks.
BAD = ("Common Law", "Sampling+")
ok = [r for r in rows if r["audio"] and r["audio"].get("bytes")
      and not any(b in str(LICENSE_NAMES.get(r["license"], "")) for b in BAD)]
for r in ok:
    r["_genres"] = [GENRES[g] for g in (r["genres"] or [])]
    r["_top"] = top_genre(r["_genres"])
by = collections.defaultdict(list)
for r in ok: by[r["_top"]].append(r)
for g in by: rng.shuffle(by[g])

chosen, per_artist = [], collections.Counter()
while len(chosen) < N and any(by.values()):          # round-robin over genres = balanced sample
    for g in TOP:
        while by.get(g):
            r = by[g].pop()
            if per_artist[r["artist"]] < 2:
                chosen.append(r); per_artist[r["artist"]] += 1; break
        if len(chosen) >= N: break
print("genre mix:", collections.Counter(r["_top"] for r in chosen))

os.makedirs(os.path.join(OUT, "audio"), exist_ok=True)
ff = imageio_ffmpeg.get_ffmpeg_exe()
meta = {}
for i, r in enumerate(chosen):
    tid = "".join(c for c in os.path.splitext(os.path.basename(r["audio"]["path"]))[0] if c.isalnum())
    out = os.path.join(OUT, "audio", tid + ".mp3")
    p = subprocess.run([ff, "-v", "error", "-y", "-i", "pipe:0", "-ac", "2", "-ar", "44100", "-b:a", "96k", out],
                       input=r["audio"]["bytes"], capture_output=True)
    if p.returncode or not os.path.exists(out):
        print("  skip", tid, p.stderr[:120]); continue
    lic = r["license"]
    meta[tid + ".mp3"] = {
        "title": r["title"] or "Untitled", "artist": r["artist"] or "Unknown", "album": r["album_title"],
        "genre": r["_top"], "genres": r["_genres"], "listens": r["listens"], "url": r["url"],
        "artist_url": r["artist_url"], "license": LICENSE_NAMES.get(lic, lic),
        "cc": {"by": bool(r["require_attribution"]), "nc": not r["allow_commercial_use"],
               "nd": not r["allow_derivatives"], "sa": bool(r["require_share_alike"])},
        "released": str(r["released"])[:10] if r["released"] else None,
    }
    print(f"  [{i+1}/{len(chosen)}] {tid}  {r['_top']:<13} {r['artist']} — {r['title']}", flush=True)
json.dump(meta, open(os.path.join(OUT, "fma_meta.json"), "w"), indent=1)
print(f"wrote {len(meta)} clips → {OUT}/audio")
