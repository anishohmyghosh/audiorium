"""Pull a genre-balanced sample of FMA-small clips (Defferrard et al. 2017) for the web demo.

Reads random parquet row groups of the Hugging Face mirror over HTTP (about 86 MB, 100 tracks each) instead of
the 7.2 GB zip, until every top-level genre has enough candidates; then tops the library up to N tracks, equal per
genre, at most 2 per artist. Clips already in data/audio are kept (so saved likes stay valid).
Writes data/audio/<id>.mp3 (96 kbps) and data/fma_meta.json with full credits and license.

    python fetch_fma.py 1000
"""
import json, os, sys, subprocess, collections, random
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
import imageio_ffmpeg

REPO = "datasets/benjamin-paine/free-music-archive-small/data"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
MAX_GROUPS = int(sys.argv[2]) if len(sys.argv) > 2 else 60
ARTIST_CAP = int(os.environ.get("ARTIST_CAP", 2))   # some genres (FMA Instrumental) are dominated by a few prolific artists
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

# Host only clips whose license allows sharing the whole recording (CC, CC0, Free Art, FMP); drop "FMA Sound
# Recording Common Law" and Sampling+ (sampling-only) tracks.
BAD = ("Common Law", "Sampling+")
META = os.path.join(OUT, "fma_meta.json")
old = json.load(open(META)) if os.path.exists(META) else {}
old = {k: v for k, v in old.items() if os.path.exists(os.path.join(OUT, "audio", k))}
have = collections.Counter(v["genre"] for v in old.values())
per_artist = collections.Counter(v["artist"] for v in old.values())
target = {g: N // len(TOP) + (i < N % len(TOP)) for i, g in enumerate(TOP)}
need = {g: max(0, target[g] - have[g]) for g in TOP}
print("have", dict(have), "→ need", need)

rng = random.Random(11 + len(old))                      # a different chunk order on each top-up
groups = [(sh, rg) for sh in shards for rg in range(pq.ParquetFile(fs.open(sh)).metadata.num_row_groups)]
rng.shuffle(groups)
pool = collections.defaultdict(list)
tid_of = lambda r: "".join(c for c in os.path.splitext(os.path.basename(r["audio"]["path"]))[0] if c.isalnum())
for n, (shard, rg) in enumerate(groups[:MAX_GROUPS]):
    if all(len(pool[g]) >= 3 * need[g] for g in TOP):            # headroom: chunks hold whole albums, artist cap rejects many
        break
    print(f"reading {os.path.basename(shard)} row group {rg}…", flush=True)
    for r in pq.ParquetFile(fs.open(shard)).read_row_group(rg).to_pylist():
        if not (r["audio"] and r["audio"].get("bytes")) or any(b in str(LICENSE_NAMES.get(r["license"], "")) for b in BAD):
            continue
        if tid_of(r) + ".mp3" in old:
            continue
        r["_genres"] = [GENRES[g] for g in (r["genres"] or [])]
        r["_top"] = top_genre(r["_genres"])
        if len(pool[r["_top"]]) < 5 * max(need[r["_top"]], 1):    # don't hoard audio we won't use
            pool[r["_top"]].append(r)
print("candidates", {g: len(pool[g]) for g in TOP})

chosen = []
for g in TOP:
    rng.shuffle(pool[g]); took = 0
    for r in pool[g]:
        if took >= need[g]: break
        if per_artist[r["artist"]] < ARTIST_CAP:
            chosen.append(r); per_artist[r["artist"]] += 1; took += 1
    if took < need[g]: print(f"  {g}: only {took}/{need[g]} new (raise MAX_GROUPS)")
print("adding:", collections.Counter(r["_top"] for r in chosen))

os.makedirs(os.path.join(OUT, "audio"), exist_ok=True)
ff = imageio_ffmpeg.get_ffmpeg_exe()
meta = dict(old)
for i, r in enumerate(chosen):
    tid = tid_of(r)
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
json.dump(meta, open(META, "w"), indent=1)
print(f"library: {len(meta)} clips →", dict(collections.Counter(v["genre"] for v in meta.values())))
