# Audiorium
### Cultivating Diversity in Music Recommendation with Latent Representations of Audio

> A next-generation, culturally inclusive music recommendation system that surfaces music based on meaning — not popularity, streams, or label affiliation.

**▶ Try the demo:** https://anishohmyghosh.github.io/audiorium/ — search 1,000 Free Music Archive clips by text or photo, right in your browser.

**Author:** Anish Ghosh (`axg1652@miami.edu`)   
**Affiliation:** Department of Music Engineering & Department of Interactive Media, University of Miami  
**Course:** Design with AI — Fall 2025

---

## Table of Contents
- [Introduction](#introduction)
- [The Problem](#the-problem)
- [Dataset](#dataset)
- [Methods](#methods)
- [System Architecture](#system-architecture)
- [User Interface](#user-interface)
- [Related Work](#related-work)
- [Evaluation](#evaluation)
- [Future Work](#future-work)
- [Web Demo](#web-demo)
- [Setup & Usage](#setup--usage)
- [References](#references)

---

## Introduction

**Audiorium** is named after a fusion of *audio* + *museum / terrarium / aquarium* — a space where users cultivate their own ecosystem of music. The application was built around one core idea: music recommendation should be driven by sonic and semantic meaning, not by engagement metrics, streaming counts, or label affiliation.

**Research Question:**
> How can machine learning be utilized to develop a music recommendation algorithm that works beyond searching?

**Target users:** Music lovers who want to go beyond the mainstream and genuinely diversify what they listen to.

---

## The Problem

With the emergence of music streaming, recommendation algorithms have become a primary force in culture curation and global discovery. Current platforms suffer from two compounding issues:

- **Feature Translation Gap:** Audio features used in mainstream algorithms struggle to translate inclusively across genres and cultures.
- **Recommendation Homogenization:** Algorithmic optimization for engagement creates echo chambers of western pop dominance — rewarding the familiar and profitable rather than delivering transformative experiences.

---

## Dataset

**Free Music Archive (FMA) Small Dataset** — the standard benchmark for genre classification and audio feature extraction.

| Property | Detail |
|---|---|
| Genre coverage | 161 genres, from broad (Rock) to niche (Glitch) |
| Dataset sizes | Small (8k tracks) → Full (106k tracks) |
| Precomputed features | MFCCs, Chroma, and more |
| License | Creative Commons — open for raw audio research |

---

## Methods

Audiorium combines three complementary AI capabilities:

| Capability | Model | Description |
|---|---|---|
| Text-to-Audio Search | CLAP | Natural language queries mapped to audio embeddings |
| Audio-to-Audio KNN | CLAP | Find tracks with similar sonic principal components |
| Image-to-Audio | OpenCLIP | Visual context mapped to audio via shared latent space |

Additional design decisions:
- Inspired by Spotify's **Text2Track** and **MusicMakerHub**
- **Rule-Based Ordering** adds slight randomization to top results, ensuring equitable distribution of diverse content over pure similarity ranking

---

## System Architecture

![Audiorium System Flow](assets/audioriumflow.png)

The system runs two parallel pipelines:

**Search pipeline (text or image input):**
```
User Prompt / Photo  →  CLAP text-to-audio / OpenCLIP image-to-audio
                     →  Top N Songs (Track ID + Accuracy Score)
                     →  Rule-Based Ordering
                     →  Recommendation Songs & Artist
```

**Queue pipeline (song selection):**
```
User Selects a Song  →  CLAP audio-to-audio KNN
                     →  Top N Songs (Track ID + Accuracy Score)
                     →  Rule-Based Ordering
                     →  Automatic Queue of Songs
```

**Index:** All audio is pre-embedded with CLAP (`laion/larger_clap_music_and_speech`) as unit vectors, so similarity is one dot product (exact cosine search, the same thing a FAISS `IndexFlatIP` computes). At FMA-small/medium scale that is instant; an approximate index only pays off past ~100k tracks.

**Image-to-audio:** CLAP has no image encoder, so a photo reaches the audio space through words. OpenCLIP scores the photo against a set of mood prompts, and the query becomes the probability-weighted mix of those prompts' CLAP text vectors.

**Rule-Based Ordering:** draw *k* songs from a Top-(3k) pool, weighted by `softmax(score / 0.03)`, then re-sort by score. CLAP cosines sit in a narrow band (~0.1–0.5), so the small temperature keeps the best matches most likely while near-ties trade places. Temperature 0 is plain top-k.

---

## User Interface

The GUI is a hybrid of a **text-bar interface** (like ChatGPT) and a **standard media player** (like Spotify). Prototyped in **Rork**, a Lovable/Cursor-based AI app prototyping tool using JSON prompting.

**Interface elements:**
- Central search bar for natural language queries
- Photo upload / camera access directly from the search bar (multimodal input)
- Results (playlists, artists) surface dynamically above the input
- Sidebar: search history, playlists, user library
- Conceptual 3D universe / neural map of music for visual discovery

**Changes from initial proposal:**
- Geolocation (Pokémon GO-style music discovery) was cut from scope
- Image-to-Audio input was added to make the experience more interactive

### Screenshots

| Search | Results | Artists |
|:---:|:---:|:---:|
| ![Search home](assets/audiorium_search_1.png) | ![Search results](assets/audiorium_search_2.png) | ![Artists](assets/audiorium_search_3.png) |

| Explore | Library |
|:---:|:---:|
| ![Explore](assets/audiorium_explore.png) | ![Library](assets/audiorium_library.png) |

---

## Related Work

| Project | Description |
|---|---|
| Musixmatch Music Lens | AI agent for music discovery |
| Music Atlas | Discovery and geographic visualization tool |
| Magenta SpaceDJ | AI-powered DJ / music tool |
| Liu et al. — CLAP (2023) | Core reference: AI-assisted sound searching via contrastive language-audio pretraining |
| Liu (2024) — CLAPSearch | Search interface built on CLAP latent space |
| Text2Tracks (Spotify Research) | Prompt-based music recommendations with generative retrieval |
| How Bad Is Your Streaming Music? | Spotify API + AI storytelling / taste critique |

---

## Evaluation

### Methodology

![Evaluation Design](assets/audieval.png)

Recommendations were collected from Audiorium, Spotify, and Apple Music, then evaluated across two dimensions — algorithmic (1,000 songs) and via user study (10 songs).

---

### Quantitative: Homogeneity Score

Measures the proportion of **major-label artists** among 1,000 recommended songs per algorithm (0 = fully independent, 1 = all major label). The population baseline — the real-world ratio of label to non-label music — is **0.3**, making that the ideal target score.

| | Audiorium | Spotify | Apple Music |
|---|---|---|---|
| **Homogeneity Score** | **0.28** | 0.61 | 0.83 |

*Table 1: Homogeneity scores for 1,000 recommended songs per algorithm*

Audiorium's score of **0.28** is the closest to the 0.3 target, confirming the algorithm is effectively label-blind and does not reward streaming popularity or label affiliation.

---

### Qualitative: User Study (Likert 1–5)

Participants listened to recommendations from each platform and rated them on diversity and likability.

| Measure | Audiorium | Spotify | Apple Music |
|---|---|---|---|
| **Diversity** | **3.62** | 2.21 | 1.35 |
| **Likability** | 1.49 | 3.25 | 2.51 |

*Table 2: Likert scale means for user perception of diversity and likability*

Audiorium achieved the **highest diversity score** by a significant margin. The lower likability score is attributed to a known confounding variable: Audiorium's recommendations come from an open-source dataset, while Spotify and Apple Music surface commercially released and professionally produced music that participants are more predisposed to enjoy.

---

## Future Work

- Retrain on the **Free Music Archive Large Dataset** (106k tracks) for broader coverage
- **Longitudinal studies** comparing commercial algorithms to Audiorium over days to weeks of real use
- Quantify the performance of the **image-to-audio recommendation** capability independently
- Explore integration with real-world music catalogs to reduce the open-source dataset confound in likability evaluation

---

## Web Demo

`web/` is a static, phone-style app (no server) published with GitHub Pages:

- **Text search** — your words are encoded in the browser by the same CLAP model (ONNX via transformers.js, 127 MB quantized, cached after the first search; verified against the Python model: identical top-10 in fp32, 9/10 overlap in q8). The example chips use pre-computed embeddings and work instantly.
- **Photo search** — CLIP ViT-B/32 in the browser → mood prompts → CLAP (as above).
- **Queue** — tap a song: audio-to-audio nearest neighbours → Rule-Based Ordering → next song, repeated.
- **Library** (desktop) — eight mood playlists (each a CLAP query over the library), saved tracks and recent plays (kept in your browser), and a player bar with shuffle, repeat and an up-next queue.
- **Ordering menu** — *Semantic Match* (top-k), *Discovery Mix* (rule-based ordering), *Hidden Gems* (same pool, nudged toward less-played tracks using FMA listen counts).
- **Music** — 1,000 thirty-second FMA-small clips, 125 from each of its 8 genres, each credited with its Creative Commons license; tracks under non-CC terms are excluded. Covers are each clip's own mel spectrogram.

Run it locally: `cd web && python -m http.server 8000` → http://localhost:8000

---

## Setup & Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python fetch_fma.py 1000      # genre-balanced FMA-small sample → data/audio (reads parquet row groups, not the 7.2 GB zip)
python build_index.py         # CLAP-embed every clip → data/ (Python) and web/ (demo)
python audiorium.py           # text search + auto-queue demo in the terminal
```

```python
import audiorium as A
lib = A.Library.load()

A.search_by_text(lib, "chill lo-fi with piano and rain")         # [(row, score), ...]
hits, moods = A.search_by_image(lib, "photo.jpg")                # + the mood prompts the photo matched
A.build_queue(lib, seed_row=0, queue_length=10)                  # audio-to-audio auto-queue
lib.tracks[row]                                                  # title, artist, genre, license, FMA url
```

Tests (no model download needed): `python test_audiorium.py` and `node web/rank.test.mjs`.
`Audiorium.ipynb` walks through the same flow step by step.

### Project Structure

```
audiorium/
├── audiorium.py         # engine: CLAP/OpenCLIP embeddings, Top N, Rule-Based Ordering, queue
├── fetch_fma.py         # pull a genre-balanced, license-filtered FMA-small sample
├── build_index.py       # embed clips; export vectors, covers and clips for the web demo
├── test_audiorium.py    # ranking checks
├── Audiorium.ipynb      # walkthrough notebook
├── tools/clip_prompts.mjs   # CLIP text vectors of the mood prompts (for in-browser photo search)
├── web/                 # the static demo (index.html, app.js, rank.js, data/, audio/, covers/)
└── assets/              # poster, diagrams, prototype screenshots
```

### Credits

Music: [Free Music Archive](https://freemusicarchive.org) via FMA (Defferrard et al., 2017); each clip keeps its artist's Creative Commons license, listed in the demo's About tab. Models: [LAION CLAP](https://huggingface.co/laion/larger_clap_music_and_speech), [OpenAI CLIP](https://huggingface.co/openai/clip-vit-base-patch32) / [OpenCLIP](https://github.com/mlfoundations/open_clip), [transformers.js](https://github.com/huggingface/transformers.js).

---

## References

1. Anderson, A., Maystre, L., Anderson, I., Mehrotra, R., & Lalmas, M. (2020). Algorithmic effects on the diversity of consumption on Spotify. *Proceedings of The Web Conference 2020*, 2155–2165.
2. Born, G., & Diaz, F. (2021). Artificial intelligence, music recommendation, and the curation of culture: A white paper. Schwartz Reisman Institute for Technology and Society, University of Toronto.
3. Defferrard, M., Benzi, K., Vandergheynst, P., & Bresson, X. (2017). FMA: A dataset for music analysis. *Proceedings of ISMIR 2017*, 316–323.
4. Liu, H. (2023). AI-assisted sound searching based on contrastive language-audio pretraining (CLAP).
5. Liu, H. (2024). Learning audio patterns with latent diffusion models and contrastive learning [Doctoral dissertation, University of Surrey].
6. Schedl, M., Zamani, H., Chen, C. W., Deldjoo, Y., & Elahi, M. (2018). Current challenges and visions in music recommender systems research. *International Journal of Multimedia Information Retrieval*, 7(2), 95–116.
7. Sturm, B. L. (2014). A simple method to determine if a music information retrieval system is a "horse." *IEEE Transactions on Multimedia*, 16(6), 1636–1644.
8. Zhu, P., Pang, R., Jiao, Y., & Tang, K. (2023). Text2Track: Text-to-Track generation with high-fidelity and structural consistency. *Proceedings of the 31st ACM International Conference on Multimedia*.
