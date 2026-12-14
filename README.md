# Khmer AutoDub (`khmer-autodub`)

Automated Khmer movie, anime, and series dubbing studio that pairs an ARM64 VPS control plane (`google-colab-cli`, `khmer-autosub-addon`, SQLite job queue, web dashboard, and Stremio addon) with a free Google Colab T4 GPU worker running `ravuthz/VoxCPM2-khmer`, Demucs vocal/M&E separation, and FFmpeg sidechain mixing.

> For full architecture diagrams, state transitions, and audio/subtitle signal processing details, see [FLOW.md](FLOW.md).

---

## Key Capabilities

- **Zero-GPU-Cost VPS Control Plane:** The dashboard, queue worker, subtitle exporter, and Stremio server run lightweight on a VPS (`127.0.0.1:7225`), bursting heavy GPU workloads onto ephemeral free Colab T4 sessions (`colab new` $\rightarrow$ `exec` $\rightarrow$ `download` $\rightarrow$ `colab stop`).
- **Integrated Khmer Subtitles:** Pulls translated `.srt` tracks straight from [`khmer-autosub-addon`](http://127.0.0.1:7205) (`--autosub-key` or `--autosub-query`), or accepts local `.srt`/`.vtt` files.
- **Three Casting & Voice Modes:**
  - `llm-cast` *(default)* — LLM dialogue director tags per-cue speaker identity, selects from **14 Khmer voice archetypes**, and assigns `normal` / `urgent` / `soft` emotional delivery with sliding context overlap and exponential-backoff retries.
  - `cast-diarize` — Audio speaker diarization (`microsoft/wavlm-base-plus-sv` embeddings + `librosa.yin` pitch F0 estimation) locked to consistent Khmer cast voices.
  - `auto-clone` — Clones the original actor timbre per cue from separated source vocals.
- **Broadcast-Style Audio Mix:** Chunked `htdemucs` vocal/M&E separation keeps sound effects and score intact (`bed_gain=1.30` by default with `--separate`), applying `sidechaincompress` ducking and `alimiter` so Khmer speech stays crisp over action scenes.
- **Browser & Stremio Playback Ready:** Automatically transcodes non-H.264 video (`h264_nvenc` / `libx264`) or stream-copies H.264 with `-movflags +faststart` into `.mp4`, uploads to Pixeldrain (`https://pixeldrain.com/api/file/<id>`), and exposes completed dubs via Stremio (`/manifest.json`, `/catalog/movie/khmer-autodub.json`, `/stream/:type/:id.json`).

---

## Project Layout

| Path | Role |
| :--- | :--- |
| [`src/dashboard_server.py`](src/dashboard_server.py) | `ThreadingHTTPServer` serving the admin web UI, `/api/*` endpoints, `/health`, and Stremio addon routes (`--host 127.0.0.1 --port 7225`) |
| [`src/dashboard_ui.py`](src/dashboard_ui.py) | Embedded HTML/CSS/JS dashboard UI for browsing `khmer-autosub-addon` tracks, queuing jobs, live log tailing, and Pixeldrain links |
| [`src/job_store.py`](src/job_store.py) | Thread-safe SQLite WAL job store (`data/autodub.db`) tracking states, cue progress, cast maps, log tails, and Pixeldrain URLs |
| [`src/dub_queue_worker.py`](src/dub_queue_worker.py) | Background queue consumer spawning `src/vps_run_colab.py` sequentially and streaming live progress into `JobStore` |
| [`src/vps_run_colab.py`](src/vps_run_colab.py) | Resumable VPS downloader, `cast_plan` cache (`build/cache/`), audio-only Colab T4 orchestrator, Colab account pool, and Pixeldrain uploader |
| [`src/colab_pool.py`](src/colab_pool.py) | Multi-account XDG-isolated `google-colab-cli` pool & HTTPS proxy failover (`503` rotation across profiles) |
| [`src/media_utils.py`](src/media_utils.py) | Multi-engine downloader (`N_m3u8DL-RE` + `yt-dlp` + `ffmpeg` for HLS/DASH; `aria2c` + `curl -C -` + cache verification for MP4/MKV), FFmpeg `256k` AAC/FLAC extractor & Pixeldrain-safe `.mp4` muxer |
| [`src/llm_cast_tagger.py`](src/llm_cast_tagger.py) | 14-voice LLM speaker & delivery tagger (`batch_size=25`, `context_overlap=6`, `max_retries=3` backoff, adaptive batch-halving, per-batch progress) |
| [`src/autosub_client.py`](src/autosub_client.py) | HTTP client for `khmer-autosub-addon` (`/api/cache`, `/api/export/:key.:ext`, and shared `/api/cast/:key` cast plans) |
| [`src/stremio_addon_client.py`](src/stremio_addon_client.py) | Stremio catalog & stream resolver (`111477`, `FlyStream`, `MkvBase`, `ArrowTV`, `Telegram`, `Cinemeta`, and custom `stremio://` manifests) |
| [`src/stremio_resources.py`](src/stremio_resources.py) | Outbound Stremio addon builder serving `catalog` (movie/series + search), `meta` (Cinemeta enrichment + episodes), `stream`, and `subtitles` |
| [`src/srt_utils.py`](src/srt_utils.py) | `.srt`/`.vtt` parser, dual-speaker turn splitting (`split_dual_speaker_cues`), same-speaker/delivery clause merging (`merge_speaker_cues`), and safe timing windows (`compute_cue_windows`) |
| [`src/khmer_text.py`](src/khmer_text.py) | Khmer speech normalizer (integers, percentages, time expressions) & music/lyric cue filter (`is_music_lyric_cue`) |
| [`src/env_utils.py`](src/env_utils.py) | Lightweight `.env` reader helper |
| [`colab/diarizer.py`](colab/diarizer.py) | 14-voice `CAST_SPECS`, 3 `DELIVERY_STYLES`, cast bank reference generator (`build_khmer_cast_bank`), and WavLM + F0 diarizer |
| [`colab/dub_worker.py`](colab/dub_worker.py) | Colab T4 worker: FFmpeg stream map selection (`select_audio_map`), chunked Demucs separation, `VoxCPM2-khmer` synthesis, `atempo` window fitting, sidechain mix, and H.264 `+faststart` mux |
| [`ecosystem.config.cjs`](ecosystem.config.cjs) | PM2 runtime configuration (`khmer-autodub`) |
| [`tests/`](tests/) | Unit test suite (`test_autosub_client.py`, `test_dashboard_server.py`, `test_job_store.py`, `test_llm_cast_tagger.py`, `test_text_and_srt.py`) |

---

## 14-Voice Cast Bank & Deliveries

Defined in [`colab/diarizer.py`](colab/diarizer.py) and validated against [`src/llm_cast_tagger.py`](src/llm_cast_tagger.py):

| Male Archetypes | Female Archetypes |
| :--- | :--- |
| `male_commander` — Authoritative military commander | `female_warrior` — Sharp, commanding leader/fighter |
| `male_gruff` — Gravelly tough veteran | `female_warm` — Warm expressive mother / lead |
| `male_deep` — Deep, warm, steady father | `female_soft` — Gentle, tender, emotional |
| `male_adult` — Natural adult male hero | `female_young` — Bright expressive teenage girl |
| `male_brisk` — Crisp, fast-paced soldier / operator | `female_mature` — Calm grandmother / queen |
| `male_young` — Bright youthful teen boy | `female_child` — High-pitched little girl |
| `male_elder` — Wise elderly grandfather / king | |
| `male_boy` — Light young boy child | |

Each character can switch dynamically across three delivery styles per cue (`normal`, `urgent` with $1.14\times$ level boost, and `soft` with $0.86\times$ level trim) while keeping the speaker's core vocal timbre locked.

---

## Configuration & Environment Variables

### Local `.env` (`/home/ubuntu/apps/video/khmer-autodub/.env`)

| Variable | Description |
| :--- | :--- |
| `HOST` | Bind address for `dashboard_server.py` (default `127.0.0.1`) |
| `PORT` | Listen port for `dashboard_server.py` (default `7225`) |
| `AUTODUB_ADMIN_TOKEN` | Admin token required via HTTP `Basic` or `Bearer` auth for `/` and `/api/*` |
| `COLAB_BIN` | Path to `google-colab-cli` binary (default `/home/ubuntu/sandbox/colab-cli-test/bin/colab`) |
| `COLAB_HTTPS_PROXY` | Optional HTTP/HTTPS proxy URL passed to `google-colab-cli` |

### Sibling Service `.env` Files Used Automatically

- **Khmer Autosub & LLM Proxy** (`/home/ubuntu/apps/video/khmer-autosub-addon/.env`):
  - `ADMIN_TOKEN` — Bearer token for `http://127.0.0.1:7205`
  - `GEMINI_BASE_URL`, `GEMINI_API_KEY`, `GEMINI_FALLBACK_MODELS` — OpenAI-compatible LLM endpoint used by `llm_cast_tagger.py` (default fallback model `gemini-3-flash-preview` at `http://127.0.0.1:4041/v1`)
- **Pixeldrain Uploader** (`/home/ubuntu/apps/bridges/pixeldrain-worker/scripts/.env`):
  - `PIXELDRAIN_API_KEY` — API key used when uploading final outputs with `--upload-pixeldrain`

---

## Running & Deployment

### 1. Start or Reload via PM2

```bash
pm2 start ecosystem.config.cjs
```

- **Local server:** `http://127.0.0.1:7225`
- **Public HTTPS route (Cloudflare Tunnel):** `https://autodub.sudolocal.qzz.io/`
- **Dashboard login:** HTTP Basic Auth with username `admin` (any username works; password checked against `AUTODUB_ADMIN_TOKEN` via `hmac.compare_digest`)
- **Stremio Addon Manifest URL:** `https://autodub.sudolocal.qzz.io/manifest.json` *(public, CORS-enabled)*

> **Note:** If a dubbing job is actively running, avoid restarting PM2 mid-job unless you want to terminate its child worker process. Edits to `src/llm_cast_tagger.py` and `src/vps_run_colab.py` automatically take effect on the next queued job because `DubQueueWorker` spawns `vps_run_colab.py` in a fresh Python subprocess per job.

### 2. Direct Server Execution (Development)

```bash
python3 src/dashboard_server.py --host 127.0.0.1 --port 7225
# Pass --no-worker to serve UI/API without starting DubQueueWorker
```

---

## HTTP API & Stremio Endpoints

Public endpoints (`/health`, `/manifest.json`, `/catalog/*`, `/stream/*`) require no authentication; admin UI & `/api/*` endpoints require `Authorization: Basic ...` or `Authorization: Bearer <AUTODUB_ADMIN_TOKEN>`.

| Method | Path | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Public | Liveness check (`{"status": "ok"}`) |
| `GET` | `/manifest.json` | Public | Stremio addon manifest (`org.khmerautodub.addon`: `catalog`, `meta`, `stream`, `subtitles`) |
| `GET` | `/catalog/:type/:id[/search=...].json` | Public | Movie & series catalogs of completed dubbed releases (with search & Cinemeta posters) |
| `GET` | `/meta/:type/:id.json` | Public | Stremio metadata (`tt...` & `autodub:<id>`, Cinemeta enrichment + series episodes) |
| `GET` | `/stream/:type/:id.json` | Public | Resolves `tt...` IMDb IDs or `autodub:<job_id>` to direct Pixeldrain stream URLs + Khmer subs |
| `GET` | `/subtitles/:type/:id.json` & `/subtitles/track/:key.(vtt\|srt)` | Public | Serves Khmer AutoSub tracks alongside dubbed streams |
| `GET` | `/` | Admin | Web Studio dashboard UI |
| `GET` | `/api/autosub?q=...` | Admin | Search cached Khmer subtitle tracks from `khmer-autosub-addon` |
| `GET` | `/api/addons` | Admin | List preset Stremio addons (`111477`, `FlyStream`, `MkvBase`, `ArrowTV`, `Telegram`) |
| `GET` | `/api/addon/catalog?type=...&source=...&q=...` | Admin | Search movies/series or browse trending via addon catalogs & Cinemeta |
| `GET` | `/api/addon/streams?type=...&id=...&source=...` | Admin | Resolve & rank playable video streams (`< 9.8 GB` H.264 MP4 prioritized) |
| `GET` | `/api/colab-pool` | Admin | List Colab pool profiles, authentication status, and proxy flag |
| `GET` | `/api/jobs` | Admin | List queued, active, and completed jobs |
| `POST` | `/api/jobs` | Admin | Enqueue a new dub job (`title`, `autosub_key`, `video_url`, optional `media_id`, `mode`, `steps`, `separate`, `bed_volume`, `max_seconds`, `output_format`) |
| `POST` | `/api/jobs/:id/cancel` | Admin | Mark job `CANCELLED` and terminate active subprocess if running |
| `POST` | `/api/jobs/:id/retry` | Admin | Reset a `FAILED` or `CANCELLED` job back to `QUEUED` |

---

## CLI Usage (`vps_run_colab.py`)

List cached tracks in `khmer-autosub-addon`:

```bash
python3 -u src/vps_run_colab.py --list-autosub "Peabody"
```

Run a full or sliced dubbing job on Colab T4 with LLM cast tagging, Demucs vocal separation, boosted M&E bed, and Pixeldrain upload:

```bash
python3 -u src/vps_run_colab.py \
  --video examples/peabody_egypt_scene.mp4 \
  --srt examples/peabody_egypt_scene.km.srt \
  --output examples/peabody_egypt_dubbed.mp4 \
  --llm-cast \
  --separate \
  --bed-volume 1.30 \
  --steps 8 \
  --upload-pixeldrain
```

### Key CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--video` | — | Local media path or `http(s)://` video URL |
| `--srt` / `--autosub-key` / `--autosub-query` | — | Local `.srt`/`.vtt` path, exact cache key, or title/IMDb search query |
| `--output` | — | Output file (`.mp4`, `.mkv`, or audio-only `.mka`/`.aac`/`.mp3`/`.wav`) |
| `--llm-cast` / `--cast-diarize` / `--auto-clone` | — | Casting strategy (`--llm-cast` runs locally on VPS before booting Colab) |
| `--separate` | `false` | Enable chunked Demucs separation for preserved M&E sound effects |
| `--bed-volume` | `1.30` w/ `--separate`, `0.38` w/o | Background M&E bed gain before sidechain ducking |
| `--audio-lang` | `eng` | Preferred FFmpeg audio stream language tag for multi-track `.mkv` inputs |
| `--steps` | `8` | VoxCPM2 diffusion inference timesteps |
| `--max-seconds` | `None` | Limit dubbed cues (and video mux trim) to first $N$ seconds |
| `--session` / `--gpu` | `autodub` / `T4` | Colab session identifier and GPU tier |
| `--mount-drive` | `false` | Mount Google Drive in Colab for HF cache persistence (`hf_cache.tar`) |
| `--colab-full-video` | `false` | Transfer/download full source video inside Colab instead of VPS audio-only extraction & local mux |
| `--optimize` / `--resume` | `false` | Enable `torch.compile` in VoxCPM2 / reuse cached cue `.wav` files in work-dir |
| `--upload-pixeldrain` | `false` | Upload finished file to `https://pixeldrain.com/api/file` and auto-delete local `build/jobs/*.mp4` afterwards |
| `--keep-output` | `false` | Keep the local output file in `build/jobs/` after Pixeldrain upload |
| `--list-colab-pool` / `--add-colab-account <name>` | — | Inspect or authorize additional Google accounts in `~/.config/colab-pool/` for `503` rotation |
| `--colab-proxy <url>` | `""` | Optional HTTPS proxy URL passed to `google-colab-cli` |

---

## Testing

```bash
python3 -m unittest discover -s tests -v
```

---

## Troubleshooting

- **LLM Proxy `500` / `429` during large movies:** `call_chat_completion` queries `/v1/models` to build an automatic text-chat model fallback chain (`GEMINI_MODEL` $\rightarrow$ `GEMINI_FALLBACK_MODELS` $\rightarrow$ working proxy Flash/Pro models), rotating immediately with `0s` delay when any model hits `404`/`429`/`5xx` and promoting the working model to the front of the chain. If every candidate model is simultaneously `429`-throttled, it backs off (`25s`, `45s`, `60s`, `60s`) without splitting batches, while non-`429` errors trigger adaptive batch-halving and per-batch checkpoints (`build/cache/ckpt_<hash>.json`) let retries resume cleanly.
- **Wrong dialogue language extracted from dual-audio `.mkv`:** Pass `--audio-lang eng` (default) or another ISO 639-2 tag; `select_audio_map` queries `ffprobe` stream language tags and selects the matching stream before falling back to `0:a:0`.
- **Large 10 GB+ BluRay / signed R2 sources:** By default `vps_run_colab.py` downloads remote video on the VPS with `curl -C - --retry 8 --retry-all-errors` (keyed without volatile URL signature query strings so retries resume cleanly), extracts only a lossless ~200 MB `.flac` audio stream to Colab T4, muxes locally on VPS, and automatically compacts to 720p H.264 if a muxed `.mp4` exceeds Pixeldrain's `10.0 GB` (`9.8 GB` safe cap) free-tier file limit. Both the source download (`src_*`) and muxed `.mp4` (`build/jobs/*.mp4`) are auto-deleted after upload (plus stale abandoned `src_*` >24h / `.compact_*` >6h files on next start), while tiny `cast_plan` JSON files stay cached in `build/cache/`.
- **Keep Colab idle balance safe:** `vps_run_colab.py` executes `colab stop -s <session>` inside a `finally:` block so T4 sessions terminate automatically on both completion and error.
