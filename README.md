# Khmer AutoDub (`khmer-autodub`)

Automated Khmer movie, anime, and series dubbing studio pairing an ARM64 VPS control plane (`google-colab-cli`, `khmer-autosub-addon`, SQLite WAL job queue, Web Studio UI, GameDrive Edge CDN proxy, and Stremio addon) with an ephemeral Google Colab T4 GPU worker running `ravuthz/VoxCPM2-khmer`, chunked `htdemucs` vocal/M&E separation, singing-preserving smart bed mixing, and FFmpeg sidechain ducking.

> For end-to-end architecture diagrams, state machine transitions, and audio/subtitle signal processing details, see [FLOW.md](FLOW.md).

---

## Key Capabilities

- **Zero-GPU-Cost VPS Control Plane:** Web Studio, queue daemon, subtitle exporter/prewarmer, metadata resolver, GameDrive CDN proxy, and Stremio `v1.1.0` addon run lightweight on the VPS (`127.0.0.1:7225`), bursting GPU synthesis cleanly onto free Colab T4 runtimes (`colab new` → `exec` → `download` → `colab stop`).
- **Live Metadata & Real-Cast Auto-Tagging:** Selecting a movie or series resolves Cinemeta + TMDB credits (`/api/addon/meta`) with actors/actresses, character names, TMDB gender, runtime, genres, and `Animation` vs `Human` profile hints — rendering inline character voice controls and injecting verified cast gender rules into LLM dialogue tagging (`build_metadata_cast_context`, `enforce_speaker_gender_consistency`).
- **Zero-Wait AutoSub Auto-Chain:** Pulls cached Khmer `.srt` tracks from [`khmer-autosub-addon`](http://127.0.0.1:7205), or automatically prewarms & polls translation (`TRANSLATING_SUB`) when queued with just an IMDb ID (`tt...` / `tt...:season:episode`) and no cached subtitle yet.
- **Verified 14-Voice Studio Bank + Audition UI:** Pre-calibrated voice anchors in [`colab/voice_bank/`](colab/voice_bank/) backed by pitch-band F0 verification (`estimate_voice_f0`, 6-attempt regeneration guard, and per-cue GPU drift retry) plus inline `▶` voice audition and candidate swapping in the Studio UI (`Cast Preview` and `Voice Bank` panels).
- **Vocal-Preserving Song & Dialogue Mix:** Chunked `htdemucs` splits vocals from Music+SFX, while `build_smart_bed_wav` keeps pure `no_vocals` strictly under Khmer dialogue (`bed_gain=1.30`) and crossfades back to original vocals during songs, `♪` lyric cues, and non-dialogue gaps (`>= 1.6s`) so singing isn't stripped into karaoke.
- **GameDrive Edge CDN + Stremio Delivery:** Streams finished `.mp4`/`.mkv` releases uploaded to Pixeldrain via GameDrive Edge CDN proxies (`/pixeldrain/gamedrive/<id>`) with automatic HTTP `200`/`206` failover to Pixeldrain Direct (`/pixeldrain/direct/<id>`), exposed cleanly across Stremio `catalog`, `meta`, `stream`, and `subtitles`.

---

## Repository Source Code & Resources

### Control Plane (`src/`)

| Path | Key Symbols / Responsibility |
| :--- | :--- |
| [`src/dashboard_server.py`](src/dashboard_server.py) | `ThreadingHTTPServer` (`make_handler`), admin auth (`_is_authorized`), `/api/*` routes, non-blocking `202`/`200` `/api/cast/preview` polling, `/api/voice-bank*` (`206` ranges), `/pixeldrain/(gamedrive\|direct)/*` (`GET` & `HEAD`), Stremio endpoints |
| [`src/dashboard_ui.py`](src/dashboard_ui.py) | Embedded Studio UI (`DASHBOARD_HTML`): Stremio catalog & low→high stream picker, real-time `#metaCastBox` actor/character panel, async `previewCast()` with inline `▶` voice test buttons, live job log tailing, Section 4 Voice Bank auditioner |
| [`src/job_store.py`](src/job_store.py) | SQLite WAL store (`data/autodub.db`, `JobStore`) persisting states (`QUEUED`, `TRANSLATING_SUB`, `TAGGING`, `DUBBING`, `MUXING`, `UPLOADING`, `COMPLETED`, `FAILED`, `CANCELLED`), cue progress, `cast_json`, `voice_profile`, `log_tail`, Pixeldrain IDs |
| [`src/dub_queue_worker.py`](src/dub_queue_worker.py) | `DubQueueWorker` daemon: auto-chains missing subtitles via `AutosubClient.ensure_khmer_subtitle`, launches `vps_run_colab.py` in isolated session groups (`start_new_session=True`) so `os.killpg` cancels child downloaders cleanly |
| [`src/vps_run_colab.py`](src/vps_run_colab.py) | CLI & VPS orchestrator: `resolve_voice_profile`, `load_or_build_cast_plan`, `_apply_cast_overrides`, chunked 24 MB Colab uploads/downloads, `HF_TOKEN` env forwarding, local FFmpeg muxing, Pixeldrain upload + auto-cleanup |
| [`src/colab_pool.py`](src/colab_pool.py) | `ColabPool` & `ColabProfile`: XDG-isolated multi-account pool (`~/.config/colab-pool/`) rotating past `HTTP 503` capacity errors with HTTPS proxy support |
| [`src/media_utils.py`](src/media_utils.py) | `_download_manifest_stream` (`N_m3u8DL-RE` → `yt-dlp` → `ffmpeg`), `download_with_resume` (`aria2c` 8-conn → `curl -C -`), `extract_audio_flac`, `mux_dubbed_media` (`-c:v copy` or `libx264` + 9.8 GB Pixeldrain cap compact), `cleanup_stale_files` |
| [`src/llm_cast_tagger.py`](src/llm_cast_tagger.py) | `tag_cues_with_llm` (`batch_size=60`, `context_overlap=6`, multi-model fallback chain via `LLM_CAST_MODEL`, per-batch checkpoints), `build_metadata_cast_context`, `enforce_speaker_gender_consistency` |
| [`src/autosub_client.py`](src/autosub_client.py) | `AutosubClient`: HTTP bridge to `127.0.0.1:7205` (`/api/cache`, `/api/export/:key.:ext`, `/api/cast/:key`, `start_prewarm`, `get_translation_job`, `ensure_khmer_subtitle`) |
| [`src/stremio_addon_client.py`](src/stremio_addon_client.py) | `StremioAddonClient`: searches presets (`111477`, `FlyStream`, `MkvBase`, `ArrowTV`, `Telegram`, `Cinemeta`, custom `stremio://`), `parse_size_gb`, `parse_resolution_p`, low→high `list_streams`, `get_media_metadata` (Cinemeta + TMDB `/credits`) |
| [`src/stremio_resources.py`](src/stremio_resources.py) | `StremioResourceBuilder` & `STREMIO_MANIFEST` (`v1.1.0`): serves movie/series catalogs, Cinemeta-enriched meta, GameDrive/Direct stream candidates, and Khmer AutoSub subtitles |
| [`src/gamedrive_cdn.py`](src/gamedrive_cdn.py) | `GameDriveCdnResolver`: resolves healthy edge hosts from `pixeldrain-bypass.gamedrive.org/api/proxy.json` (`cdn.pixeldrain.eu.cc` fallback) and streams `200`/`206` with mid-seek Direct API failover |
| [`src/srt_utils.py`](src/srt_utils.py) | `parse_subtitles` (`.srt`/`.vtt`), `split_dual_speaker_cues`, `merge_speaker_cues`, `compute_cue_windows` |
| [`src/khmer_text.py`](src/khmer_text.py) | `normalize_khmer_for_tts` (numbers, %, timestamps) and `is_music_lyric_cue` |
| [`src/env_utils.py`](src/env_utils.py) | Lightweight `.env` key-value parser (`read_env_value`) |

### Colab Worker & Voice Bank (`colab/`)

| Path | Key Symbols / Responsibility |
| :--- | :--- |
| [`colab/dub_worker.py`](colab/dub_worker.py) | T4 GPU pipeline: `separate_stems` (chunked `htdemucs`), `VoxCPM2-khmer` generation, per-cue `is_cue_f0_out_of_gender` retry, `fit_audio_to_window` (`atempo`), `compute_dialogue_mute_spans` + `build_smart_bed_wav` (vocal-preserving songs), `sidechaincompress` + `alimiter` mux |
| [`colab/transcribe_worker.py`](colab/transcribe_worker.py) | Audio-First Colab T4 ASR worker: Demucs vocal extraction + `faster-whisper` (`large-v3-turbo`, word-level pause segmentation via `split_whisper_segments_to_cues`) + `WavLM` acoustic diarization (`diarize_and_classify_cues`) |
| [`colab/diarizer.py`](colab/diarizer.py) | 14 `CAST_SPECS`, 3 `DELIVERY_STYLES`, `_VOICE_F0_BANDS`, `estimate_voice_f0`, 6-attempt `_generate_verified_voice`, `build_khmer_cast_bank` (prefers pre-vetted `VOICE_BANK_DIR` WAVs), `is_cue_f0_out_of_gender`, WavLM + YIN diarizer |
| [`colab/build_voice_bank.py`](colab/build_voice_bank.py) | Synthesizes/verifies active anchors into `colab/voice_bank/` on Colab & uploads verification montage |
| [`colab/clone_child_voices.py`](colab/clone_child_voices.py) | Generates pitch-verified `male_boy` & `female_child` candidate WAVs + Pixeldrain uploads |
| [`colab/extract_clean_khdiamond.py`](colab/extract_clean_khdiamond.py) | Extracts isolated actor vocal clips from KHDiamond HLS sources into `colab/voice_bank/candidates/` |
| [`colab/build_banks_from_sources.py`](colab/build_banks_from_sources.py) | Multi-source voice bank builder helper for clean/KHDiamond anchor curation |
| [`colab/voice_bank/`](colab/voice_bank/) | Active 14 WAV anchors (`cast_<archetype>__normal.wav`, git-ignored `.wav` binaries), [`manifest.json`](colab/voice_bank/manifest.json), and [`candidates/manifest.json`](colab/voice_bank/candidates/manifest.json) |

### Runtime Config, Service Integrations & Tests

| Path | Role |
| :--- | :--- |
| [`ecosystem.config.cjs`](ecosystem.config.cjs) | PM2 config for `khmer-autodub` (`127.0.0.1:7225`) |
| [`.env.example`](.env.example) | Template for local `.env` secrets (`HOST`, `PORT`, `AUTODUB_ADMIN_TOKEN`, `COLAB_BIN`, `HF_TOKEN`, `LLM_CAST_MODEL`) |
| [`tests/`](tests/) | Unit test suite (`test_autosub_client.py`, `test_colab_pool.py`, `test_dashboard_server.py`, `test_gamedrive_cdn.py`, `test_job_store.py`, `test_llm_cast_tagger.py`, `test_media_and_cache.py`, `test_stremio_addon_client.py`, `test_stremio_resources.py`, `test_text_and_srt.py`, `test_transcribe_worker.py`, `test_voice_bank.py`) |
| `../khmer-autosub-addon` | Sibling subtitle & cast server (`127.0.0.1:7205`): [`lib/dubCast.js`](../khmer-autosub-addon/lib/dubCast.js) & [`server.js`](../khmer-autosub-addon/server.js) share `dub_cast_plans` and run AutoSub prewarm jobs (`TMDB_API_KEY` also reused from its `.env`) |

---

## 14-Voice Cast Bank & Deliveries

Defined in [`colab/diarizer.py`](colab/diarizer.py) and validated across [`src/llm_cast_tagger.py`](src/llm_cast_tagger.py):

| Male Archetypes | Female Archetypes |
| :--- | :--- |
| `male_commander` — Authoritative military commander | `female_warrior` — Sharp, commanding leader/fighter |
| `male_gruff` — Gravelly tough veteran | `female_warm` — Warm expressive mother / lead |
| `male_deep` — Deep, warm, steady father | `female_soft` — Gentle, tender, emotional |
| `male_adult` — Natural adult male hero | `female_young` — Bright expressive teenage girl |
| `male_brisk` — Crisp, fast-paced operator | `female_mature` — Calm elder / queen |
| `male_young` — Bright youthful teen | `female_child` — High-pitched child (`FC_2` verified) |
| `male_elder` — Wise elderly grandfather | |
| `male_boy` — Young boy (`cand1` verified) | |

Each speaker switches dynamically across three deliveries per cue (`normal`, `urgent` at $1.14\times$, and `soft` at $0.86\times$) with per-cue F0 gender verification on synthesized segments $\ge 0.4\text{s}$.

---

## Configuration & Environment Variables

### Local `.env` (`/home/ubuntu/apps/video/khmer-autodub/.env`)

| Variable | Description |
| :--- | :--- |
| `HOST` / `PORT` | Dashboard HTTP bind address & port (default `127.0.0.1:7225`) |
| `AUTODUB_ADMIN_TOKEN` | Admin token checked via HTTP `Basic` or `Bearer` auth for Studio `/` and `/api/*` |
| `COLAB_BIN` | Path to `google-colab-cli` binary (default `/home/ubuntu/sandbox/colab-cli-test/bin/colab`) |
| `COLAB_HTTPS_PROXY` | Optional HTTPS proxy URL passed to `google-colab-cli` |
| `HF_TOKEN` | Hugging Face token injected cleanly into Colab `dub_worker.py` subprocess env for faster VoxCPM2 pulls |
| `LLM_CAST_MODEL` | Preferred fast model for LLM cast tagging (e.g. `gemini-3.1-flash-lite-preview`), independent of subtitle translation model |
| `TMDB_API_KEY` | Optional TMDB v3 API key (falls back to `../khmer-autosub-addon/.env` automatically) |

### Sibling Service `.env` Files Used Automatically

- **Khmer Autosub & LLM Proxy** (`/home/ubuntu/apps/video/khmer-autosub-addon/.env`): `ADMIN_TOKEN`, `GEMINI_BASE_URL`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_FALLBACK_MODELS`, `TMDB_API_KEY`.
- **Pixeldrain Uploader** (`/home/ubuntu/apps/bridges/pixeldrain-worker/scripts/.env`): `PIXELDRAIN_API_KEY`.

---

## Running & Deployment

```bash
pm2 start ecosystem.config.cjs
# Or direct without queue worker:
python3 src/dashboard_server.py --host 127.0.0.1 --port 7225 --no-worker
```

- **Local UI:** `http://127.0.0.1:7225`
- **Public HTTPS (Cloudflare Tunnel):** `https://autodub.sudolocal.qzz.io/`
- **Stremio Manifest:** `https://autodub.sudolocal.qzz.io/manifest.json`

> **Active Job Safety:** Avoid restarting PM2 while a job is running (`TRANSLATING_SUB` / `TAGGING` / `DUBBING` / `MUXING` / `UPLOADING`), as cancelling/restarting terminates the running process group. Clicking **Cancel** in the UI terminates the entire `vps_run_colab.py` + `yt-dlp` / `ffmpeg` process group cleanly with zero orphan processes.

---

## HTTP API & Stremio Endpoints

Public endpoints (`/health`, `/manifest.json`, `/catalog/*`, `/meta/*`, `/stream/*`, `/subtitles/*`, `/pixeldrain/*`) require no auth; Studio `/` and `/api/*` require `Basic` or `Bearer <AUTODUB_ADMIN_TOKEN>`.

| Method | Path | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Public | Liveness JSON (`{"status": "ok"}`) |
| `GET` | `/manifest.json` | Public | Stremio `v1.1.0` manifest (`org.khmerautodub.addon`) |
| `GET` | `/catalog/:type/:id[/search=...].json` | Public | Movie & series catalogs of completed dubs |
| `GET` | `/meta/:type/:id.json` | Public | Stremio metadata (`tt...` & `autodub:<id>`) |
| `GET` | `/stream/:type/:id.json` | Public | Resolves dubbed streams via GameDrive CDN + Direct failover + Khmer subs |
| `GET` | `/subtitles/:type/:id.json` & `/subtitles/track/:key.(vtt\|srt)` | Public | Serves Khmer AutoSub subtitle tracks |
| `GET`/`HEAD` | `/pixeldrain/(gamedrive\|direct)/:id` | Public | Edge CDN proxy with `206` range + mid-seek Pixeldrain Direct failover |
| `GET` | `/` | Admin | Studio web UI |
| `GET` | `/api/autosub?q=...` | Admin | Search cached Khmer subtitles on `khmer-autosub-addon` |
| `GET` | `/api/addons` | Admin | List preset Stremio addons |
| `GET` | `/api/addon/catalog?type=...&source=...&q=...` | Admin | Search addon catalogs & Cinemeta |
| `GET` | `/api/addon/meta?type=...&id=...` | Admin | Live Cinemeta + TMDB credits (`actor`, `character`, `gender`, `suggested_archetype`, `profile_url`, `suggested_voice_profile`) |
| `GET` | `/api/addon/streams?type=...&id=...&source=...` | Admin | Resolve & sort streams low→high by size and resolution (detecting `H264` / `HEVC`) |
| `POST` | `/api/cast/preview` | Admin | Non-blocking cast tagging preview (`202` live cue progress → `200` editable map) |
| `GET` | `/api/voice-bank` | Admin | List 14 active archetypes, F0 Hz, and candidates |
| `GET`/`HEAD` | `/api/voice-bank/file/<wav>` | Admin | Range-capable audio audition endpoint for studio & candidate `.wav` files |
| `POST` | `/api/voice-bank/select` | Admin | Swap active studio anchor for an archetype from `candidates/` |
| `GET` | `/api/colab-pool` | Admin | List Google Colab pool accounts, auth state, and proxy |
| `GET` | `/api/jobs` / `POST` `/api/jobs` | Admin | List or enqueue dub jobs (`title`, optional `autosub_key` when `media_id` is set, `video_url`, `mode`, `voice_profile`, `steps`, `bed_volume`, `max_seconds`, `output_format`, `cast_overrides`) |
| `POST` | `/api/jobs/:id/cancel` / `/api/jobs/:id/retry` | Admin | Kill active job process group (`CANCELLED`) or re-queue failed/cancelled job |

---

## CLI Usage (`vps_run_colab.py`)

```bash
python3 -u src/vps_run_colab.py \
  --video "https://..." \
  --autosub-key "<cache_key>" \
  --media-id "tt12042730" \
  --output "build/jobs/out.mkv" \
  --llm-cast --separate --bed-volume 1.30 --steps 6 --upload-pixeldrain
```

### Key CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--video` | — | Local file or `http(s)://` / `.m3u8` / `.mpd` stream |
| `--srt` / `--autosub-key` / `--autosub-query` / `--transcribe-first` | — | Local `.srt`/`.vtt`, AutoSub key/query, or `--transcribe-first` (Whisper + WavLM pre-pass on Colab T4) |
| `--media-id` | `""` | IMDb/series ID (`tt12042730`, `tt1234567:1:1`) for AutoSub fallback, metadata cast hints, and `auto` bank detection |
| `--output` | — | Output container (`.mp4`, `.mkv`, or audio-only `.mka`/`.aac`/`.mp3`/`.wav`) |
| `--llm-cast` / `--cast-diarize` / `--auto-clone` | — | Casting strategy |
| `--cast-overrides` | `None` | JSON speaker/role → archetype overrides merged onto cast plan |
| `--voice-profile` | `auto` | Voice bank profile selector (`auto`, `animation`, `human`) |
| `--separate` / `--bed-volume` | `false` / `1.30` w/ `--separate` | Enable Demucs separation & set M&E bed gain |
| `--audio-lang` | `eng` | Preferred source audio language stream (`ffprobe`) |
| `--steps` / `--max-seconds` | `8` / `None` | Diffusion steps (`4–15`) & optional slice trim |
| `--session` / `--gpu` | `autodub` / `T4` | Colab session name & GPU type |
| `--mount-drive` / `--colab-full-video` | `false` | Optional Google Drive HF cache or in-Colab full-video transfer |
| `--optimize` / `--resume` | `false` | `torch.compile` VoxCPM2 / reuse generated cue `.wav`s |
| `--upload-pixeldrain` / `--keep-output` | `false` | Upload to Pixeldrain and auto-delete local `build/jobs/*` unless `--keep-output` |
| `--list-colab-pool` / `--add-colab-account` / `--colab-proxy` | — | Inspect/register Colab pool accounts or override proxy |

---

## Testing

```bash
python3 -W error::SyntaxWarning -m unittest discover -s tests -v
```
