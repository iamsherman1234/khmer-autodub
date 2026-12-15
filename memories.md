# Khmer AutoDub — Engineering & Operations Memory (`memories.md`)

Living operational memory for `khmer-autodub` and companion services. Update and push to GitHub whenever new durable rules, verified voice choices, fixes, or infrastructure constraints are established.

> **Security Rule:** Never store API keys, tokens, passwords, or Colab OAuth credentials in this file or anywhere tracked by Git. Store secrets strictly in git-ignored `.env` files and `~/.config/colab-pool/`.

---

## 1. Environment & Service Topology (`2026-12-14`)

- **Workspace & Control Plane:** `/home/ubuntu/apps/video/khmer-autodub` (`127.0.0.1:7225`, Cloudflare route `https://autodub.sudolocal.qzz.io/`, PM2 `khmer-autodub` id `26`).
- **Disk Constraint:** VPS root disk is ~`150 GB`. Keep `build/` clean — `vps_run_colab.py` auto-deletes downloaded `src_*`, extracted `audio_*`, finished `shard_*`, and local `build/jobs/*` outputs after Pixeldrain upload (unless `--keep-output` is passed), and purges abandoned files `>24h` (`>6h` for `.compact_*`).
- **Companion Services:**
  - `khmer-autosub-addon` (`127.0.0.1:7205`, PM2 id `9`, SQLite DB at `/srv/sudo-cloud/state/khmer-autosub/subtitles.db`). Note: in `khmer-autosub-addon`, `translation_jobs.progress` is an integer count of translated cues, not a `0–100` percentage.
  - Local LLM Proxy (`127.0.0.1:4041/v1`). Subtitle translation uses `gemini-3.6-flash`; `khmer-autodub` cast tagging pins faster non-thinking `LLM_CAST_MODEL=gemini-3.1-flash-lite-preview` in local `.env` (`60` cues in ~`6.8s` vs `25–48s` per `25` cues).
  - Multi-Account Colab Pool (`~/.config/colab-pool/`): 10 authenticated Google accounts (`default`, `acc2`–`acc10`) rotated automatically across shards and `HTTP 503` capacity limits. `HF_TOKEN` is stored in `.env` and injected into the Colab `dub_worker.py` subprocess environment.
  - Metadata Enrichment: Reuses `TMDB_API_KEY` from `../khmer-autosub-addon/.env` (or local `.env`) alongside Cinemeta for live actor/character/gender/genre resolution (`/api/addon/meta`).
  - Tokenized Stream Addons: Secret source URLs (`PENGU_ADDON_URL`, `EXTRA_STREAM_ADDONS_JSON`) live strictly in git-ignored `.env` and are loaded automatically by `load_configured_addons()` (`stremio_addon_client.py`). `media_utils.download_with_resume()` runs `probe_redirect_manifest()` to detect `/play/...` → `.m3u8`/`.mpd` HTTP redirects before downloading.

---

## 2. Voice Bank Decisions & Guardrails

- **Studio Voice Anchors (`colab/voice_bank/`, git-ignored `.wav` + tracked manifests):**
  - Replaced noisy initial `animation/` & `human/` split banks and discarded *Luca* / *Moana* clones that did not match operator preference.
  - **Approved `female_child`:** Candidate `#2` (`female_child__cand2.wav`, `230.8 Hz`, Pixeldrain `yns9FUZj`). Rejected `#3` and earlier synthetic child takes.
  - **Approved `male_boy`:** Candidate `#1` active (`male_boy__cand1.wav`, `211.9 Hz`, `89oQJEyM`); Candidate `#2` also kept (`171.4 Hz`, `1NtzeDbz`). Candidate `#3` rejected.
  - **Approved KHDiamond Clones (`colab/voice_bank/candidates/`):** `khd_human1` (`152.4 Hz`, `qvDVU565`), `khd_human2` (`328.8 Hz`, `aa86NbDg`), `khd_anim1` (`162.4 Hz`, `zGtc8VWY`), `khd_anim3` (`151.9 Hz`, `6TQ26Qyj`) extracted from verified KHDiamond human/animation streams.
  - **Voicebox-Style KHDiamond Cloner (`src/khdiamond_cloner.py` + `colab/extract_clean_khdiamond.py`):** Cherry-picked Voicebox's (`jamiepine/voicebox`) multi-clip SNR composite builder (`build_composite_reference`, `10–16s` stitched solo speech with `150ms` gaps), `-20 dB` RMS loudness normalization (`normalize_audio_rms`, `0.85` peak clamp), Ward/Average cosine silhouette clustering, and distinct F0-slot assignment + up to 4 pitch-verified VoxCPM2 takes per actor, publishing directly into `candidates/manifest.json`. Note: Voicebox itself does not ship Khmer in its 8 commercial TTS engines (`OmniVoice` requires custom enum changes and is `CC-BY-NC`), so using Voicebox's audio/clustering workflow into `VoxCPM2` gives native Khmer cloning.
- **Multi-Layer Pitch & Gender Verification:**
  - `colab/diarizer.py` calibrates 14 archetypes via `_VOICE_F0_BANDS`, runs up to 6 pitch-checked generations (`estimate_voice_f0`), and prefers pre-vetted `VOICE_BANK_DIR` anchors.
  - `colab/dub_worker.py` runs per-cue F0 gender validation on segments `>= 0.4s` and retries with `cfg + 0.4` if voice gender drifts.
  - `src/llm_cast_tagger.py` & `../khmer-autosub-addon/lib/dubCast.js` enforce deterministic gender consistency (`Mr_`, `King_`, `Dad`, `លោក`, `ប៉ា` vs `Mrs_`, `Queen_`, `Mom`, `លោកស្រី`, `អ្នកនាង`) plus TMDB character gender locks (e.g., locking `Ryland Grace` via `Ryan Gosling` to male).

---

## 3. Colab T4, Downloads, Muxing & Audio Mix Lessons

- **Free Colab Session ~80-Minute Ceiling (Solved via Sharding — `ae2ea53`, `3881791`):**
  - Observed failure: full `1,665`-cue *Project Hail Mary* run (`3728724a5208`) dropped with `RuntimeError: Connection was lost` at cue `805 / 1665` (`~82m` on T4), wiping Colab `/content` cue WAVs.
  - Permanent solution: `plan_dub_shards()` auto-splits jobs `> 600` cues into balanced shards (`~500 cues/shard`, ~25–30 min each) at silent inter-cue midpoints, rotates starting pool accounts (`start_offset`), caches full audio + each completed `shard_*.mka` on VPS for crash-safe retries, and stitches cleanly via `concat_audio_segments`.
  - `download_file_chunked()` wraps `exec` size probes with `--timeout 60` (`90s` host timeout) and falls back to direct `colab download` (`240s` timeout) if a kernel WebSocket stalls after TTS finishes (`120a2fa`).
  - `run_colab()` and `run_colab_stream()` watch for `colab-cli`'s non-daemon WebSocket zombie hang after `RuntimeError: Connection was lost.` (`futex_do_wait` blocking `subprocess.run` until timeout), reap hung processes within `2s`, and automatically retry transient setup/transfer failures up to `3` times.
- **Dual-Speaker Overlap & Fast Replies (`srt_utils.py`, `llm_cast_tagger.py`, `dub_worker.py`):**
  - `split_dual_speaker_cues_with_pairs()` tags `- Turn A / - Turn B` (and `Question? - Reply`) reply lines with `[dual-turn reply]` for LLM alternation.
  - `compute_cue_windows(..., speakers=...)` allows natural `450ms` overlap (`900ms` min window floor) across *different* speakers with `max_tempo=1.52`, preventing short replies (`<900ms`) from being truncated mid-syllable while keeping same-speaker lines strictly non-overlapping.
- **Stream Codec vs Container (`MP4` vs `MKV`):**
  - Pick **H.264** streams when outputting `.mp4` so FFmpeg uses instant `-c:v copy`.
  - If picking **HEVC (`h265`)** streams, select **`MKV`** output; otherwise `.mp4` forces hours of CPU `libx264` re-encoding on the VPS (observed ~7 min for a `300s` HEVC test slice of *Steps*).
  - Stremio addon stream picker (`list_streams`) parses sizes and resolutions (`parse_resolution_p`), sorting streams low → high size then resolution and tagging `H264` / `HEVC`.
- **Diffusion Steps & Bed Gain:**
  - Default `bed_volume=1.30` (`--separate`) / `0.38` (unseparated) with sidechain compression (`threshold=0.06`, `ratio=2.2`).
  - Use `steps=8` for short clips / normal movies (~1,300 cues took ~121m before sharding), and `steps=6` for extra speed on long 2.5h+ movies.
- **Preserving Singing Vocals in Songs (`build_smart_bed_wav`):**
  - Demucs `--two-stems=vocals` removes singing alongside dialogue inside `no_vocals.wav`, muting songs into karaoke if used raw.
  - `build_smart_bed_wav()` locks `no_vocals.wav` only during synthesized dialogue spans (`[-300ms, +250ms]`, merging pauses `<1.6s` to block English bleed) and crossfades (`250ms` cosine) back to sample-rate-aligned `orig_wav` scaled to `~1.0x` during songs, `♪` lyric cues, and `>=1.6s` non-dialogue gaps.
- **Process-Group Cancellation & UI Proxy Timeouts:**
  - `DubQueueWorker` spawns jobs with `start_new_session=True` and cancels via `os.killpg(proc.pid, signal.SIGTERM)` so child `yt-dlp` / `aria2c` / `ffmpeg` processes terminate without orphans.
  - `/api/cast/preview` runs asynchronously (`202` progress polling every `2.5s` → `200`) to avoid Cloudflare's `100s` (`524`) request timeout on long subtitle tracks.

---

- **Audio-First Transcription Mode (`subtitle_source='transcribe'`, `--transcribe-first`):**
  - VPS has `2` ARM64 vCPU cores / `11 GiB` RAM (`~5.4 GiB` available, swap active) — too tight for local Whisper/WavLM; always run ASR + WavLM on **Colab T4** (`15 GB` VRAM, ~15m full-movie run via [`colab/transcribe_worker.py`](colab/transcribe_worker.py)).
  - **Colab Python 3.13 / CUDA 13 Guards:**
    - Passing a WAV path string to `faster_whisper.WhisperModel.transcribe()` triggers PyAV `av.open(..., metadata_errors="ignore")` → `TypeError` on Python 3.13 (`av-19.1.0`). `load_whisper_audio_16k()` decodes via `ffmpeg` (`-vn -ac 1 -ar 16000`) + `soundfile.read(..., dtype="float32")` into a 1D `float32` NumPy array so Whisper skips PyAV completely.
    - **Colab CUDA 13 + Real `faster-whisper` (`word_timestamps=True`, `beam_size=5`):** Do **not** install `nvidia-cublas-cu12` into system `site-packages` (overwrites `nvidia/cublas==13` needed by `torch`). Instead, `ensure_cuda12_shims()` installs `nvidia-cublas-cu12` + `nvidia-cudnn-cu12` (`--no-deps`) into isolated `/content/cuda12_libs` and preloads `.so`s via `ctypes.CDLL(..., mode=ctypes.RTLD_GLOBAL)` — verified live on Colab T4 (`Torch CUDA ok: True cu: 13.0` + `faster-whisper` `FW encode ok`). Real `word_timestamps=True` + `beam_size=5` prevents greedy mishearings and character-count micro-cues (`zero_gap`), with `_transcribe_with_transformers()` kept purely as fallback.
    - **ASR Prompt, Diarization & Hallucination Cleanup (`dub-anything` cherry-picks):** `whisper_prompt` sends character names only (`<=180` chars, no actor names in parentheses). Primary `faster-whisper` runs with `condition_on_previous_text=False` (stops cross-window snowball loops), `SafeWhisperModel.find_alignment` (sub-2-frame alignment crash shield), stock Whisper hallucination filter (`thank you for watching`, `amara.org`, recovered `"thanks"`), `find_uncovered_vad_stretches()` targeted soft-speech recovery, and `snap_cues_to_vad_and_edges()` (Silero VAD snap + 5ms RMS soft onset walk + inter-turn vocal dip alignment). `diarizer.py` uses `min_cluster_size = max(2, min(10, int(0.02 * len(valid_idx))))` to keep secondary speakers distinct. `clean_whisper_hallucination()` + `_collapse_repeated_clauses()` + smart word-pause merging (`>=0.22s` or `>=28` chars for sentence breaks) strip non-verbal loops (`Oh, oh, oh...`, `Ha ha ha...`) and tiny sub-350ms fragment chops cleanly.
  - Whisper (`large-v3-turbo`) transcribes isolated `vocals.wav` seeded with TMDB cast names, segments via word pauses (`>= 0.35s`), clusters speakers with `WavLM` + pitch F0 (`diarize_and_classify_cues`), uploads custom SRT + TMDB story to `khmer-autosub-addon` `POST /api/prewarm`, and feeds `[audio=SPK_X/arch]` hints into LLM cast tagging (`vps_run_colab.py` caches `asr_*` on disk for crash-safe retries).

## 4. Operational Checklists

- **Before Restarting PM2 (`khmer-autodub`):** Always query `data/autodub.db` (`SELECT id, title, state FROM dub_jobs WHERE state NOT IN ('COMPLETED','FAILED','CANCELLED')`) — **never** restart PM2 while a job is active unless intentionally aborting it. Edits to `src/vps_run_colab.py` or `src/llm_cast_tagger.py` take effect on the next job without restarting PM2 because `DubQueueWorker` spawns `vps_run_colab.py` per job.
- **Series Cast Persistence (`job_store.py`, `dub_queue_worker.py`, `dashboard_server.py`, `dashboard_ui.py`):** Series picks (`tt...:S:E`) save cleanly into SQLite `series_cast` keyed by base series ID (`tt...`), auto-hydrating `metaCastBox` (`SERIES LOCKED` pill + `Reset`) across episode changes and browser reloads, merging automatically under episode `cast_overrides` in `DubQueueWorker`, and recording newly tagged side characters with `prefer_existing=True` so Episode 1 character voices carry cleanly across Episodes 2–N.
- **Stremio Addon Sources (`src/stremio_addon_client.py`, `src/dashboard_ui.py`):** Default preset sources include `111477 FTP Addon`, `FlyStream (Local 7220)`, `MkvBase (Local 7099)`, and `ArrowTV Ultra (Local 7195)` (`catalog+stream`; `Telegram` excluded), sorting `.m3u8` HLS ahead of `.mpd` DASH manifests.
- **Pre-Push Verification:** Always run `python3 -W error::SyntaxWarning -m unittest discover -s tests` (`74` tests passing) before pushing to GitHub, and verify `git status` excludes `.env`, `*.db`, `*.wav`, `build/`, and `data/`.
- **AutoSub Transient Limit Recovery (`src/autosub_client.py`):** `ensure_khmer_subtitle()` auto-retries up to `3` times on `provider_limit` / rate-limit `FAILED` states (waiting up to `35s` cooldown cleanly while respecting `is_cancelled`) instead of aborting partially completed long-movie translations.
- **Multilingual / Hindi Source Language Support (`media_utils.py`, `dashboard_ui.py`, `transcribe_worker.py`, `vps_run_colab.py`):** Studio UI exposes `Source Audio Language` (`eng`, `auto`, `hin`, `zho`, `kor`, `jpn`, `tha`), wired end-to-end via `resolve_source_language_codes()` to FFmpeg `--audio-lang`, Whisper `large-v3-turbo` `--language` (dropping English-only `distil-large-v3` fallback for non-English audio and locking `detected_language` for VAD recovery clips), isolated ASR caches (`asr_<digest>_<lang>.srt`), and AutoSub `prewarm(lang=...)`.
- **Universal Voice Bank Candidate Assignment (`dashboard_server.py`, `dashboard_ui.py`, `diarizer.py`):**
  - `/api/voice-bank` returns `archetypes` (`VALID_ARCHETYPES`), `all_candidates` (all `.wav` files in `candidates/` with `assigned_to`), and `active_selections` (`active_selections.json`).
  - `POST /api/voice-bank/select` allows assigning any harvested candidate `.wav` to any of the 14 actual actor roles (cross-archetype supported cleanly), persists `active_selections.json`, and `diarizer._generate_verified_voice()` honors explicitly selected Studio UI voices even if an actor's F0 sits on a borderline band.
  - Per-movie Metadata Cast (`metaCastBox`) and Cast Preview (`castPreviewBox`) now list both the 14 archetypes and all `cand:<filename>.wav` harvested candidates inside each character dropdown (`▶` plays directly via `/api/voice-bank/file/<cand>`), and `vps_run_colab.py` + `diarizer.py` apply `cand:` overrides directly end-to-end on Colab T4.
- **KHDiamond Voicebox Cloner (`src/khdiamond_cloner.py`, `colab/extract_clean_khdiamond.py`):**
  - `_separate_stems()` pre-decodes non-WAV `.m4a` slices to `48kHz` stereo WAV via `ffmpeg` before running Demucs (`demucs/audio.py` on Colab Python 3.13 raises `IndexError` when probing mono/quirky `.m4a` headers directly), deleting `_src/*.wav` after separation.
  - `slice_remote_audio()` validates slices via `probe_media_duration_ms()` (`>= 15,000 ms`, retrying once at half offset if short), while `run_khdiamond_clone()` and `stage_extract()` skip individual dead proxy streams or noisy/corrupt files cleanly instead of aborting the batch.
  - Multi-actor clustering uses `AgglomerativeClustering(n_clusters=None, distance_threshold=0.18, metric="cosine", linkage="average")` on WavLM x-vectors with `min_snr_db=8.5` and human female F0 cutoff `>= 202.0 Hz` (keeping expressive `185–186 Hz` male dubbers in `male_*`), preserving up to `10` clusters per group; `khdiamond_cloner.py --pool-offset` isolates Colab accounts for concurrent runs and balances underrepresented archetypes via `existing_counts.json`. Verified `67` total candidates in `manifest.json`: `khdv2`–`khdv7` (`44`) plus `khdv8` (`13`: `5` animation `female_mature` `221.2Hz`, `male_boy` `176.5Hz`, `female_soft` `274.3Hz`, `female_child` `262.3Hz`, `female_young` `317.9Hz` + `8` human `male_brisk` `161.1Hz`, `male_young` `131.9Hz`, first `male_gruff` `123.4Hz`, `female_soft` `300.0Hz`, `male_boy` `165.5Hz`, `female_mature` `252.6Hz`, `female_warrior` `305.7Hz`, `female_child` `225.4Hz`).

---

## 5. Dubbed Releases & Benchmarks Log

| Job ID | Title | IMDb | Cues | Format | Notes & Pixeldrain ID |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `68434eb611d5` | *Wildwood* | `tt2056785` | `1661/1661` | `mkv` | `COMPLETED` (`ZVnDLeRv`), registered in `autodub.db` |
| `014500072a84` | *Mr. Peabody & Sherman* | `tt0864835` | `1311/1311` | `mp4` | `COMPLETED` (`Bvi6DNoo`), `steps=8`, full run `230.7m` wall (`121.3m` T4 TTS) |
| `7efd8e4ae2d8` | *Steps* (`300s` slice) | `tt14413964` | `79/79` | `mp4` | `COMPLETED` (`Afb24VVG`), tested AutoSub Option 2 auto-chain (`1,488` full cues) + `female_child #2` |
| `3728724a5208` | *Project Hail Mary* | `tt12042730` | `1665/1665` | `mkv` | `COMPLETED` (`3VzsmLK4`), first full 4-shard Colab run (`steps=6`, `bed_volume=1.4`, TMDB cast + song bed) |
| `efcc5418b270` | *The Invite* (`300s` SRT) | `tt14173636` | `63/63` | `mp4` | `COMPLETED` (`YE4ehppD`), mixed archetypes + `cand:khdv4` direct character overrides |
| `2dec59d14c0c` | *The Invite* (`300s` ASR) | `tt14173636` | `53/53` | `mp4` | `COMPLETED` (`66W6k3EL`), CUDA 12 `faster-whisper` + VAD snap beat SRT on A/B watch |

- **TMDB ID Catalog & Series Support (`stremio_addon_client.py`, `job_store.py`, `dub_queue_worker.py`, `vps_run_colab.py`, `stremio_resources.py`, `dashboard_ui.py`):** Added `split_media_base_and_episode()` and UI `baseMediaId()` / `hasEpisodeSuffix()` helpers so `tmdb:<id>` (e.g. `tmdb:1003596`) and `tmdb:<id>:<season>:<ep>` (e.g. `tmdb:106379:1:1` from running `ArrowTV Ultra`) are no longer truncated to `"tmdb"` or misclassified as series; resolves addon `/meta` + TMDB `append_to_response=credits,external_ids` (`imdb_id` + full character cast) cleanly across Metadata Cast, series locks, AutoSub lookup, and Colab cast hints.
- **Fast Manifest Stream Downloads (`src/media_utils.py`):** `_prefer_local_mediaflow()` rewrites `https://mediaflow.sudolocal.qzz.io/proxy/...` directly to `http://127.0.0.1:8888/proxy/...` when local MediaFlow is listening (skipping Cloudflare Tunnel hairpinning); `_download_manifest_stream()` runs `N_m3u8DL-RE` with `--thread-count 32 --download-retry-count 8 --http-request-timeout 30 --check-segments-count false`, uses `_pick_usable_download()` so `ffprobe`-verified merged `yt-dlp` outputs aren't discarded when a single dead tail fragment causes non-zero exit (`101`), and `aria2c` falls back from `8` to `2` connections with `--max-tries=8 --retry-wait` on `HTTP 429` limits while resuming in place.
- **Natural Laughter & Emotional Reaction Preservation (`src/khmer_text.py`, `src/srt_utils.py`, `colab/dub_worker.py`):** Added `is_nonverbal_vocal_cue()` + `is_passthrough_vocal_cue()` to let standalone non-verbal cues (`[laughs]`, `(chuckles)`, `(សើច)`, `*sighs*`, `[gasps]`, `[sobs]`, `ហាហា`, etc.) carve out Demucs mute spans and keep the real actor audio instead of robotic TTS, stripped inline `[laughs]`/`(សើច)` labels in `normalize_khmer_for_tts()`, prevented `merge_speaker_cues()` from merging reactions into speech, and tightened `compute_dialogue_mute_spans()` gap bridge from `1600ms` to `600ms` (`180ms` pads) so actor chuckles/sighs/breaths in dialogue pauses pass through naturally.
- **Colab Safe Episode Sharding & Timeout (`src/vps_run_colab.py`):** Lowered `plan_dub_shards()` thresholds (`max_cues_per_shard=400`, `min_cues_to_shard=450`, `min_duration_ms_to_shard=2_400_000`) and bumped `colab exec --timeout` from `1800s` (`30m`) to `3600s` (`60m`), so `~60m` / `500+` cue TV episodes split safely across 2 cached shards (~20–25m each) instead of timing out at ~80% and restarting from cue `0`.
- **Khmer Kinship Directionality & Bilingual Acoustic Cast Matching (`khmer-autosub-addon` + `khmer-autodub`):**
  - `khmer-autosub-addon` (`metaContext.js`, `khmerPrompt.js`, `glossary.js`, `qualityValidator.js`, `semanticReview.js`): Enriched `tt...` IMDb IDs via TMDB `/find` + `/credits` (`"Actor as Character (female/male)"`), added `KINSHIP_DIRECTION_RULES` preventing reversed `បង/អូន/កូន/ប៉ា/ម៉ាក់` or unwarranted romantic pronouns across turns, expanded glossary sampling across the full film (`48` cues), and added `alternative_slash_translation` rejection/repair so `"A / B"` multi-choice guesses are cleaned automatically (`114` Node tests passing).
  - `khmer-autodub` (`khmer_text.py`, `autosub_client.py`, `llm_cast_tagger.py`, `vps_run_colab.py`, `dub_worker.py`): Strips slash alternatives in TTS normalization, fetches bilingual `?bilingual=1` English hints (`[en: ...]`) + canonical TMDB `Character_Name` keys (`ver_tag v2` invalidating stale generic `Scientist`/`Assistant` caches), preserves `locked_speakers` across multi-shard plans, and runs `reconcile_cast_with_vocal_pitch()` against Demucs `vocals_wav` F0 to auto-flip misgendered speakers and split mixed-gender role buckets (`male_ <-> female_`).
- **Multi-Party Group Conversations & Simultaneous Multi-Speaker Turns (`2026-12-15`):**
  - `khmer-autosub-addon` (`sceneContext.js`, `glossary.js`, `khmerPrompt.js`, `taggedProtocol.js`, `translator.js`, `khmerLexicon.js`, `semanticReview.js`): Added per-addressee `addressMap` rules, `summarizeSceneParticipants()` `[SCENE_CONTEXT]` participant/dynamic injection, expanded lookback/lookahead (`8/5` in translation, `6/5` in semantic review), scene-boundary window cuts in `runConcurrentWindows()`, explicit multi-party `(Speaker -> Addressee)` matrices (`ពុកម៉ែនិងកូន`, `មិត្ត`, `ក្រុមការងារ`, couple+guests, casual British/peer `"love"`/`"mate"` guard), and lexical collision detectors (`male_particle_with_oun_self`, `pronoun_register_mix`, `casual_endearment_as_spouse`) (`115` Node tests passing).
  - `khmer-autodub` (`src/srt_utils.py`): Normalized asymmetric multi-line simultaneous cues (`line1\n- line2` without leading dash or terminal punctuation on line 1) in `parse_subtitles()`, and lowered `split_dual_speaker_cues_with_pairs()` threshold from `600ms` to `450ms` with proportional tail reservation so brisk 2–3 speaker group overlaps split into distinct speaker turns.
