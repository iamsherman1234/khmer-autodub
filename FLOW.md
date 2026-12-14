# Khmer AutoDub — Architecture & Pipeline Flow (`FLOW.md`)

End-to-end architecture across the VPS control plane (`khmer-autodub`), companion services (`khmer-autosub-addon`, Cinemeta, TMDB, LLM proxy, GameDrive CDN, Pixeldrain), ephemeral Google Colab T4 workers, SQLite WAL state machine, and vocal-preserving audio processing.

---

## 1. End-to-End System Topology

```mermaid
flowchart LR
    User["Browser Studio / Stremio Client"] -->|"HTTPS"| CF["Cloudflare Tunnel (autodub.sudolocal.qzz.io)"]
    CF -->|"HTTP 127.0.0.1:7225"| Srv["dashboard_server.py"]

    Srv -->|"WAL Read / Write"| DB[("data/autodub.db")]
    Srv -->|"Catalog / Meta / Low→High Streams"| Addons["111477 · FlyStream · MkvBase · ArrowTV · Telegram"]
    Srv -->|"Actor/Character Metadata"| Meta["Cinemeta + TMDB /credits (TMDB_API_KEY)"]
    Srv -->|"Range 206 Failover Proxy"| GD["gamedrive_cdn.py → GameDrive Edge CDN / Pixeldrain Direct"]

    DB -->|"Claim QUEUED job"| QWorker["DubQueueWorker (dub_queue_worker.py)"]
    QWorker -->|"Prewarm / Poll missing SRT"| Autosub["khmer-autosub-addon (127.0.0.1:7205)"]
    QWorker -->|"Isolated PGID Subprocess"| Runner["vps_run_colab.py"]

    Runner -->|"Metadata-locked 60-cue batches"| Proxy["LLM Proxy (127.0.0.1:4041/v1)"]
    Source["Remote Stream (.mp4 / .mkv / .m3u8 / .mpd)"] -->|"N_m3u8DL-RE / yt-dlp / aria2c → 48kHz M4A"| Runner
    Runner -->|"24MB Chunked Upload (audio + SRT + voice_bank + HF_TOKEN)"| Colab["Colab T4 GPU Pool (colab_pool.py → dub_worker.py)"]

    Colab -->|"Demucs + VoxCPM2 + F0 Guard + Smart Song Bed → MKA"| Runner
    Runner -->|"FFmpeg (-c:v copy MKV/H264 or libx264 MP4) → Pixeldrain"| PD["Pixeldrain (pixeldrain.com/api/file/<id>)"]
    PD -->|"Cached GameDrive / Direct HTTP 206"| User
```

---

## 2. Job Queue State Machine (`JobStore`)

Managed sequentially by `DubQueueWorker` ([`src/dub_queue_worker.py`](src/dub_queue_worker.py)) persisting into [`src/job_store.py`](src/job_store.py).

```mermaid
stateDiagram-v2
    [*] --> QUEUED: POST /api/jobs
    QUEUED --> TRANSCRIBING: subtitle_source == "transcribe" ([asr])
    QUEUED --> TRANSLATING_SUB: claim_next_queued() when autosub_key empty
    QUEUED --> TAGGING: claim_next_queued() when autosub_key present
    TRANSCRIBING --> TRANSLATING_SUB: "[autosub]" (upload Whisper SRT + TMDB story)
    TRANSLATING_SUB --> TAGGING: ensure_khmer_subtitle() COMPLETED
    TAGGING --> DUBBING: "[colab] Creating session" or "[tts] Loading"
    DUBBING --> DUBBING: "[tts] Synthesized X/Y cues"
    DUBBING --> MUXING: "[mux]"
    MUXING --> UPLOADING: "Saved dubbed output:"
    UPLOADING --> COMPLETED: returncode == 0

    TRANSLATING_SUB --> FAILED: prewarm / polling error
    TAGGING --> FAILED: returncode != 0 / exception
    DUBBING --> FAILED: returncode != 0 / exception
    MUXING --> FAILED: returncode != 0 / exception
    UPLOADING --> FAILED: returncode != 0 / exception

    TRANSLATING_SUB --> CANCELLED: POST /api/jobs/:id/cancel
    QUEUED --> CANCELLED: POST /api/jobs/:id/cancel
    TAGGING --> CANCELLED: cancel_if_active() (os.killpg SIGTERM)
    DUBBING --> CANCELLED: cancel_if_active() (os.killpg SIGTERM)
    FAILED --> QUEUED: POST /api/jobs/:id/retry
    CANCELLED --> QUEUED: POST /api/jobs/:id/retry
    COMPLETED --> [*]
```

---

## 3. UI Selection, Preview & Execution Sequence

```mermaid
sequenceDiagram
    autonumber
    actor LO as Operator (Studio / Stremio)
    participant UI as dashboard_ui & dashboard_server
    participant Meta as Cinemeta + TMDB API
    participant Auto as khmer-autosub-addon (7205)
    participant LLM as LLM Proxy (gemini-3.1-flash-lite-preview)
    participant Run as vps_run_colab.py & ColabPool
    participant T4 as Colab T4 (dub_worker.py)
    participant CDN as Pixeldrain & GameDrive CDN

    LO->>UI: Select Movie / Enter IMDb ID
    par Real-time enrichment
        UI->>Meta: GET /api/addon/meta -> genres, runtime, top 16 cast & TMDB genders
        UI->>Auto: GET /api/autosub?q=... -> check cached Khmer SRT
        UI->>UI: GET /api/addon/streams -> sort low→high size/resolution (H264/HEVC)
    end
    LO-->>UI: Audition & tweak actor/character archetypes in #metaCastBox (optional)

    opt Click "Preview Cast" (non-blocking)
        loop Every 2.5s until ready
            UI->>LLM: POST /api/cast/preview (returns 202 progress while running, else 200)
        end
    end

    LO->>UI: Submit job (POST /api/jobs)
    opt autosub_key omitted
        UI->>Auto: POST /api/prewarm & poll job until COMPLETED
    end

    UI->>Run: Spawn python3 -u vps_run_colab.py (start_new_session=True)
    Run->>Run: load_or_build_cast_plan (uses cache or tags with metadata cast lock + _apply_cast_overrides)
    Run->>Run: Download source (N_m3u8DL-RE → yt-dlp → aria2c → curl) & extract 48kHz 256k AAC
    Run->>T4: Allocate authenticated T4 via ColabPool (503 rotation) & inject HF_TOKEN
    Run->>T4: Chunked upload (code, SRT, cast_plan, 14 voice_bank WAVs, input_audio.m4a)

    T4->>T4: Chunked Demucs htdemucs → no_vocals.wav + vocals.wav
    T4->>T4: Load VoxCPM2-khmer & synthesize cues w/ F0 pitch gender guard
    T4->>T4: build_smart_bed_wav() preserves singing vocals in songs/gaps → sidechain mix output_dub.mka
    T4-->>Run: Download output_dub.mka & finally: colab stop

    Run->>Run: FFmpeg mux (H264/MKV -c:v copy, or libx264 MP4; compact if > 9.8 GB) & cleanup source cache
    Run->>CDN: Upload to Pixeldrain & expose via /pixeldrain/gamedrive/<id> + Stremio addon
```

---

## 4. Cast Gender Lock, Song Preservation & Audio Mixing Pipeline

Implemented across [`src/llm_cast_tagger.py`](src/llm_cast_tagger.py), [`src/srt_utils.py`](src/srt_utils.py), [`colab/diarizer.py`](colab/diarizer.py), and [`colab/dub_worker.py`](colab/dub_worker.py):

```mermaid
flowchart TD
    MetaCast["TMDB / Cinemeta Cast Credits"] --> Prompt["build_metadata_cast_context()"]
    SRT["Khmer SRT / VTT"] --> Split["split_dual_speaker_cues()"]
    Split --> Tag["LLM Director (60-cue batches + checkpoints)"]
    Prompt --> Tag
    Tag --> Guard["enforce_speaker_gender_consistency() (title + TMDB character gender)"]
    Guard --> Merge["merge_speaker_cues() (same speaker + delivery, gap <= 450ms)"]
    Merge --> Win["compute_cue_windows()"]

    Win --> Loop["Per cue synthesis"]
    Loop --> Lyric{"is_music_lyric_cue()?"}
    Lyric -->|"Yes"| RecordSong["Record in music_lyric_spans_ms & skip TTS"]
    Lyric -->|"No"| TTS["VoxCPM2.generate() w/ Studio Voice Bank"]
    TTS --> F0["estimate_voice_f0() >= 0.4s check (retry cfg+0.4 on wrong gender)"]
    F0 --> Fit["fit_audio_to_window() (FFmpeg atempo) + delivery gain"]
    Fit --> Place["Place on 48kHz timeline & record dubbed_spans_ms"]

    SrcAudio["orig_wav (48kHz)"] --> Demucs["Chunked htdemucs → no_vocals.wav"]
    Place --> MuteSpans["compute_dialogue_mute_spans() (pad [-300,+250]ms, merge <=1600ms, carve ♪ lyrics)"]
    RecordSong --> MuteSpans
    Demucs --> SmartBed["build_smart_bed_wav() (250ms cosine fade: no_vocals in speech, aligned orig_wav in songs)"]
    MuteSpans --> SmartBed
    SmartAudio["Smart Bed WAV"] --> Sidechain["FFmpeg: bed*bed_gain + vox*1.05 → sidechaincompress → alimiter=0.95 → aac 192k"]
    Place --> Sidechain
```

---

## 5. FFmpeg Mix & Failover Stream Parameters

1. **Vocal-Preserving Bed ([`colab/dub_worker.py`](colab/dub_worker.py)):**
   - Dialogue spans keep pure `no_vocals.wav` so original speech never leaks under Khmer dialogue.
   - Singing numbers, `♪` lyric cues, and non-dialogue gaps (`>= 1.6s`) crossfade over `250ms` back to sample-rate-aligned `orig_wav` scaled by $\min(1.0, 1.0 / \max(\text{bed\_gain}, 0.25))$, preserving authentic singing voices at ~`1.0x` level while keeping `SFX Bed Gain` active for action/M&E stems.
2. **Sidechain Ducking (`colab/dub_worker.py`):**
   - `[1:a]volume={bed_gain}` (`1.30` default w/ `--separate`, `0.38` without) ducked by `sidechaincompress=threshold=0.06:ratio=2.2:attack=25:release=250` against `[2:a]` (`volume=1.05`), finished via `amix=inputs=2:duration=first:dropout_transition=2:normalize=0,alimiter=limit=0.95`.
3. **Final Mux & Pixeldrain Safe Cap ([`src/media_utils.py`](src/media_utils.py)):**
   - `.mkv` and H.264 `.mp4` streams copy video zero-cost (`-c:v copy`); non-H.264 `.mp4` sources encode `libx264` (`h264_nvenc` when inside Colab) + `+faststart`. Any `.mp4` exceeding `9.8 GB` auto-compacts to `min(1280, iw)` CRF `24`.
4. **GameDrive CDN Failover ([`src/gamedrive_cdn.py`](src/gamedrive_cdn.py)):**
   - Queries `pixeldrain-bypass.gamedrive.org/api/proxy.json` (TTL `300s`, default `cdn.pixeldrain.eu.cc`) and validates HTTP `200`/`206` status + `Content-Range` before piping to clients; if an edge returns non-`206` on mid-file seek (`Range: bytes=N-` with `N > 0`), transparently fails over to Pixeldrain Direct (`pixeldrain.com/api/file/<id>`).

---

## 6. Queue Log Parser Markers ([`src/dub_queue_worker.py`](src/dub_queue_worker.py))

| Log Pattern | State / Field Updated |
| :--- | :--- |
| `[asr]` / `[asr-setup]` / `[asr-diarize]` | Transitions `state` → `TRANSCRIBING` (Audio-First Whisper + WavLM pass) |
| `[autosub]` / `[autosub] Translation ...` | Transitions `state` → `TRANSLATING_SUB`, appends cue count tail |
| `[llm-cast] Cast map ...: {...}` / `[cast] ...: {...}` / `[diarize] ...: {...}` | Updates `cast_json` (`cast_map`) |
| `[colab] Creating session` or `[tts] Loading` | Transitions `state` → `DUBBING` |
| `[tts] Synthesized X/Y cues` | Updates `state=DUBBING`, `progress_cues=X`, `total_cues=Y` |
| `[mux]` | Transitions `state` → `MUXING` |
| `Saved dubbed output: <path>` | Transitions `state` → `UPLOADING`, records `output_path` |
| `Pixeldrain URL: https://pixeldrain.com/u/<id>` | Saves `pixeldrain_url`, `pixeldrain_id`, and `pixeldrain_direct` |
