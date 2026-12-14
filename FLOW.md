# Khmer AutoDub — Architecture & Pipeline Flow (`FLOW.md`)

This document traces the exact runtime flow across the VPS control plane (`khmer-autodub`), local companion services (`khmer-autosub-addon` & LLM proxy), the ephemeral Google Colab T4 GPU worker, SQLite state transitions, and final Stremio / Pixeldrain delivery.

---

## 1. End-to-End System Topology

```mermaid
flowchart LR
    User["User Browser / Stremio Client"] -->|"HTTPS"| CF["Cloudflare Tunnel (autodub.sudolocal.qzz.io)"]
    CF -->|"HTTP 127.0.0.1:7225"| Srv["dashboard_server.py"]

    Srv -->|"Read / Write WAL"| DB[("data/autodub.db")]
    Srv -->|"Search Movies & Streams"| Addons["Stremio Addons (111477, FlyStream, MkvBase, ArrowTV, Cinemeta)"]
    DB -->|"Claim QUEUED job"| QWorker["DubQueueWorker (dub_queue_worker.py)"]

    QWorker -->|"Spawns subprocess"| Runner["vps_run_colab.py"]
    Runner -->|"GET /api/cache & /api/export"| Autosub["khmer-autosub-addon (127.0.0.1:7205)"]
    Runner -->|"POST /v1/chat/completions"| Proxy["Local LLM Proxy (127.0.0.1:4041/v1)"]

    Runner -->|"Upload ~200MB FLAC + SRT + cast_plan"| Colab["Google Colab T4 GPU (dub_worker.py)"]
    Source["Remote MKV / MP4 Source"] -->|"curl -C - on VPS -> local FLAC"| Runner
    Colab -->|"Demucs + VoxCPM2-khmer -> ~130MB MKA"| Runner
    Runner -->|"FFmpeg +faststart MP4 mux + Pixeldrain PUT/POST"| PD["Pixeldrain (pixeldrain.com/api/file/<id>)"]
    PD -->|"Direct HTTP 206 Stream"| User
```

---

## 2. Job Queue State Machine (`JobStore`)

Every web-submitted job passes sequentially through `DubQueueWorker` ([`src/dub_queue_worker.py`](src/dub_queue_worker.py)) and updates [`src/job_store.py`](src/job_store.py) whenever matching log lines arrive from `vps_run_colab.py`.

```mermaid
stateDiagram-v2
    [*] --> QUEUED: POST /api/jobs
    QUEUED --> TAGGING: claim_next_queued()
    TAGGING --> DUBBING: "[colab] Creating session" or "[tts] Loading"
    DUBBING --> DUBBING: "[tts] Synthesized X/Y cues"
    DUBBING --> MUXING: "[mux]"
    MUXING --> UPLOADING: "Saved dubbed output:"
    UPLOADING --> COMPLETED: returncode == 0

    TAGGING --> FAILED: returncode != 0 / exception
    DUBBING --> FAILED: returncode != 0 / exception
    MUXING --> FAILED: returncode != 0 / exception
    UPLOADING --> FAILED: returncode != 0 / exception

    QUEUED --> CANCELLED: POST /api/jobs/:id/cancel
    TAGGING --> CANCELLED: cancel_if_active()
    DUBBING --> CANCELLED: cancel_if_active()
    FAILED --> QUEUED: POST /api/jobs/:id/retry
    CANCELLED --> QUEUED: POST /api/jobs/:id/retry
    COMPLETED --> [*]
```

---

## 3. VPS $\leftrightarrow$ Colab Execution Sequence

```mermaid
sequenceDiagram
    autonumber
    actor LO as Operator (Browser / CLI)
    participant Srv as dashboard_server & JobStore
    participant Run as vps_run_colab.py
    participant Auto as khmer-autosub-addon
    participant LLM as LLM Proxy (gemini-3-flash-preview)
    participant T4 as Colab T4 (dub_worker.py)
    participant PD as Pixeldrain

    LO->>Srv: Enqueue job (title, media_id, autosub_key, video_url)
    Srv->>Run: Launch python3 -u vps_run_colab.py

    Run->>Auto: Fetch Khmer SRT by autosub_key
    Auto-->>Run: Return .srt text

    alt mode == llm-cast
        Run->>Run: split_dual_speaker_cues()
        alt cast_plan cached locally or on khmer-autosub-addon (/api/cast/:key)
            Run-->>Srv: "[llm-cast] Loaded cached/shared cast plan"
        else cache miss
            loop Each 25-cue batch (6-cue overlap context)
                Run->>LLM: POST /v1/chat/completions (3x backoff + halving fallback)
                LLM-->>Run: JSON [{id, speaker, voice, delivery}]
                Run-->>Srv: "[llm-cast] Tagged batch B/N (end/total cues, S speakers)"
            end
            Run->>Run: merge_speaker_cues() & write cache + cast_plan.json
            Run->>Auto: POST /api/cast/:key (share cast_plan with autosub)
        end
    end

    Run->>Run: Verify complete cache or download via N_m3u8DL-RE/yt-dlp (HLS/DASH) / aria2c/curl (MP4/MKV) & extract 48kHz M4A
    Run->>T4: ColabPool.allocate_session (rotates across accounts on HTTP 503) -> colab new --gpu T4
    Run->>T4: Upload code, SRT, cast_plan & chunked (24MB parts) input_audio.m4a -> output_dub.mka (--timeout 1800 idle limit)

    opt --separate / --cast-diarize / --auto-clone
        T4->>T4: Chunked Demucs htdemucs -> no_vocals.wav + vocals.wav
    end
    T4->>T4: Load ravuthz/VoxCPM2-khmer & synthesize needed cast bank prompts
    loop Each subtitle cue
        T4->>T4: Normalize Khmer numbers/time -> generate WAV -> atempo fit -> timeline += clip
        T4-->>Srv: "[tts] Synthesized X/Y cues"
    end
    T4->>T4: Sidechain duck M&E bed -> output_dub.mka
    T4-->>Run: Finish (exit 0)

    Run->>T4: colab download output_dub.mka
    Run->>T4: finally: colab stop -s <session>
    Run->>Run: Local FFmpeg mux (+faststart H.264 MP4, compact if > 9.8 GB) & unlink source cache
    Run->>PD: Upload MP4 -> pixeldrain.com/u/<id> & /api/file/<id> (unlink local MP4 unless --keep-output)
    Run-->>Srv: Exit 0 -> state = COMPLETED (stream visible in Stremio)
```

---

## 4. Subtitle, Cast & Audio Signal Pipeline

Inside [`src/llm_cast_tagger.py`](src/llm_cast_tagger.py), [`src/srt_utils.py`](src/srt_utils.py), [`src/khmer_text.py`](src/khmer_text.py), and [`colab/dub_worker.py`](colab/dub_worker.py), dialogue cues and audio streams flow through four stages:

```mermaid
flowchart TD
    SRT["Khmer SRT / VTT"] --> Split["split_dual_speaker_cues()"]
    Split --> CastMode{"Casting Mode"}

    CastMode -->|"llm-cast"| LLM["LLM Director (14 archetypes + normal/urgent/soft)"]
    CastMode -->|"cast-diarize"| Diarize["WavLM x-vectors + YIN Pitch F0 (diarizer.py)"]
    CastMode -->|"auto-clone"| Clone["Per-cue Reference Extraction from vocals.wav"]

    LLM --> Merge["merge_speaker_cues() (same speaker + delivery, gap <= 450ms)"]
    Diarize --> Merge
    Clone --> Win["compute_cue_windows() (borrows safe inter-cue slack)"]
    Merge --> Win

    Win --> Loop["For each cue window"]
    Loop --> Lyric{"is_music_lyric_cue?"}
    Lyric -->|"Yes"| Skip["Skip cue"]
    Lyric -->|"No"| Norm["normalize_khmer_for_tts()"]
    Norm --> Gen["VoxCPM2.generate() using locked cast prompt or ref WAV"]
    Gen --> Trim["trim_silence() + fit_audio_to_window() (FFmpeg atempo)"]
    Trim --> Gain["Apply delivery gain (urgent=1.14x, soft=0.86x)"]
    Gain --> Place["Accumulate at cue.start_ms in 48kHz voice timeline"]

    SrcVid["Source Video"] --> AudMap["select_audio_map(lang=eng)"]
    AudMap --> Sep{"--separate?"}
    Sep -->|"Yes"| Demucs["Chunked htdemucs -> no_vocals.wav (bed_gain=1.30)"]
    Sep -->|"No"| OrigBed["orig_audio.wav (bed_gain=0.38)"]

    Place --> Mix["FFmpeg Filtergraph Mix"]
    Demucs --> Mix
    OrigBed --> Mix
    SrcVid -->|"0:v:0 (copy H.264 or encode NVENC/libx264)"| Mix
    Mix --> Out["+faststart MP4 / MKV / MKA"]
```

---

## 5. FFmpeg Sidechain Mix Parameters

To keep Khmer dialogue clear during explosions, crowds, or background music while avoiding flat silence:

1. **Background bed gain:** `bed_gain = 1.30` when `--separate` is enabled (`0.38` when mixing directly against unseparated original audio), overridable via `--bed-volume`.
2. **Voice track prep:** Converted to `stereo` and scaled by `volume=1.05`, then split into `[vox]` and sidechain trigger `[vox_sc]`.
3. **Sidechain ducking:** `sidechaincompress=threshold=0.06:ratio=2.2:attack=25:release=250` gently ducks `[bed_raw]` only while Khmer dialogue is speaking.
4. **Final mix & safety ceiling:** `amix=inputs=2:duration=first:dropout_transition=2:normalize=0,alimiter=limit=0.95` encodes to `aac` at `192k`.

---

## 6. Log Parsing & Monitoring Reference

`DubQueueWorker` watches stdout from `vps_run_colab.py` (keeps a rolling `deque(maxlen=40)` in `dub_jobs.log_tail`) for these exact markers:

| Log Pattern | State / Field Updated |
| :--- | :--- |
| `[llm-cast] Tagged batch B/N (X/Y cues, S speakers)` | Updates `log_tail` during long LLM tagging runs |
| `[llm-cast] Cast map ...: {...}` / `[cast] ...: {...}` / `[diarize] ...: {...}` | Populates `cast_json` (`cast_map`) |
| `[colab] Creating session` or `[tts] Loading` | Transitions `state` $\rightarrow$ `DUBBING` |
| `[tts] Synthesized X/Y cues` | Sets `state=DUBBING`, `progress_cues=X`, `total_cues=Y` |
| `[mux]` | Transitions `state` $\rightarrow$ `MUXING` |
| `Saved dubbed output: <path>` | Transitions `state` $\rightarrow$ `UPLOADING`, saves `output_path` |
| `Pixeldrain URL: https://pixeldrain.com/u/<id>` | Extracts `pixeldrain_url`, `pixeldrain_id`, and `pixeldrain_direct` |
