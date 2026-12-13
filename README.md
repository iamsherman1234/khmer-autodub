# Khmer AutoDub (`khmer-autodub`)

Automated Khmer movie/anime dubbing studio bridging your ARM64 VPS (`google-colab-cli` + `khmer-autosub-addon`) with a free Google Colab T4 GPU running `ravuthz/VoxCPM2-khmer` + Demucs + FFmpeg, plus a SQLite job queue, web dashboard, and Stremio addon.

## Project Layout

- `src/dashboard_server.py` & `src/dashboard_ui.py` — Web dashboard (`http://127.0.0.1:7225`), REST job API, and Stremio addon (`/manifest.json`, `/catalog/movie/khmer-autodub.json`, `/stream/:type/:id.json`)
- `src/job_store.py` & `src/dub_queue_worker.py` — SQLite WAL job queue (`data/autodub.db`) and sequential Colab T4 background runner
- `src/llm_cast_tagger.py` — 14-voice speaker & `normal` / `urgent` / `soft` delivery tagger using your local LLM proxy
- `src/autosub_client.py` — Bridge to `khmer-autosub-addon` (`http://127.0.0.1:7205`)
- `src/srt_utils.py` & `src/khmer_text.py` — `.srt`/`.vtt` parser, dual-speaker turn splitting, same-speaker clause merging, and Khmer speech normalizer
- `colab/diarizer.py` & `colab/dub_worker.py` — Colab T4 worker (14-voice Khmer cast bank, chunked Demucs, `VoxCPM2-khmer`, `atempo` sync, gentle sidechain ducking, auto H.264 `.mp4` / `.mkv` / `.mka`)
- `src/vps_run_colab.py` — CLI runner (`colab new` $\rightarrow$ `upload` $\rightarrow$ `exec` $\rightarrow$ `download` $\rightarrow$ Pixeldrain upload $\rightarrow$ `colab stop`)
- `ecosystem.config.cjs` — PM2 process config (`khmer-autodub` on `127.0.0.1:7225`)

## Running

1. **Start / check the Dashboard & Stremio server (already running in PM2):**
   ```bash
   pm2 start ecosystem.config.cjs
   ```
   - Dashboard UI: `https://autodub.sudolocal.qzz.io/` (login user `admin`, password = `AUTODUB_ADMIN_TOKEN` in `.env`)
   - Stremio Manifest: `https://autodub.sudolocal.qzz.io/manifest.json`

2. **Run tests:**
   ```bash
   python3 -m unittest discover -s tests -v
   ```
