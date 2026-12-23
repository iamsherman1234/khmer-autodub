# KHDiamond Dubbed Style & Voice Cloning (`VoxCPM2-khmer`)

100% pure KHDiamond training and voice-bank extraction pipeline for `khmer-autodub`:
1. **Real 1st-Generation `48 kHz` Voice Bank References & Emotions**: Demucs-separated KHDiamond actor composites (`khddir_*.wav`) stored at full `48,000 Hz` PCM-16 in `colab/voice_bank/candidates/` with `WavLM` 512-dim `float16_le` embeddings — zero double-cloning wash — plus real human-acted `48 kHz` emotion clips in `colab/voice_bank/candidates/emotions/<stem>__<emo>.wav` (preferred automatically over DSP shaping by `diarizer.py` and bundled by `vps_run_colab.py`).
2. **VoxCPM2 Style LoRA (`r=64, alpha=64, LM+DiT+Proj`)**: Fine-tunes `ravuthz/VoxCPM2-khmer` (`enable_lm: true`, `enable_dit: true`, `enable_proj: true`) strictly on KHDiamond dubbed dialogue so prosody, cadence, emotion, and spoken Cambodian phrasing match KHDiamond actors.

## Why `16 kHz` Dataset Clips & `48 kHz` Output?

`ravuthz/VoxCPM2-khmer` uses an asymmetric **AudioVAE** (`audio_vae_config` in HuggingFace `config.json`):
- **Encoder input**: `16,000 Hz` (`sample_rate: 16000`). OpenBMB's `scripts/train_voxcpm_finetune.py` strictly asserts `sample_rate == base_model.audio_vae.sample_rate` (`16000`).
- **Decoder output**: `48,000 Hz` (`out_sample_rate: 48000`). Inference and A/B benchmarks always emit full `48,000 Hz` audio.
- **Voice Bank actor references**: Stored at full `48,000 Hz` (`colab/voice_bank/candidates/*__khddir_*.wav`).

## Commands

```bash
# 1a. Harvest natural-pause pure KHDiamond utterances + 48 kHz direct actor references (Free T4s only)
python3 training/harvest_khdiamond_pure.py --self-test
python3 -u training/harvest_khdiamond_pure.py --slugs ironman3,zootopia,avengers,black_widow,captain_marvel --max-new-vb 16

# 1b. Batched G4 htdemucs_ft + WavLM + real 48 kHz emotion extraction harvester
python3 training/harvest_khdiamond_g4_blitz.py --self-test
python3 -u training/harvest_khdiamond_g4_blitz.py --account acc11 --demucs-model htdemucs_ft --max-new-vb 28

# 2. Build 100% pure KHDiamond 16 kHz VoxCPM2 manifest bundle (WavLM speaker-cluster ref_audio pairing)
python3 training/prepare_voxcpm_khmer_dataset.py --self-test
python3 training/prepare_voxcpm_khmer_dataset.py

# 3. Probe browser-connected G4 / A100 runtime across acc11, acc12, pro_chumlayan & train r=64 LM+DiT+Proj LoRA
python3 training/push_and_train_voxcpm_colab.py --self-test
python3 training/push_and_train_voxcpm_colab.py --probe-only
python3 -u training/push_and_train_voxcpm_colab.py --lora-r 64 --lora-alpha 64 --enable-proj --override-steps 500

# 3b. Continual warm-start fine-tuning (v4 33-movie pure KHDiamond dataset: 1,215 clips / 59.52 min)
#     Supports Free T4 (--pool-free: frozen-BF16, MiniCPM activation checkpointing, isolated A/B eval subprocesses,
#     pre-A/B output packaging & remote salvage download) or browser-attached G4/A100 (~3-5 min for 100 steps).
python3 -u training/push_and_train_voxcpm_colab.py \
  --init-lora training/artifacts/voxcpm2_khmer_dub_lora/v3_backup \
  --lora-r 64 --lora-alpha 64 --enable-proj --lr 2.5e-5 --override-steps 100
# Add --pool-free --pool-offset 6 to run on a Free T4 pool account (~80 min).

# 4. Run AutoDub with active LoRA (auto-detected from training/artifacts/voxcpm2_khmer_dub_lora/active or VOXCPM_LORA_PATH)
python3 -u src/vps_run_colab.py --video "..." --media-id tt... --llm-cast --separate --output build/jobs/out.mp4
# Or disable LoRA to compare base model:
python3 -u src/vps_run_colab.py --no-lora --video "..." ...
```

## Current State (`2026-12-23`)

- **Dataset (`training/dataset/voxcpm_bundle/`, v6/v5-ready)**: `45` pure KHDiamond titles, `1,568` clips (`77.85 min`, `328` WavLM speaker clusters, `1,416` train / `152` val, `0` overlap, `127.28 MB` tar).
- **`48 kHz` Voice Bank (`colab/voice_bank/candidates/`)**: **`91` manually verified `48 kHz` actors** + **`30` clean human-acted `48 kHz` emotion WAVs** (`candidates/emotions/`; `91` rejected mixed/bad clips & `7` exact duplicates safely preserved in `_deleted/`, `14/14` exact-category default slots in `active_selections.json`, `34` movie-style tags, `91/91` WavLM embeddings).
- **Active LoRA (`active/`)**: **`v6` LIVE** (`r=64, alpha=64, LM+DiT+Proj`, `fp=1722b528a0`, `392/392` loaded, `0` skipped, **`step_0000075` val `0.9698`**, **`-0.0377`** vs `v5` `1.0075`, `diff 0.9255`, `stop 0.0443`; all 6 `48 kHz` A/B clips clean `2.7–3.4s`). Backups preserved: `v5_backup/` (`fp=172f7d04f9`, `1.0075`, Pixeldrain `DTnY1ekV`), `v4_backup/` (`MKSvoo63`), `v3_backup/` (`jJefyYUi`), `v2_backup/`. `v7` archived at `0.9857` (`training_summary_v7_candidate.json`), confirming plateau on the current 45-title dataset.
- **Voice Bank Embeddings, Auto-Casting & Trainer Hardening**: All **`91/91`** `WavLM` vectors merged under canonical `"embeddings"` key; `dub_worker.py` applies `style_region`-aware casting (`-10.0` exact match, `-5.0` East-Asian affinity, `-2.0` real-emotion tie-breaker); `push_and_train_voxcpm_colab.py` pulls every new best validation checkpoint live to `live_best/` and fails fast on dead/preempted Colab VMs.

## Manual CLI Direct Voice Harvest (`khdiamond_cloner.py`)

```bash
# Preserve real 1st-gen KHDiamond actor composites without synthetic re-generation
python3 -u src/khdiamond_cloner.py --direct-reference --human-id "khd:..." --anim-id "khd:..." --prefix khddir
```
