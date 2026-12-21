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

# 4. Run AutoDub with active LoRA (auto-detected from training/artifacts/voxcpm2_khmer_dub_lora/active or VOXCPM_LORA_PATH)
python3 -u src/vps_run_colab.py --video "..." --media-id tt... --llm-cast --separate --output build/jobs/out.mp4
# Or disable LoRA to compare base model:
python3 -u src/vps_run_colab.py --no-lora --video "..." ...
```

## Manual CLI Direct Voice Harvest (`khdiamond_cloner.py`)

```bash
# Preserve real 1st-gen KHDiamond actor composites without synthetic re-generation
python3 -u src/khdiamond_cloner.py --direct-reference --human-id "khd:..." --anim-id "khd:..." --prefix khddir
```
