"""Speaker diarization (WavLM x-vectors + pitch F0) and 14-voice Khmer cast bank."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

CAST_SPECS: dict[str, tuple[str, str]] = {
    "male_commander": (
        "Booming, authoritative Cambodian military commander voice, firm clear projection",
        "កងទ័ពទាំងអស់ត្រៀមខ្លួន! កុំដកថយជាដាច់ខាត យើងត្រូវតែការពារតំបន់នេះឱ្យបាន!",
    ),
    "male_gruff": (
        "Gravelly, tough veteran Cambodian male voice, intense gritty movie tone",
        "កុំគិតថាឯងអាចរត់រួចពីទីនេះឱ្យសោះ បើហ៊ានបោះជំហានមួយទៀត នឹងដឹងខ្លួនហើយ។",
    ),
    "male_deep": (
        "Deep, warm, steady Cambodian father voice, natural expressive movie dubbing",
        "កូនស្តាប់ប៉ានិយាយណា ថ្ងៃនេះយើងត្រូវតែប្រុងប្រយ័ត្នឱ្យបានខ្ពស់បំផុត ហើយកុំចូលទៅជិតព្រៃនោះឱ្យសោះ។",
    ),
    "male_adult": (
        "Clear natural Cambodian adult male hero voice, expressive conversational pace",
        "បងយល់ហើយ អូនកុំបារម្ភអី ពួកយើងនឹងដោះស្រាយរឿងនេះជាមួយគ្នាឱ្យបានល្អ។",
    ),
    "male_brisk": (
        "Crisp, fast-paced Cambodian male field soldier or radio operator voice",
        "រាយការណ៍បន្ទាន់! ក្រុមទីពីរបានទៅដល់ចំណុចគោលដៅហើយ កំពុងរង់ចាំបញ្ជាបន្ទាប់។",
    ),
    "male_young": (
        "Bright youthful Cambodian teen boy voice, energetic conversational tone",
        "មែនហើយ! ខ្ញុំគិតថារឿងនេះពិតជាគួរឱ្យចាប់អារម្មណ៍ណាស់ តោះពួកយើងទៅមើលឥឡូវនេះ!",
    ),
    "male_elder": (
        "Measured, wise elderly Cambodian grandfather or king voice, calm gravitas",
        "ចៅអើយ កុំប្រញាប់ប្រញាល់ពេក រឿងធំត្រូវការការអត់ធ្មត់ និងប្រាជ្ញាជាធំ។",
    ),
    "male_boy": (
        "Light, innocent young Cambodian boy child voice, clear natural tone",
        "បងប្រុស! មើលទៅខាងនោះមើល តើមានអ្វីកើតឡើងនៅលើមេឃហ្នឹង?",
    ),
    "female_warrior": (
        "Sharp, confident, commanding Cambodian female leader or fighter voice",
        "តាមខ្ញុំមក! កុំឈរស្ទាក់ស្ទើរនៅទីនេះទៀត ត្រូវប្រញាប់ចេញដំណើរឥឡូវនេះ!",
    ),
    "female_warm": (
        "Warm expressive Cambodian mother or lead actress voice, clear conversational pace",
        "ប្រ៊ូ កូនធ្វើលំហាត់រួចហើយឬនៅ? កុំភ្លេចរៀបចំបន្ទប់ និងស្រោចទឹកផ្កាផងណាកូន។",
    ),
    "female_soft": (
        "Gentle, tender, emotional Cambodian female voice, sincere heartfelt tone",
        "ខ្ញុំសុំទោសផង ខ្ញុំមិននឹកស្មានថារឿងគ្រប់យ៉ាងនឹងក្លាយទៅជាបែបនេះសោះ។",
    ),
    "female_young": (
        "Bright expressive Cambodian teenage girl voice, natural lively conversation",
        "ប៉ាហ្អា! កុំបារម្ភពេកអី កូនធំហើយ កូនចេះមើលថែខ្លួនឯងបានតើ។",
    ),
    "female_mature": (
        "Calm mature Cambodian grandmother or queen voice, soft steady storytelling tone",
        "ចៅសម្លាញ់ ចូរចាំពាក្យយាយណា គ្រប់យ៉ាងនៅលើលោកនេះសុទ្ធតែមានហេតុផលរបស់វា។",
    ),
    "female_child": (
        "Sweet, high-pitched young Cambodian little girl voice, playful natural speech",
        "ម៉ាក់ហ្អា! កូនចង់ទៅលេងនៅសួនច្បារជាមួយម៉ាក់ដែរ!",
    ),
}

DELIVERY_STYLES: dict[str, tuple[str, str]] = {
    "normal": ("", ""),
    "urgent": (
        "urgent intense shouting high-energy emergency delivery",
        "ប្រញាប់ឡើង! ប្រយ័ត្ន! ត្រូវតែចេញពីទីនេះឱ្យបានលឿនបំផុតឥឡូវនេះ!",
    ),
    "soft": (
        "soft quiet intimate gentle emotional whisper-like delivery",
        "ស្តាប់ខ្ញុំណា... កុំនិយាយឮពេក ពួកយើងត្រូវតែលាក់ខ្លួននៅទីនេះសិន។",
    ),
}

_MALE_POOL = (
    "male_deep",
    "male_commander",
    "male_gruff",
    "male_adult",
    "male_brisk",
    "male_young",
    "male_elder",
    "male_boy",
)
_FEMALE_POOL = (
    "female_warm",
    "female_young",
    "female_warrior",
    "female_soft",
    "female_mature",
    "female_child",
)


def _estimate_pitch_hz(clip_16k, sr: int = 16000) -> float | None:
    import librosa
    import numpy as np

    if len(clip_16k) < int(sr * 0.25):
        return None
    f0 = librosa.yin(clip_16k, fmin=65.0, fmax=380.0, sr=sr)
    voiced = f0[(f0 > 72.0) & (f0 < 360.0)]
    if voiced.size < 4:
        return None
    return float(np.percentile(voiced, 25))


def diarize_and_classify_cues(
    vocals_wav: Path,
    cues: list,
    device: str = "cuda",
    distance_threshold: float = 0.36,
) -> tuple[list[str], dict[str, str]]:
    """Cluster cues by WavLM speaker embedding and assign each cluster a Khmer archetype."""
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from sklearn.cluster import AgglomerativeClustering
    from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

    if not cues:
        return [], {}

    sv_model_id = "microsoft/wavlm-base-plus-sv"
    print(f"[diarize] Loading {sv_model_id} on {device}...", flush=True)
    extractor = AutoFeatureExtractor.from_pretrained(sv_model_id)
    sv_model = AutoModelForAudioXVector.from_pretrained(sv_model_id).to(device).eval()

    embeddings: list[np.ndarray | None] = []
    pitches: list[float | None] = []

    with sf.SoundFile(vocals_wav) as fh:
        src_sr = fh.samplerate
        total_frames = len(fh)
        for cue in cues:
            pad_ms = 140 if cue.duration_ms < 850 else 0
            s_ms = max(0, cue.start_ms - pad_ms)
            e_ms = cue.end_ms + pad_ms
            start_idx = max(0, int(src_sr * (s_ms / 1000.0)))
            end_idx = min(total_frames, int(src_sr * (e_ms / 1000.0)))
            frames = end_idx - start_idx
            if frames < int(src_sr * 0.25):
                embeddings.append(None)
                pitches.append(None)
                continue

            fh.seek(start_idx)
            clip = fh.read(frames, dtype="float32")
            if clip.ndim > 1:
                clip = clip.mean(axis=1)
            rms = float(np.sqrt(np.mean(clip**2)))
            if rms < 0.008:
                embeddings.append(None)
                pitches.append(None)
                continue

            clip_16k = librosa.resample(clip, orig_sr=src_sr, target_sr=16000) if src_sr != 16000 else clip
            pitches.append(_estimate_pitch_hz(clip_16k, 16000))
            inputs = extractor(clip_16k, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                emb = sv_model(**inputs).embeddings[0].detach().cpu().numpy().astype(np.float32)
            norm = float(np.linalg.norm(emb))
            embeddings.append(emb / max(norm, 1e-8))

    valid_idx = [i for i, e in enumerate(embeddings) if e is not None]
    if not valid_idx:
        return ["SPK_0"] * len(cues), {"SPK_0": "female_warm"}

    if len(valid_idx) == 1:
        labels_valid = [0]
    else:
        mat = np.stack([embeddings[i] for i in valid_idx], axis=0)
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=distance_threshold,
        )
        labels_valid = clustering.fit_predict(mat).tolist()

    cluster_indices: dict[int, list[int]] = {}
    for pos, lbl in zip(valid_idx, labels_valid):
        cluster_indices.setdefault(lbl, []).append(pos)

    min_cluster_size = max(2, int(0.05 * len(valid_idx)))
    major_lbls = [lbl for lbl, idxs in cluster_indices.items() if len(idxs) >= min_cluster_size]
    if not major_lbls:
        major_lbls = [max(cluster_indices, key=lambda k: len(cluster_indices[k]))]

    centroids = {
        lbl: np.mean([embeddings[i] for i in cluster_indices[lbl]], axis=0)
        for lbl in major_lbls
    }
    for lbl, cnt_vec in centroids.items():
        centroids[lbl] = cnt_vec / max(float(np.linalg.norm(cnt_vec)), 1e-8)

    cue_speakers: list[str | None] = [None] * len(cues)
    for pos, lbl in zip(valid_idx, labels_valid):
        if lbl in centroids:
            cue_speakers[pos] = f"SPK_{lbl}"
        else:
            emb = embeddings[pos]
            best_lbl = max(major_lbls, key=lambda m: float(np.dot(emb, centroids[m])))
            cue_speakers[pos] = f"SPK_{best_lbl}"

    last_spk = cue_speakers[valid_idx[0]]
    for i in range(len(cue_speakers)):
        if cue_speakers[i] is None:
            cue_speakers[i] = last_spk
        else:
            last_spk = cue_speakers[i]

    final_speakers = [s or "SPK_0" for s in cue_speakers]

    cluster_pitches: dict[str, list[float]] = {}
    cluster_counts: dict[str, int] = {}
    for spk, p in zip(final_speakers, pitches):
        cluster_counts[spk] = cluster_counts.get(spk, 0) + 1
        if p is not None:
            cluster_pitches.setdefault(spk, []).append(p)

    sorted_clusters = sorted(cluster_counts.items(), key=lambda kv: -kv[1])
    spk_f0 = {
        spk: (float(np.median(cluster_pitches[spk])) if cluster_pitches.get(spk) else 185.0)
        for spk, _ in sorted_clusters
    }

    male_clusters = sorted(
        [s for s, f0 in spk_f0.items() if f0 < 172.0],
        key=lambda s: spk_f0[s],
    )
    female_clusters = sorted(
        [s for s, f0 in spk_f0.items() if f0 >= 172.0],
        key=lambda s: -cluster_counts[s],
    )

    speaker_to_archetype: dict[str, str] = {}
    for rank, spk in enumerate(male_clusters):
        speaker_to_archetype[spk] = _MALE_POOL[min(rank, len(_MALE_POOL) - 1)]

    if len(female_clusters) == 1:
        s0 = female_clusters[0]
        speaker_to_archetype[s0] = "female_young" if spk_f0[s0] >= 225.0 else "female_warm"
    elif len(female_clusters) >= 2:
        by_pitch_desc = sorted(female_clusters, key=lambda s: -spk_f0[s])
        speaker_to_archetype[by_pitch_desc[0]] = "female_young"
        for rank, spk in enumerate(by_pitch_desc[1:]):
            speaker_to_archetype[spk] = _FEMALE_POOL[min(rank, len(_FEMALE_POOL) - 1)]

    summary = ", ".join(
        f"{spk}({speaker_to_archetype[spk]}, F0={spk_f0[spk]:.0f}Hz, n={cluster_counts[spk]})"
        for spk, _ in sorted_clusters
    )
    print(f"[diarize] Found {len(sorted_clusters)} speaker(s): {summary}", flush=True)
    return final_speakers, speaker_to_archetype


def build_khmer_cast_bank(
    model: Any,
    sr: int,
    cast_requests: set[str] | set[tuple[str, str]],
    cast_dir: Path,
    trim_fn: Any,
) -> dict[tuple[str, str], tuple[str, str]]:
    """Synthesize clean native Khmer prompt_wav + prompt_text per (archetype, delivery)."""
    import numpy as np
    import soundfile as sf

    cast_dir.mkdir(parents=True, exist_ok=True)
    bank: dict[tuple[str, str], tuple[str, str]] = {}

    normalized_pairs: set[tuple[str, str]] = set()
    for item in cast_requests:
        if isinstance(item, tuple):
            arch, deliv = item
        else:
            arch, deliv = item, "normal"
        if arch not in CAST_SPECS:
            arch = "female_warm"
        if deliv not in DELIVERY_STYLES:
            deliv = "normal"
        normalized_pairs.add((arch, deliv))

    # Ensure base normal prototype exists first so urgent/soft variants can preserve the exact voice timbre
    needed_normals = {arch for arch, _ in normalized_pairs}
    for arch in sorted(needed_normals):
        style_desc, base_text = CAST_SPECS[arch]
        norm_wav = cast_dir / f"cast_{arch}__normal.wav"
        if not norm_wav.exists():
            print(f"[cast] Generating Khmer cast voice '{arch}' (normal)...", flush=True)
            wav = np.asarray(
                model.generate(
                    text=f"({style_desc}) {base_text}",
                    cfg_value=2.0,
                    inference_timesteps=10,
                ),
                dtype=np.float32,
            ).squeeze()
            wav = trim_fn(wav, sr)
            sf.write(norm_wav, wav, sr)
        if (arch, "normal") in normalized_pairs:
            bank[(arch, "normal")] = (str(norm_wav), base_text)

    for arch, deliv in sorted(normalized_pairs):
        if deliv == "normal":
            continue
        style_desc, _ = CAST_SPECS[arch]
        deliv_desc, deliv_text = DELIVERY_STYLES[deliv]
        var_wav = cast_dir / f"cast_{arch}__{deliv}.wav"
        norm_wav = cast_dir / f"cast_{arch}__normal.wav"
        if not var_wav.exists():
            print(f"[cast] Generating '{arch}' ({deliv}) delivery...", flush=True)
            wav = np.asarray(
                model.generate(
                    text=f"({style_desc}, {deliv_desc}) {deliv_text}",
                    reference_wav_path=str(norm_wav),
                    cfg_value=2.2,
                    inference_timesteps=10,
                ),
                dtype=np.float32,
            ).squeeze()
            wav = trim_fn(wav, sr)
            sf.write(var_wav, wav, sr)
        bank[(arch, deliv)] = (str(var_wav), deliv_text)

    return bank


def main() -> None:
    """Standalone CLI entrypoint so diarization memory is fully freed before VoxCPM2 loads."""
    work_dir = Path(__file__).resolve().parent
    src_dir = work_dir / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from srt_utils import SubtitleCue

    parser = argparse.ArgumentParser(description="Run speaker diarization in isolated process")
    parser.add_argument("--vocals", required=True)
    parser.add_argument("--cues-json", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    raw_cues = json.loads(Path(args.cues_json).read_text(encoding="utf-8"))
    cues = [SubtitleCue(**item) for item in raw_cues]
    speakers, spk_to_arch = diarize_and_classify_cues(
        Path(args.vocals), cues, device=args.device
    )
    Path(args.out_json).write_text(
        json.dumps({"speakers": speakers, "speaker_to_archetype": spk_to_arch}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
