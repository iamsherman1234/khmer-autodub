"""VPS orchestrator for Voicebox-style KHDiamond Khmer voice extraction and VoxCPM2 cloning."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from colab_pool import ColabPool, safe_stop_colab_session
from env_utils import read_env_value
from media_utils import probe_media_duration_ms
from stremio_addon_client import StremioAddonClient, normalize_addon_base
from vps_run_colab import (
    DEFAULT_COLAB_BIN,
    DEFAULT_ENV_PATH,
    download_file_chunked,
    run_colab,
    run_colab_stream,
    upload_file_chunked,
    upload_pixeldrain,
)

DEFAULT_KHDIAMOND_MANIFEST = "https://khdiamond-ui.sudolocal.qzz.io/u/36090473/manifest.json"
DEFAULT_CANDIDATES_DIR = ROOT_DIR / "colab" / "voice_bank" / "candidates"


def _fetch_json(url: str, timeout: float = 12.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "KhmerAutoDub/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data if isinstance(data, dict) else {}


def discover_khdiamond_streams(
    manifest_url: str = DEFAULT_KHDIAMOND_MANIFEST,
    max_items: int = 2,
    catalog_id: str = "khd_unlocked",
) -> list[dict[str, str]]:
    """Fetch playable Khmer-dubbed movie streams from the KHDiamond Stremio addon."""
    base = normalize_addon_base(manifest_url)
    cat = _fetch_json(f"{base}/catalog/movie/{urllib.parse.quote(catalog_id, safe='')}.json")
    metas = list(cat.get("metas") or [])
    picked: list[dict[str, str]] = []
    for meta in metas:
        if len(picked) >= max_items:
            break
        mid = str(meta.get("id") or "").strip()
        mtype = str(meta.get("type") or "movie").strip()
        if not mid:
            continue
        try:
            sdata = _fetch_json(f"{base}/stream/{mtype}/{urllib.parse.quote(mid, safe=':')}.json")
        except Exception:
            continue
        streams = [
            s
            for s in (sdata.get("streams") or [])
            if str(s.get("url") or "").startswith(("http://", "https://"))
            and "n=trailer" not in str(s.get("url") or "").lower()
        ]
        if not streams:
            continue
        genres = " ".join(str(g) for g in (meta.get("genres") or [])).lower()
        kind = "animation" if "animation" in genres else "human"
        picked.append(
            {
                "id": mid,
                "title": str(meta.get("name") or mid),
                "kind": kind,
                "url": str(streams[0]["url"]),
            }
        )
    return picked


def resolve_khdiamond_item_stream(manifest_url: str, item_id: str, kind: str) -> dict[str, str]:
    """Resolve a full-length (non-trailer) KHDiamond stream URL for an explicit catalog item ID."""
    clean_id = item_id.strip()
    base = normalize_addon_base(manifest_url)
    sdata = _fetch_json(f"{base}/stream/movie/{urllib.parse.quote(clean_id, safe=':')}.json")
    streams = [
        s
        for s in (sdata.get("streams") or [])
        if str(s.get("url") or "").startswith(("http://", "https://"))
        and "n=trailer" not in str(s.get("url") or "").lower()
    ]
    if not streams:
        raise RuntimeError(f"No playable full stream found for KHDiamond item '{clean_id}'")
    return {"id": clean_id, "title": clean_id, "kind": kind, "url": str(streams[0]["url"])}


def _run_audio_slice_ffmpeg(url: str, out_m4a: Path, offset_sec: int, duration_sec: int) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        str(max(0, offset_sec)),
        "-t",
        str(max(30, duration_sec)),
        "-i",
        url,
        "-vn",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        str(out_m4a),
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode != 0 or not out_m4a.is_file() or out_m4a.stat().st_size == 0:
        raise RuntimeError(f"Failed slicing KHDiamond audio ({url}): {res.stdout[-400:]}")


def slice_remote_audio(url: str, out_m4a: Path, offset_sec: int = 300, duration_sec: int = 300) -> Path:
    """Download a verified mid-movie audio slice via ffmpeg without fetching the full video."""
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    _run_audio_slice_ffmpeg(url, out_m4a, offset_sec=offset_sec, duration_sec=duration_sec)
    dur_ms = probe_media_duration_ms(out_m4a)
    if dur_ms < 15_000 and offset_sec > 60:
        fallback_offset = max(60, offset_sec // 2)
        _run_audio_slice_ffmpeg(url, out_m4a, offset_sec=fallback_offset, duration_sec=duration_sec)
        dur_ms = probe_media_duration_ms(out_m4a)
    if dur_ms < 10_000:
        raise RuntimeError(f"KHDiamond slice too short/empty ({dur_ms} ms) for {url}")
    return out_m4a


def merge_candidate_manifest(
    manifest_path: Path,
    new_entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Merge new voice candidates into candidates/manifest.json while preserving existing entries."""
    existing: list[dict[str, Any]] = []
    if manifest_path.is_file():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing = list(raw.get("voices") or [])
        except ValueError:
            existing = []

    by_key = {(str(e.get("archetype") or ""), str(e.get("local_file") or e.get("file") or "")): dict(e) for e in existing}
    for entry in new_entries:
        key = (str(entry.get("archetype") or ""), str(entry.get("local_file") or ""))
        by_key[key] = dict(entry)

    payload = {"voices": list(by_key.values())}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def run_khdiamond_clone(
    sources: list[dict[str, str]],
    candidates_dir: Path = DEFAULT_CANDIDATES_DIR,
    colab_bin: str = DEFAULT_COLAB_BIN,
    gpu: str = "T4",
    session: str = "autodub_khd_clone",
    offset_sec: int = 300,
    duration_sec: int = 300,
    upload_pd: bool = True,
    candidate_prefix: str = "khdv2",
    pool_offset: int = 0,
    direct_reference: bool = False,
) -> list[dict[str, Any]]:
    """Slice KHDiamond audio, run Voicebox-style extraction + VoxCPM2 cloning on Colab, and publish candidates."""
    if not sources:
        raise ValueError("No KHDiamond streams provided")

    candidates_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="khd_clone_"))
    try:
        slice_dir = tmp_dir / "slices"
        slice_files: list[Path] = []
        counts = {"animation": 0, "human": 0}
        for src in sources:
            kind = "animation" if src.get("kind") == "animation" else "human"
            pfx = "anim" if kind == "animation" else "human"
            idx = counts[kind] + 1
            dest = slice_dir / f"{pfx}{idx}.m4a"
            label = src.get("title", src["url"][:48])
            print(f"[khd] Slicing {duration_sec}s @ {offset_sec}s from '{label}' -> {dest.name}...", flush=True)
            try:
                slice_remote_audio(src["url"], dest, offset_sec=offset_sec, duration_sec=duration_sec)
            except Exception as exc:
                dest.unlink(missing_ok=True)
                print(f"[khd] Skipping '{label}' ({dest.name}): {exc}", flush=True)
                continue
            counts[kind] = idx
            slice_files.append(dest)
        if not slice_files:
            raise RuntimeError("No valid KHDiamond audio slices obtained from provided sources")

        pool = ColabPool()
        colab_proxy = read_env_value("COLAB_PROXY", DEFAULT_ENV_PATH) or os.environ.get("COLAB_PROXY", "")
        prof = pool.allocate_session(
            colab_bin=colab_bin,
            session=session,
            gpu=gpu,
            fallback_proxy=colab_proxy,
            start_offset=pool_offset,
        )
        colab_env = prof.build_env(fallback_proxy=colab_proxy)
        remote_dir = "/content/autodub"

        try:
            run_colab(
                colab_bin,
                ["exec", "-s", session],
                stdin_text="import os\nos.makedirs('/content/autodub/khd_slices', exist_ok=True)\n",
                env=colab_env,
            )
            existing_counts: dict[str, int] = {}
            manifest_path = candidates_dir / "manifest.json"
            if manifest_path.is_file():
                try:
                    existing_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                    existing_counts = dict(
                        Counter(
                            str(v.get("archetype") or "")
                            for v in (existing_raw.get("voices") or [])
                            if v.get("archetype")
                        )
                    )
                except ValueError:
                    existing_counts = {}
            counts_json = tmp_dir / "existing_counts.json"
            counts_json.write_text(json.dumps(existing_counts, ensure_ascii=False), encoding="utf-8")

            uploads: list[tuple[Path, str]] = [
                (ROOT_DIR / "colab" / "diarizer.py", f"{remote_dir}/diarizer.py"),
                (ROOT_DIR / "colab" / "extract_clean_khdiamond.py", f"{remote_dir}/extract_clean_khdiamond.py"),
                (counts_json, f"{remote_dir}/khd_slices/existing_counts.json"),
            ]
            for sf_p in slice_files:
                uploads.append((sf_p, f"{remote_dir}/khd_slices/{sf_p.name}"))
            for lp, rp in uploads:
                upload_file_chunked(colab_bin, session, lp, rp, tmp_dir, env=colab_env)

            hf_token = (os.environ.get("HF_TOKEN") or read_env_value("HF_TOKEN", DEFAULT_ENV_PATH) or "").strip()
            hf_lines = (
                f"env['HF_TOKEN'] = {hf_token!r}\nenv['HUGGINGFACE_HUB_TOKEN'] = {hf_token!r}\n"
                if hf_token
                else ""
            )
            second_stage = "direct" if direct_reference else "clone"
            for stage in ("extract", second_stage):
                print(f"[khd] Running Colab --stage {stage} on '{prof.name}'...", flush=True)
                runner = (
                    "import os, subprocess, sys\n"
                    "env = os.environ.copy()\n"
                    + hf_lines
                    + f"cmd = [sys.executable, '{remote_dir}/extract_clean_khdiamond.py', '--stage', '{stage}']\n"
                    "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)\n"
                    "assert proc.stdout is not None\n"
                    "for line in proc.stdout:\n"
                    "    print(line, end='', flush=True)\n"
                    "rc = proc.wait()\n"
                    "if rc != 0:\n"
                    "    raise SystemExit(rc)\n"
                )
                run_colab_stream(colab_bin, ["exec", "-s", session, "--timeout", "1800"], stdin_text=runner, env=colab_env)

            dl_json = tmp_dir / "cloned.json"
            download_file_chunked(colab_bin, session, f"{remote_dir}/khd_cloned/cloned.json", dl_json, tmp_dir, env=colab_env)
            cloned_meta = json.loads(dl_json.read_text(encoding="utf-8"))

            pd_key = (os.environ.get("PIXELDRAIN_API_KEY") or read_env_value("PIXELDRAIN_API_KEY", DEFAULT_ENV_PATH) or "").strip()
            added: list[dict[str, Any]] = []
            for kind in ("animation", "human"):
                for idx, item in enumerate(cloned_meta.get(kind, []), start=1):
                    clone_name = str(item.get("clone_file") or "")
                    if not clone_name:
                        continue
                    arch = str(item.get("guessed_archetype") or "male_adult")
                    tag = f"{candidate_prefix}_{kind}{idx}"
                    local_name = f"{arch}__{tag}.wav"
                    local_wav = candidates_dir / local_name
                    download_file_chunked(
                        colab_bin,
                        session,
                        f"{remote_dir}/khd_cloned/{clone_name}",
                        local_wav,
                        tmp_dir,
                        env=colab_env,
                    )
                    entry: dict[str, Any] = {
                        "archetype": arch,
                        "candidate": tag,
                        "local_file": local_name,
                        "f0_hz": item.get("cloned_f0_hz"),
                        "band_dist": item.get("band_dist", 0.0),
                        "source_kind": kind,
                        "source_snr_db": item.get("mean_snr_db", item.get("best_snr_db")),
                        "clips_used": item.get("clips_used", 1),
                    }
                    if item.get("spoken_text"):
                        entry["spoken_text"] = str(item["spoken_text"])
                    if upload_pd and pd_key:
                        try:
                            pd = upload_pixeldrain(local_wav, pd_key)
                            entry["pixeldrain_url"] = pd["url"]
                            entry["pixeldrain_cdn"] = pd["cdn"]
                        except Exception as exc:
                            print(f"[khd] Pixeldrain skipped for {local_name}: {exc}", flush=True)
                    added.append(entry)

            merge_candidate_manifest(candidates_dir / "manifest.json", added)
            print(f"[khd] Published {len(added)} KHDiamond candidate(s) -> {candidates_dir}", flush=True)
            return added
        finally:
            safe_stop_colab_session(colab_bin, session, colab_env)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clone clean Khmer voices from KHDiamond streams into Voice Bank")
    parser.add_argument("--manifest", default=DEFAULT_KHDIAMOND_MANIFEST, help="KHDiamond Stremio manifest URL")
    parser.add_argument("--human-url", action="append", default=[], help="Explicit human movie stream URL")
    parser.add_argument("--anim-url", action="append", default=[], help="Explicit animation movie stream URL")
    parser.add_argument("--human-id", action="append", default=[], help="KHDiamond movie ID to resolve as human")
    parser.add_argument("--anim-id", action="append", default=[], help="KHDiamond movie ID to resolve as animation")
    parser.add_argument("--max-auto", type=int, default=2, help="Unlocked KHDiamond movies to auto-pick when no explicit URLs are given")
    parser.add_argument("--session", default="autodub_khd_clone", help="Colab CLI session name")
    parser.add_argument("--offset-sec", type=int, default=300, help="Start offset into each movie (seconds)")
    parser.add_argument("--duration-sec", type=int, default=300, help="Slice length per movie (seconds)")
    parser.add_argument("--no-pixeldrain", action="store_true", help="Skip Pixeldrain upload for candidates")
    parser.add_argument("--prefix", default="khdv2", help="Candidate tag prefix")
    parser.add_argument("--pool-offset", type=int, default=0, help="ColabPool starting account offset to avoid colliding with active dub jobs")
    parser.add_argument("--direct-reference", action="store_true", help="Keep real 1st-gen Demucs-separated KHDiamond WAVs instead of synthetic VoxCPM2 re-cloning")
    args = parser.parse_args()

    sources: list[dict[str, str]] = []
    for u in args.human_url:
        sources.append({"title": "KHDiamond Human", "kind": "human", "url": u})
    for u in args.anim_url:
        sources.append({"title": "KHDiamond Animation", "kind": "animation", "url": u})
    for item_id in args.human_id:
        sources.append(resolve_khdiamond_item_stream(args.manifest, item_id, "human"))
    for item_id in args.anim_id:
        sources.append(resolve_khdiamond_item_stream(args.manifest, item_id, "animation"))
    if not sources:
        sources = discover_khdiamond_streams(args.manifest, max_items=args.max_auto)

    results = run_khdiamond_clone(
        sources,
        session=args.session,
        offset_sec=args.offset_sec,
        duration_sec=args.duration_sec,
        upload_pd=not args.no_pixeldrain,
        candidate_prefix=args.prefix,
        pool_offset=args.pool_offset,
        direct_reference=args.direct_reference,
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
