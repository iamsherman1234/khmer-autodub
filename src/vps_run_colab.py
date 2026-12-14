"""VPS orchestrator: runs Khmer AutoDub jobs on a free Colab T4 via google-colab-cli."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from dataclasses import asdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from autosub_client import AutosubClient
from colab_pool import ColabPool, ColabProfile
from env_utils import read_env_value
from llm_cast_tagger import tag_cues_with_llm
from media_utils import (
    PIXELDRAIN_SAFE_MAX_BYTES,
    cleanup_stale_files,
    download_with_resume,
    extract_audio_flac,
    mux_dubbed_media,
)
from srt_utils import load_subtitles

DEFAULT_COLAB_BIN = "/home/ubuntu/sandbox/colab-cli-test/bin/colab"
DEFAULT_ENV_PATH = ROOT_DIR / ".env"
DEFAULT_PIXELDRAIN_ENV = Path("/home/ubuntu/apps/bridges/pixeldrain-worker/scripts/.env")
DEFAULT_CACHE_DIR = ROOT_DIR / "build" / "cache"
COLAB_TRANSFER_CHUNK_BYTES = 24 * 1024 * 1024


def run_colab(
    colab_bin: str,
    args: list[str],
    stdin_text: str | None = None,
    env: dict[str, str] | None = None,
) -> None:
    cmd = [colab_bin, *args]
    res = subprocess.run(cmd, input=stdin_text, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Colab command failed ({res.returncode}): {' '.join(cmd)}")


def upload_file_chunked(
    colab_bin: str,
    session: str,
    local_p: Path,
    remote_p: str,
    tmp_dir: Path,
    env: dict[str, str] | None = None,
    chunk_bytes: int = COLAB_TRANSFER_CHUNK_BYTES,
) -> None:
    """Upload file to Colab, splitting >24MB files so Jupyter proxy never drops large payloads."""
    size = local_p.stat().st_size
    if size <= chunk_bytes:
        run_colab(colab_bin, ["upload", "-s", session, str(local_p), remote_p], env=env)
        return

    chunk_dir_local = tmp_dir / f"_up_{local_p.stem}"
    chunk_dir_local.mkdir(parents=True, exist_ok=True)
    remote_chunk_dir = f"/content/autodub/_up_{local_p.stem}"
    run_colab(
        colab_bin,
        ["exec", "-s", session],
        stdin_text=f"import os, shutil\nshutil.rmtree({remote_chunk_dir!r}, ignore_errors=True)\nos.makedirs({remote_chunk_dir!r}, exist_ok=True)\n",
        env=env,
    )
    parts: list[str] = []
    with local_p.open("rb") as src:
        idx = 0
        while True:
            buf = src.read(chunk_bytes)
            if not buf:
                break
            name = f"part_{idx:04d}"
            part_local = chunk_dir_local / name
            part_local.write_bytes(buf)
            parts.append(name)
            run_colab(
                colab_bin,
                ["upload", "-s", session, str(part_local), f"{remote_chunk_dir}/{name}"],
                env=env,
            )
            part_local.unlink(missing_ok=True)
            idx += 1
    print(f"[colab] Assembling {len(parts)} chunks -> {remote_p}...", flush=True)
    assemble_py = (
        "import os, shutil\n"
        f"with open({remote_p!r}, 'wb') as out:\n"
        f"    for name in {parts!r}:\n"
        f"        with open(os.path.join({remote_chunk_dir!r}, name), 'rb') as f:\n"
        "            shutil.copyfileobj(f, out)\n"
        f"shutil.rmtree({remote_chunk_dir!r}, ignore_errors=True)\n"
    )
    run_colab(colab_bin, ["exec", "-s", session], stdin_text=assemble_py, env=env)


def download_file_chunked(
    colab_bin: str,
    session: str,
    remote_p: str,
    local_p: Path,
    tmp_dir: Path,
    env: dict[str, str] | None = None,
    chunk_bytes: int = COLAB_TRANSFER_CHUNK_BYTES,
) -> None:
    """Download file from Colab cleanly, splitting >24MB outputs on remote side first."""
    probe_py = f"import os\nprint(os.path.getsize({remote_p!r}))\n"
    res = subprocess.run(
        [colab_bin, "exec", "-s", session],
        input=probe_py,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Colab remote size check failed for {remote_p}: {res.stdout}")
    size_lines = [l.strip() for l in (res.stdout or "").splitlines() if l.strip().isdigit()]
    remote_size = int(size_lines[-1]) if size_lines else 0
    if remote_size <= chunk_bytes:
        run_colab(colab_bin, ["download", "-s", session, remote_p, str(local_p)], env=env)
        return

    n_parts = (remote_size + chunk_bytes - 1) // chunk_bytes
    remote_chunk_dir = f"/content/autodub/_dl_{local_p.stem}"
    split_py = (
        "import os, shutil\n"
        f"shutil.rmtree({remote_chunk_dir!r}, ignore_errors=True)\n"
        f"os.makedirs({remote_chunk_dir!r}, exist_ok=True)\n"
        f"with open({remote_p!r}, 'rb') as src:\n"
        f"    for idx in range({n_parts}):\n"
        f"        buf = src.read({chunk_bytes})\n"
        f"        with open(os.path.join({remote_chunk_dir!r}, f'part_{{idx:04d}}'), 'wb') as out:\n"
        "            out.write(buf)\n"
    )
    run_colab(colab_bin, ["exec", "-s", session], stdin_text=split_py, env=env)
    chunk_dir_local = tmp_dir / f"_dl_{local_p.stem}"
    chunk_dir_local.mkdir(parents=True, exist_ok=True)
    with local_p.open("wb") as out:
        for idx in range(n_parts):
            name = f"part_{idx:04d}"
            part_local = chunk_dir_local / name
            run_colab(
                colab_bin,
                ["download", "-s", session, f"{remote_chunk_dir}/{name}", str(part_local)],
                env=env,
            )
            out.write(part_local.read_bytes())
            part_local.unlink(missing_ok=True)
    run_colab(
        colab_bin,
        ["exec", "-s", session],
        stdin_text=f"import shutil\nshutil.rmtree({remote_chunk_dir!r}, ignore_errors=True)\n",
        env=env,
    )


def upload_pixeldrain(file_path: Path, api_key: str) -> dict[str, str]:
    out = subprocess.check_output(
        [
            "curl",
            "-sS",
            "-u",
            f":{api_key}",
            "-F",
            f"file=@{file_path}",
            "https://pixeldrain.com/api/file",
        ],
        text=True,
    )
    data = json.loads(out)
    if not data.get("success") or "id" not in data:
        raise RuntimeError(f"Pixeldrain upload failed: {out}")
    fid = data["id"]
    return {
        "id": fid,
        "url": f"https://pixeldrain.com/u/{fid}",
        "cdn": f"https://cdn.pixeldrain.eu.cc/{fid}",
    }


def list_autosub_tracks(query: str) -> None:
    rows = AutosubClient().list_cache(query)
    if not rows:
        print("No cached Khmer subtitles found.")
        return
    for row in rows[:25]:
        print(
            f"{row.get('cache_key')} | {row.get('media_id')} | "
            f"{row.get('media_title')} | cues={row.get('cue_count')} | style={row.get('style')}"
        )


def resolve_subtitle_file(args: argparse.Namespace, tmp_dir: Path) -> Path:
    if args.srt:
        return Path(args.srt).resolve()
    if args.autosub_key or args.autosub_query is not None:
        dest = tmp_dir / "autosub_export.srt"
        matched, saved = AutosubClient().resolve_and_save(
            dest_path=dest,
            cache_key=args.autosub_key,
            query=args.autosub_query,
        )
        if matched:
            print(
                f"Fetched Khmer SRT from khmer-autosub-addon: "
                f"{matched.get('media_title')} ({matched.get('cache_key')}, {matched.get('cue_count')} cues)"
            )
        else:
            print(f"Fetched Khmer SRT from khmer-autosub-addon key={args.autosub_key}")
        return saved
    raise ValueError("Provide either --srt, --autosub-key, or --autosub-query")


def load_or_build_cast_plan(
    srt_local: Path,
    title_hint: str,
    max_seconds: float | None,
    cache_dir: Path,
    out_path: Path,
    autosub_key: str | None = None,
) -> Path:
    """Reuse local or khmer-autosub-addon cast plan for the same SRT, or tag and share it."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        srt_local.read_bytes() + f"|llm-cast|{max_seconds}".encode("utf-8")
    ).hexdigest()[:16]
    cache_file = cache_dir / f"cast_{digest}.json"

    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("cues") and cached.get("speaker_to_archetype"):
                spk_map = cached["speaker_to_archetype"]
                print(
                    f"[llm-cast] Loaded cached cast plan ({len(spk_map)} speakers, {len(cached['cues'])} cues)",
                    flush=True,
                )
                print(f"[llm-cast] Cast map ({len(cached['cues'])} merged cues): {spk_map}", flush=True)
                out_path.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
                return out_path
        except ValueError:
            pass

    if autosub_key and max_seconds is None:
        shared = AutosubClient().get_cast_plan(autosub_key)
        if shared:
            spk_map = shared["speaker_to_archetype"]
            print(
                f"[llm-cast] Loaded shared cast plan from khmer-autosub-addon ({len(spk_map)} speakers, {len(shared['cues'])} cues)",
                flush=True,
            )
            print(f"[llm-cast] Cast map ({len(shared['cues'])} merged cues): {spk_map}", flush=True)
            serialized = json.dumps(shared, ensure_ascii=False)
            cache_file.write_text(serialized, encoding="utf-8")
            out_path.write_text(serialized, encoding="utf-8")
            return out_path

    raw_cues = load_subtitles(srt_local)
    if max_seconds is not None:
        cutoff_ms = int(max_seconds * 1000)
        raw_cues = [c for c in raw_cues if c.start_ms < cutoff_ms]
    print(f"[llm-cast] Tagging {len(raw_cues)} cues with LLM...", flush=True)
    ckpt_file = cache_dir / f"ckpt_{digest}.json"
    tagged_cues, tagged_spks, spk_map, tagged_delivs = tag_cues_with_llm(
        raw_cues,
        title_hint=title_hint,
        checkpoint_path=ckpt_file,
    )
    print(f"[llm-cast] Cast map ({len(tagged_cues)} merged cues): {spk_map}", flush=True)
    plan_obj = {
        "cues": [asdict(c) for c in tagged_cues],
        "speakers": tagged_spks,
        "speaker_to_archetype": spk_map,
        "deliveries": tagged_delivs,
    }
    payload = json.dumps(plan_obj, ensure_ascii=False)
    cache_file.write_text(payload, encoding="utf-8")
    out_path.write_text(payload, encoding="utf-8")
    if autosub_key and max_seconds is None:
        AutosubClient().save_cast_plan(autosub_key, plan_obj)
    return out_path


def _cached_source_path(video_url: str, cache_dir: Path) -> Path:
    """Derive a stable cache path ignoring signed URL query params so retries can resume."""
    parsed = urllib.parse.urlparse(video_url)
    url_hash = hashlib.sha256(f"{parsed.netloc}{parsed.path}".encode("utf-8")).hexdigest()[:16]
    suffix = Path(parsed.path).suffix.lower()
    if suffix in {".m3u8", ".mpd"} or "manifest.m3u8" in video_url.lower():
        suffix = ".mp4"
    elif suffix not in {".mp4", ".mkv", ".mov", ".webm", ".avi", ".ts"}:
        suffix = ".media"
    return cache_dir / f"src_{url_hash}{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Khmer AutoDub job on Colab T4 from VPS")
    parser.add_argument("--list-autosub", nargs="?", const="", default=None, help="List cached Khmer tracks from khmer-autosub-addon")
    parser.add_argument("--list-colab-pool", action="store_true", help="List configured Colab pool accounts and auth status")
    parser.add_argument("--add-colab-account", default=None, help="Authorize an additional Google account profile (e.g. acc2)")
    parser.add_argument("--colab-proxy", default=None, help="Optional HTTPS proxy URL for Colab CLI traffic")
    parser.add_argument("--video", help="Local video file path or remote video URL")
    parser.add_argument("--srt", help="Local Khmer SRT/VTT path")
    parser.add_argument("--autosub-key", help="Export Khmer SRT directly from khmer-autosub-addon cache_key")
    parser.add_argument("--autosub-query", help="Export top matching Khmer SRT from khmer-autosub-addon by title/IMDb")
    parser.add_argument("--output", help="Local output file path (.mp4/.mkv/.mka)")
    parser.add_argument("--session", default="autodub", help="Colab session name")
    parser.add_argument("--gpu", default="T4", help="Colab GPU type (default: T4)")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--max-seconds", type=float, default=None, help="Only dub cues within first N seconds")
    parser.add_argument("--bed-volume", type=float, default=None, help="Override M&E background volume (default: 1.30 with --separate)")
    parser.add_argument("--audio-lang", default="eng", help="Preferred source audio language tag (default: eng)")
    parser.add_argument("--separate", action="store_true", help="Enable Demucs vocal/M&E separation")
    parser.add_argument("--auto-clone", action="store_true", help="Auto-clone original speakers per cue from vocals")
    parser.add_argument("--cast-diarize", action="store_true", help="Diarize speakers and lock native Khmer cast voices")
    parser.add_argument("--llm-cast", action="store_true", help="Tag character roles via LLM before synthesis")
    parser.add_argument("--colab-full-video", action="store_true", help="Transfer/download full video inside Colab instead of VPS audio extraction")
    parser.add_argument("--mount-drive", action="store_true", help="Mount Google Drive in Colab for HF/Demucs caching")
    parser.add_argument("--optimize", action="store_true", help="Enable torch.compile optimization in VoxCPM2")
    parser.add_argument("--resume", action="store_true", help="Reuse cached cue WAVs in remote work-dir")
    parser.add_argument("--upload-pixeldrain", action="store_true")
    parser.add_argument("--keep-output", action="store_true", help="Keep local dubbed file in build/jobs after Pixeldrain upload")
    parser.add_argument("--colab-bin", default=os.environ.get("COLAB_BIN", DEFAULT_COLAB_BIN))
    args = parser.parse_args()
    colab_proxy = (
        args.colab_proxy
        or os.environ.get("COLAB_HTTPS_PROXY")
        or read_env_value("COLAB_HTTPS_PROXY", DEFAULT_ENV_PATH)
    )
    pool = ColabPool()

    if args.list_colab_pool:
        for prof in pool.list_profiles():
            print(
                f"{prof.name:16s} | auth={prof.is_authenticated()} | "
                f"proxy={prof.proxy_url or colab_proxy or '-'}"
            )
        return

    if args.add_colab_account:
        prof = pool.register_account(args.add_colab_account, args.colab_bin, proxy_url=colab_proxy)
        print(f"Profile '{prof.name}' authenticated={prof.is_authenticated()} ({prof.keyring_path()})")
        return

    if args.list_autosub is not None:
        list_autosub_tracks(args.list_autosub)
        return

    if not args.video or not args.output:
        parser.error("--video and --output are required unless using --list-autosub")

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        srt_local = resolve_subtitle_file(args, tmp_dir)
        cast_plan_local: Path | None = None
        if args.llm_cast:
            cast_plan_local = load_or_build_cast_plan(
                srt_local=srt_local,
                title_hint=args.autosub_query or Path(args.video).stem,
                max_seconds=args.max_seconds,
                cache_dir=DEFAULT_CACHE_DIR,
                out_path=tmp_dir / "cast_plan.json",
                autosub_key=args.autosub_key,
            )

        out_local = Path(args.output).resolve()
        out_local.parent.mkdir(parents=True, exist_ok=True)
        cleanup_stale_files(DEFAULT_CACHE_DIR, out_local.parent)
        use_vps_audio_flow = (
            not args.colab_full_video
            and bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
        )

        local_source_vid: Path | None = None
        downloaded_source_temp = False
        remote_dir = "/content/autodub"
        remote_srt = f"{remote_dir}/input{srt_local.suffix}"
        uploads: list[tuple[Path, str]] = [
            (SRC_DIR / "media_utils.py", f"{remote_dir}/src/media_utils.py"),
            (SRC_DIR / "srt_utils.py", f"{remote_dir}/src/srt_utils.py"),
            (SRC_DIR / "khmer_text.py", f"{remote_dir}/src/khmer_text.py"),
            (ROOT_DIR / "colab" / "diarizer.py", f"{remote_dir}/diarizer.py"),
            (ROOT_DIR / "colab" / "dub_worker.py", f"{remote_dir}/dub_worker.py"),
            (srt_local, remote_srt),
        ]
        if cast_plan_local is not None:
            uploads.append((cast_plan_local, f"{remote_dir}/cast_plan.json"))

        if use_vps_audio_flow:
            if Path(args.video).exists():
                local_source_vid = Path(args.video).resolve()
            else:
                local_source_vid = _cached_source_path(args.video, DEFAULT_CACHE_DIR)
                print(
                    f"[video] Downloading source video on VPS (resumable) -> {local_source_vid.name}",
                    flush=True,
                )
                download_with_resume(args.video, local_source_vid)
                downloaded_source_temp = True

            local_audio_m4a = tmp_dir / "input_audio.m4a"
            audio_map = extract_audio_flac(
                local_source_vid,
                local_audio_m4a,
                audio_lang=args.audio_lang,
                max_seconds=args.max_seconds,
            )
            audio_mb = local_audio_m4a.stat().st_size / (1024 * 1024)
            print(
                f"[audio] Extracted {audio_map} -> {local_audio_m4a.name} ({audio_mb:.1f} MB)",
                flush=True,
            )
            remote_video = f"{remote_dir}/input_audio.m4a"
            remote_out = f"{remote_dir}/output_dub.mka"
            colab_download_target = tmp_dir / "output_dub.mka"
            uploads.append((local_audio_m4a, remote_video))
        else:
            is_local_video = Path(args.video).exists()
            remote_video = (
                f"{remote_dir}/input{Path(args.video).suffix}"
                if is_local_video
                else args.video
            )
            remote_out = f"{remote_dir}/output{out_local.suffix}"
            colab_download_target = out_local
            if is_local_video:
                uploads.append((Path(args.video).resolve(), remote_video))

        active_profile: ColabProfile = pool.allocate_session(
            colab_bin=args.colab_bin,
            session=args.session,
            gpu=args.gpu,
            fallback_proxy=colab_proxy,
        )
        colab_env = active_profile.build_env(fallback_proxy=colab_proxy)
        try:
            if args.mount_drive:
                run_colab(args.colab_bin, ["drivemount", "-s", args.session], env=colab_env)

            setup_py = "import os\nos.makedirs('/content/autodub/src', exist_ok=True)\n"
            run_colab(args.colab_bin, ["exec", "-s", args.session], stdin_text=setup_py, env=colab_env)

            for local_p, remote_p in uploads:
                upload_file_chunked(
                    args.colab_bin,
                    args.session,
                    local_p,
                    remote_p,
                    tmp_dir,
                    env=colab_env,
                )

            worker_args = [
                "--video",
                remote_video,
                "--srt",
                remote_srt,
                "--output",
                remote_out,
                "--steps",
                str(args.steps),
                "--audio-lang",
                args.audio_lang,
            ]
            if args.max_seconds is not None:
                worker_args.extend(["--max-seconds", str(args.max_seconds)])
            if args.bed_volume is not None:
                worker_args.extend(["--bed-volume", str(args.bed_volume)])
            if cast_plan_local is not None:
                worker_args.extend(["--cast-plan", f"{remote_dir}/cast_plan.json"])
            for flag, enabled in (
                ("--separate", args.separate),
                ("--auto-clone", args.auto_clone),
                ("--cast-diarize", args.cast_diarize),
                ("--optimize", args.optimize),
                ("--resume", args.resume),
            ):
                if enabled:
                    worker_args.append(flag)

            runner_code = (
                "import subprocess, sys\n"
                f"cmd = [sys.executable, '{remote_dir}/dub_worker.py', *{worker_args!r}]\n"
                "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
                "assert proc.stdout is not None\n"
                "for line in proc.stdout:\n"
                "    print(line, end='', flush=True)\n"
                "rc = proc.wait()\n"
                "if rc != 0:\n"
                "    raise SystemExit(rc)\n"
            )
            run_colab(
                args.colab_bin,
                ["exec", "-s", args.session, "--timeout", "1800"],
                stdin_text=runner_code,
                env=colab_env,
            )
            download_file_chunked(
                args.colab_bin,
                args.session,
                remote_out,
                colab_download_target,
                tmp_dir,
                env=colab_env,
            )
        finally:
            subprocess.run([args.colab_bin, "stop", "-s", args.session], env=colab_env, check=False)

        if use_vps_audio_flow:
            assert local_source_vid is not None
            print(f"[mux] Muxing dubbed audio with source video -> {out_local}", flush=True)
            mux_dubbed_media(
                video_path=local_source_vid,
                dub_audio_path=colab_download_target,
                out_path=out_local,
                max_seconds=args.max_seconds,
                max_bytes=PIXELDRAIN_SAFE_MAX_BYTES if args.upload_pixeldrain else None,
            )
            if downloaded_source_temp:
                local_source_vid.unlink(missing_ok=True)

        print(f"Saved dubbed output: {out_local}", flush=True)

        if args.upload_pixeldrain:
            key = read_env_value("PIXELDRAIN_API_KEY", DEFAULT_PIXELDRAIN_ENV)
            if not key:
                raise RuntimeError("PIXELDRAIN_API_KEY not found")
            info = upload_pixeldrain(out_local, key)
            print(f"Pixeldrain URL: {info['url']}", flush=True)
            print(f"Pixeldrain CDN: {info['cdn']}", flush=True)
            if not args.keep_output:
                out_local.unlink(missing_ok=True)
                print(f"[cleanup] Removed local output after upload: {out_local.name}", flush=True)


if __name__ == "__main__":
    main()
