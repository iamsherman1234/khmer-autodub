"""VPS orchestrator: runs Khmer AutoDub jobs on a free Colab T4 via google-colab-cli."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from autosub_client import AutosubClient
from env_utils import read_env_value
from llm_cast_tagger import tag_cues_with_llm
from srt_utils import load_subtitles

DEFAULT_COLAB_BIN = "/home/ubuntu/sandbox/colab-cli-test/bin/colab"
DEFAULT_PIXELDRAIN_ENV = Path("/home/ubuntu/apps/bridges/pixeldrain-worker/scripts/.env")


def run_colab(colab_bin: str, args: list[str], stdin_text: str | None = None) -> None:
    cmd = [colab_bin, *args]
    res = subprocess.run(cmd, input=stdin_text, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Colab command failed ({res.returncode}): {' '.join(cmd)}")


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Khmer AutoDub job on Colab T4 from VPS")
    parser.add_argument("--list-autosub", nargs="?", const="", default=None, help="List cached Khmer tracks from khmer-autosub-addon")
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
    parser.add_argument("--mount-drive", action="store_true", help="Mount Google Drive in Colab for HF/Demucs caching")
    parser.add_argument("--optimize", action="store_true", help="Enable torch.compile optimization in VoxCPM2")
    parser.add_argument("--resume", action="store_true", help="Reuse cached cue WAVs in remote work-dir")
    parser.add_argument("--upload-pixeldrain", action="store_true")
    parser.add_argument("--colab-bin", default=os.environ.get("COLAB_BIN", DEFAULT_COLAB_BIN))
    args = parser.parse_args()

    if args.list_autosub is not None:
        list_autosub_tracks(args.list_autosub)
        return

    if not args.video or not args.output:
        parser.error("--video and --output are required unless using --list-autosub")

    with tempfile.TemporaryDirectory() as tmp_str:
        srt_local = resolve_subtitle_file(args, Path(tmp_str))
        cast_plan_local: Path | None = None
        if args.llm_cast:
            raw_cues = load_subtitles(srt_local)
            if args.max_seconds is not None:
                cutoff_ms = int(args.max_seconds * 1000)
                raw_cues = [c for c in raw_cues if c.start_ms < cutoff_ms]
            print(f"[llm-cast] Tagging {len(raw_cues)} cues with LLM...")
            tagged_cues, tagged_spks, spk_map, tagged_delivs = tag_cues_with_llm(
                raw_cues,
                title_hint=args.autosub_query or Path(args.video).stem,
            )
            print(f"[llm-cast] Cast map ({len(tagged_cues)} merged cues): {spk_map}")
            cast_plan_local = Path(tmp_str) / "cast_plan.json"
            cast_plan_local.write_text(
                json.dumps(
                    {
                        "cues": [asdict(c) for c in tagged_cues],
                        "speakers": tagged_spks,
                        "speaker_to_archetype": spk_map,
                        "deliveries": tagged_delivs,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        out_local = Path(args.output).resolve()
        out_local.parent.mkdir(parents=True, exist_ok=True)
        is_local_video = Path(args.video).exists()

        remote_dir = "/content/autodub"
        remote_srt = f"{remote_dir}/input{srt_local.suffix}"
        remote_out = f"{remote_dir}/output{out_local.suffix}"
        remote_video = f"{remote_dir}/input{Path(args.video).suffix}" if is_local_video else args.video

        run_colab(args.colab_bin, ["new", "-s", args.session, "--gpu", args.gpu])
        try:
            if args.mount_drive:
                run_colab(args.colab_bin, ["drivemount", "-s", args.session])

            setup_py = "import os\nos.makedirs('/content/autodub/src', exist_ok=True)\n"
            run_colab(args.colab_bin, ["exec", "-s", args.session], stdin_text=setup_py)

            uploads = [
                (SRC_DIR / "srt_utils.py", f"{remote_dir}/src/srt_utils.py"),
                (SRC_DIR / "khmer_text.py", f"{remote_dir}/src/khmer_text.py"),
                (ROOT_DIR / "colab" / "diarizer.py", f"{remote_dir}/diarizer.py"),
                (ROOT_DIR / "colab" / "dub_worker.py", f"{remote_dir}/dub_worker.py"),
                (srt_local, remote_srt),
            ]
            if is_local_video:
                uploads.append((Path(args.video).resolve(), remote_video))
            if cast_plan_local is not None:
                uploads.append((cast_plan_local, f"{remote_dir}/cast_plan.json"))

            for local_p, remote_p in uploads:
                run_colab(args.colab_bin, ["upload", "-s", args.session, str(local_p), remote_p])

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
            )
            run_colab(args.colab_bin, ["download", "-s", args.session, remote_out, str(out_local)])
            print(f"Saved dubbed output: {out_local}")

            if args.upload_pixeldrain:
                key = read_env_value("PIXELDRAIN_API_KEY", DEFAULT_PIXELDRAIN_ENV)
                if not key:
                    raise RuntimeError("PIXELDRAIN_API_KEY not found")
                info = upload_pixeldrain(out_local, key)
                print(f"Pixeldrain URL: {info['url']}")
                print(f"Pixeldrain CDN: {info['cdn']}")
        finally:
            subprocess.run([args.colab_bin, "stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
