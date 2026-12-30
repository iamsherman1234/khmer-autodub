"""VPS orchestrator: runs Khmer AutoDub jobs on a free Colab T4 via google-colab-cli."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from autosub_client import AutosubClient
from colab_pool import (
    ColabPool,
    ColabProfile,
    colab_config_args,
    find_duplicate_emails,
    safe_stop_colab_session,
)
from env_utils import read_env_value
from khmer_text import is_passthrough_vocal_cue
from llm_cast_tagger import VALID_ARCHETYPES, normalize_speaker_key, tag_cues_with_llm
from media_utils import (
    PIXELDRAIN_SAFE_MAX_BYTES,
    can_acquire_exclusive_lock,
    cleanup_stale_files,
    concat_audio_segments,
    download_with_resume,
    extract_audio_flac,
    file_lock,
    get_or_create_mux_stage_secret,
    is_complete_media_file,
    is_direct_public_media_url,
    is_valid_mux_stage_filename,
    mux_dubbed_media,
    needs_video_reencode,
    probe_media_duration_ms,
    probe_redirect_manifest,
    resolve_source_language_codes,
    sign_mux_stage_token,
    slice_audio_segment,
)
from srt_utils import load_subtitles, split_dual_speaker_cues_with_pairs
from stremio_addon_client import StremioAddonClient
from sub_sync import (
    VALID_SUBTITLE_SOURCES,
    VIDEO_LOCKED_SUBTITLE_SOURCES,
    is_khmer_cues,
    resolve_video_synced_khmer_srt,
)

DEFAULT_COLAB_BIN = "/home/ubuntu/sandbox/colab-cli-test/bin/colab"
DEFAULT_ENV_PATH = ROOT_DIR / ".env"
DEFAULT_PIXELDRAIN_ENV = Path("/home/ubuntu/apps/bridges/pixeldrain-worker/scripts/.env")
DEFAULT_CACHE_DIR = ROOT_DIR / "build" / "cache"
DEFAULT_PUBLIC_URL = "https://autodub.sudolocal.qzz.io"
COLAB_TRANSFER_CHUNK_BYTES = 24 * 1024 * 1024
COLAB_MUX_DIRECT_UPLOAD_MAX_BYTES = 48 * 1024 * 1024


def _format_srt_ts(ms: int) -> str:
    ms = max(0, int(ms))
    hrs, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def _write_srt_from_cues(cues: list[dict], out_path: Path) -> Path:
    lines: list[str] = []
    for idx, c in enumerate(cues, 1):
        lines.append(f"{idx}\n{_format_srt_ts(int(c['start_ms']))} --> {_format_srt_ts(int(c['end_ms']))}\n{c['text']}\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def plan_dub_shards(
    cues: list[dict],
    total_duration_ms: int,
    max_cues_per_shard: int = 400,
    min_cues_to_shard: int = 450,
    min_duration_ms_to_shard: int = 2_400_000,
) -> list[dict]:
    """Split medium/long cue lists at silent inter-cue midpoints so each Colab T4 session finishes safely under limits."""
    should_shard = (
        len(cues) > min_cues_to_shard
        or (total_duration_ms > min_duration_ms_to_shard and len(cues) >= 200)
    )
    if not cues or total_duration_ms <= 0 or max_cues_per_shard <= 0 or not should_shard:
        return [
            {
                "shard_index": 0,
                "start_ms": 0,
                "end_ms": max(0, int(total_duration_ms)),
                "cue_start": 0,
                "cue_end": len(cues),
            }
        ]

    dur_shards = (
        math.ceil(total_duration_ms / min_duration_ms_to_shard)
        if total_duration_ms > min_duration_ms_to_shard
        else 2
    )
    num_shards = max(2, math.ceil(len(cues) / max_cues_per_shard), dur_shards)
    total = len(cues)
    shards: list[dict] = []
    prev_ms = 0
    for i in range(num_shards):
        cue_lo = (i * total) // num_shards
        cue_hi = ((i + 1) * total) // num_shards
        if i == num_shards - 1:
            win_end = int(total_duration_ms)
        else:
            prev_end = int(cues[cue_hi - 1]["end_ms"])
            next_start = int(cues[cue_hi]["start_ms"])
            cut = (prev_end + next_start) // 2 if next_start > prev_end else prev_end
            win_end = max(prev_ms + 1000, min(int(total_duration_ms) - 1000, cut))
        shards.append(
            {
                "shard_index": i,
                "start_ms": prev_ms,
                "end_ms": win_end,
                "cue_start": cue_lo,
                "cue_end": cue_hi,
            }
        )
        prev_ms = win_end
    return shards


_TTS_LINE_RE = re.compile(r"^(\[tts\]\s+Synthesized\s+)(\d+)/(\d+)(\s+cues.*)$")


def run_colab_stream(
    colab_bin: str,
    args: list[str],
    stdin_text: str | None = None,
    env: dict[str, str] | None = None,
    cue_offset: int = 0,
    global_total_cues: int | None = None,
) -> None:
    cmd = [colab_bin, *colab_config_args(env), *args]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    if stdin_text is not None and proc.stdin is not None:
        proc.stdin.write(stdin_text)
        proc.stdin.close()
    assert proc.stdout is not None
    kill_timer: threading.Timer | None = None
    try:
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\n")
            if global_total_cues and (m := _TTS_LINE_RE.match(line)):
                local_done = int(m.group(2))
                line = f"{m.group(1)}{cue_offset + local_done}/{global_total_cues}{m.group(4)}"
            print(line, flush=True)
            if kill_timer is None and "Connection was lost." in line and hasattr(proc, "kill"):
                def _reap_hung() -> None:
                    if proc.poll() is None:
                        proc.kill()

                kill_timer = threading.Timer(2.0, _reap_hung)
                kill_timer.daemon = True
                kill_timer.start()
        rc = proc.wait()
    finally:
        if kill_timer is not None:
            kill_timer.cancel()
    if rc != 0:
        raise RuntimeError(f"Colab command failed ({rc}): {' '.join(cmd)}")


def _run_colab_once(
    cmd: list[str],
    stdin_text: str | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = 300.0,
    lost_grace_s: float = 2.0,
) -> int:
    """Execute one `colab` command, reaping zombie processes promptly on lost connections."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    if stdin_text is not None and proc.stdin is not None:
        proc.stdin.write(stdin_text)
        proc.stdin.close()

    q: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                q.put(line)
        finally:
            q.put(None)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()

    deadline = (time.monotonic() + timeout) if timeout is not None else None
    lost_conn_at: float | None = None
    timed_out = False
    while True:
        now = time.monotonic()
        wait_s = 0.25
        if deadline is not None:
            left = deadline - now
            if left <= 0:
                timed_out = True
                break
            wait_s = min(wait_s, left)
        if lost_conn_at is not None and (now - lost_conn_at) >= lost_grace_s:
            break
        try:
            item = q.get(timeout=wait_s)
        except queue.Empty:
            if proc.poll() is not None and q.empty():
                break
            continue
        if item is None:
            break
        print(item, end="", flush=True)
        if lost_conn_at is None and "Connection was lost." in item:
            lost_conn_at = time.monotonic()

    if proc.poll() is None:
        proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
    else:
        proc.wait()
    reader.join(timeout=1.0)
    if timed_out:
        return -1
    rc = proc.returncode if proc.returncode is not None else -1
    if rc == 0 and lost_conn_at is not None:
        return 1
    return rc


def run_colab(
    colab_bin: str,
    args: list[str],
    stdin_text: str | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = 300.0,
    retries: int = 3,
    retry_delay_s: float = 5.0,
    lost_grace_s: float = 2.0,
) -> None:
    cmd = [colab_bin, *colab_config_args(env), *args]
    attempts = max(1, retries)
    last_rc = 1
    for attempt in range(1, attempts + 1):
        last_rc = _run_colab_once(
            cmd,
            stdin_text=stdin_text,
            env=env,
            timeout=timeout,
            lost_grace_s=lost_grace_s,
        )
        if last_rc == 0:
            return
        if attempt < attempts:
            print(
                f"[colab] Retrying transient failure ({last_rc}) in {retry_delay_s:.0f}s "
                f"(attempt {attempt + 1}/{attempts})...",
                flush=True,
            )
            if retry_delay_s > 0:
                time.sleep(retry_delay_s)
    raise RuntimeError(f"Colab command failed ({last_rc}): {' '.join(cmd)}")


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
    """Download file from Colab cleanly, falling back to direct download if exec probe stalls."""
    probe_py = f"import os\nprint(os.path.getsize({remote_p!r}))\n"
    remote_size: int | None = None
    try:
        res = subprocess.run(
            [colab_bin, *colab_config_args(env), "exec", "-s", session, "--timeout", "60"],
            input=probe_py,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            timeout=90.0,
        )
        if res.returncode == 0:
            size_lines = [l.strip() for l in (res.stdout or "").splitlines() if l.strip().isdigit()]
            remote_size = int(size_lines[-1]) if size_lines else 0
    except subprocess.TimeoutExpired:
        print(f"[colab] Size probe timed out; trying direct download of {remote_p}...", flush=True)

    if remote_size is None or remote_size <= chunk_bytes:
        run_colab(colab_bin, ["download", "-s", session, remote_p, str(local_p)], env=env, timeout=240.0)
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
    run_colab(colab_bin, ["exec", "-s", session, "--timeout", "120"], stdin_text=split_py, env=env, timeout=180.0)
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
                timeout=180.0,
            )
            out.write(part_local.read_bytes())
            part_local.unlink(missing_ok=True)
    try:
        run_colab(
            colab_bin,
            ["exec", "-s", session, "--timeout", "60"],
            stdin_text=f"import shutil\nshutil.rmtree({remote_chunk_dir!r}, ignore_errors=True)\n",
            env=env,
            timeout=90.0,
        )
    except Exception:
        pass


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


def resolve_voice_profile(
    requested: str = "auto",
    media_id: str = "",
    title: str = "",
) -> str:
    """Resolve studio voice bank ('animation' or 'human') from explicit choice or Cinemeta genre."""
    clean = (requested or "auto").strip().lower()
    if clean in {"animation", "human"}:
        return clean

    mid = (media_id or "").strip()
    if mid.startswith(("tt", "tmdb:")):
        if mid.startswith("tt"):
            base_id = mid.split(":", 1)[0]
            mtype = "series" if ":" in mid else "movie"
            url = f"https://v3-cinemeta.strem.io/meta/{mtype}/{urllib.parse.quote(base_id, safe='')}.json"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "KhmerAutoDub/1.1"})
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    meta = json.loads(resp.read().decode("utf-8")).get("meta") or {}
                genres = [str(g).lower() for g in (meta.get("genres") or [])]
                if "animation" in genres:
                    return "animation"
                if genres:
                    return "human"
            except Exception:
                pass
        try:
            meta = StremioAddonClient().get_media_metadata(mid)
            profile = str(meta.get("suggested_voice_profile") or "").strip().lower()
            if profile in {"animation", "human"} and (meta.get("genres") or meta.get("cast")):
                return profile
        except Exception:
            pass

    lower_title = (title or "").lower()
    anim_hints = ("peabody", "wildwood", "luca", "moana", "frozen", "coco", "shrek", "toy", "panda", "minion", "encanto", "zootopia", "anime", "cartoon")
    return "animation" if any(h in lower_title for h in anim_hints) else "human"


def _resolve_cand_alias(cand_name: str, bank_root: Path | None = None) -> str:
    safe = Path(str(cand_name or "").strip()).name
    if not safe or not safe.endswith(".wav"):
        return safe
    bdir = bank_root or (ROOT_DIR / "colab" / "voice_bank")
    cand_dir = bdir / "candidates"
    if (cand_dir / safe).is_file():
        return safe
    aliases_path = cand_dir / "aliases.json"
    if aliases_path.is_file():
        try:
            aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
        except ValueError:
            aliases = {}
        if isinstance(aliases, dict) and safe in aliases:
            return Path(str(aliases[safe])).name
    return safe


def _is_valid_cast_target(val: str) -> bool:
    if val in VALID_ARCHETYPES or val in {"clone_original", "auto_match"}:
        return True
    if not val.startswith("cand:"):
        return False
    raw = val[5:]
    safe = Path(raw).name
    return bool(raw) and safe == raw and "/" not in raw and "\\" not in raw and safe.endswith(".wav")


def _normalize_cast_target(val: str) -> str:
    s = str(val or "").strip()
    if s.startswith("cand:") and _is_valid_cast_target(s):
        return f"cand:{_resolve_cand_alias(s[5:])}"
    return s


def _apply_cast_overrides(plan_obj: dict, cast_overrides: dict[str, str] | None) -> dict:
    if not cast_overrides:
        return plan_obj
    spk_map = dict(plan_obj.get("speaker_to_archetype") or {})
    norm_overrides: dict[str, str] = {}
    clean_overrides: dict[str, str] = {}
    for k, v in cast_overrides.items():
        if not _is_valid_cast_target(v):
            continue
        norm_v = _normalize_cast_target(v)
        clean_overrides[str(k)] = norm_v
        nk = re.sub(r"[^a-z0-9]+", " ", str(k).lower()).strip()
        if nk:
            norm_overrides[nk] = norm_v
    changed: dict[str, str] = {}
    locked: set[str] = set()
    for spk in list(spk_map.keys()):
        arch = clean_overrides.get(spk)
        if not _is_valid_cast_target(str(arch or "")):
            norm_spk = re.sub(r"[^a-z0-9]+", " ", spk.lower()).strip()
            arch = norm_overrides.get(norm_spk)
            if not arch and norm_spk:
                spk_toks = [t for t in norm_spk.split() if len(t) >= 3]
                for nk, nv in norm_overrides.items():
                    if norm_spk in nk.split() or any(t in nk.split() for t in spk_toks):
                        arch = nv
                        break
        if arch and _is_valid_cast_target(arch):
            if arch == "auto_match":
                continue
            locked.add(spk)
            if spk_map[spk] != arch:
                spk_map[spk] = arch
                changed[spk] = arch
    if not changed and not locked:
        return plan_obj
    updated = dict(plan_obj)
    updated["speaker_to_archetype"] = spk_map
    if locked:
        updated["locked_speakers"] = sorted(locked)
    if changed:
        print(f"[llm-cast] Applied cast overrides: {changed}", flush=True)
    return updated


def _is_generic_stale_shared_plan(shared: dict, metadata_cast: list[dict] | None) -> bool:
    """Return True when a shared cast plan lacks named characters despite TMDB cast metadata."""
    if not metadata_cast:
        return False
    char_tokens: set[str] = set()
    for entry in metadata_cast[:12]:
        if not isinstance(entry, dict):
            continue
        ch = re.sub(r"\([^)]*\)", "", str(entry.get("character") or "")).strip()
        for tok in re.sub(r"[^a-z0-9]+", " ", ch.lower()).split():
            if len(tok) >= 3:
                char_tokens.add(tok)
    if not char_tokens:
        return False
    spk_tokens: set[str] = set()
    for spk in (shared.get("speaker_to_archetype") or {}).keys():
        for tok in re.sub(r"[^a-z0-9]+", " ", str(spk).lower()).split():
            if len(tok) >= 3:
                spk_tokens.add(tok)
    return not (spk_tokens & char_tokens)


def _aggregate_character_audio_traits(
    plan_cues: list[dict],
    plan_speakers: list[str],
    acoustic_diarize: dict | None,
) -> tuple[dict[str, int], dict[str, str]]:
    """Aggregate per-character neural age and confident gender from overlapping diarization cues."""
    if not acoustic_diarize or not isinstance(acoustic_diarize, dict):
        return {}, {}
    ac_cues = acoustic_diarize.get("cues") or []
    ac_spks = acoustic_diarize.get("speakers") or []
    cue_valid = acoustic_diarize.get("cue_valid")
    cue_ages = acoustic_diarize.get("cue_age") or []
    spk_gender_map = acoustic_diarize.get("speaker_gender") or {}
    spk_conf_map = acoustic_diarize.get("speaker_gender_conf") or {}
    spk_age_map = acoustic_diarize.get("speaker_age") or {}
    if not ac_cues or not ac_spks:
        return {}, {}

    ages_by_char: dict[str, list[float]] = {}
    genders_by_char: dict[str, list[str]] = {}
    for c_obj, char_name in zip(plan_cues, plan_speakers):
        if not char_name or not isinstance(c_obj, dict):
            continue
        cs = int(c_obj.get("start_ms", 0))
        ce = int(c_obj.get("end_ms", 0))
        best_ov = 0
        best_idx = -1
        for idx, ac in enumerate(ac_cues):
            if not isinstance(ac, dict):
                continue
            ov = min(ce, int(ac.get("end_ms", 0))) - max(cs, int(ac.get("start_ms", 0)))
            if ov > best_ov:
                best_ov = ov
                best_idx = idx
        if best_idx < 0 or best_ov <= 0 or best_idx >= len(ac_spks):
            continue
        if isinstance(cue_valid, list) and best_idx < len(cue_valid) and not cue_valid[best_idx]:
            continue
        ac_spk = str(ac_spks[best_idx])
        c_age = cue_ages[best_idx] if best_idx < len(cue_ages) else None
        if c_age is None:
            c_age = spk_age_map.get(ac_spk)
        if c_age is not None:
            try:
                ages_by_char.setdefault(char_name, []).append(float(c_age))
            except (TypeError, ValueError):
                pass
        g = str(spk_gender_map.get(ac_spk) or "").strip().lower()
        try:
            conf = float(spk_conf_map.get(ac_spk, 0.0) or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        if g in {"male", "female", "child"} and conf >= 0.70:
            genders_by_char.setdefault(char_name, []).append(g)

    speaker_audio_ages: dict[str, int] = {}
    for char_name, vals in ages_by_char.items():
        if vals:
            s_vals = sorted(vals)
            n = len(s_vals)
            med = s_vals[n // 2] if n % 2 == 1 else 0.5 * (s_vals[n // 2 - 1] + s_vals[n // 2])
            speaker_audio_ages[char_name] = int(round(max(5.0, min(85.0, med))))

    speaker_audio_genders: dict[str, str] = {}
    for char_name, g_list in genders_by_char.items():
        if not g_list:
            continue
        counts: dict[str, int] = {}
        for g in g_list:
            counts[g] = counts.get(g, 0) + 1
        top_g, top_n = max(counts.items(), key=lambda kv: kv[1])
        if top_n >= 0.60 * len(g_list):
            speaker_audio_genders[char_name] = top_g

    return speaker_audio_ages, speaker_audio_genders


def load_or_build_cast_plan(
    srt_local: Path,
    title_hint: str,
    max_seconds: float | None,
    cache_dir: Path,
    out_path: Path,
    autosub_key: str | None = None,
    cast_overrides: dict[str, str] | None = None,
    on_progress=None,
    media_id: str = "",
    acoustic_diarize: dict | None = None,
    source_cue_map_override: dict[tuple[int, int], str] | None = None,
    allow_shared_plan: bool = True,
) -> Path:
    """Reuse local or khmer-autosub-addon cast plan for the same SRT, or tag and share it."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata_cast: list[dict] | None = None
    is_animation_meta = False
    mid = (media_id or "").strip()
    if mid.startswith(("tt", "tmdb:")):
        try:
            meta = StremioAddonClient().get_media_metadata(mid)
            metadata_cast = meta.get("cast") or None
            is_animation_meta = (
                str(meta.get("suggested_voice_profile") or "").strip().lower() == "animation"
            )
            if metadata_cast:
                print(
                    f"[llm-cast] Loaded metadata cast hints ({len(metadata_cast)} actors/characters) for {mid}",
                    flush=True,
                )
        except Exception:
            metadata_cast = None

    source_cue_map: dict[tuple[int, int], str] = {}
    if source_cue_map_override is not None:
        source_cue_map = dict(source_cue_map_override)
    elif autosub_key:
        try:
            source_cue_map = AutosubClient().export_source_cue_map(autosub_key)
        except Exception:
            source_cue_map = {}

    meta_sig = ",".join(
        f"{c.get('character', '')}:{c.get('gender', '')}"
        for c in (metadata_cast or [])[:24]
        if isinstance(c, dict)
    )
    speaker_ages: dict[str, int] = {}
    speaker_genders: dict[str, str] = {}
    for entry in (metadata_cast or []):
        if not isinstance(entry, dict):
            continue
        ch = re.sub(r"\([^)]*\)", "", str(entry.get("character") or "")).strip() or str(entry.get("actor") or "").strip()
        key = normalize_speaker_key(ch)
        if not key:
            continue
        if not is_animation_meta and isinstance(entry.get("age"), int):
            speaker_ages[key] = int(entry["age"])
        raw_g = str(entry.get("gender") or "").strip().lower()
        if raw_g in {"male", "female"}:
            speaker_genders[key] = raw_g

    def _finalize_cast_out(plan_dict: dict) -> Path:
        eff = _apply_cast_overrides(plan_dict, cast_overrides)
        audio_ages, audio_genders = _aggregate_character_audio_traits(
            eff.get("cues") or [],
            eff.get("speakers") or [],
            acoustic_diarize,
        )
        if speaker_ages or speaker_genders or audio_ages or audio_genders:
            eff = dict(eff)
            if speaker_ages:
                eff["speaker_ages"] = speaker_ages
            if speaker_genders:
                eff["speaker_genders"] = speaker_genders
            if audio_ages:
                eff["speaker_audio_ages"] = audio_ages
            if audio_genders:
                eff["speaker_audio_genders"] = audio_genders
        print(
            f"[llm-cast] Cast map ({len(eff['cues'])} merged cues): {eff['speaker_to_archetype']}",
            flush=True,
        )
        out_path.write_text(json.dumps(eff, ensure_ascii=False), encoding="utf-8")
        return out_path

    has_audio = bool(acoustic_diarize and acoustic_diarize.get("speakers"))
    ver_tag = f"|v4|{meta_sig}|{bool(source_cue_map)}" if (meta_sig or source_cue_map) else "|v4"
    if has_audio:
        ver_tag += "|aud4"
    digest = hashlib.sha256(
        srt_local.read_bytes() + f"|llm-cast|{max_seconds}{ver_tag}".encode("utf-8")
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
                return _finalize_cast_out(cached)
        except ValueError:
            pass

    if allow_shared_plan and autosub_key and max_seconds is None:
        shared = AutosubClient().get_cast_plan(autosub_key)
        shared_has_audio = bool(shared and shared.get("has_acoustic_diarize") is True)
        if shared and (not has_audio or shared_has_audio) and not _is_generic_stale_shared_plan(shared, metadata_cast):
            spk_map = shared["speaker_to_archetype"]
            print(
                f"[llm-cast] Loaded shared cast plan from khmer-autosub-addon ({len(spk_map)} speakers, {len(shared['cues'])} cues)",
                flush=True,
            )
            cache_file.write_text(json.dumps(shared, ensure_ascii=False), encoding="utf-8")
            return _finalize_cast_out(shared)
        if shared:
            if has_audio and not shared_has_audio:
                print("[llm-cast] Ignoring text-only shared cast plan (audio diarization available); re-tagging...", flush=True)
            else:
                print("[llm-cast] Ignoring stale shared cast plan without TMDB characters; re-tagging...", flush=True)

    raw_cues = load_subtitles(srt_local)
    if max_seconds is not None:
        cutoff_ms = int(max_seconds * 1000)
        raw_cues = [c for c in raw_cues if c.start_ms < cutoff_ms]

    print(f"[llm-cast] Tagging {len(raw_cues)} cues with LLM...", flush=True)
    if on_progress:
        on_progress(0, len(raw_cues), {})
    ckpt_file = cache_dir / f"ckpt_{digest}.json"
    llm_kw: dict = {
        "title_hint": title_hint,
        "checkpoint_path": ckpt_file,
        "on_progress": on_progress,
        "metadata_cast": metadata_cast,
    }
    if acoustic_diarize is not None:
        llm_kw["acoustic_diarize"] = acoustic_diarize
    if source_cue_map:
        llm_kw["source_cue_map"] = source_cue_map
    tagged_cues, tagged_spks, spk_map, tagged_delivs = tag_cues_with_llm(
        raw_cues,
        **llm_kw,
    )
    plan_obj = {
        "cues": [asdict(c) for c in tagged_cues],
        "speakers": tagged_spks,
        "speaker_to_archetype": spk_map,
        "deliveries": tagged_delivs,
        "has_acoustic_diarize": has_audio,
    }
    cache_file.write_text(json.dumps(plan_obj, ensure_ascii=False), encoding="utf-8")
    if allow_shared_plan and autosub_key and max_seconds is None:
        AutosubClient().save_cast_plan(autosub_key, plan_obj)
    return _finalize_cast_out(plan_obj)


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


def _build_metadata_hints(media_id: str, title_hint: str) -> tuple[str, str]:
    """Build Whisper initial_prompt + AutoSub story context from Cinemeta/TMDB metadata."""
    mid = (media_id or "").strip()
    if not mid.startswith(("tt", "tmdb:")):
        return title_hint, title_hint
    try:
        meta = StremioAddonClient().get_media_metadata(mid)
        title = str(meta.get("title") or title_hint or mid)
        year = str(meta.get("year") or "").strip()
        genres = [str(g).strip() for g in (meta.get("genres") or []) if str(g).strip()]
        cast = meta.get("cast") or []
        chars = []
        char_names = []
        for c in cast[:16]:
            ch = re.sub(r"\([^)]*\)", "", str(c.get("character") or "")).strip()
            act = str(c.get("actor") or "").strip()
            g = str(c.get("gender") or "").strip().lower()
            g_tag = f" ({g})" if g in {"male", "female"} else ""
            if ch:
                char_names.append(ch)
            if ch and act:
                chars.append(f"{act} as {ch}{g_tag}")
            elif ch or act:
                chars.append(f"{ch or act}{g_tag}")
        prompt = ", ".join(dict.fromkeys(char_names[:8])) + "." if char_names else title
        desc = str(meta.get("description") or "").strip()
        story_lines = [f"Title: {title}"]
        if year:
            story_lines.append(f"Year: {year}")
        if genres:
            story_lines.append(f"Genres: {', '.join(genres[:6])}")
        if chars:
            story_lines.append(f"Cast: {', '.join(chars)}")
        if desc:
            story_lines.append(f"Overview: {desc}")
        story = "\n".join(story_lines).strip()[:1900]
        return prompt[:180], story
    except Exception:
        return title_hint, title_hint


def _run_colab_asr(
    audio_m4a: Path,
    vid_digest: str,
    pool: ColabPool,
    args: argparse.Namespace,
    colab_proxy: str,
    tmp_dir: Path,
    cache_dir: Path,
    whisper_prompt: str,
    whisper_lang: str = "en",
) -> tuple[Path, dict | None]:
    """Run Whisper + WavLM diarization on Colab T4 (cached on VPS for crash-safe retries)."""
    lang_tag = whisper_lang or "auto"
    cache_id = vid_digest if lang_tag == "en" else f"{vid_digest}_{lang_tag}"
    asr_srt = cache_dir / f"asr_{cache_id}.srt"
    asr_diarize_p = cache_dir / f"asr_diarize_{cache_id}.json"
    if asr_srt.is_file() and asr_srt.stat().st_size > 20 and asr_diarize_p.is_file():
        print(f"[asr] Reusing cached Colab transcription: {asr_srt.name}", flush=True)
        try:
            diarize_obj = json.loads(asr_diarize_p.read_text(encoding="utf-8"))
        except ValueError:
            diarize_obj = None
        return asr_srt, diarize_obj

    remote_dir = "/content/autodub"
    asr_session = f"{args.session}_asr"
    asr_uploads = [
        (SRC_DIR / "media_utils.py", f"{remote_dir}/src/media_utils.py"),
        (SRC_DIR / "srt_utils.py", f"{remote_dir}/src/srt_utils.py"),
        (SRC_DIR / "khmer_text.py", f"{remote_dir}/src/khmer_text.py"),
        (ROOT_DIR / "colab" / "diarizer.py", f"{remote_dir}/diarizer.py"),
        (ROOT_DIR / "colab" / "dub_worker.py", f"{remote_dir}/dub_worker.py"),
        (ROOT_DIR / "colab" / "transcribe_worker.py", f"{remote_dir}/transcribe_worker.py"),
        (audio_m4a, f"{remote_dir}/input_audio.m4a"),
    ]
    active_profile = pool.allocate_session(
        colab_bin=args.colab_bin,
        session=asr_session,
        gpu=args.gpu,
        fallback_proxy=colab_proxy,
        allow_free_fallback=bool(args.fallback_free_t4 or args.gpu == "AUTO"),
        account=args.colab_account,
    )
    colab_env = active_profile.build_env(fallback_proxy=colab_proxy, include_proxy=False)
    try:
        setup_py = (
            "import os, shutil\n"
            "shutil.rmtree('/content/autodub', ignore_errors=True)\n"
            "os.makedirs('/content/autodub/src', exist_ok=True)\n"
        )
        run_colab(args.colab_bin, ["exec", "-s", asr_session], stdin_text=setup_py, env=colab_env)
        for lp, rp in asr_uploads:
            upload_file_chunked(args.colab_bin, asr_session, lp, rp, tmp_dir, env=colab_env)

        asr_args = [
            "--audio",
            f"{remote_dir}/input_audio.m4a",
            "--out-srt",
            f"{remote_dir}/transcribed.srt",
            "--out-diarize",
            f"{remote_dir}/transcribe_diarize.json",
            "--language",
            whisper_lang,
            "--separate",
        ]
        if whisper_prompt:
            asr_args.extend(["--prompt", whisper_prompt])

        hf_token = (os.environ.get("HF_TOKEN") or read_env_value("HF_TOKEN", DEFAULT_ENV_PATH) or "").strip()
        hf_env_lines = (
            f"runner_env['HF_TOKEN'] = {hf_token!r}\n"
            f"runner_env['HUGGINGFACE_HUB_TOKEN'] = {hf_token!r}\n"
            if hf_token
            else ""
        )
        runner_code = (
            "import os, subprocess, sys\n"
            "runner_env = os.environ.copy()\n"
            + hf_env_lines
            + f"cmd = [sys.executable, '{remote_dir}/transcribe_worker.py', *{asr_args!r}]\n"
            "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=runner_env)\n"
            "assert proc.stdout is not None\n"
            "for line in proc.stdout:\n"
            "    print(line, end='', flush=True)\n"
            "rc = proc.wait()\n"
            "if rc != 0:\n"
            "    raise SystemExit(rc)\n"
        )
        print(f"[asr] Starting Colab Whisper + WavLM transcription on '{active_profile.name}'...", flush=True)
        run_colab_stream(
            args.colab_bin,
            ["exec", "-s", asr_session, "--timeout", "2400"],
            stdin_text=runner_code,
            env=colab_env,
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        dl_srt = tmp_dir / "transcribed.srt"
        dl_diarize = tmp_dir / "transcribe_diarize.json"
        download_file_chunked(args.colab_bin, asr_session, f"{remote_dir}/transcribed.srt", dl_srt, tmp_dir, env=colab_env)
        download_file_chunked(args.colab_bin, asr_session, f"{remote_dir}/transcribe_diarize.json", dl_diarize, tmp_dir, env=colab_env)
        shutil.move(str(dl_srt), str(asr_srt))
        shutil.move(str(dl_diarize), str(asr_diarize_p))
        try:
            diarize_obj = json.loads(asr_diarize_p.read_text(encoding="utf-8"))
        except ValueError:
            diarize_obj = None
        return asr_srt, diarize_obj
    finally:
        safe_stop_colab_session(
            args.colab_bin,
            asr_session,
            colab_env,
            keep_backend=bool(active_profile.adopted_endpoint),
        )


def _run_colab_diarize(
    audio_m4a: Path,
    srt_local: Path,
    max_seconds: float | None,
    vid_digest: str,
    pool: ColabPool,
    args: argparse.Namespace,
    colab_proxy: str,
    tmp_dir: Path,
    cache_dir: Path,
) -> dict | None:
    """Run pre-cast WavLM speaker diarization + pitch extraction on Colab (cached on VPS)."""
    srt_digest = hashlib.sha256(
        srt_local.read_bytes() + f"|{max_seconds}".encode("utf-8")
    ).hexdigest()[:12]
    diarize_cache_p = cache_dir / f"diarize_v3_{vid_digest}_{srt_digest}.json"
    if diarize_cache_p.is_file() and diarize_cache_p.stat().st_size > 20:
        try:
            cached = json.loads(diarize_cache_p.read_text(encoding="utf-8"))
            has_empty_neural = "speaker_gender" in cached and not cached.get("speaker_gender")
            if isinstance(cached, dict) and cached.get("speakers") and not has_empty_neural:
                print(
                    f"[diarize] Reusing cached audio diarization: {diarize_cache_p.name}",
                    flush=True,
                )
                return cached
            if isinstance(cached, dict) and has_empty_neural:
                print(
                    f"[diarize] Ignoring incomplete neural diarization cache: {diarize_cache_p.name}",
                    flush=True,
                )
        except ValueError:
            pass

    raw_cues = load_subtitles(srt_local)
    if max_seconds is not None:
        cutoff_ms = int(max_seconds * 1000)
        raw_cues = [c for c in raw_cues if c.start_ms < cutoff_ms]
    split_cues, _dual_idx = split_dual_speaker_cues_with_pairs(raw_cues)
    if not split_cues:
        return None

    cues_json_local = tmp_dir / "diarize_cues.json"
    cues_json_local.write_text(
        json.dumps([asdict(c) for c in split_cues], ensure_ascii=False),
        encoding="utf-8",
    )

    remote_dir = "/content/autodub"
    diar_session = f"{args.session}_diarize"
    diar_uploads = [
        (SRC_DIR / "media_utils.py", f"{remote_dir}/src/media_utils.py"),
        (SRC_DIR / "srt_utils.py", f"{remote_dir}/src/srt_utils.py"),
        (SRC_DIR / "khmer_text.py", f"{remote_dir}/src/khmer_text.py"),
        (ROOT_DIR / "colab" / "diarizer.py", f"{remote_dir}/diarizer.py"),
        (ROOT_DIR / "colab" / "dub_worker.py", f"{remote_dir}/dub_worker.py"),
        (audio_m4a, f"{remote_dir}/input_audio.m4a"),
        (cues_json_local, f"{remote_dir}/diarize_cues.json"),
    ]
    active_profile = pool.allocate_session(
        colab_bin=args.colab_bin,
        session=diar_session,
        gpu=args.gpu,
        fallback_proxy=colab_proxy,
        allow_free_fallback=bool(args.fallback_free_t4 or args.gpu == "AUTO"),
        account=args.colab_account,
    )
    colab_env = active_profile.build_env(fallback_proxy=colab_proxy, include_proxy=False)
    try:
        setup_py = (
            "import os, shutil\n"
            "shutil.rmtree('/content/autodub', ignore_errors=True)\n"
            "os.makedirs('/content/autodub/src', exist_ok=True)\n"
        )
        run_colab(args.colab_bin, ["exec", "-s", diar_session], stdin_text=setup_py, env=colab_env)
        for lp, rp in diar_uploads:
            upload_file_chunked(args.colab_bin, diar_session, lp, rp, tmp_dir, env=colab_env)

        diar_args = [
            "--audio",
            f"{remote_dir}/input_audio.m4a",
            "--cues-json",
            f"{remote_dir}/diarize_cues.json",
            "--out-json",
            f"{remote_dir}/diarize_out.json",
            "--device",
            "cuda",
            "--separate",
        ]
        runner_code = (
            "import subprocess, sys\n"
            f"cmd = [sys.executable, '{remote_dir}/diarizer.py', *{diar_args!r}]\n"
            "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
            "assert proc.stdout is not None\n"
            "for line in proc.stdout:\n"
            "    print(line, end='', flush=True)\n"
            "rc = proc.wait()\n"
            "if rc != 0:\n"
            "    raise SystemExit(rc)\n"
        )
        print(
            f"[diarize] Starting pre-cast WavLM diarization ({len(split_cues)} cues) on '{active_profile.name}'...",
            flush=True,
        )
        run_colab_stream(
            args.colab_bin,
            ["exec", "-s", diar_session, "--timeout", "1800"],
            stdin_text=runner_code,
            env=colab_env,
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        dl_diarize = tmp_dir / "diarize_out.json"
        download_file_chunked(
            args.colab_bin,
            diar_session,
            f"{remote_dir}/diarize_out.json",
            dl_diarize,
            tmp_dir,
            env=colab_env,
        )
        parsed = json.loads(dl_diarize.read_text(encoding="utf-8"))
        tmp_cache = diarize_cache_p.with_suffix(".json.tmp")
        tmp_cache.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
        tmp_cache.replace(diarize_cache_p)
        return parsed if isinstance(parsed, dict) else None
    finally:
        safe_stop_colab_session(
            args.colab_bin,
            diar_session,
            colab_env,
            keep_backend=bool(active_profile.adopted_endpoint),
        )


def build_voice_bank_bundle(voice_bank_dir: Path, bank_root: Path, cache_dir: Path) -> Path | None:
    """Pack studio anchors and all 66 candidate WAVs/manifests into one cached tar archive."""
    items: list[tuple[Path, str]] = []
    if voice_bank_dir.is_dir():
        for wav_p in sorted(voice_bank_dir.glob("*.wav")):
            items.append((wav_p, wav_p.name))
        for fn in ("manifest.json", "active_selections.json"):
            fp = voice_bank_dir / fn
            if fp.is_file():
                items.append((fp, fn))
    cand_dir = bank_root / "candidates"
    if cand_dir.is_dir():
        for wav_p in sorted(cand_dir.glob("*.wav")):
            items.append((wav_p, f"candidates/{wav_p.name}"))
        emo_dir = cand_dir / "emotions"
        if emo_dir.is_dir():
            for wav_p in sorted(emo_dir.glob("*.wav")):
                items.append((wav_p, f"candidates/emotions/{wav_p.name}"))
        for fn in ("manifest.json", "aliases.json", "embeddings.json"):
            fp = cand_dir / fn
            if fp.is_file():
                items.append((fp, f"candidates/{fn}"))
    if not items:
        return None

    sig = hashlib.sha256()
    for p, arcname in items:
        st = p.stat()
        sig.update(f"{arcname}|{st.st_size}|{st.st_mtime_ns};".encode("utf-8"))
    bundle_hash = sig.hexdigest()[:14]
    cache_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = cache_dir / f"vb_bundle_{bundle_hash}.tar"
    if bundle_path.is_file() and bundle_path.stat().st_size > 0:
        return bundle_path

    now_ts = time.time()
    for old_b in cache_dir.glob("vb_bundle_*.tar"):
        if old_b == bundle_path:
            continue
        try:
            if now_ts - old_b.stat().st_mtime > 7200:
                old_b.unlink(missing_ok=True)
        except OSError:
            pass
    tmp_tar = cache_dir / f"vb_bundle_{bundle_hash}.tar.{os.getpid()}.tmp"
    with tarfile.open(tmp_tar, "w") as tf:
        for p, arcname in items:
            tf.add(p, arcname=arcname, recursive=False)
    tmp_tar.replace(bundle_path)
    return bundle_path


def build_global_actor_clips(
    audio_m4a: Path,
    base_cues: list[dict],
    speakers: list[str],
    out_m4a: Path,
    out_json: Path,
) -> bool:
    """Stitch up to 6 clean solo vocal windows per character across the whole film for cross-shard consistency."""
    import wave

    if not audio_m4a.is_file() or not base_cues or not speakers:
        return False
    dur_ms = probe_media_duration_ms(audio_m4a)
    if dur_ms <= 0:
        return False

    by_spk: dict[str, list[tuple[int, int, int, int]]] = {}
    n_cues = min(len(base_cues), len(speakers))
    for i in range(n_cues):
        c = base_cues[i]
        spk = str(speakers[i] or "").strip()
        if not spk or is_passthrough_vocal_cue(str(c.get("text") or "")):
            continue
        s_ms = max(0, int(c.get("start_ms") or 0))
        e_ms = min(dur_ms, int(c.get("end_ms") or 0))
        c_dur = e_ms - s_ms
        if c_dur < 800:
            continue
        prev_end = int(base_cues[i - 1]["end_ms"]) if i > 0 else 0
        next_start = int(base_cues[i + 1]["start_ms"]) if i + 1 < len(base_cues) else dur_ms
        gap = max(0, min(s_ms - prev_end, next_start - e_ms))
        by_spk.setdefault(spk, []).append((min(c_dur, 5500), gap, s_ms, min(e_ms, s_ms + 6500)))

    if not by_spk:
        return False

    sr = 24000
    gap_bytes = b"\x00\x00" * int(round(0.2 * sr))
    meta_rows: list[dict] = []
    cur_frames = 0

    with tempfile.TemporaryDirectory(prefix="actor_clips_") as td_str:
        td = Path(td_str)
        stitched_wav = td / "actor_clips.wav"
        with wave.open(str(stitched_wav), "wb") as wf_out:
            wf_out.setnchannels(1)
            wf_out.setsampwidth(2)
            wf_out.setframerate(sr)

            for spk in sorted(by_spk.keys()):
                cands = sorted(by_spk[spk], key=lambda item: (item[0], item[1]), reverse=True)
                tot_ms = 0
                picked = 0
                for _c_dur, _gap, s_ms, e_ms in cands:
                    if picked >= 6 or tot_ms >= 22000:
                        break
                    seg_wav = td / f"seg_{picked}.wav"
                    subprocess.check_call(
                        [
                            "ffmpeg",
                            "-y",
                            "-ss",
                            f"{s_ms / 1000.0:.3f}",
                            "-t",
                            f"{(e_ms - s_ms) / 1000.0:.3f}",
                            "-i",
                            str(audio_m4a),
                            "-vn",
                            "-ac",
                            "1",
                            "-ar",
                            str(sr),
                            "-c:a",
                            "pcm_s16le",
                            str(seg_wav),
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    with wave.open(str(seg_wav), "rb") as wf_in:
                        pcm = wf_in.readframes(wf_in.getnframes())
                    n_frames = len(pcm) // 2
                    if n_frames <= 0:
                        continue
                    if cur_frames > 0:
                        wf_out.writeframes(gap_bytes)
                        cur_frames += len(gap_bytes) // 2
                    start_out_ms = int(round(cur_frames * 1000.0 / sr))
                    wf_out.writeframes(pcm)
                    cur_frames += n_frames
                    end_out_ms = int(round(cur_frames * 1000.0 / sr))
                    meta_rows.append({"speaker": spk, "start_ms": start_out_ms, "end_ms": end_out_ms})
                    tot_ms += (e_ms - s_ms)
                    picked += 1

        if not meta_rows:
            return False
        subprocess.check_call(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(stitched_wav),
                "-c:a",
                "aac",
                "-b:a",
                "96k",
                str(out_m4a),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    out_json.write_text(json.dumps(meta_rows, ensure_ascii=False), encoding="utf-8")
    return out_m4a.is_file() and out_json.is_file()


DEFAULT_LORA_ACTIVE_DIR = ROOT_DIR / "training" / "artifacts" / "voxcpm2_khmer_dub_lora" / "active"


def resolve_active_lora_dir(explicit_path: str = "", no_lora: bool = False) -> Path | None:
    """Resolve explicit, .env VOXCPM_LORA_PATH, or default active VoxCPM2 LoRA directory."""
    if no_lora:
        return None
    cand_raw = (
        (explicit_path or "").strip()
        or (os.environ.get("VOXCPM_LORA_PATH") or "").strip()
        or (read_env_value("VOXCPM_LORA_PATH", DEFAULT_ENV_PATH) or "").strip()
    )
    if cand_raw:
        p = Path(cand_raw).expanduser()
        if p.is_dir() and (p / "lora_config.json").is_file() and any(p.glob("lora_weights.*")):
            return p
        return None
    if (
        DEFAULT_LORA_ACTIVE_DIR.is_dir()
        and (DEFAULT_LORA_ACTIVE_DIR / "lora_config.json").is_file()
        and any(DEFAULT_LORA_ACTIVE_DIR.glob("lora_weights.*"))
    ):
        return DEFAULT_LORA_ACTIVE_DIR
    return None


def compute_lora_fingerprint(lora_dir: Path | None) -> str:
    if lora_dir is None or not lora_dir.is_dir():
        return "base"
    h = hashlib.sha256()
    for fn in ("lora_config.json", "lora_weights.safetensors", "lora_weights.ckpt", "lora_weights.pth"):
        fp = lora_dir / fn
        if fp.is_file():
            st = fp.stat()
            h.update(f"{fn}:{st.st_size}:{int(st.st_mtime)}|".encode("utf-8"))
    return h.hexdigest()[:10]


def build_lora_bundle(lora_dir: Path | None, cache_dir: Path) -> Path | None:
    if lora_dir is None or not lora_dir.is_dir():
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp_tag = compute_lora_fingerprint(lora_dir)
    tar_path = cache_dir / f"lora_bundle_{fp_tag}.tar"
    if tar_path.is_file() and tar_path.stat().st_size > 1024:
        return tar_path
    tmp_tar = cache_dir / f"lora_bundle_{fp_tag}.tar.{os.getpid()}.tmp"
    with tarfile.open(tmp_tar, "w") as tf:
        for f in sorted(lora_dir.iterdir()):
            if f.is_file():
                tf.add(f, arcname=f.name)
    tmp_tar.replace(tar_path)
    return tar_path


def compute_dub_cache_digest(
    *,
    vid_digest: str,
    cast_mode_tag: str,
    steps: int,
    bed_volume: float | None,
    separate: bool,
    resolved_profile: str,
    global_total_cues: int,
    plan_obj_full: dict | None,
    lora_fingerprint: str = "base",
) -> str:
    """Compute stable cache digest for stitched dubbed audio."""
    cast_sig_src = ""
    if plan_obj_full is not None:
        cast_sig_src = json.dumps(
            {
                "map": sorted((plan_obj_full.get("speaker_to_archetype") or {}).items()),
                "locked": sorted(plan_obj_full.get("locked_speakers") or []),
                "deliveries": list(plan_obj_full.get("deliveries") or []),
            },
            sort_keys=True,
        )
    raw = (
        f"{vid_digest}|{cast_mode_tag}|{steps}|{bed_volume}|"
        f"{separate}|{resolved_profile}|{global_total_cues}|{cast_sig_src}|{lora_fingerprint}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _resolve_pixeldrain_api_key() -> str:
    return (
        read_env_value("PIXELDRAIN_API_KEY", DEFAULT_PIXELDRAIN_ENV)
        or read_env_value("PIXELDRAIN_API_KEY", DEFAULT_ENV_PATH)
        or os.environ.get("PIXELDRAIN_API_KEY")
        or ""
    ).strip()


def _probe_stage_url_ok(url: str) -> bool:
    try:
        res = subprocess.run(
            [
                "curl",
                "-fsSIL",
                "-A",
                "KhmerAutoDub/1.1",
                "--max-time",
                "6",
                url,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10.0,
        )
        return res.returncode == 0
    except Exception:
        return False


def _build_colab_mux_video_urls(
    local_source_vid: Path,
    raw_video_arg: str,
    cache_dir: Path,
) -> tuple[list[str], int | None]:
    """Build ordered reachable video URLs and expected size for Colab GPU muxing."""
    urls: list[str] = []
    expected_size: int | None = None

    public_base = (
        os.environ.get("AUTODUB_PUBLIC_URL")
        or read_env_value("AUTODUB_PUBLIC_URL", DEFAULT_ENV_PATH)
        or DEFAULT_PUBLIC_URL
    ).strip().rstrip("/")
    if (
        public_base
        and local_source_vid.is_file()
        and local_source_vid.parent.resolve() == cache_dir.resolve()
        and is_valid_mux_stage_filename(local_source_vid.name)
    ):
        admin_tok = read_env_value("AUTODUB_ADMIN_TOKEN", DEFAULT_ENV_PATH)
        sec = get_or_create_mux_stage_secret(cache_dir, admin_tok)
        exp, sig = sign_mux_stage_token(local_source_vid.name, sec)
        q_name = urllib.parse.quote(local_source_vid.name, safe="")
        stage_url = f"{public_base}/api/mux-stage/{q_name}?exp={exp}&sig={sig}"
        if _probe_stage_url_ok(stage_url):
            urls.append(stage_url)
            expected_size = local_source_vid.stat().st_size

    raw_url = str(raw_video_arg or "").strip()
    if is_direct_public_media_url(raw_url) and not probe_redirect_manifest(raw_url):
        if raw_url not in urls:
            urls.append(raw_url)

    return urls, expected_size


def prepare_mux_subtitles(
    *,
    srt_local: Path,
    tmp_dir: Path,
    max_seconds: float | None = None,
    autosub_key: str = "",
    warped_source_cue_map: dict[tuple[int, int], str] | None = None,
    asr_srt_path: Path | None = None,
    local_source_vid: Path | None = None,
    autosub_src_lang: str = "und",
    acoustic_diarize: dict | None = None,
) -> tuple[Path | None, Path | None, str]:
    """Prepare Khmer and original-language SRT files for embedding into output video."""
    cutoff_ms = int(max_seconds * 1000) if max_seconds is not None else None
    km_out: Path | None = None
    if srt_local.is_file() and srt_local.stat().st_size > 0:
        try:
            km_cues = load_subtitles(srt_local)
            if cutoff_ms is not None:
                km_cues = [c for c in km_cues if c.start_ms < cutoff_ms]
            if km_cues:
                km_out = tmp_dir / "mux_khmer.srt"
                _write_srt_from_cues([asdict(c) for c in km_cues], km_out)
        except Exception:
            km_out = None

    orig_rows: list[dict] = []
    if warped_source_cue_map:
        for (s_ms, e_ms), txt in sorted(warped_source_cue_map.items()):
            clean_txt = str(txt or "").strip()
            if clean_txt and e_ms > s_ms:
                orig_rows.append({"start_ms": int(s_ms), "end_ms": int(e_ms), "text": clean_txt})
    elif asr_srt_path is not None and asr_srt_path.is_file() and asr_srt_path.stat().st_size > 0:
        try:
            orig_rows = [asdict(c) for c in load_subtitles(asr_srt_path)]
        except Exception:
            orig_rows = []
    elif autosub_key:
        try:
            src_map = AutosubClient().export_source_cue_map(autosub_key)
            for (s_ms, e_ms), txt in sorted(src_map.items()):
                clean_txt = str(txt or "").strip()
                if clean_txt and e_ms > s_ms:
                    orig_rows.append({"start_ms": int(s_ms), "end_ms": int(e_ms), "text": clean_txt})
        except Exception:
            orig_rows = []

    if not orig_rows and local_source_vid is not None:
        for ext in (".sidecar.srt", ".sidecar.vtt"):
            sc = local_source_vid.with_name(f"{local_source_vid.name}{ext}")
            if sc.is_file() and sc.stat().st_size > 0:
                try:
                    sc_cues = load_subtitles(sc)
                    if sc_cues and not is_khmer_cues(sc_cues):
                        orig_rows = [asdict(c) for c in sc_cues]
                        break
                except Exception:
                    pass

    if cutoff_ms is not None and orig_rows:
        orig_rows = [r for r in orig_rows if int(r["start_ms"]) < cutoff_ms]

    orig_out: Path | None = None
    if orig_rows:
        orig_out = tmp_dir / "mux_original.srt"
        _write_srt_from_cues(orig_rows, orig_out)

    clean_src_lang = (autosub_src_lang or "").strip().lower()
    if clean_src_lang and clean_src_lang not in {"auto", "und"}:
        orig_sub_lang = resolve_source_language_codes(clean_src_lang)[2]
    elif isinstance(acoustic_diarize, dict) and acoustic_diarize.get("detected_language"):
        orig_sub_lang = resolve_source_language_codes(str(acoustic_diarize["detected_language"]))[2]
    elif orig_rows:
        ascii_alpha = 0
        total_alpha = 0
        for row in orig_rows:
            for ch in str(row.get("text") or ""):
                if ch.isalpha():
                    total_alpha += 1
                    if ch.isascii():
                        ascii_alpha += 1
        orig_sub_lang = "eng" if (total_alpha > 0 and (ascii_alpha / total_alpha) > 0.60) else "und"
    else:
        orig_sub_lang = "eng"

    return km_out, orig_out, orig_sub_lang


def _try_colab_gpu_mux(
    *,
    local_source_vid: Path,
    raw_video_arg: str,
    dub_audio_path: Path,
    out_local: Path,
    pool: ColabPool,
    colab_bin: str,
    session_base: str,
    colab_proxy: str,
    tmp_dir: Path,
    cache_dir: Path,
    max_seconds: float | None = None,
    max_bytes: int | None = None,
    upload_to_pixeldrain: bool = False,
    keep_output: bool = False,
    orig_audio_lang: str = "eng",
    khmer_srt_path: Path | None = None,
    orig_srt_path: Path | None = None,
    orig_sub_lang: str = "eng",
) -> dict[str, str] | None:
    """Mux re-encoded MP4 on a Free Colab T4 GPU (NVENC) and optionally upload directly to Pixeldrain."""
    direct_upload_video = (
        local_source_vid.is_file()
        and local_source_vid.stat().st_size <= COLAB_MUX_DIRECT_UPLOAD_MAX_BYTES
    )
    video_urls: list[str] = []
    expected_size: int | None = None
    if not direct_upload_video:
        video_urls, expected_size = _build_colab_mux_video_urls(
            local_source_vid, raw_video_arg, cache_dir
        )
        if not video_urls:
            raise RuntimeError("No Colab-reachable staging or direct URL available")

    pd_key = ""
    if upload_to_pixeldrain:
        pd_key = _resolve_pixeldrain_api_key()
        if not pd_key:
            raise RuntimeError("PIXELDRAIN_API_KEY not found")

    mux_session = f"{session_base}_mux"
    mux_profile = pool.allocate_session(
        colab_bin=colab_bin,
        session=mux_session,
        gpu="T4",
        fallback_proxy=colab_proxy,
        allow_free_fallback=True,
    )
    colab_env = mux_profile.build_env(fallback_proxy=colab_proxy, include_proxy=False)
    remote_dir = "/content/autodub_mux"
    try:
        setup_py = (
            "import os, shutil\n"
            f"shutil.rmtree({remote_dir!r}, ignore_errors=True)\n"
            f"os.makedirs({remote_dir!r}, exist_ok=True)\n"
        )
        run_colab(colab_bin, ["exec", "-s", mux_session], stdin_text=setup_py, env=colab_env)
        upload_file_chunked(
            colab_bin,
            mux_session,
            ROOT_DIR / "colab" / "mux_worker.py",
            f"{remote_dir}/mux_worker.py",
            tmp_dir,
            env=colab_env,
        )
        upload_file_chunked(
            colab_bin,
            mux_session,
            dub_audio_path,
            f"{remote_dir}/output_dub.mka",
            tmp_dir,
            env=colab_env,
        )
        mux_args = [
            "--dub-audio",
            f"{remote_dir}/output_dub.mka",
            "--output",
            f"{remote_dir}/output_mux.mp4",
            "--result-json",
            f"{remote_dir}/mux_result.json",
        ]
        if direct_upload_video:
            remote_vid = f"{remote_dir}/input_src.media"
            upload_file_chunked(
                colab_bin,
                mux_session,
                local_source_vid,
                remote_vid,
                tmp_dir,
                env=colab_env,
            )
            mux_args.extend(["--video-file", remote_vid])
        else:
            for vu in video_urls:
                mux_args.extend(["--video-url", vu])
            if expected_size is not None:
                mux_args.extend(["--expected-size", str(expected_size)])
        if max_seconds is not None:
            mux_args.extend(["--max-seconds", str(max_seconds)])
        if max_bytes is not None:
            mux_args.extend(["--max-bytes", str(max_bytes)])
        if orig_audio_lang:
            mux_args.extend(["--orig-audio-lang", orig_audio_lang])
        if orig_sub_lang:
            mux_args.extend(["--orig-sub-lang", orig_sub_lang])
        if khmer_srt_path is not None and khmer_srt_path.is_file() and khmer_srt_path.stat().st_size > 0:
            remote_km_srt = f"{remote_dir}/khmer.srt"
            upload_file_chunked(
                colab_bin,
                mux_session,
                khmer_srt_path,
                remote_km_srt,
                tmp_dir,
                env=colab_env,
            )
            mux_args.extend(["--khmer-srt", remote_km_srt])
        if orig_srt_path is not None and orig_srt_path.is_file() and orig_srt_path.stat().st_size > 0:
            remote_orig_srt = f"{remote_dir}/original.srt"
            upload_file_chunked(
                colab_bin,
                mux_session,
                orig_srt_path,
                remote_orig_srt,
                tmp_dir,
                env=colab_env,
            )
            mux_args.extend(["--orig-srt", remote_orig_srt])
        if upload_to_pixeldrain:
            mux_args.extend(
                [
                    "--upload-pixeldrain",
                    "--upload-name",
                    out_local.name,
                    "--delete-after-upload",
                ]
            )

        pd_env_line = f"runner_env['PIXELDRAIN_API_KEY'] = {pd_key!r}\n" if pd_key else ""
        runner_code = (
            "import os, subprocess, sys\n"
            "runner_env = os.environ.copy()\n"
            + pd_env_line
            + f"cmd = [sys.executable, '{remote_dir}/mux_worker.py', *{mux_args!r}]\n"
            "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=runner_env)\n"
            "assert proc.stdout is not None\n"
            "for line in proc.stdout:\n"
            "    print(line, end='', flush=True)\n"
            "rc = proc.wait()\n"
            "if rc != 0:\n"
            "    raise SystemExit(rc)\n"
        )
        run_colab_stream(
            colab_bin,
            ["exec", "-s", mux_session, "--timeout", "3600"],
            stdin_text=runner_code,
            env=colab_env,
        )

        res_local = tmp_dir / "mux_result.json"
        download_file_chunked(
            colab_bin,
            mux_session,
            f"{remote_dir}/mux_result.json",
            res_local,
            tmp_dir,
            env=colab_env,
        )
        res_obj = json.loads(res_local.read_text(encoding="utf-8"))
        enc_used = res_obj.get("encoder") or "unknown"
        out_bytes = int(res_obj.get("size_bytes") or 0)
        print(
            f"[mux] Colab mux complete ({enc_used}, {out_bytes / (1024 * 1024):.1f} MB)",
            flush=True,
        )

        if upload_to_pixeldrain and isinstance(res_obj.get("pixeldrain"), dict):
            pd_info = dict(res_obj["pixeldrain"])
            if keep_output and pd_info.get("id"):
                out_local.parent.mkdir(parents=True, exist_ok=True)
                subprocess.check_call(
                    [
                        "curl",
                        "-fsSL",
                        "-u",
                        f":{pd_key}",
                        "-o",
                        str(out_local),
                        f"https://pixeldrain.com/api/file/{pd_info['id']}",
                    ]
                )
            return pd_info

        download_file_chunked(
            colab_bin,
            mux_session,
            f"{remote_dir}/output_mux.mp4",
            out_local,
            tmp_dir,
            env=colab_env,
        )
        return None
    finally:
        safe_stop_colab_session(
            colab_bin,
            mux_session,
            colab_env,
            keep_backend=bool(mux_profile.adopted_endpoint),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Khmer AutoDub job on Colab T4 from VPS")
    parser.add_argument("--list-autosub", nargs="?", const="", default=None, help="List cached Khmer tracks from khmer-autosub-addon")
    parser.add_argument("--list-colab-pool", action="store_true", help="List configured Colab pool accounts and auth status")
    parser.add_argument("--add-colab-account", default=None, help="Authorize an additional Google account profile (e.g. acc2)")
    parser.add_argument("--paid", action="store_true", help="Mark added Colab account as a Paid/Pro account for on-demand L4/A100/G4")
    parser.add_argument("--remove-colab-account", nargs="+", default=None, help="Remove one or more named Colab pool account profiles (e.g. acc2 acc3)")
    parser.add_argument("--colab-proxy", default=None, help="Optional HTTPS proxy URL for Colab CLI traffic")
    parser.add_argument("--video", help="Local video file path or remote video URL")
    parser.add_argument("--srt", help="Local Khmer SRT/VTT path")
    parser.add_argument("--autosub-key", help="Export Khmer SRT directly from khmer-autosub-addon cache_key")
    parser.add_argument("--autosub-query", help="Export top matching Khmer SRT from khmer-autosub-addon by title/IMDb")
    parser.add_argument("--transcribe-first", action="store_true", help="Transcribe vocals on Colab T4 (Whisper + WavLM) and translate via AutoSub before dubbing")
    parser.add_argument("--subtitle-source", default="autosub", choices=list(VALID_SUBTITLE_SOURCES), help="Subtitle acquisition/sync mode (default: autosub)")
    parser.add_argument("--sync-sub", action="store_true", help="Force-sync external/cached AutoSub subtitles against video timeline before dubbing")
    parser.add_argument("--output", help="Local output file path (.mp4/.mkv/.mka)")
    parser.add_argument("--session", default="autodub", help="Colab session name")
    parser.add_argument("--gpu", default="T4", help="Colab GPU type (default: T4, or AUTO for Best -> T4)")
    parser.add_argument("--colab-account", default="", help="Pin Colab allocation to a specific pool profile (e.g. pro_chumlayan)")
    parser.add_argument("--fallback-free-t4", action="store_true", help="Auto-fallback Paid GPU (L4/A100/G4) to Free T4 Pool when unavailable")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--shard-cues", type=int, default=400, help="Auto-split jobs >450 cues or >40m into shards of N cues across Colab pool (0 disables)")
    parser.add_argument("--max-seconds", type=float, default=None, help="Only dub cues within first N seconds")
    parser.add_argument("--bed-volume", type=float, default=None, help="Override M&E background volume (default: 1.30 with --separate)")
    parser.add_argument("--audio-lang", default="eng", help="Preferred source audio language tag (default: eng)")
    parser.add_argument("--separate", action="store_true", help="Enable Demucs vocal/M&E separation")
    parser.add_argument("--auto-clone", action="store_true", help="Auto-clone original speakers per cue from vocals")
    parser.add_argument("--cast-diarize", action="store_true", help="Diarize speakers and lock native Khmer cast voices")
    parser.add_argument("--llm-cast", action="store_true", help="Tag character roles via LLM before synthesis")
    parser.add_argument("--no-audio-diarize", action="store_true", help="Skip pre-cast audio diarization hints before llm-cast")
    parser.add_argument("--clone-actors", action="store_true", help="Clone each character's own voice from clean original movie vocals")
    parser.add_argument("--cast-overrides", default=None, help="JSON object overriding speaker -> archetype mappings")
    parser.add_argument("--voice-profile", default="auto", choices=["auto", "animation", "human"], help="Select cloned studio voice bank")
    parser.add_argument("--media-id", default="", help="IMDb/media ID for auto-detecting Animation vs Human voice bank")
    parser.add_argument("--colab-full-video", action="store_true", help="Transfer/download full video inside Colab instead of VPS audio extraction")
    parser.add_argument("--no-colab-mux", action="store_true", help="Disable offloading video re-encode muxing to Free Colab T4 NVENC")
    parser.add_argument("--mount-drive", action="store_true", help="Mount Google Drive in Colab for HF/Demucs caching")
    parser.add_argument("--optimize", action="store_true", help="Enable torch.compile optimization in VoxCPM2")
    parser.add_argument("--lora-path", default="", help="Optional VoxCPM2 LoRA adapter directory (overrides VOXCPM_LORA_PATH / active default)")
    parser.add_argument("--no-lora", action="store_true", help="Disable active VoxCPM2 LoRA adapter and use base model")
    parser.add_argument("--resume", action="store_true", help="Reuse cached cue WAVs in remote work-dir")
    parser.add_argument("--upload-pixeldrain", action="store_true")
    parser.add_argument("--keep-output", action="store_true", help="Keep local dubbed file in build/jobs after Pixeldrain upload")
    parser.add_argument("--colab-bin", default=os.environ.get("COLAB_BIN", DEFAULT_COLAB_BIN))
    args = parser.parse_args()
    args.gpu = (args.gpu or "T4").strip().upper() or "T4"
    colab_proxy = (
        args.colab_proxy
        or os.environ.get("COLAB_HTTPS_PROXY")
        or read_env_value("COLAB_HTTPS_PROXY", DEFAULT_ENV_PATH)
    )
    pool = ColabPool()

    if args.list_colab_pool:
        profiles = pool.list_profiles()
        dup_map = find_duplicate_emails(profiles)
        for prof in profiles:
            dup_of = dup_map.get(prof.name, "")
            dup_suffix = f" | DUPLICATE_OF={dup_of}" if dup_of else ""
            print(
                f"{prof.name:16s} | tier={prof.tier:4s} | auth={prof.is_authenticated()} | "
                f"email={prof.email or '-'} | "
                f"proxy={prof.proxy_url or colab_proxy or '-'}{dup_suffix}"
            )
        return

    if args.add_colab_account:
        prof = pool.register_account(
            args.add_colab_account,
            args.colab_bin,
            proxy_url=colab_proxy,
            tier="paid" if args.paid else "",
        )
        print(
            f"Profile '{prof.name}' tier={prof.tier} authenticated={prof.is_authenticated()} "
            f"email={prof.email or '-'} ({prof.keyring_path()})"
        )
        return

    if args.remove_colab_account:
        for acct in args.remove_colab_account:
            removed = pool.remove_account(acct)
            status = "removed" if removed else "not found"
            print(f"Profile '{acct}' {status}")
        return

    if args.list_autosub is not None:
        list_autosub_tracks(args.list_autosub)
        return

    if not args.video or not args.output:
        parser.error("--video and --output are required unless using --list-autosub")

    with tempfile.TemporaryDirectory() as tmp_str, contextlib.ExitStack() as cache_stack:
        tmp_dir = Path(tmp_str)
        out_local = Path(args.output).resolve()
        out_local.parent.mkdir(parents=True, exist_ok=True)
        cleanup_stale_files(DEFAULT_CACHE_DIR, out_local.parent)
        use_vps_audio_flow = (
            not args.colab_full_video
            and bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
        )

        local_source_vid: Path | None = None
        downloaded_source_temp = False
        stream_audio_lang, whisper_lang, autosub_src_lang = resolve_source_language_codes(args.audio_lang)
        local_audio_m4a: Path | None = None
        vid_digest = ""
        asr_srt_path_used: Path | None = None
        if use_vps_audio_flow:
            if Path(args.video).exists():
                local_source_vid = Path(args.video).resolve()
            else:
                local_source_vid = _cached_source_path(args.video, DEFAULT_CACHE_DIR)
                with file_lock(DEFAULT_CACHE_DIR / f".dl_{local_source_vid.name}.lock"):
                    print(
                        f"[video] Downloading source video on VPS (resumable) -> {local_source_vid.name}",
                        flush=True,
                    )
                    download_with_resume(args.video, local_source_vid)
                downloaded_source_temp = True
            vid_digest = hashlib.sha256(
                f"{local_source_vid.name}|{stream_audio_lang}|{args.max_seconds}".encode("utf-8")
            ).hexdigest()[:16]
            cache_stack.enter_context(
                file_lock(DEFAULT_CACHE_DIR / f".use_{vid_digest}.lock", shared=True)
            )
            cached_audio_m4a = DEFAULT_CACHE_DIR / f"audio_{vid_digest}.m4a"
            if is_complete_media_file(cached_audio_m4a):
                print(
                    f"[audio] Reusing extracted audio cache: {cached_audio_m4a.name} "
                    f"({cached_audio_m4a.stat().st_size / 1e6:.1f} MB)",
                    flush=True,
                )
                local_audio_m4a = cached_audio_m4a
            else:
                with file_lock(DEFAULT_CACHE_DIR / ".local_ffmpeg.lock"):
                    if is_complete_media_file(cached_audio_m4a):
                        print(
                            f"[audio] Reusing extracted audio cache: {cached_audio_m4a.name} "
                            f"({cached_audio_m4a.stat().st_size / 1e6:.1f} MB)",
                            flush=True,
                        )
                    else:
                        audio_map = extract_audio_flac(
                            local_source_vid,
                            cached_audio_m4a,
                            audio_lang=stream_audio_lang,
                            max_seconds=args.max_seconds,
                        )
                        audio_mb = cached_audio_m4a.stat().st_size / (1024 * 1024)
                        print(
                            f"[audio] Extracted {audio_map} -> {cached_audio_m4a.name} ({audio_mb:.1f} MB)",
                            flush=True,
                        )
                local_audio_m4a = cached_audio_m4a

        acoustic_diarize: dict | None = None
        resolved_autosub_key = args.autosub_key
        warped_source_cue_map: dict[tuple[int, int], str] | None = None
        allow_shared_cast_plan = True
        effective_sub_source = (
            "transcribe"
            if args.transcribe_first
            else ("autosub-sync" if args.sync_sub and args.subtitle_source == "autosub" else args.subtitle_source)
        )
        run_asr_fallback = False
        srt_local: Path | None = None

        if args.srt:
            srt_local = resolve_subtitle_file(args, tmp_dir)
        elif effective_sub_source in VIDEO_LOCKED_SUBTITLE_SOURCES:
            if local_source_vid is None:
                raise RuntimeError(f"--subtitle-source {effective_sub_source} requires VPS FFmpeg/ffprobe video access")
            _wp, story_ctx = _build_metadata_hints(
                args.media_id, args.autosub_query or Path(args.video).stem
            )
            sync_res = resolve_video_synced_khmer_srt(
                video_path=local_source_vid,
                audio_path=local_audio_m4a,
                subtitle_source=effective_sub_source,
                media_id=args.media_id,
                autosub_key=args.autosub_key or "",
                autosub_query=args.autosub_query or "",
                audio_lang=args.audio_lang,
                max_seconds=args.max_seconds,
                tmp_dir=tmp_dir,
                cache_dir=DEFAULT_CACHE_DIR,
                story_ctx=story_ctx,
            )
            if sync_res is not None:
                srt_local = Path(sync_res["srt_path"])
                resolved_autosub_key = str(sync_res.get("autosub_key") or "")
                if sync_res.get("was_warped_in_place"):
                    allow_shared_cast_plan = False
                    warped_source_cue_map = sync_res.get("source_cue_map") or {}
            else:
                print(
                    "[sub-sync] No embedded or external subtitles found; falling back to Colab Whisper ASR...",
                    flush=True,
                )
                run_asr_fallback = True

        if srt_local is None and ((effective_sub_source == "transcribe" and not args.autosub_key) or run_asr_fallback):
            if local_audio_m4a is None:
                raise RuntimeError("--transcribe-first requires VPS FFmpeg/ffprobe audio extraction")
            whisper_prompt, story_ctx = _build_metadata_hints(
                args.media_id, args.autosub_query or Path(args.video).stem
            )
            asr_srt_path, acoustic_diarize = _run_colab_asr(
                audio_m4a=local_audio_m4a,
                vid_digest=vid_digest,
                pool=pool,
                args=args,
                colab_proxy=colab_proxy,
                tmp_dir=tmp_dir,
                cache_dir=DEFAULT_CACHE_DIR,
                whisper_prompt=whisper_prompt,
                whisper_lang=whisper_lang,
            )
            asr_srt_path_used = asr_srt_path
            asr_text = asr_srt_path.read_text(encoding="utf-8")
            detected_iso = str((acoustic_diarize or {}).get("detected_language") or "").strip().lower()
            if autosub_src_lang == "und" and detected_iso:
                _, _, autosub_src_lang = resolve_source_language_codes(detected_iso)
            base_media = (args.media_id or "").strip() or (args.autosub_query or "").strip() or vid_digest
            safe_asr_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", base_media).strip("_")[:80] or vid_digest
            media_target = f"asr:{safe_asr_slug}"
            client = AutosubClient()
            resolved_autosub_key = client.ensure_khmer_subtitle(
                media_id=media_target,
                media_type="movie",
                progress_cb=lambda line: print(line, flush=True),
                srt_text=asr_text,
                story=story_ctx,
                skip_cache=True,
                lang=autosub_src_lang,
            )
            srt_local = tmp_dir / "autosub_transcribed.km.srt"
            srt_local.write_text(client.export_subtitle(resolved_autosub_key, ext="srt"), encoding="utf-8")
            print(f"[autosub] Translated Whisper SRT -> key={resolved_autosub_key}", flush=True)
        elif srt_local is None:
            srt_local = resolve_subtitle_file(args, tmp_dir)

        cast_plan_local: Path | None = None
        if args.llm_cast:
            if (
                acoustic_diarize is None
                and local_audio_m4a is not None
                and not args.no_audio_diarize
            ):
                try:
                    acoustic_diarize = _run_colab_diarize(
                        audio_m4a=local_audio_m4a,
                        srt_local=srt_local,
                        max_seconds=args.max_seconds,
                        vid_digest=vid_digest,
                        pool=pool,
                        args=args,
                        colab_proxy=colab_proxy,
                        tmp_dir=tmp_dir,
                        cache_dir=DEFAULT_CACHE_DIR,
                    )
                except Exception as exc:
                    print(
                        f"[diarize] Warning: pre-cast audio diarization skipped ({exc}); continuing with text-only llm-cast",
                        flush=True,
                    )
            parsed_overrides = None
            if args.cast_overrides:
                parsed_overrides = json.loads(args.cast_overrides)
                if not isinstance(parsed_overrides, dict):
                    raise ValueError("--cast-overrides must be a JSON object")
            cast_plan_local = load_or_build_cast_plan(
                srt_local=srt_local,
                title_hint=args.autosub_query or args.media_id or Path(args.video).stem,
                max_seconds=args.max_seconds,
                cache_dir=DEFAULT_CACHE_DIR,
                out_path=tmp_dir / "cast_plan.json",
                autosub_key=resolved_autosub_key,
                cast_overrides=parsed_overrides,
                media_id=args.media_id,
                acoustic_diarize=acoustic_diarize,
                source_cue_map_override=warped_source_cue_map,
                allow_shared_plan=allow_shared_cast_plan,
            )

        remote_dir = "/content/autodub"
        remote_srt = f"{remote_dir}/input{srt_local.suffix}"
        uploads: list[tuple[Path, str]] = [
            (SRC_DIR / "media_utils.py", f"{remote_dir}/src/media_utils.py"),
            (SRC_DIR / "srt_utils.py", f"{remote_dir}/src/srt_utils.py"),
            (SRC_DIR / "khmer_text.py", f"{remote_dir}/src/khmer_text.py"),
            (ROOT_DIR / "colab" / "diarizer.py", f"{remote_dir}/diarizer.py"),
            (ROOT_DIR / "colab" / "dub_worker.py", f"{remote_dir}/dub_worker.py"),
        ]
        resolved_profile = resolve_voice_profile(
            requested=args.voice_profile,
            media_id=args.media_id,
            title=args.autosub_query or Path(args.video).stem,
        )
        bank_root = ROOT_DIR / "colab" / "voice_bank"
        profile_bank = bank_root / resolved_profile
        voice_bank_dir = profile_bank if (profile_bank.is_dir() and any(profile_bank.glob("*.wav"))) else bank_root
        vb_bundle = build_voice_bank_bundle(voice_bank_dir, bank_root, DEFAULT_CACHE_DIR)
        if vb_bundle is not None:
            print(
                f"[cast] Bundling '{resolved_profile}' voice bank + all candidates ({vb_bundle.stat().st_size / (1024 * 1024):.1f} MB)",
                flush=True,
            )
            uploads.append((vb_bundle, f"{remote_dir}/voice_bank_bundle.tar"))

        active_lora_dir = resolve_active_lora_dir(args.lora_path, no_lora=bool(args.no_lora))
        lora_fingerprint = compute_lora_fingerprint(active_lora_dir)
        lora_bundle = build_lora_bundle(active_lora_dir, DEFAULT_CACHE_DIR)
        if lora_bundle is not None:
            print(
                f"[tts] Bundling VoxCPM2 KHDiamond LoRA ({lora_fingerprint}, {lora_bundle.stat().st_size / (1024 * 1024):.1f} MB)",
                flush=True,
            )
            uploads.append((lora_bundle, f"{remote_dir}/lora_bundle.tar"))

        deferred_cleanup: list[Path] = []
        if use_vps_audio_flow:
            assert local_audio_m4a is not None
            cached_audio_m4a = local_audio_m4a

            plan_obj_full: dict | None = None
            if cast_plan_local is not None:
                plan_obj_full = json.loads(cast_plan_local.read_text(encoding="utf-8"))
                base_cues = list(plan_obj_full.get("cues") or [])
            else:
                base_cues = [asdict(c) for c in load_subtitles(srt_local)]
                if args.max_seconds is not None:
                    cutoff_ms = int(args.max_seconds * 1000)
                    base_cues = [c for c in base_cues if int(c["start_ms"]) < cutoff_ms]

            total_dur_ms = probe_media_duration_ms(local_audio_m4a)
            global_total_cues = len(base_cues)
            cast_mode_tag = (
                "clone-actors"
                if args.clone_actors
                else ("llm-cast" if args.llm_cast else ("cast-diarize" if args.cast_diarize else "auto-clone"))
            )
            shard_digest = compute_dub_cache_digest(
                vid_digest=vid_digest,
                cast_mode_tag=cast_mode_tag,
                steps=args.steps,
                bed_volume=args.bed_volume,
                separate=bool(args.separate),
                resolved_profile=resolved_profile,
                global_total_cues=global_total_cues,
                plan_obj_full=plan_obj_full,
                lora_fingerprint=lora_fingerprint,
            )
            stitched_dub_cache = DEFAULT_CACHE_DIR / f"dub_{shard_digest}.mka"

            if is_complete_media_file(stitched_dub_cache):
                print(
                    f"[tts] Synthesized {global_total_cues}/{global_total_cues} cues (cached)",
                    flush=True,
                )
                print(
                    f"[mux] Reusing completed dubbed audio cache: {stitched_dub_cache.name}",
                    flush=True,
                )
                colab_download_target = stitched_dub_cache
            else:
                pre_allocated_profile: ColabProfile | None = None
                effective_gpu = args.gpu
                if args.gpu in {"AUTO", "L4", "A100", "G4", "H100"}:
                    try:
                        pre_allocated_profile = pool.allocate_session(
                            colab_bin=args.colab_bin,
                            session=args.session,
                            gpu=args.gpu,
                            wait_cycles=1,
                            fallback_proxy=colab_proxy,
                            allow_free_fallback=False,
                            account=args.colab_account,
                        )
                        effective_gpu = pre_allocated_profile.adopted_gpu or args.gpu
                        args.gpu = effective_gpu
                    except RuntimeError:
                        if not (args.fallback_free_t4 or args.gpu == "AUTO"):
                            raise
                        print(
                            f"[pool] Paid {args.gpu} unavailable; auto-falling back to Free T4 Pool (safe multi-shard mode)...",
                            flush=True,
                        )
                        args.gpu = "T4"
                        effective_gpu = "T4"

                shard_outputs: list[Path] = []
                try:
                    shard_max_cues = args.shard_cues
                    shard_min_cues = 450
                    shard_min_dur_ms = 2_400_000
                    if args.shard_cues == 400:
                        if effective_gpu == "L4":
                            shard_max_cues, shard_min_cues, shard_min_dur_ms = 900, 950, 6_600_000
                        elif effective_gpu in {"A100", "G4", "H100"}:
                            shard_max_cues, shard_min_cues, shard_min_dur_ms = 1400, 1450, 10_800_000
                    shards = plan_dub_shards(
                        base_cues,
                        total_duration_ms=total_dur_ms,
                        max_cues_per_shard=shard_max_cues,
                        min_cues_to_shard=shard_min_cues,
                        min_duration_ms_to_shard=shard_min_dur_ms,
                    )

                    has_actor_clips = False
                    ac_m4a_local = tmp_dir / "actor_clips.m4a"
                    ac_json_local = tmp_dir / "actor_clips.json"
                    if len(shards) > 1 and plan_obj_full is not None and (args.llm_cast or args.clone_actors):
                        has_actor_clips = build_global_actor_clips(
                            local_audio_m4a,
                            base_cues,
                            list(plan_obj_full.get("speakers") or []),
                            ac_m4a_local,
                            ac_json_local,
                        )
                        if has_actor_clips:
                            print(
                                f"[cast] Built cross-shard actor reference bundle ({ac_m4a_local.stat().st_size / 1024:.0f} KB)",
                                flush=True,
                            )

                    if len(shards) > 1:
                        print(
                            f"[shard] Splitting {global_total_cues} cues across {len(shards)} safe Colab {effective_gpu} shards "
                            f"(~{max(1, global_total_cues // len(shards))} cues/shard)",
                            flush=True,
                        )

                    cross_shard_cand_locks: dict[str, str] = {}
                    global_speaker_counts: dict[str, int] = (
                        dict(Counter(plan_obj_full.get("speakers") or []))
                        if plan_obj_full is not None
                        else {}
                    )

                    for s_idx, sh in enumerate(shards):
                        shard_num = s_idx + 1
                        shard_cache = (
                            DEFAULT_CACHE_DIR
                            / f"shard_{shard_digest}_{shard_num:02d}_of_{len(shards):02d}.mka"
                        )
                        if len(shards) > 1 and is_complete_media_file(shard_cache):
                            print(
                                f"[shard] Reusing completed shard {shard_num}/{len(shards)}: {shard_cache.name}",
                                flush=True,
                            )
                            shard_outputs.append(shard_cache)
                            continue

                        if len(shards) == 1:
                            shard_audio_p = local_audio_m4a
                            shard_srt_p = srt_local
                            shard_plan_p = cast_plan_local
                            shard_out_p = tmp_dir / "output_dub.mka"
                        else:
                            sh_start_ms = int(sh["start_ms"])
                            sh_end_ms = int(sh["end_ms"])
                            cue_lo = int(sh["cue_start"])
                            cue_hi = int(sh["cue_end"])
                            shard_audio_p = tmp_dir / f"shard_audio_{shard_num:02d}.m4a"
                            slice_audio_segment(
                                local_audio_m4a,
                                shard_audio_p,
                                start_seconds=sh_start_ms / 1000.0,
                                duration_seconds=(sh_end_ms - sh_start_ms) / 1000.0,
                            )
                            shifted_cues = [
                                {
                                    "index": k + 1,
                                    "start_ms": max(0, int(c["start_ms"]) - sh_start_ms),
                                    "end_ms": max(max(0, int(c["start_ms"]) - sh_start_ms) + 50, int(c["end_ms"]) - sh_start_ms),
                                    "text": c["text"],
                                }
                                for k, c in enumerate(base_cues[cue_lo:cue_hi])
                            ]
                            shard_srt_p = tmp_dir / f"shard_{shard_num:02d}.srt"
                            _write_srt_from_cues(shifted_cues, shard_srt_p)
                            shard_plan_p = None
                            if plan_obj_full is not None:
                                merged_arch = {
                                    **(plan_obj_full.get("speaker_to_archetype") or {}),
                                    **cross_shard_cand_locks,
                                }
                                merged_locks = list(
                                    dict.fromkeys(
                                        list(plan_obj_full.get("locked_speakers") or [])
                                        + list(cross_shard_cand_locks.keys())
                                    )
                                )
                                shard_plan_p = tmp_dir / f"shard_cast_{shard_num:02d}.json"
                                shard_plan_p.write_text(
                                    json.dumps(
                                        {
                                            "cues": shifted_cues,
                                            "speakers": (plan_obj_full.get("speakers") or [])[cue_lo:cue_hi],
                                            "speaker_to_archetype": merged_arch,
                                            "locked_speakers": merged_locks,
                                            "speaker_ages": plan_obj_full.get("speaker_ages") or {},
                                            "speaker_genders": plan_obj_full.get("speaker_genders") or {},
                                            "speaker_audio_ages": plan_obj_full.get("speaker_audio_ages") or {},
                                            "speaker_audio_genders": plan_obj_full.get("speaker_audio_genders") or {},
                                            "global_speaker_counts": global_speaker_counts,
                                            "deliveries": (plan_obj_full.get("deliveries") or [])[cue_lo:cue_hi],
                                        },
                                        ensure_ascii=False,
                                    ),
                                    encoding="utf-8",
                                )
                            shard_out_p = shard_cache

                        shard_uploads = [
                            *uploads,
                            (shard_srt_p, remote_srt),
                            (shard_audio_p, f"{remote_dir}/input_audio.m4a"),
                        ]
                        if shard_plan_p is not None:
                            shard_uploads.append((shard_plan_p, f"{remote_dir}/cast_plan.json"))
                        if has_actor_clips:
                            shard_uploads.append((ac_m4a_local, f"{remote_dir}/actor_clips.m4a"))
                            shard_uploads.append((ac_json_local, f"{remote_dir}/actor_clips.json"))

                        last_shard_exc: Exception | None = None
                        for attempt in range(2):
                            use_pre = attempt == 0 and pre_allocated_profile is not None
                            shard_session = (
                                args.session
                                if (len(shards) == 1 or use_pre)
                                else f"{args.session}_s{shard_num}"
                            )
                            if use_pre:
                                assert pre_allocated_profile is not None
                                active_profile: ColabProfile = pre_allocated_profile
                                pre_allocated_profile = None
                            else:
                                active_profile = pool.allocate_session(
                                    colab_bin=args.colab_bin,
                                    session=shard_session,
                                    gpu=args.gpu,
                                    fallback_proxy=colab_proxy,
                                    start_offset=s_idx + attempt,
                                    allow_free_fallback=bool(args.fallback_free_t4 or args.gpu == "AUTO"),
                                    account=args.colab_account,
                                )
                            colab_env = active_profile.build_env(fallback_proxy=colab_proxy, include_proxy=False)
                            try:
                                if args.mount_drive:
                                    run_colab(args.colab_bin, ["drivemount", "-s", shard_session], env=colab_env)
                                clean_ws = (
                                    "shutil.rmtree('/content/autodub', ignore_errors=True)\n"
                                    if not args.resume
                                    else ""
                                )
                                setup_py = (
                                    "import os, shutil\n"
                                    + clean_ws
                                    + "os.makedirs('/content/autodub/src', exist_ok=True)\n"
                                    + "os.makedirs('/content/autodub/voice_bank/candidates', exist_ok=True)\n"
                                )
                                run_colab(args.colab_bin, ["exec", "-s", shard_session], stdin_text=setup_py, env=colab_env)
                                for local_p, remote_p in shard_uploads:
                                    upload_file_chunked(
                                        args.colab_bin,
                                        shard_session,
                                        local_p,
                                        remote_p,
                                        tmp_dir,
                                        env=colab_env,
                                    )
                                worker_args = [
                                    "--video",
                                    f"{remote_dir}/input_audio.m4a",
                                    "--srt",
                                    remote_srt,
                                    "--output",
                                    f"{remote_dir}/output_dub.mka",
                                    "--steps",
                                    str(args.steps),
                                    "--audio-lang",
                                    stream_audio_lang,
                                    "--voice-profile",
                                    resolved_profile,
                                ]
                                if len(shards) == 1 and args.max_seconds is not None:
                                    worker_args.extend(["--max-seconds", str(args.max_seconds)])
                                if args.bed_volume is not None:
                                    worker_args.extend(["--bed-volume", str(args.bed_volume)])
                                if shard_plan_p is not None:
                                    worker_args.extend(["--cast-plan", f"{remote_dir}/cast_plan.json"])
                                if has_actor_clips:
                                    worker_args.extend([
                                        "--actor-clips-audio",
                                        f"{remote_dir}/actor_clips.m4a",
                                        "--actor-clips-meta",
                                        f"{remote_dir}/actor_clips.json",
                                    ])
                                if lora_bundle is not None:
                                    worker_args.extend(["--lora-path", f"{remote_dir}/lora_adapter"])
                                for flag, enabled in (
                                    ("--separate", args.separate),
                                    ("--auto-clone", args.auto_clone),
                                    ("--cast-diarize", args.cast_diarize),
                                    ("--clone-actors", args.clone_actors),
                                    ("--optimize", args.optimize),
                                    ("--resume", args.resume),
                                ):
                                    if enabled:
                                        worker_args.append(flag)

                                hf_token = (os.environ.get("HF_TOKEN") or read_env_value("HF_TOKEN", DEFAULT_ENV_PATH) or "").strip()
                                hf_env_lines = (
                                    f"runner_env['HF_TOKEN'] = {hf_token!r}\n"
                                    f"runner_env['HUGGINGFACE_HUB_TOKEN'] = {hf_token!r}\n"
                                    if hf_token
                                    else ""
                                )
                                runner_code = (
                                    "import os, subprocess, sys, tarfile\n"
                                    f"bundle_p = '{remote_dir}/voice_bank_bundle.tar'\n"
                                    "if os.path.exists(bundle_p):\n"
                                    f"    with tarfile.open(bundle_p, 'r') as tf:\n"
                                    f"        tf.extractall('{remote_dir}/voice_bank')\n"
                                    "    os.remove(bundle_p)\n"
                                    f"lora_p = '{remote_dir}/lora_bundle.tar'\n"
                                    "if os.path.exists(lora_p):\n"
                                    f"    os.makedirs('{remote_dir}/lora_adapter', exist_ok=True)\n"
                                    "    with tarfile.open(lora_p, 'r') as tf:\n"
                                    f"        tf.extractall('{remote_dir}/lora_adapter')\n"
                                    "    os.remove(lora_p)\n"
                                    "runner_env = os.environ.copy()\n"
                                    + hf_env_lines
                                    + f"cmd = [sys.executable, '{remote_dir}/dub_worker.py', *{worker_args!r}]\n"
                                    "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=runner_env)\n"
                                    "assert proc.stdout is not None\n"
                                    "for line in proc.stdout:\n"
                                    "    print(line, end='', flush=True)\n"
                                    "rc = proc.wait()\n"
                                    "if rc != 0:\n"
                                    "    raise SystemExit(rc)\n"
                                )
                                if len(shards) > 1:
                                    print(
                                        f"[shard] Running shard {shard_num}/{len(shards)} "
                                        f"(cues {int(sh['cue_start']) + 1}..{int(sh['cue_end'])} / {global_total_cues}) "
                                        f"on '{active_profile.name}'...",
                                        flush=True,
                                    )
                                run_colab_stream(
                                    args.colab_bin,
                                    ["exec", "-s", shard_session, "--timeout", "3600"],
                                    stdin_text=runner_code,
                                    env=colab_env,
                                    cue_offset=int(sh["cue_start"]),
                                    global_total_cues=global_total_cues if len(shards) > 1 else None,
                                )
                                dl_tmp = tmp_dir / f"dl_shard_{shard_num:02d}.mka"
                                download_file_chunked(
                                    args.colab_bin,
                                    shard_session,
                                    f"{remote_dir}/output_dub.mka",
                                    dl_tmp,
                                    tmp_dir,
                                    env=colab_env,
                                )
                                shard_out_p.parent.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(dl_tmp), str(shard_out_p))
                                if len(shards) > 1 and plan_obj_full is not None and not args.clone_actors:
                                    cast_tmp = tmp_dir / f"resolved_cast_{shard_num:02d}.json"
                                    try:
                                        download_file_chunked(
                                            args.colab_bin,
                                            shard_session,
                                            f"{remote_dir}/resolved_cast_map.json",
                                            cast_tmp,
                                            tmp_dir,
                                            env=colab_env,
                                        )
                                        raw_cast = json.loads(cast_tmp.read_text(encoding="utf-8"))
                                        if isinstance(raw_cast, dict):
                                            for k_spk, v_cand in raw_cast.items():
                                                if isinstance(v_cand, str) and v_cand.startswith("cand:"):
                                                    cross_shard_cand_locks.setdefault(str(k_spk), v_cand)
                                    except Exception:
                                        pass
                                last_shard_exc = None
                                break
                            except Exception as exc:
                                last_shard_exc = exc
                                print(
                                    f"[shard] Shard {shard_num}/{len(shards)} attempt {attempt + 1}/2 failed ({exc}); "
                                    + ("rotating to next Colab account..." if attempt == 0 else "aborting."),
                                    flush=True,
                                )
                            finally:
                                safe_stop_colab_session(
                                    args.colab_bin,
                                    shard_session,
                                    colab_env,
                                    keep_backend=bool(active_profile.adopted_endpoint),
                                )

                        if last_shard_exc is not None:
                            raise last_shard_exc
                        shard_outputs.append(shard_out_p)
                        if len(shards) > 1:
                            shard_audio_p.unlink(missing_ok=True)
                finally:
                    if pre_allocated_profile is not None:
                        safe_stop_colab_session(
                            args.colab_bin,
                            args.session,
                            pre_allocated_profile.build_env(fallback_proxy=colab_proxy, include_proxy=False),
                            keep_backend=bool(pre_allocated_profile.adopted_endpoint),
                        )

                DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                tmp_joined = DEFAULT_CACHE_DIR / f".tmp_dub_{shard_digest}.mka"
                tmp_joined.unlink(missing_ok=True)
                try:
                    if len(shard_outputs) > 1:
                        print(f"[mux] Joining {len(shard_outputs)} dubbed audio shards...", flush=True)
                        concat_audio_segments(shard_outputs, tmp_joined)
                    else:
                        shutil.move(str(shard_outputs[0]), str(tmp_joined))
                    tmp_joined.replace(stitched_dub_cache)
                finally:
                    tmp_joined.unlink(missing_ok=True)
                for sp in shard_outputs:
                    if sp != stitched_dub_cache:
                        sp.unlink(missing_ok=True)
                colab_download_target = stitched_dub_cache

            assert local_source_vid is not None
            km_mux_srt, orig_mux_srt, orig_sub_lang = prepare_mux_subtitles(
                srt_local=srt_local,
                tmp_dir=tmp_dir,
                max_seconds=args.max_seconds,
                autosub_key=resolved_autosub_key or "",
                warped_source_cue_map=warped_source_cue_map,
                asr_srt_path=asr_srt_path_used,
                local_source_vid=local_source_vid,
                autosub_src_lang=autosub_src_lang,
                acoustic_diarize=acoustic_diarize,
            )
            max_pd_bytes = PIXELDRAIN_SAFE_MAX_BYTES if args.upload_pixeldrain else None
            need_reencode, mux_reason = needs_video_reencode(
                local_source_vid,
                out_local,
                dub_audio_path=colab_download_target,
                max_bytes=max_pd_bytes,
            )
            pre_uploaded_pd: dict[str, str] | None = None
            muxed_remotely = False
            if need_reencode and not args.no_colab_mux:
                print(
                    f"[mux] Video re-encode required ({mux_reason}); offloading to Free Colab T4 NVENC...",
                    flush=True,
                )
                try:
                    pre_uploaded_pd = _try_colab_gpu_mux(
                        local_source_vid=local_source_vid,
                        raw_video_arg=args.video,
                        dub_audio_path=colab_download_target,
                        out_local=out_local,
                        pool=pool,
                        colab_bin=args.colab_bin,
                        session_base=args.session,
                        colab_proxy=colab_proxy,
                        tmp_dir=tmp_dir,
                        cache_dir=DEFAULT_CACHE_DIR,
                        max_seconds=args.max_seconds,
                        max_bytes=max_pd_bytes,
                        upload_to_pixeldrain=bool(args.upload_pixeldrain),
                        keep_output=bool(args.keep_output),
                        orig_audio_lang=stream_audio_lang or args.audio_lang,
                        khmer_srt_path=km_mux_srt,
                        orig_srt_path=orig_mux_srt,
                        orig_sub_lang=orig_sub_lang,
                    )
                    muxed_remotely = True
                except Exception as exc:
                    print(
                        f"[mux] Colab GPU mux unavailable ({exc}); falling back to local VPS FFmpeg mux...",
                        flush=True,
                    )

            if not muxed_remotely:
                print(f"[mux] Muxing dubbed audio + original audio & subtitles -> {out_local}", flush=True)
                with file_lock(DEFAULT_CACHE_DIR / ".local_ffmpeg.lock"):
                    mux_dubbed_media(
                        video_path=local_source_vid,
                        dub_audio_path=colab_download_target,
                        out_path=out_local,
                        max_seconds=args.max_seconds,
                        max_bytes=max_pd_bytes,
                        orig_audio_lang=stream_audio_lang or args.audio_lang,
                        khmer_srt_path=km_mux_srt,
                        orig_srt_path=orig_mux_srt,
                        orig_sub_lang=orig_sub_lang,
                    )
            deferred_cleanup.extend(
                [
                    stitched_dub_cache,
                    cached_audio_m4a,
                    DEFAULT_CACHE_DIR / f"asr_{vid_digest}.srt",
                    DEFAULT_CACHE_DIR / f"asr_diarize_{vid_digest}.json",
                ]
            )
            if downloaded_source_temp:
                deferred_cleanup.append(local_source_vid)
        else:
            pre_uploaded_pd = None
            is_local_video = Path(args.video).exists()
            remote_video = (
                f"{remote_dir}/input{Path(args.video).suffix}"
                if is_local_video
                else args.video
            )
            remote_out = f"{remote_dir}/output{out_local.suffix}"
            colab_download_target = out_local
            full_uploads = [*uploads, (srt_local, remote_srt)]
            if cast_plan_local is not None:
                full_uploads.append((cast_plan_local, f"{remote_dir}/cast_plan.json"))
            if is_local_video:
                full_uploads.append((Path(args.video).resolve(), remote_video))

            active_profile = pool.allocate_session(
                colab_bin=args.colab_bin,
                session=args.session,
                gpu=args.gpu,
                fallback_proxy=colab_proxy,
                allow_free_fallback=bool(args.fallback_free_t4 or args.gpu == "AUTO"),
                account=args.colab_account,
            )
            colab_env = active_profile.build_env(fallback_proxy=colab_proxy, include_proxy=False)
            try:
                if args.mount_drive:
                    run_colab(args.colab_bin, ["drivemount", "-s", args.session], env=colab_env)
                clean_ws = (
                    "shutil.rmtree('/content/autodub', ignore_errors=True)\n"
                    if not args.resume
                    else ""
                )
                setup_py = (
                    "import os, shutil\n"
                    + clean_ws
                    + "os.makedirs('/content/autodub/src', exist_ok=True)\n"
                    + "os.makedirs('/content/autodub/voice_bank/candidates', exist_ok=True)\n"
                )
                run_colab(args.colab_bin, ["exec", "-s", args.session], stdin_text=setup_py, env=colab_env)
                for local_p, remote_p in full_uploads:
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
                    stream_audio_lang,
                    "--voice-profile",
                    resolved_profile,
                ]
                if args.max_seconds is not None:
                    worker_args.extend(["--max-seconds", str(args.max_seconds)])
                if args.bed_volume is not None:
                    worker_args.extend(["--bed-volume", str(args.bed_volume)])
                if cast_plan_local is not None:
                    worker_args.extend(["--cast-plan", f"{remote_dir}/cast_plan.json"])
                if lora_bundle is not None:
                    worker_args.extend(["--lora-path", f"{remote_dir}/lora_adapter"])
                for flag, enabled in (
                    ("--separate", args.separate),
                    ("--auto-clone", args.auto_clone),
                    ("--cast-diarize", args.cast_diarize),
                    ("--clone-actors", args.clone_actors),
                    ("--optimize", args.optimize),
                    ("--resume", args.resume),
                ):
                    if enabled:
                        worker_args.append(flag)

                hf_token = (os.environ.get("HF_TOKEN") or read_env_value("HF_TOKEN", DEFAULT_ENV_PATH) or "").strip()
                hf_env_lines = (
                    f"runner_env['HF_TOKEN'] = {hf_token!r}\n"
                    f"runner_env['HUGGINGFACE_HUB_TOKEN'] = {hf_token!r}\n"
                    if hf_token
                    else ""
                )
                runner_code = (
                    "import os, subprocess, sys, tarfile\n"
                    f"bundle_p = '{remote_dir}/voice_bank_bundle.tar'\n"
                    "if os.path.exists(bundle_p):\n"
                    f"    with tarfile.open(bundle_p, 'r') as tf:\n"
                    f"        tf.extractall('{remote_dir}/voice_bank')\n"
                    "    os.remove(bundle_p)\n"
                    f"lora_p = '{remote_dir}/lora_bundle.tar'\n"
                    "if os.path.exists(lora_p):\n"
                    f"    os.makedirs('{remote_dir}/lora_adapter', exist_ok=True)\n"
                    "    with tarfile.open(lora_p, 'r') as tf:\n"
                    f"        tf.extractall('{remote_dir}/lora_adapter')\n"
                    "    os.remove(lora_p)\n"
                    "runner_env = os.environ.copy()\n"
                    + hf_env_lines
                    + f"cmd = [sys.executable, '{remote_dir}/dub_worker.py', *{worker_args!r}]\n"
                    "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=runner_env)\n"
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
                safe_stop_colab_session(
                    args.colab_bin,
                    args.session,
                    colab_env,
                    keep_backend=bool(active_profile.adopted_endpoint),
                )

        print(f"Saved dubbed output: {out_local}", flush=True)

        if args.upload_pixeldrain:
            if pre_uploaded_pd is not None:
                info = pre_uploaded_pd
            else:
                key = _resolve_pixeldrain_api_key()
                if not key:
                    raise RuntimeError("PIXELDRAIN_API_KEY not found")
                info = upload_pixeldrain(out_local, key)
            print(f"Pixeldrain URL: {info['url']}", flush=True)
            print(f"Pixeldrain CDN: {info['cdn']}", flush=True)
            if not args.keep_output and out_local.exists():
                out_local.unlink(missing_ok=True)
                print(f"[cleanup] Removed local output after upload: {out_local.name}", flush=True)

        cache_stack.close()
        if deferred_cleanup:
            if vid_digest and not can_acquire_exclusive_lock(
                DEFAULT_CACHE_DIR / f".use_{vid_digest}.lock"
            ):
                print("[cleanup] Keeping shared cache files for active concurrent job", flush=True)
            else:
                for cp in deferred_cleanup:
                    cp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
