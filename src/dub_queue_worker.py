"""Background worker thread/process draining JobStore via vps_run_colab.py."""

from __future__ import annotations

import ast
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from autosub_client import AutosubClient
from colab_pool import PAID_ONLY_GPUS, ColabPool
from job_store import JobStore
from stremio_addon_client import StremioAddonClient, split_media_base_and_episode
from vps_run_colab import DEFAULT_COLAB_BIN

ROOT_DIR = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT_DIR / "build" / "jobs"
RUNNER_PATH = ROOT_DIR / "src" / "vps_run_colab.py"

_TTS_PROGRESS_RE = re.compile(r"\[tts\]\s+Synthesized\s+(\d+)/(\d+)\s+cues")
_CAST_MAP_RE = re.compile(r"\[(?:llm-cast|cast|diarize)\].*?(\{.*\})")
_PD_URL_RE = re.compile(r"Pixeldrain URL:\s*(https://pixeldrain\.com/u/(\S+))")
_AUTOSUB_KEY_RE = re.compile(r"\[(?:autosub|sub-sync|sub-extract)\][^\n]*?\bkey=([0-9a-f]{16,64})\b")
_TQDM_BAR_RE = re.compile(r"\d+%\|.*(?:it/s|s/it)\]")


def _is_noisy_progress_line(line: str) -> bool:
    """Filter high-frequency tqdm progress ticks so cast/diarization/drift logs stay in log_tail."""
    return bool(_TQDM_BAR_RE.search(line))
_ALLOC_GPU_RE = re.compile(
    r"\[pool\]\s+(?:Allocated\s+(T4|L4|A100|G4|H100)\s+runtime|"
    r".*?connected fallback\s+'(T4|L4|A100|G4|H100)'\s+runtime|"
    r"[Aa]ttached to existing browser\s+'?(T4|L4|A100|G4|H100)'?\s+runtime|"
    r".*?attached to existing browser\s+'?(T4|L4|A100|G4|H100)'?\s+runtime)"
)


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")
    return slug[:60] or "autodub"


class DubQueueWorker:
    """Single-worker queue processor running Colab T4 dub jobs sequentially."""

    def __init__(
        self,
        store: JobStore,
        poll_interval: float = 2.0,
        autosub: AutosubClient | None = None,
        colab_pool: ColabPool | None = None,
        colab_bin: str = DEFAULT_COLAB_BIN,
    ) -> None:
        self.store = store
        self.poll_interval = poll_interval
        self.autosub = autosub
        self.pool = colab_pool or ColabPool()
        self.colab_bin = colab_bin
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_proc: subprocess.Popen[str] | None = None
        self._active_job_id: str | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="dub-queue-worker")
        self._thread.start()

    def _terminate_active_proc(self) -> None:
        proc = self._active_proc
        if not proc or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._terminate_active_proc()
        if self._thread:
            self._thread.join(timeout=5.0)

    def cancel_if_active(self, job_id: str) -> None:
        with self._lock:
            if self._active_job_id == job_id:
                self._terminate_active_proc()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            job = self.store.claim_next_queued()
            if job is None:
                self._stop_event.wait(self.poll_interval)
                continue
            self._process_job(job)

    def _process_job(self, job: dict) -> None:
        job_id = job["id"]
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        out_name = f"{_safe_slug(job['title'])}_{job_id}.{job['output_format']}"
        out_path = BUILD_DIR / out_name
        session_name = f"autodub_{job_id[:8]}"
        tail: deque[str] = deque(maxlen=250)
        pixeldrain_id = ""
        pixeldrain_url = ""

        with self._lock:
            self._active_job_id = job_id

        try:
            autosub_key = str(job.get("autosub_key") or "").strip()
            subtitle_source = str(job.get("subtitle_source") or "autosub").strip().lower()
            if not autosub_key and subtitle_source == "autosub":
                media_id = str(job.get("media_id") or "").strip()
                base_id, has_ep = split_media_base_and_episode(media_id)
                media_type = "series" if has_ep else "movie"
                sub_media_id = media_id
                if base_id.lower().startswith("tmdb:"):
                    try:
                        imdb_id = str(
                            StremioAddonClient().get_media_metadata(media_id, media_type).get("imdb_id") or ""
                        ).strip()
                        if imdb_id.startswith("tt"):
                            sub_media_id = imdb_id + media_id[len(base_id):]
                    except Exception:
                        pass
                client = self.autosub or AutosubClient()

                def _on_sub_progress(line: str) -> None:
                    tail.append(line)
                    self.store.update(job_id, state="TRANSLATING_SUB", log_tail="\n".join(tail))

                def _is_cancelled() -> bool:
                    latest = self.store.get(job_id)
                    return self._stop_event.is_set() or bool(latest and latest["state"] == "CANCELLED")

                self.store.update(job_id, state="TRANSLATING_SUB")
                autosub_key = client.ensure_khmer_subtitle(
                    media_id=sub_media_id,
                    media_type=media_type,
                    progress_cb=_on_sub_progress,
                    is_cancelled=_is_cancelled,
                )
                tail.append(f"[autosub] Khmer subtitle ready: {autosub_key}")
                self.store.update(
                    job_id,
                    state="TAGGING",
                    autosub_key=autosub_key,
                    log_tail="\n".join(tail),
                )

            latest = self.store.get(job_id)
            if self._stop_event.is_set() or (latest and latest["state"] == "CANCELLED"):
                return

            requested_gpu = str(job.get("gpu") or "T4").strip().upper() or "T4"
            requested_paid_gpu = requested_gpu in PAID_ONLY_GPUS or requested_gpu == "AUTO"
            ran_on_paid_gpu = requested_paid_gpu
            pinned_account = str(job.get("colab_account") or "").strip()
            pool_settings = self.pool.get_settings()

            cmd = [
                sys.executable,
                "-u",
                str(RUNNER_PATH),
                "--video",
                job["video_url"],
                "--output",
                str(out_path),
                "--session",
                session_name,
                "--steps",
                str(job["steps"]),
                "--bed-volume",
                str(job["bed_volume"]),
                "--voice-profile",
                str(job.get("voice_profile") or "auto"),
                "--audio-lang",
                str(job.get("audio_lang") or "eng"),
                "--gpu",
                requested_gpu,
                "--upload-pixeldrain",
            ]
            if pinned_account:
                cmd.extend(["--colab-account", pinned_account])
            if requested_gpu == "AUTO" or (
                requested_paid_gpu and pool_settings.get("fallback_to_free_t4", True)
            ):
                cmd.append("--fallback-free-t4")
            if subtitle_source != "autosub":
                cmd.extend(["--subtitle-source", subtitle_source])
            if autosub_key and subtitle_source not in {"transcribe", "video-extract"}:
                cmd.extend(["--autosub-key", autosub_key])
            if subtitle_source == "transcribe":
                cmd.append("--transcribe-first")
            if job.get("media_id"):
                cmd.extend(["--media-id", str(job["media_id"])])
            if job["separate"]:
                cmd.append("--separate")
            media_id_str = str(job.get("media_id") or "").strip()
            _, is_series_ep = split_media_base_and_episode(media_id_str)
            user_cast = dict(job.get("cast_map") or {})
            effective_cast = dict(user_cast)
            if is_series_ep:
                saved_sc = self.store.get_series_cast(media_id_str)
                if job["mode"] == "clone-actors":
                    saved_sc = {k: v for k, v in saved_sc.items() if v == "clone_original"}
                effective_cast = {**saved_sc, **user_cast}
            if job["mode"] in {"llm-cast", "clone-actors"}:
                cmd.append("--llm-cast")
                if job["mode"] == "clone-actors":
                    cmd.append("--clone-actors")
                if effective_cast:
                    cmd.extend(["--cast-overrides", json.dumps(effective_cast, ensure_ascii=False)])
            elif job["mode"] == "cast-diarize":
                cmd.append("--cast-diarize")
            else:
                cmd.append("--auto-clone")
            if job.get("max_seconds") is not None:
                cmd.extend(["--max-seconds", str(job["max_seconds"])])

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            with self._lock:
                self._active_proc = proc

            assert proc.stdout is not None
            cur_state = str(job.get("state") or "")
            for raw_line in proc.stdout:
                line = raw_line.rstrip()
                if not line:
                    continue
                if not _is_noisy_progress_line(line):
                    tail.append(line)
                updates: dict[str, object] = {"log_tail": "\n".join(tail)}

                if "[asr]" in line or "[asr-setup]" in line or "[asr-diarize]" in line:
                    updates["state"] = "TRANSCRIBING"
                elif "[autosub]" in line or "[sub-extract]" in line or "[sub-sync]" in line:
                    updates["state"] = "TRANSLATING_SUB"
                elif "[llm-cast]" in line or ("[diarize]" in line and cur_state not in {"DUBBING", "MUXING", "UPLOADING"}):
                    updates["state"] = "TAGGING"
                elif (
                    "[colab] Creating session" in line
                    or "[tts] Loading" in line
                    or "[shard] Running shard" in line
                    or "[pool] Colab accounts ready" in line
                    or "[pool] Attached to existing browser" in line
                ):
                    updates["state"] = "DUBBING"
                elif "[mux]" in line:
                    updates["state"] = "MUXING"
                elif "Saved dubbed output:" in line:
                    updates["state"] = "UPLOADING"
                    updates["output_path"] = str(out_path)

                if "auto-falling back to Free T4 Pool" in line:
                    ran_on_paid_gpu = False
                    updates["gpu"] = "T4"
                else:
                    m_gpu = _ALLOC_GPU_RE.search(line)
                    if m_gpu:
                        actual_gpu = next((g for g in m_gpu.groups() if g), "")
                        if actual_gpu:
                            updates["gpu"] = actual_gpu
                            ran_on_paid_gpu = actual_gpu in PAID_ONLY_GPUS

                if "state" in updates:
                    cur_state = str(updates["state"])
                m_tts = _TTS_PROGRESS_RE.search(line)
                if m_tts:
                    updates["state"] = "DUBBING"
                    cur_state = "DUBBING"
                    updates["progress_cues"] = int(m_tts.group(1))
                    updates["total_cues"] = int(m_tts.group(2))

                m_cast = _CAST_MAP_RE.search(line)
                if m_cast:
                    try:
                        parsed = ast.literal_eval(m_cast.group(1))
                        if isinstance(parsed, dict):
                            cleaned = {
                                str(k): str(v)
                                for k, v in parsed.items()
                                if k and v and not str(k).endswith(("_male", "_female"))
                            }
                            merged_cast = {**cleaned, **effective_cast}
                            updates["cast_map"] = merged_cast
                            if is_series_ep:
                                persisted = {
                                    spk: ("clone_original" if str(val).startswith("ref:") else str(val))
                                    for spk, val in merged_cast.items()
                                }
                                existing_saved = self.store.get_series_cast(media_id_str)
                                if not existing_saved:
                                    to_save = persisted
                                else:
                                    to_save = dict(existing_saved)
                                    for spk, val in persisted.items():
                                        prev = to_save.get(spk, "")
                                        prev_locked = prev.startswith("cand:") or prev == "clone_original"
                                        new_locked = val.startswith("cand:") or val == "clone_original"
                                        if spk in user_cast or not prev or (new_locked and not prev_locked):
                                            to_save[spk] = val
                                self.store.save_series_cast(media_id_str, to_save, merge=False)
                    except (ValueError, SyntaxError):
                        pass

                m_sub = _AUTOSUB_KEY_RE.search(line)
                if m_sub:
                    updates["autosub_key"] = m_sub.group(1)

                m_pd = _PD_URL_RE.search(line)
                if m_pd:
                    pixeldrain_url = m_pd.group(1)
                    pixeldrain_id = m_pd.group(2)

                self.store.update(job_id, **updates)

            rc = proc.wait()
            latest = self.store.get(job_id)
            if latest and latest["state"] == "CANCELLED":
                if requested_paid_gpu and ran_on_paid_gpu and not self._stop_event.is_set():
                    self._maybe_auto_disconnect_paid(job_id, tail, pinned_account=pinned_account)
                return

            if rc == 0 and pixeldrain_id:
                self.store.update(
                    job_id,
                    state="COMPLETED",
                    output_path=str(out_path),
                    pixeldrain_id=pixeldrain_id,
                    pixeldrain_url=pixeldrain_url,
                    pixeldrain_direct=f"https://pixeldrain.com/api/file/{pixeldrain_id}",
                    log_tail="\n".join(tail),
                )
            elif rc == 0:
                self.store.update(
                    job_id,
                    state="COMPLETED",
                    output_path=str(out_path),
                    log_tail="\n".join(tail),
                )
            else:
                last_err = tail[-1] if tail else f"Exited with code {rc}"
                self.store.update(
                    job_id,
                    state="FAILED",
                    error=last_err[:400],
                    log_tail="\n".join(tail),
                )
            if requested_paid_gpu and ran_on_paid_gpu and not self._stop_event.is_set():
                self._maybe_auto_disconnect_paid(job_id, tail, pinned_account=pinned_account)
        except Exception as exc:
            latest = self.store.get(job_id)
            if latest and latest["state"] == "CANCELLED":
                return
            self.store.update(job_id, state="FAILED", error=str(exc)[:400], log_tail="\n".join(tail))
        finally:
            with self._lock:
                self._active_proc = None
                self._active_job_id = None
            time.sleep(0.2)

    def _maybe_auto_disconnect_paid(
        self, job_id: str, tail: deque[str], *, pinned_account: str = ""
    ) -> None:
        """Disconnect Paid Colab GPU runtimes when queue empties and auto-disconnect is enabled."""
        try:
            if not self.pool.get_settings().get("auto_disconnect_paid_gpu", True):
                return
            if self.store.has_active_or_queued_paid_jobs():
                return
            if pinned_account:
                eps = self.pool.disconnect_account_sessions(pinned_account, self.colab_bin)
                disc = {pinned_account: eps} if eps else {}
            else:
                disc = self.pool.disconnect_all_paid_sessions(self.colab_bin)
            if disc:
                summary = ", ".join(f"{acct} ({len(eps)})" for acct, eps in disc.items())
                tail.append(
                    f"[pool] Queue finished — auto-disconnected paid GPU runtime(s) to save Compute Units: {summary}"
                )
                self.store.update(job_id, log_tail="\n".join(tail))
        except Exception:
            pass
