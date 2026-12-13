"""Background worker thread/process draining JobStore via vps_run_colab.py."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from job_store import JobStore

ROOT_DIR = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT_DIR / "build" / "jobs"
RUNNER_PATH = ROOT_DIR / "src" / "vps_run_colab.py"

_TTS_PROGRESS_RE = re.compile(r"\[tts\]\s+Synthesized\s+(\d+)/(\d+)\s+cues")
_CAST_MAP_RE = re.compile(r"\[(?:llm-cast|cast|diarize)\].*?(\{.*\})")
_PD_URL_RE = re.compile(r"Pixeldrain URL:\s*(https://pixeldrain\.com/u/(\S+))")


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")
    return slug[:60] or "autodub"


class DubQueueWorker:
    """Single-worker queue processor running Colab T4 dub jobs sequentially."""

    def __init__(self, store: JobStore, poll_interval: float = 2.0) -> None:
        self.store = store
        self.poll_interval = poll_interval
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

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            if self._active_proc and self._active_proc.poll() is None:
                self._active_proc.terminate()
        if self._thread:
            self._thread.join(timeout=5.0)

    def cancel_if_active(self, job_id: str) -> None:
        with self._lock:
            if self._active_job_id == job_id and self._active_proc and self._active_proc.poll() is None:
                self._active_proc.terminate()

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

        cmd = [
            sys.executable,
            "-u",
            str(RUNNER_PATH),
            "--video",
            job["video_url"],
            "--autosub-key",
            job["autosub_key"],
            "--output",
            str(out_path),
            "--session",
            session_name,
            "--steps",
            str(job["steps"]),
            "--bed-volume",
            str(job["bed_volume"]),
            "--upload-pixeldrain",
        ]
        if job["separate"]:
            cmd.append("--separate")
        if job["mode"] == "llm-cast":
            cmd.append("--llm-cast")
        elif job["mode"] == "cast-diarize":
            cmd.append("--cast-diarize")
        else:
            cmd.append("--auto-clone")
        if job.get("max_seconds") is not None:
            cmd.extend(["--max-seconds", str(job["max_seconds"])])

        tail: deque[str] = deque(maxlen=40)
        pixeldrain_id = ""
        pixeldrain_url = ""

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with self._lock:
            self._active_proc = proc
            self._active_job_id = job_id

        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip()
                if not line:
                    continue
                tail.append(line)
                updates: dict[str, object] = {"log_tail": "\n".join(tail)}

                if "[colab] Creating session" in line or "[tts] Loading" in line:
                    updates["state"] = "DUBBING"
                elif "[mux]" in line:
                    updates["state"] = "MUXING"
                elif "Saved dubbed output:" in line:
                    updates["state"] = "UPLOADING"
                    updates["output_path"] = str(out_path)

                m_tts = _TTS_PROGRESS_RE.search(line)
                if m_tts:
                    updates["state"] = "DUBBING"
                    updates["progress_cues"] = int(m_tts.group(1))
                    updates["total_cues"] = int(m_tts.group(2))

                m_cast = _CAST_MAP_RE.search(line)
                if m_cast:
                    try:
                        parsed = ast.literal_eval(m_cast.group(1))
                        if isinstance(parsed, dict):
                            updates["cast_map"] = parsed
                    except (ValueError, SyntaxError):
                        pass

                m_pd = _PD_URL_RE.search(line)
                if m_pd:
                    pixeldrain_url = m_pd.group(1)
                    pixeldrain_id = m_pd.group(2)

                self.store.update(job_id, **updates)

            rc = proc.wait()
            latest = self.store.get(job_id)
            if latest and latest["state"] == "CANCELLED":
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
        except Exception as exc:
            self.store.update(job_id, state="FAILED", error=str(exc)[:400], log_tail="\n".join(tail))
        finally:
            with self._lock:
                self._active_proc = None
                self._active_job_id = None
            time.sleep(0.2)
