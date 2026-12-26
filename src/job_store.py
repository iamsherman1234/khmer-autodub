"""SQLite job queue and completed-dub store for Khmer AutoDub."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("/home/ubuntu/apps/video/khmer-autodub/data/autodub.db")
TERMINAL_STATES = ("COMPLETED", "FAILED", "CANCELLED")
ACTIVE_STATES = (
    "QUEUED",
    "TRANSCRIBING",
    "TRANSLATING_SUB",
    "TAGGING",
    "DUBBING",
    "MUXING",
    "UPLOADING",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS dub_jobs (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    media_id TEXT NOT NULL DEFAULT '',
    autosub_key TEXT NOT NULL,
    video_url TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'llm-cast',
    steps INTEGER NOT NULL DEFAULT 8,
    separate INTEGER NOT NULL DEFAULT 1,
    bed_volume REAL NOT NULL DEFAULT 1.30,
    max_seconds REAL,
    output_format TEXT NOT NULL DEFAULT 'mp4',
    state TEXT NOT NULL DEFAULT 'QUEUED',
    progress_cues INTEGER NOT NULL DEFAULT 0,
    total_cues INTEGER NOT NULL DEFAULT 0,
    cast_json TEXT NOT NULL DEFAULT '{}',
    log_tail TEXT NOT NULL DEFAULT '',
    output_path TEXT NOT NULL DEFAULT '',
    pixeldrain_id TEXT NOT NULL DEFAULT '',
    pixeldrain_url TEXT NOT NULL DEFAULT '',
    pixeldrain_direct TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_dub_jobs_state_created ON dub_jobs(state, created_at);
CREATE INDEX IF NOT EXISTS idx_dub_jobs_media ON dub_jobs(media_id, state);
CREATE TABLE IF NOT EXISTS series_cast (
    series_id TEXT PRIMARY KEY,
    cast_json TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);
"""


class JobStore:
    """Thread-safe SQLite wrapper for queuing and tracking AutoDub jobs."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            cols = {r[1] for r in conn.execute("PRAGMA table_info(dub_jobs)")}
            if "voice_profile" not in cols:
                conn.execute(
                    "ALTER TABLE dub_jobs ADD COLUMN voice_profile TEXT NOT NULL DEFAULT 'auto'"
                )
            if "subtitle_source" not in cols:
                conn.execute(
                    "ALTER TABLE dub_jobs ADD COLUMN subtitle_source TEXT NOT NULL DEFAULT 'autosub'"
                )
            if "audio_lang" not in cols:
                conn.execute(
                    "ALTER TABLE dub_jobs ADD COLUMN audio_lang TEXT NOT NULL DEFAULT 'eng'"
                )
            if "gpu" not in cols:
                conn.execute(
                    "ALTER TABLE dub_jobs ADD COLUMN gpu TEXT NOT NULL DEFAULT 'T4'"
                )
            if "colab_account" not in cols:
                conn.execute(
                    "ALTER TABLE dub_jobs ADD COLUMN colab_account TEXT NOT NULL DEFAULT ''"
                )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    @staticmethod
    def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        item = dict(row)
        try:
            item["cast_map"] = json.loads(item.pop("cast_json") or "{}")
        except ValueError:
            item["cast_map"] = {}
        item["separate"] = bool(item["separate"])
        return item

    def enqueue(
        self,
        title: str,
        autosub_key: str,
        video_url: str,
        media_id: str = "",
        mode: str = "llm-cast",
        steps: int = 8,
        separate: bool = True,
        bed_volume: float = 1.30,
        max_seconds: float | None = None,
        output_format: str = "mp4",
        cast_map: dict[str, str] | None = None,
        voice_profile: str = "auto",
        subtitle_source: str = "autosub",
        audio_lang: str = "eng",
        gpu: str = "T4",
        colab_account: str = "",
    ) -> dict[str, Any]:
        if mode not in {"llm-cast", "cast-diarize", "auto-clone", "clone-actors"}:
            raise ValueError(f"Unsupported dubbing mode: {mode}")
        if output_format not in {"mp4", "mkv", "mka"}:
            raise ValueError(f"Unsupported output_format: {output_format}")
        if voice_profile not in {"auto", "animation", "human"}:
            raise ValueError(f"Unsupported voice_profile: {voice_profile}")
        if subtitle_source not in {"autosub", "video-auto", "video-extract", "autosub-sync", "transcribe"}:
            raise ValueError(f"Unsupported subtitle_source: {subtitle_source}")
        clean_lang = (audio_lang or "eng").strip().lower() or "eng"
        if not re.match(r"^[a-z]{2,4}$", clean_lang):
            raise ValueError(f"Unsupported audio_lang: {audio_lang}")
        clean_gpu = (gpu or "T4").strip().upper() or "T4"
        if clean_gpu not in {"AUTO", "T4", "L4", "A100", "G4", "H100"}:
            raise ValueError(f"Unsupported gpu: {gpu}")
        clean_account = (colab_account or "").strip()
        if clean_account and not re.match(r"^[A-Za-z0-9_-]{1,32}$", clean_account):
            raise ValueError(f"Unsupported colab_account: {colab_account}")

        now = int(time.time())
        job_id = uuid.uuid4().hex[:12]
        clean_media = media_id.strip()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dub_jobs (
                    id, title, media_id, autosub_key, video_url, mode, steps,
                    separate, bed_volume, max_seconds, output_format, cast_json, voice_profile, subtitle_source, audio_lang, gpu, colab_account, state,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?, ?)
                """,
                (
                    job_id,
                    title.strip() or "Untitled",
                    clean_media,
                    autosub_key.strip(),
                    video_url.strip(),
                    mode,
                    int(steps),
                    1 if separate else 0,
                    float(bed_volume),
                    float(max_seconds) if max_seconds is not None else None,
                    output_format,
                    json.dumps(cast_map or {}, ensure_ascii=False),
                    voice_profile,
                    subtitle_source,
                    clean_lang,
                    clean_gpu,
                    clean_account,
                    now,
                    now,
                ),
            )
        has_ep = (
            clean_media.lower().startswith("tmdb:") and clean_media.count(":") >= 2
        ) or (not clean_media.lower().startswith("tmdb:") and ":" in clean_media)
        if has_ep and cast_map:
            self.save_series_cast(clean_media, cast_map, merge=True)
        job = self.get(job_id)
        assert job is not None
        return job

    @staticmethod
    def base_series_id(media_id: str) -> str:
        clean = (media_id or "").strip()
        if not clean:
            return ""
        parts = clean.split(":")
        if parts[0].lower() == "tmdb" and len(parts) >= 2 and parts[1].strip():
            return f"tmdb:{parts[1].strip()}"
        return parts[0].strip()

    def get_series_cast(self, media_id: str) -> dict[str, str]:
        """Return saved character-to-voice map for a series ID (falling back to latest episode job)."""
        sid = self.base_series_id(media_id)
        if not sid:
            return {}
        with self._connect() as conn:
            row = conn.execute(
                "SELECT cast_json FROM series_cast WHERE series_id = ?",
                (sid,),
            ).fetchone()
            if row:
                try:
                    data = json.loads(row["cast_json"] or "{}")
                    if isinstance(data, dict):
                        return {str(k): str(v) for k, v in data.items() if k and v}
                except ValueError:
                    pass
            ep_row = conn.execute(
                "SELECT cast_json FROM dub_jobs WHERE media_id LIKE ? AND state != 'CANCELLED' ORDER BY created_at DESC LIMIT 1",
                (f"{sid}:%",),
            ).fetchone()
            if ep_row:
                try:
                    data = json.loads(ep_row["cast_json"] or "{}")
                    if isinstance(data, dict):
                        return {str(k): str(v) for k, v in data.items() if k and v}
                except ValueError:
                    pass
        return {}

    def save_series_cast(
        self,
        media_id: str,
        cast_map: dict[str, str],
        merge: bool = True,
        prefer_existing: bool = False,
    ) -> dict[str, str]:
        """Persist series-wide character voices across episodes by base series ID."""
        sid = self.base_series_id(media_id)
        if not sid:
            return {}
        clean_new = {str(k): str(v) for k, v in (cast_map or {}).items() if str(k).strip() and str(v).strip()}
        if merge:
            existing = self.get_series_cast(sid)
            merged = {**clean_new, **existing} if prefer_existing else {**existing, **clean_new}
        else:
            merged = clean_new
        now = int(time.time())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO series_cast (series_id, cast_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(series_id) DO UPDATE SET
                    cast_json = excluded.cast_json,
                    updated_at = excluded.updated_at
                """,
                (sid, json.dumps(merged, ensure_ascii=False), now),
            )
        return merged

    def clear_series_cast(self, media_id: str) -> None:
        sid = self.base_series_id(media_id)
        if not sid:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO series_cast (series_id, cast_json, updated_at)
                VALUES (?, '{}', ?)
                ON CONFLICT(series_id) DO UPDATE SET
                    cast_json = '{}',
                    updated_at = excluded.updated_at
                """,
                (sid, int(time.time())),
            )

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM dub_jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_dict(row)

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM dub_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [d for r in rows if (d := self._row_to_dict(r)) is not None]

    def claim_next_queued(self) -> dict[str, Any] | None:
        """Atomically claim the oldest QUEUED job for processing."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT id FROM dub_jobs WHERE state = 'QUEUED' ORDER BY created_at ASC LIMIT 1"
            ).fetchone()
            if not row:
                conn.commit()
                return None
            now = int(time.time())
            conn.execute(
                "UPDATE dub_jobs SET state = 'TAGGING', error = '', updated_at = ? WHERE id = ? AND state = 'QUEUED'",
                (now, row["id"]),
            )
            conn.commit()
        return self.get(row["id"])

    def update(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "state",
            "autosub_key",
            "gpu",
            "progress_cues",
            "total_cues",
            "log_tail",
            "output_path",
            "pixeldrain_id",
            "pixeldrain_url",
            "pixeldrain_direct",
            "error",
        }
        updates: dict[str, Any] = {}
        for k, v in fields.items():
            if k == "cast_map":
                updates["cast_json"] = json.dumps(v or {}, ensure_ascii=False)
            elif k in allowed:
                updates[k] = v
        if not updates:
            return self.get(job_id)

        updates["updated_at"] = int(time.time())
        cols = ", ".join(f"{k} = ?" for k in updates)
        vals = list(updates.values()) + [job_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE dub_jobs SET {cols} WHERE id = ?", vals)
        return self.get(job_id)

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE dub_jobs SET state = 'CANCELLED', updated_at = ? "
                "WHERE id = ? AND state IN ('QUEUED', 'TRANSLATING_SUB', 'TAGGING', 'DUBBING', 'MUXING', 'UPLOADING')",
                (int(time.time()), job_id),
            )
        return self.get(job_id)

    def retry(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE dub_jobs SET state = 'QUEUED', progress_cues = 0, error = '', log_tail = '', updated_at = ? "
                "WHERE id = ? AND state IN ('FAILED', 'CANCELLED')",
                (int(time.time()), job_id),
            )
        return self.get(job_id)

    def has_active_or_queued_paid_jobs(self) -> bool:
        """Return True if any non-terminal job targets a Paid/Pro GPU tier."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM dub_jobs WHERE state IN "
                "('QUEUED', 'TRANSCRIBING', 'TRANSLATING_SUB', 'TAGGING', 'DUBBING', 'MUXING', 'UPLOADING') "
                "AND gpu IN ('AUTO', 'L4', 'A100', 'G4', 'H100') LIMIT 1"
            ).fetchone()
        return row is not None

    def _unlink_job_output(self, output_path_str: str) -> None:
        raw = str(output_path_str or "").strip()
        if not raw:
            return
        try:
            p = Path(raw).resolve()
            if p.is_file() and p.parent.name == "jobs" and "build" in p.parts:
                p.unlink(missing_ok=True)
        except OSError:
            pass

    def delete_job(self, job_id: str) -> dict[str, Any] | None:
        """Delete a single job row from SQLite and remove its local output file if present."""
        existing = self.get(job_id)
        if existing is None:
            return None
        with self._connect() as conn:
            conn.execute("DELETE FROM dub_jobs WHERE id = ?", (job_id,))
        self._unlink_job_output(str(existing.get("output_path") or ""))
        return existing

    def clear_jobs(
        self,
        scope: str = "history",
        *,
        clear_series_cast: bool = False,
    ) -> dict[str, Any]:
        """Bulk-delete queue history or reset the full queue database."""
        clean_scope = (scope or "history").strip().lower()
        if clean_scope == "finished":
            clean_scope = "history"
        if clean_scope not in {"failed", "completed", "history", "all"}:
            raise ValueError(f"Unsupported clear scope: {scope}")

        if clean_scope == "failed":
            where_sql = "WHERE state IN ('FAILED', 'CANCELLED')"
        elif clean_scope == "completed":
            where_sql = "WHERE state = 'COMPLETED'"
        elif clean_scope == "history":
            where_sql = "WHERE state IN ('COMPLETED', 'FAILED', 'CANCELLED')"
        else:
            where_sql = ""

        series_deleted = 0
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id, output_path FROM dub_jobs {where_sql}"
            ).fetchall()
            deleted_ids = [str(r["id"]) for r in rows]
            output_paths = [str(r["output_path"] or "") for r in rows]
            conn.execute(f"DELETE FROM dub_jobs {where_sql}")
            if clean_scope == "all" or clear_series_cast:
                cnt_row = conn.execute("SELECT COUNT(*) FROM series_cast").fetchone()
                series_deleted = int(cnt_row[0]) if cnt_row else 0
                conn.execute("DELETE FROM series_cast")

        if clean_scope == "all":
            try:
                vac_conn = sqlite3.connect(self.db_path, timeout=15.0, isolation_level=None)
                try:
                    vac_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    vac_conn.execute("VACUUM;")
                finally:
                    vac_conn.close()
            except sqlite3.Error:
                pass

        for op in output_paths:
            self._unlink_job_output(op)

        return {
            "scope": clean_scope,
            "deleted_jobs": len(deleted_ids),
            "deleted_ids": deleted_ids,
            "cleared_series_cast": series_deleted,
        }

    def list_completed_for_media(self, media_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if media_id:
                rows = conn.execute(
                    "SELECT * FROM dub_jobs WHERE state = 'COMPLETED' AND pixeldrain_id != '' AND media_id = ? "
                    "ORDER BY updated_at DESC",
                    (media_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM dub_jobs WHERE state = 'COMPLETED' AND pixeldrain_id != '' "
                    "ORDER BY updated_at DESC LIMIT 100"
                ).fetchall()
        return [d for r in rows if (d := self._row_to_dict(r)) is not None]
