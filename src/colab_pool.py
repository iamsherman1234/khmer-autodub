"""Multi-account & proxy pool manager for google-colab-cli."""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

DEFAULT_POOL_DIR = Path.home() / ".config" / "colab-pool"
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


@dataclass(frozen=True)
class ColabProfile:
    """Isolated google-colab-cli credential and session profile."""

    name: str
    config_home: Path | None = None
    data_home: Path | None = None
    proxy_url: str = ""

    def keyring_path(self) -> Path:
        base = self.data_home if self.data_home is not None else (Path.home() / ".local" / "share")
        return base / "python_keyring" / "keyring_pass.cfg"

    def is_authenticated(self) -> bool:
        kf = self.keyring_path()
        if not kf.is_file():
            return False
        try:
            text = kf.read_text(encoding="utf-8", errors="ignore")
            return "colab" in text.lower() and kf.stat().st_size > 20
        except OSError:
            return False

    def build_env(
        self,
        base_env: dict[str, str] | None = None,
        fallback_proxy: str = "",
    ) -> dict[str, str]:
        env = dict(os.environ if base_env is None else base_env)
        if self.config_home is not None:
            self.config_home.mkdir(parents=True, exist_ok=True)
            env["XDG_CONFIG_HOME"] = str(self.config_home)
        if self.data_home is not None:
            self.data_home.mkdir(parents=True, exist_ok=True)
            env["XDG_DATA_HOME"] = str(self.data_home)
        proxy = (self.proxy_url or fallback_proxy).strip()
        if proxy:
            env["HTTPS_PROXY"] = proxy
            env["HTTP_PROXY"] = proxy
            env["https_proxy"] = proxy
            env["http_proxy"] = proxy
        return env


def safe_stop_colab_session(
    colab_bin: str,
    session: str,
    env: dict[str, str],
    timeout_s: float = 25.0,
) -> None:
    """Best-effort headless `colab stop` that can never hang on stdin prompts or dead sockets."""
    try:
        subprocess.run(
            [colab_bin, "stop", "-s", session],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        pass


class ColabPool:
    """Rotates Colab GPU session allocation across multiple authorized Google accounts."""

    def __init__(self, pool_dir: Path = DEFAULT_POOL_DIR) -> None:
        self.pool_dir = Path(pool_dir)

    def list_profiles(self) -> list[ColabProfile]:
        profiles: list[ColabProfile] = [ColabProfile(name="default")]
        if self.pool_dir.is_dir():
            for d in sorted(self.pool_dir.iterdir()):
                if not d.is_dir() or d.name == "default":
                    continue
                proxy_file = d / "proxy.txt"
                proxy_url = (
                    proxy_file.read_text(encoding="utf-8").strip()
                    if proxy_file.is_file()
                    else ""
                )
                profiles.append(
                    ColabProfile(
                        name=d.name,
                        config_home=d / "config",
                        data_home=d / "data",
                        proxy_url=proxy_url,
                    )
                )
        return profiles

    def get_profile(self, name: str) -> ColabProfile:
        clean = name.strip()
        if clean == "default":
            return ColabProfile(name="default")
        if not _SAFE_NAME_RE.match(clean):
            raise ValueError("Account profile name must match [A-Za-z0-9_-]{1,32}")
        base = self.pool_dir / clean
        proxy_file = base / "proxy.txt"
        proxy_url = proxy_file.read_text(encoding="utf-8").strip() if proxy_file.is_file() else ""
        return ColabProfile(
            name=clean,
            config_home=base / "config",
            data_home=base / "data",
            proxy_url=proxy_url,
        )

    def register_account(
        self,
        name: str,
        colab_bin: str,
        proxy_url: str = "",
    ) -> ColabProfile:
        """Create an isolated XDG profile directory and trigger Colab OAuth login."""
        prof = self.get_profile(name)
        if prof.config_home is not None:
            prof.config_home.mkdir(parents=True, exist_ok=True)
        if prof.data_home is not None:
            prof.data_home.mkdir(parents=True, exist_ok=True)
        if proxy_url.strip() and prof.name != "default":
            (self.pool_dir / prof.name / "proxy.txt").write_text(
                proxy_url.strip() + "\n", encoding="utf-8"
            )
            prof = self.get_profile(prof.name)
        env = prof.build_env()
        subprocess.run([colab_bin, "usage"], env=env, check=False)
        return prof

    def allocate_session(
        self,
        colab_bin: str,
        session: str,
        gpu: str = "T4",
        wait_cycles: int = 2,
        cooldown_s: float = 30.0,
        fallback_proxy: str = "",
        start_offset: int = 0,
    ) -> ColabProfile:
        """Try `colab new` across authenticated accounts until one allocates a GPU."""
        all_profiles = self.list_profiles()
        candidates = [p for p in all_profiles if p.is_authenticated()]
        if not candidates:
            candidates = [ColabProfile(name="default")]
        if len(candidates) > 1 and start_offset:
            off = start_offset % len(candidates)
            candidates = candidates[off:] + candidates[:off]

        print(
            f"[pool] Colab accounts ready ({len(candidates)}): "
            + ", ".join(p.name for p in candidates),
            flush=True,
        )
        last_err = ""
        cycles = max(1, wait_cycles)

        for cycle in range(cycles):
            for prof in candidates:
                env = prof.build_env(fallback_proxy=fallback_proxy)
                cmd = [colab_bin, "new", "-s", session, "--gpu", gpu]
                try:
                    res = subprocess.run(
                        cmd,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=150,
                    )
                    rc = res.returncode
                    out = (res.stdout or "").strip()
                except subprocess.TimeoutExpired as exc:
                    rc = 124
                    partial = exc.stdout or ""
                    if isinstance(partial, bytes):
                        partial = partial.decode("utf-8", errors="ignore")
                    out = (partial + "\ncolab new timed out after 150s").strip()
                if out:
                    print(out, flush=True)
                if rc == 0:
                    print(f"[pool] Allocated {gpu} runtime on account '{prof.name}'", flush=True)
                    return prof

                lines = [l.strip() for l in out.splitlines() if l.strip()]
                last_err = lines[-1] if lines else f"exit {rc}"
                print(
                    f"[pool] Account '{prof.name}' failed to allocate {gpu} ({last_err})",
                    flush=True,
                )
                low_out = out.lower()
                if not any(tok in low_out for tok in ("invalid_grant", "expired or revoked", "aborted", "authorization")):
                    safe_stop_colab_session(colab_bin, session, env)

            if cycle < cycles - 1 and cooldown_s > 0:
                print(
                    f"[pool] All {len(candidates)} account(s) busy/503; "
                    f"retrying in {cooldown_s:.0f}s (cycle {cycle + 2}/{cycles})...",
                    flush=True,
                )
                time.sleep(cooldown_s)

        raise RuntimeError(
            f"Colab {gpu} unavailable across {len(candidates)} account(s): {last_err}"
        )
