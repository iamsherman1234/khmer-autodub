"""Multi-account & proxy pool manager for google-colab-cli."""

from __future__ import annotations

import base64
import configparser
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_POOL_DIR = Path.home() / ".config" / "colab-pool"
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"


def _parse_keyring_credentials(keyring_file: Path) -> dict[str, object] | None:
    """Extract OAuth credential dict from google-colab-cli's keyring_pass.cfg."""
    try:
        raw = keyring_file.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        direct = json.loads(raw)
        if isinstance(direct, dict):
            return direct
    except ValueError:
        pass
    cp = configparser.RawConfigParser()
    try:
        cp.read_string(raw)
    except configparser.Error:
        return None
    for section in cp.sections():
        for _, value in cp.items(section):
            val = value.strip()
            if not val:
                continue
            candidates = [val]
            try:
                padded = val + ("=" * ((4 - len(val) % 4) % 4))
                candidates.append(base64.b64decode(padded.encode("ascii")).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                pass
            for cand in candidates:
                try:
                    parsed = json.loads(cand)
                    if isinstance(parsed, dict) and any(
                        k in parsed for k in ("token", "refresh_token", "client_id", "token_uri")
                    ):
                        return parsed
                except ValueError:
                    continue
    return None


def _build_url_opener(proxy_url: str = "") -> urllib.request.OpenerDirector:
    clean = proxy_url.strip()
    if clean:
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": clean, "https": clean}))
    return urllib.request.build_opener()


def _query_userinfo_email(
    opener: urllib.request.OpenerDirector,
    access_token: str,
    timeout: float,
) -> str:
    req = urllib.request.Request(
        _GOOGLE_USERINFO_URL,
        headers={"Authorization": f"Bearer {access_token}"},
    )
    with opener.open(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if isinstance(data, dict):
        return str(data.get("email") or "").strip()
    return ""


def _refresh_oauth_token(
    opener: urllib.request.OpenerDirector,
    token_uri: str,
    refresh_token: str,
    client_id: str,
    client_secret: str,
    timeout: float,
) -> str:
    body = urllib.parse.urlencode(
        {
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": client_id,
            "client_secret": client_secret,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        token_uri,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    with opener.open(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if isinstance(data, dict):
        return str(data.get("access_token") or "").strip()
    return ""


def fetch_keyring_email(keyring_file: Path, proxy_url: str = "", timeout: float = 5.0) -> str:
    """Resolve Google account email from keyring credentials, refreshing expired tokens if needed."""
    creds = _parse_keyring_credentials(keyring_file)
    if not creds:
        return ""
    token = str(creds.get("token") or "").strip()
    refresh_token = str(creds.get("refresh_token") or "").strip()
    client_id = str(creds.get("client_id") or "").strip()
    client_secret = str(creds.get("client_secret") or "").strip()
    has_refresh = bool(refresh_token and client_id and client_secret)
    if not token and not has_refresh:
        return ""

    opener = _build_url_opener(proxy_url)
    if token:
        try:
            return _query_userinfo_email(opener, token, timeout)
        except urllib.error.HTTPError as exc:
            if exc.code not in (401, 403):
                return ""
        except (OSError, urllib.error.URLError, ValueError, TimeoutError):
            return ""

    if not has_refresh:
        return ""
    token_uri = str(creds.get("token_uri") or _GOOGLE_TOKEN_URL).strip() or _GOOGLE_TOKEN_URL
    try:
        new_token = _refresh_oauth_token(
            opener, token_uri, refresh_token, client_id, client_secret, timeout
        )
        if not new_token:
            return ""
        return _query_userinfo_email(opener, new_token, timeout)
    except (OSError, urllib.error.URLError, ValueError, TimeoutError):
        return ""


def find_duplicate_emails(profiles: list[ColabProfile]) -> dict[str, str]:
    """Return {profile_name: first_owner_name} for profiles sharing a non-empty email."""
    seen: dict[str, str] = {}
    duplicates: dict[str, str] = {}
    for prof in profiles:
        low = prof.email.strip().lower()
        if not low:
            continue
        owner = seen.get(low)
        if owner is not None:
            duplicates[prof.name] = owner
        else:
            seen[low] = prof.name
    return duplicates


@dataclass(frozen=True)
class ColabProfile:
    """Isolated google-colab-cli credential and session profile."""

    name: str
    config_home: Path | None = None
    data_home: Path | None = None
    proxy_url: str = ""
    email: str = ""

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

    def _email_file_for(self, name: str) -> Path:
        if name == "default":
            return self.pool_dir / "default_email.txt"
        return self.pool_dir / name / "email.txt"

    def _load_or_backfill_email(
        self,
        name: str,
        kr_path: Path,
        proxy_url: str = "",
        force_refresh: bool = False,
    ) -> str:
        email_file = self._email_file_for(name)
        cached = email_file.read_text(encoding="utf-8").strip() if email_file.is_file() else ""
        if cached and not force_refresh:
            return cached
        if not kr_path.is_file():
            return cached
        email = fetch_keyring_email(kr_path, proxy_url=proxy_url)
        if email:
            try:
                email_file.parent.mkdir(parents=True, exist_ok=True)
                email_file.write_text(email + "\n", encoding="utf-8")
            except OSError:
                pass
            return email
        return cached

    def list_profiles(self) -> list[ColabProfile]:
        default_prof = ColabProfile(name="default")
        profiles: list[ColabProfile] = [
            ColabProfile(
                name="default",
                email=self._load_or_backfill_email("default", default_prof.keyring_path()),
            )
        ]
        if self.pool_dir.is_dir():
            for d in sorted(self.pool_dir.iterdir()):
                if not d.is_dir() or d.name == "default":
                    continue
                profiles.append(self.get_profile(d.name))
        return profiles

    def get_profile(self, name: str, *, resolve_email: bool = True) -> ColabProfile:
        clean = name.strip()
        if clean == "default":
            default_prof = ColabProfile(name="default")
            email = (
                self._load_or_backfill_email("default", default_prof.keyring_path())
                if resolve_email
                else ""
            )
            return ColabProfile(name="default", email=email)
        if not _SAFE_NAME_RE.match(clean):
            raise ValueError("Account profile name must match [A-Za-z0-9_-]{1,32}")
        base = self.pool_dir / clean
        proxy_file = base / "proxy.txt"
        proxy_url = proxy_file.read_text(encoding="utf-8").strip() if proxy_file.is_file() else ""
        prof = ColabProfile(
            name=clean,
            config_home=base / "config",
            data_home=base / "data",
            proxy_url=proxy_url,
        )
        email = (
            self._load_or_backfill_email(clean, prof.keyring_path(), proxy_url=proxy_url)
            if resolve_email
            else ""
        )
        return ColabProfile(
            name=clean,
            config_home=prof.config_home,
            data_home=prof.data_home,
            proxy_url=proxy_url,
            email=email,
        )

    def remove_account(self, name: str) -> bool:
        """Delete a named Colab pool profile directory (never removes 'default')."""
        clean = name.strip()
        if clean == "default":
            raise ValueError("Cannot remove the 'default' profile")
        if not _SAFE_NAME_RE.match(clean):
            raise ValueError("Account profile name must match [A-Za-z0-9_-]{1,32}")
        target = self.pool_dir / clean
        if not target.is_dir():
            return False
        shutil.rmtree(target)
        return True

    def register_account(
        self,
        name: str,
        colab_bin: str,
        proxy_url: str = "",
    ) -> ColabProfile:
        """Create an isolated XDG profile directory and trigger Colab OAuth login."""
        prof = self.get_profile(name, resolve_email=False)
        if prof.config_home is not None:
            prof.config_home.mkdir(parents=True, exist_ok=True)
        if prof.data_home is not None:
            prof.data_home.mkdir(parents=True, exist_ok=True)
        if proxy_url.strip() and prof.name != "default":
            (self.pool_dir / prof.name / "proxy.txt").write_text(
                proxy_url.strip() + "\n", encoding="utf-8"
            )
            prof = self.get_profile(prof.name, resolve_email=False)
        env = prof.build_env()
        subprocess.run([colab_bin, "usage"], env=env, check=False)
        kr_path = prof.keyring_path()
        if kr_path.is_file():
            expired_path = kr_path.with_name(kr_path.name + ".expired")
            try:
                if expired_path.is_file():
                    expired_path.unlink()
            except OSError:
                pass
            self._load_or_backfill_email(
                prof.name,
                kr_path,
                proxy_url=prof.proxy_url,
                force_refresh=True,
            )
        updated = self.get_profile(prof.name)
        if updated.email:
            low = updated.email.strip().lower()
            dups = [
                p.name
                for p in self.list_profiles()
                if p.name != updated.name and p.email.strip().lower() == low
            ]
            if dups:
                print(
                    f"[pool] WARNING: Account '{updated.name}' uses the same email "
                    f"({updated.email}) as: {', '.join(dups)}",
                    flush=True,
                )
        return updated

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
        auth_profiles = [p for p in all_profiles if p.is_authenticated()]
        dup_map = find_duplicate_emails(auth_profiles)
        candidates: list[ColabProfile] = []
        for prof in auth_profiles:
            dup_of = dup_map.get(prof.name)
            if dup_of is not None:
                print(
                    f"[pool] Skipping duplicate account '{prof.name}' "
                    f"(same email {prof.email} as '{dup_of}')",
                    flush=True,
                )
                continue
            candidates.append(prof)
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
