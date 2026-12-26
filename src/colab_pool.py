"""Multi-account & proxy pool manager for google-colab-cli."""

from __future__ import annotations

import base64
import configparser
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

DEFAULT_POOL_DIR = Path.home() / ".config" / "colab-pool"
DEFAULT_CAMBODIA_PROXY = "http://127.0.0.1:7005"
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
_OAUTH_URL_RE = re.compile(r"(https://accounts\.google\.com/\S+)")
VALID_GPUS = ("AUTO", "T4", "L4", "A100", "G4", "H100")
PAID_ONLY_GPUS = frozenset({"L4", "A100", "G4", "H100"})
KNOWN_PAID_EMAILS = frozenset({"chumlayan95@gmail.com"})
AUTO_PAID_CHAIN: tuple[str, ...] = ("H100", "G4", "A100", "L4")
PAID_GPU_FALLBACKS: dict[str, tuple[str, ...]] = {
    "AUTO": AUTO_PAID_CHAIN,
    "G4": ("G4", "A100", "L4"),
    "H100": ("H100", "G4", "A100", "L4"),
    "A100": ("A100", "L4"),
    "L4": ("L4",),
}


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


def colab_sessions_path_for_env(env: dict[str, str] | None) -> str | None:
    """Return an isolated per-profile colab-cli sessions.json path, or None for default HOME."""
    if not env:
        return None
    explicit = (env.get("COLAB_CLI_CONFIG_PATH") or "").strip()
    if explicit:
        return explicit
    xdg_cfg = (env.get("XDG_CONFIG_HOME") or "").strip()
    if xdg_cfg:
        return str(Path(xdg_cfg) / "colab-cli" / "sessions.json")
    return None


def colab_config_args(env: dict[str, str] | None) -> list[str]:
    """Return global `--config <sessions.json>` args so colab-cli isolates state per account."""
    cfg_path = colab_sessions_path_for_env(env)
    return ["--config", cfg_path] if cfg_path else []


_LEASE_LOCK = threading.Lock()
_HELD_LEASES: dict[tuple[str, str], tuple[int, int]] = {}


def release_colab_lease_for_env(env: dict[str, str] | None) -> None:
    """Release any in-process/OS account lease recorded in `env`."""
    if not env:
        return
    pool_dir_raw = (env.get("COLAB_POOL_DIR") or "").strip()
    acct_name = (env.get("COLAB_POOL_ACCOUNT") or "").strip()
    if not pool_dir_raw or not acct_name:
        return
    try:
        key = (str(Path(pool_dir_raw).resolve()), acct_name)
    except OSError:
        key = (pool_dir_raw, acct_name)
    with _LEASE_LOCK:
        held = _HELD_LEASES.pop(key, None)
    if held is None:
        return
    fd, _tid = held
    try:
        if fcntl is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


@dataclass(frozen=True)
class ColabProfile:
    """Isolated google-colab-cli credential and session profile."""

    name: str
    config_home: Path | None = None
    data_home: Path | None = None
    proxy_url: str = ""
    email: str = ""
    tier: str = "free"
    adopted_endpoint: str = ""
    adopted_gpu: str = ""
    pool_dir: Path | None = None

    def sessions_path(self) -> Path | None:
        if self.config_home is None:
            return None
        return self.config_home / "colab-cli" / "sessions.json"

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
        *,
        include_proxy: bool = True,
    ) -> dict[str, str]:
        env = dict(os.environ if base_env is None else base_env)
        if self.config_home is not None:
            self.config_home.mkdir(parents=True, exist_ok=True)
            env["XDG_CONFIG_HOME"] = str(self.config_home)
            sp = self.sessions_path()
            assert sp is not None
            sp.parent.mkdir(parents=True, exist_ok=True)
            env["COLAB_CLI_CONFIG_PATH"] = str(sp)
        else:
            env.pop("COLAB_CLI_CONFIG_PATH", None)
        if self.data_home is not None:
            self.data_home.mkdir(parents=True, exist_ok=True)
            env["XDG_DATA_HOME"] = str(self.data_home)
        proxy = (self.proxy_url or fallback_proxy).strip() if include_proxy else ""
        if proxy:
            env["HTTPS_PROXY"] = proxy
            env["HTTP_PROXY"] = proxy
            env["https_proxy"] = proxy
            env["http_proxy"] = proxy
        else:
            for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
                env.pop(k, None)
        env["COLAB_POOL_ACCOUNT"] = self.name
        if self.pool_dir is not None:
            env["COLAB_POOL_DIR"] = str(self.pool_dir.resolve())
        return env


_ADOPT_SCRIPT = """
import json, os, sys
from colab_cli.common import state
from colab_cli.state import SessionState

if os.environ.get("COLAB_CLI_CONFIG_PATH"):
    state.config_path = os.environ["COLAB_CLI_CONFIG_PATH"]
target_session = sys.argv[1]
target_gpu = sys.argv[2].strip().upper()
local_sessions, assignments = state.sync_sessions()
busy = {s.endpoint for n, s in local_sessions.items() if n != target_session and s.endpoint}
for a in assignments:
    acc = (a.accelerator.value if hasattr(a.accelerator, "value") else str(a.accelerator)).upper()
    if acc != target_gpu or a.endpoint in busy:
        continue
    info = getattr(a, "runtime_proxy_info", None)
    if not info or not getattr(info, "url", "") or not getattr(info, "token", ""):
        continue
    sess = SessionState(
        name=target_session,
        token=info.token,
        url=info.url,
        endpoint=a.endpoint,
        token_expires_at=info.expires_at(),
        variant=a.variant.name if hasattr(a.variant, "name") else str(a.variant),
        accelerator=acc,
        machine_shape=a.machine_shape.name if hasattr(a.machine_shape, "name") else str(a.machine_shape),
    )
    state.store.add(sess)
    print(json.dumps({"adopted": True, "endpoint": a.endpoint, "accelerator": acc}))
    sys.exit(0)
sys.exit(1)
"""

_DETACH_SCRIPT = """
import contextlib, os, sys
from colab_cli.common import state
from colab_cli.runtime import ColabRuntime

if os.environ.get("COLAB_CLI_CONFIG_PATH"):
    state.config_path = os.environ["COLAB_CLI_CONFIG_PATH"]
target_session = sys.argv[1]
s = state.get_session(target_session, ignore_missing_session=True)
try:
    if s and s.kernel_id:
        rt = ColabRuntime(s.url, s.token, kernel_id=s.kernel_id)
        with contextlib.suppress(Exception):
            rt.execute_code("import shutil; shutil.rmtree('/content/autodub', ignore_errors=True)", timeout=10.0)
        with contextlib.suppress(Exception):
            rt.stop(shutdown_kernel=True)
finally:
    state.store.remove(target_session)
"""

_LIST_SESSIONS_SCRIPT = """
import json, os
from colab_cli.common import state

if os.environ.get("COLAB_CLI_CONFIG_PATH"):
    state.config_path = os.environ["COLAB_CLI_CONFIG_PATH"]
rows = []
for a in state.client.list_assignments():
    acc = (a.accelerator.value if hasattr(a.accelerator, "value") else str(a.accelerator)).upper()
    rows.append({
        "endpoint": a.endpoint,
        "accelerator": acc,
        "shape": a.machine_shape.name if hasattr(a.machine_shape, "name") else str(a.machine_shape),
        "variant": a.variant.name if hasattr(a.variant, "name") else str(a.variant),
    })
print(json.dumps({"sessions": rows}))
"""

_DISCONNECT_SCRIPT = """
import contextlib, json, os, sys
from colab_cli.common import state
from colab_cli.runtime import ColabRuntime

if os.environ.get("COLAB_CLI_CONFIG_PATH"):
    state.config_path = os.environ["COLAB_CLI_CONFIG_PATH"]
target_ep = (sys.argv[1] if len(sys.argv) > 1 else "").strip()
local_sessions = state.store.list()
name_by_ep = {s.endpoint: n for n, s in local_sessions.items() if s.endpoint}
disconnected = []
for a in state.client.list_assignments():
    if target_ep and a.endpoint != target_ep:
        continue
    lname = name_by_ep.get(a.endpoint)
    if lname:
        s = state.store.get(lname)
        if s and s.kernel_id:
            with contextlib.suppress(Exception):
                ColabRuntime(s.url, s.token, kernel_id=s.kernel_id).stop(shutdown_kernel=True)
    with contextlib.suppress(Exception):
        state.client.unassign(a.endpoint)
        disconnected.append(a.endpoint)
    for n, s in list(local_sessions.items()):
        if s.endpoint == a.endpoint:
            state.store.remove(n)
print(json.dumps({"disconnected": disconnected}))
"""

DEFAULT_POOL_SETTINGS: dict[str, bool] = {
    "auto_disconnect_paid_gpu": True,
    "fallback_to_free_t4": True,
}


def _resolve_colab_python(colab_bin: str) -> str | None:
    """Return the venv python3 sibling of a real colab binary path, or None for bare names."""
    if not colab_bin or ("/" not in colab_bin and "\\" not in colab_bin):
        return None
    bin_path = Path(colab_bin)
    if not bin_path.exists():
        return None
    py_path = bin_path.resolve().with_name("python3")
    return str(py_path) if py_path.is_file() else None


def safe_stop_colab_session(
    colab_bin: str,
    session: str,
    env: dict[str, str],
    timeout_s: float = 25.0,
    *,
    keep_backend: bool = False,
) -> None:
    """Stop a CLI Colab session, or detach non-destructively when sharing a browser GPU VM."""
    try:
        if keep_backend:
            py_bin = _resolve_colab_python(colab_bin)
            if not py_bin:
                return
            try:
                subprocess.run(
                    [py_bin, "-c", _DETACH_SCRIPT, session],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=timeout_s,
                    check=False,
                )
            except (subprocess.TimeoutExpired, OSError):
                pass
            return
        try:
            subprocess.run(
                [colab_bin, *colab_config_args(env), "stop", "-s", session],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            pass
    finally:
        release_colab_lease_for_env(env)


class ColabPool:
    """Rotates Colab GPU session allocation across multiple authorized Google accounts."""

    def __init__(self, pool_dir: Path = DEFAULT_POOL_DIR) -> None:
        self.pool_dir = Path(pool_dir)

    def _email_file_for(self, name: str) -> Path:
        if name == "default":
            return self.pool_dir / "default_email.txt"
        return self.pool_dir / name / "email.txt"

    def _tier_file_for(self, name: str) -> Path:
        if name == "default":
            return self.pool_dir / "default_tier.txt"
        return self.pool_dir / name / "tier.txt"

    def _proxy_file_for(self, name: str) -> Path:
        if name == "default":
            return self.pool_dir / "default_proxy.txt"
        return self.pool_dir / name / "proxy.txt"

    def _settings_file(self) -> Path:
        return self.pool_dir / "settings.json"

    def _lock_file_for(self, name: str) -> Path:
        return self.pool_dir / ".locks" / f"{self._validate_profile_name(name)}.lock"

    def try_acquire_account_lease(self, name: str) -> bool:
        """Acquire a non-blocking cross-thread & cross-process lease for a Colab account."""
        clean_name = self._validate_profile_name(name)
        key = (str(self.pool_dir.resolve()), clean_name)
        tid = threading.get_ident()
        with _LEASE_LOCK:
            existing = _HELD_LEASES.get(key)
            if existing is not None:
                return existing[1] == tid
            lock_file = self._lock_file_for(clean_name)
            lock_file.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                os.close(fd)
                return False
            try:
                payload = f"{os.getpid()}:{tid}:{int(time.time())}\n".encode("utf-8")
                os.ftruncate(fd, 0)
                os.pwrite(fd, payload, 0)
            except OSError:
                pass
            _HELD_LEASES[key] = (fd, tid)
            return True

    def release_account_lease(self, name: str) -> None:
        """Release this process's lease for `name` if currently held."""
        clean_name = self._validate_profile_name(name)
        key = (str(self.pool_dir.resolve()), clean_name)
        with _LEASE_LOCK:
            held = _HELD_LEASES.pop(key, None)
        if held is None:
            return
        fd, _tid = held
        try:
            if fcntl is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def get_settings(self) -> dict[str, bool]:
        """Return persisted paid-GPU automation toggles."""
        out = dict(DEFAULT_POOL_SETTINGS)
        sf = self._settings_file()
        if sf.is_file():
            try:
                raw = json.loads(sf.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for key in DEFAULT_POOL_SETTINGS:
                        if key in raw:
                            out[key] = bool(raw[key])
            except ValueError:
                pass
        return out

    def update_settings(
        self,
        *,
        auto_disconnect_paid_gpu: bool | None = None,
        fallback_to_free_t4: bool | None = None,
    ) -> dict[str, bool]:
        """Persist updated paid-GPU automation toggles to settings.json."""
        cur = self.get_settings()
        if auto_disconnect_paid_gpu is not None:
            cur["auto_disconnect_paid_gpu"] = bool(auto_disconnect_paid_gpu)
        if fallback_to_free_t4 is not None:
            cur["fallback_to_free_t4"] = bool(fallback_to_free_t4)
        sf = self._settings_file()
        sf.parent.mkdir(parents=True, exist_ok=True)
        sf.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
        return cur

    def set_account_proxy(self, name: str, proxy_url: str) -> ColabProfile:
        clean = self._validate_profile_name(name)
        if clean != "default" and not (self.pool_dir / clean).is_dir():
            raise ValueError(f"Unknown Colab profile: {clean}")
        clean_proxy = (proxy_url or "").strip()
        pf = self._proxy_file_for(clean)
        if clean_proxy:
            pf.parent.mkdir(parents=True, exist_ok=True)
            pf.write_text(clean_proxy + "\n", encoding="utf-8")
        elif pf.is_file():
            pf.unlink()
        return self.get_profile(clean)

    def _load_tier(self, name: str, email: str = "") -> str:
        tf = self._tier_file_for(name)
        if tf.is_file():
            raw = tf.read_text(encoding="utf-8", errors="ignore").strip().lower()
            if raw in {"free", "paid"}:
                return raw
        if email.strip().lower() in KNOWN_PAID_EMAILS:
            return "paid"
        return "free"

    def _save_tier_choice(self, name: str, tier: str = "", email: str = "") -> None:
        clean_t = (tier or "").strip().lower()
        if clean_t not in {"free", "paid"} and email.strip().lower() in KNOWN_PAID_EMAILS:
            clean_t = "paid"
        if clean_t in {"free", "paid"}:
            tf = self._tier_file_for(name)
            tf.parent.mkdir(parents=True, exist_ok=True)
            tf.write_text(clean_t + "\n", encoding="utf-8")

    @staticmethod
    def _validate_profile_name(name: str) -> str:
        clean = (name or "").strip()
        if clean != "default" and not _SAFE_NAME_RE.match(clean):
            raise ValueError("Account profile name must match [A-Za-z0-9_-]{1,32}")
        return clean

    def set_account_tier(self, name: str, tier: str) -> ColabProfile:
        clean = self._validate_profile_name(name)
        clean_tier = (tier or "").strip().lower()
        if clean_tier not in {"free", "paid"}:
            raise ValueError("tier must be 'free' or 'paid'")
        if clean != "default" and not (self.pool_dir / clean).is_dir():
            raise ValueError(f"Unknown Colab profile: {clean}")
        self._save_tier_choice(clean, clean_tier)
        return self.get_profile(clean)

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
        profiles: list[ColabProfile] = [self.get_profile("default")]
        if self.pool_dir.is_dir():
            for d in sorted(self.pool_dir.iterdir()):
                if not d.is_dir() or d.name == "default" or d.name.startswith("."):
                    continue
                profiles.append(self.get_profile(d.name))
        return profiles

    def get_profile(self, name: str, *, resolve_email: bool = True) -> ColabProfile:
        clean = self._validate_profile_name(name)
        proxy_file = self._proxy_file_for(clean)
        proxy_url = proxy_file.read_text(encoding="utf-8").strip() if proxy_file.is_file() else ""
        if clean == "default":
            default_prof = ColabProfile(name="default", proxy_url=proxy_url)
            email = (
                self._load_or_backfill_email("default", default_prof.keyring_path(), proxy_url=proxy_url)
                if resolve_email
                else ""
            )
            return ColabProfile(
                name="default",
                proxy_url=proxy_url,
                email=email,
                tier=self._load_tier("default", email),
                pool_dir=self.pool_dir,
            )
        base = self.pool_dir / clean
        prof = ColabProfile(
            name=clean,
            config_home=base / "config",
            data_home=base / "data",
            proxy_url=proxy_url,
            pool_dir=self.pool_dir,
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
            tier=self._load_tier(clean, email),
            pool_dir=self.pool_dir,
        )

    def remove_account(self, name: str) -> bool:
        """Delete a named Colab pool profile directory (never removes 'default')."""
        clean = self._validate_profile_name(name)
        if clean == "default":
            raise ValueError("Cannot remove the 'default' profile")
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
        tier: str = "",
    ) -> ColabProfile:
        """Create an isolated XDG profile directory and trigger Colab OAuth login."""
        clean_tier = (tier or "").strip().lower()
        if clean_tier and clean_tier not in {"free", "paid"}:
            raise ValueError("tier must be 'free' or 'paid'")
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
        if clean_tier:
            self._save_tier_choice(prof.name, clean_tier)
        env = prof.build_env()
        subprocess.run([colab_bin, "usage"], env=env, check=False)
        kr_path = prof.keyring_path()
        resolved_email = ""
        if kr_path.is_file():
            expired_path = kr_path.with_name(kr_path.name + ".expired")
            try:
                if expired_path.is_file():
                    expired_path.unlink()
            except OSError:
                pass
            resolved_email = self._load_or_backfill_email(
                prof.name,
                kr_path,
                proxy_url=prof.proxy_url,
                force_refresh=True,
            )
        if not clean_tier and resolved_email:
            self._save_tier_choice(prof.name, "", email=resolved_email)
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

    def start_remote_oauth(
        self,
        name: str,
        colab_bin: str,
        tier: str = "paid",
        proxy_url: str = "",
    ) -> tuple[subprocess.Popen[str], str]:
        """Start `colab usage` under an isolated profile and capture the Google OAuth URL."""
        clean_name = self._validate_profile_name(name)
        clean_tier = (tier or "paid").strip().lower()
        if clean_tier not in {"free", "paid"}:
            raise ValueError("tier must be 'free' or 'paid'")
        prof = self.get_profile(clean_name, resolve_email=False)
        if prof.config_home is not None:
            prof.config_home.mkdir(parents=True, exist_ok=True)
        if prof.data_home is not None:
            prof.data_home.mkdir(parents=True, exist_ok=True)
        if proxy_url.strip() and clean_name != "default":
            (self.pool_dir / clean_name / "proxy.txt").write_text(
                proxy_url.strip() + "\n", encoding="utf-8"
            )
            prof = self.get_profile(clean_name, resolve_email=False)
        self._save_tier_choice(clean_name, clean_tier)

        kr_path = prof.keyring_path()
        for stale in (kr_path, kr_path.with_name(kr_path.name + ".expired")):
            try:
                if stale.is_file():
                    stale.unlink()
            except OSError:
                pass

        env = prof.build_env()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            [colab_bin, "usage"],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        line_q: queue.Queue[str | None] = queue.Queue()

        def _pump() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    line_q.put(line)
            finally:
                line_q.put(None)

        threading.Thread(target=_pump, daemon=True).start()

        deadline = time.monotonic() + 12.0
        seen_lines: list[str] = []
        auth_url = ""
        while time.monotonic() < deadline:
            rem = max(0.05, deadline - time.monotonic())
            try:
                line = line_q.get(timeout=rem)
            except queue.Empty:
                break
            if line is None:
                break
            seen_lines.append(line.rstrip())
            m = _OAUTH_URL_RE.search(line)
            if m:
                auth_url = m.group(1)
                break

        if not auth_url:
            try:
                proc.kill()
                proc.wait(timeout=3.0)
            except OSError:
                pass
            tail = " | ".join(seen_lines[-6:])
            raise RuntimeError(f"Could not capture Google OAuth URL from colab-cli ({tail or 'timeout'})")
        return proc, auth_url

    def finish_remote_oauth(
        self,
        name: str,
        proc: subprocess.Popen[str],
        code: str,
        tier: str = "",
    ) -> ColabProfile:
        """Complete an active `start_remote_oauth` flow with the user's pasted code."""
        clean_name = self._validate_profile_name(name)
        clean_code = (code or "").strip()
        if not clean_code:
            raise ValueError("Authorization code is required")
        try:
            if proc.stdin is not None:
                proc.stdin.write(clean_code + "\n")
                proc.stdin.flush()
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=25.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)
            raise RuntimeError("Timed out exchanging Google OAuth code with Colab")

        prof = self.get_profile(clean_name, resolve_email=False)
        kr_path = prof.keyring_path()
        resolved_email = ""
        if kr_path.is_file():
            expired_path = kr_path.with_name(kr_path.name + ".expired")
            try:
                if expired_path.is_file():
                    expired_path.unlink()
            except OSError:
                pass
            resolved_email = self._load_or_backfill_email(
                clean_name,
                kr_path,
                proxy_url=prof.proxy_url,
                force_refresh=True,
            )
        self._save_tier_choice(clean_name, tier=tier, email=resolved_email)
        updated = self.get_profile(clean_name)
        if not updated.is_authenticated():
            raise RuntimeError("Google OAuth authorization failed or was rejected")
        return updated

    def _run_colab_json_script(
        self,
        colab_bin: str,
        prof: ColabProfile,
        script: str,
        *args: str,
        timeout_s: float = 15.0,
    ) -> dict | None:
        """Run a short helper script under `colab`'s virtualenv python3 and parse its JSON line."""
        py_bin = _resolve_colab_python(colab_bin)
        if not py_bin:
            return None
        try:
            res = subprocess.run(
                [py_bin, "-c", script, *args],
                env=prof.build_env(include_proxy=False),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None
        if res.returncode != 0:
            return None
        for line in reversed((res.stdout or "").splitlines()):
            raw = line.strip()
            if raw.startswith("{"):
                try:
                    data = json.loads(raw)
                    if isinstance(data, dict):
                        return data
                except ValueError:
                    continue
        return None

    def list_active_sessions(
        self,
        name: str,
        colab_bin: str,
        timeout_s: float = 10.0,
    ) -> list[dict[str, str]]:
        """Query live Colab server assignments for an authenticated profile."""
        clean = self._validate_profile_name(name)
        if clean != "default" and not (self.pool_dir / clean).is_dir():
            raise ValueError(f"Unknown Colab profile: {clean}")
        prof = self.get_profile(clean, resolve_email=False)
        if not prof.is_authenticated():
            return []
        data = self._run_colab_json_script(
            colab_bin, prof, _LIST_SESSIONS_SCRIPT, timeout_s=timeout_s
        )
        if not data:
            return []
        return [
            {
                "endpoint": str(row.get("endpoint") or ""),
                "accelerator": str(row.get("accelerator") or ""),
                "shape": str(row.get("shape") or ""),
                "variant": str(row.get("variant") or ""),
            }
            for row in (data.get("sessions") or [])
            if isinstance(row, dict) and row.get("endpoint")
        ]

    def disconnect_account_sessions(
        self,
        name: str,
        colab_bin: str,
        endpoint: str = "",
        timeout_s: float = 20.0,
    ) -> list[str]:
        """Unassign one (or all) live Colab runtimes on `name` to stop Compute Unit burn."""
        clean = self._validate_profile_name(name)
        if clean != "default" and not (self.pool_dir / clean).is_dir():
            raise ValueError(f"Unknown Colab profile: {clean}")
        prof = self.get_profile(clean, resolve_email=False)
        if not prof.is_authenticated():
            return []
        data = self._run_colab_json_script(
            colab_bin,
            prof,
            _DISCONNECT_SCRIPT,
            (endpoint or "").strip(),
            timeout_s=timeout_s,
        )
        if not data:
            return []
        return [str(ep) for ep in (data.get("disconnected") or []) if ep]

    def disconnect_all_paid_sessions(self, colab_bin: str) -> dict[str, list[str]]:
        """Disconnect live runtimes across all authenticated unique Paid accounts."""
        auth_profiles = [p for p in self.list_profiles() if p.is_authenticated()]
        dup_map = find_duplicate_emails(auth_profiles)
        results: dict[str, list[str]] = {}
        for prof in auth_profiles:
            if prof.name in dup_map or prof.tier != "paid":
                continue
            eps = self.disconnect_account_sessions(prof.name, colab_bin)
            if eps:
                results[prof.name] = eps
        return results

    def _try_adopt_browser_session(
        self,
        colab_bin: str,
        session: str,
        target_gpu: str,
        prof: ColabProfile,
        timeout_s: float = 15.0,
    ) -> str:
        """Bind `session` to an existing browser-connected server assignment matching `target_gpu`."""
        data = self._run_colab_json_script(
            colab_bin, prof, _ADOPT_SCRIPT, session, target_gpu, timeout_s=timeout_s
        )
        return str(data.get("endpoint") or "").strip() if data else ""

    def allocate_session(
        self,
        colab_bin: str,
        session: str,
        gpu: str = "T4",
        wait_cycles: int = 2,
        cooldown_s: float = 30.0,
        fallback_proxy: str = "",
        start_offset: int = 0,
        allow_free_fallback: bool | None = None,
        account: str = "",
    ) -> ColabProfile:
        """Try `colab new` across tier-eligible authenticated accounts until one allocates a GPU."""
        clean_gpu = (gpu or "T4").strip().upper() or "T4"
        if clean_gpu not in VALID_GPUS:
            raise ValueError(f"Unsupported Colab GPU: {gpu}")

        is_auto = clean_gpu == "AUTO"
        effective_free_fallback = (
            True if (allow_free_fallback is None and is_auto) else bool(allow_free_fallback)
        )
        clean_account = self._validate_profile_name(account) if (account or "").strip() else ""

        if clean_account:
            if clean_account != "default" and not (self.pool_dir / clean_account).is_dir():
                raise ValueError(f"Unknown Colab profile: {clean_account}")
            pinned = self.get_profile(clean_account)
            if not pinned.is_authenticated():
                raise RuntimeError(f"Colab account '{clean_account}' is not authenticated")
            candidates: list[ColabProfile] = [pinned]
        else:
            all_profiles = self.list_profiles()
            auth_profiles = [p for p in all_profiles if p.is_authenticated()]
            dup_map = find_duplicate_emails(auth_profiles)
            candidates = []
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
                candidates = [self.get_profile("default", resolve_email=False)]

            if clean_gpu in PAID_ONLY_GPUS or is_auto:
                paid = [p for p in candidates if p.tier == "paid"]
                if not paid:
                    if effective_free_fallback:
                        print(
                            f"[pool] Paid {clean_gpu} unavailable; auto-falling back to Free T4 Pool...",
                            flush=True,
                        )
                        return self.allocate_session(
                            colab_bin=colab_bin,
                            session=session,
                            gpu="T4",
                            wait_cycles=wait_cycles,
                            cooldown_s=cooldown_s,
                            fallback_proxy=fallback_proxy,
                            start_offset=start_offset,
                            allow_free_fallback=False,
                            account="",
                        )
                    raise RuntimeError(
                        f"Colab {clean_gpu} requires an authenticated Paid account "
                        f"(e.g. chumlayan95@gmail.com). Connect or mark a Paid account in "
                        f"Studio section 5, or select Free Pool (T4)."
                    )
                candidates = paid
            else:
                free = [p for p in candidates if p.tier != "paid"]
                if free:
                    candidates = free

            if len(candidates) > 1 and start_offset:
                off = start_offset % len(candidates)
                candidates = candidates[off:] + candidates[:off]

        print(
            f"[pool] Colab accounts ready ({len(candidates)}): "
            + ", ".join(p.name for p in candidates),
            flush=True,
        )
        gpu_chain = (
            PAID_GPU_FALLBACKS.get(clean_gpu, (clean_gpu,))
            if (clean_gpu in PAID_ONLY_GPUS or is_auto)
            else (clean_gpu,)
        )
        last_err = ""
        cycles = 1 if is_auto else max(1, wait_cycles)
        rejected_pairs: set[tuple[str, str]] = set()

        def _try_new(target_gpu: str, cmd_env: dict[str, str]) -> tuple[int, str]:
            cmd_env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
            cmd_env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "60")
            cmd = [colab_bin, *colab_config_args(cmd_env), "new", "-s", session, "--gpu", target_gpu]
            if target_gpu == "A100":
                cmd.append("--high-mem")
            try:
                res = subprocess.run(
                    cmd,
                    env=cmd_env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=90,
                )
                return res.returncode, (res.stdout or "").strip()
            except subprocess.TimeoutExpired as exc:
                partial = exc.stdout or ""
                if isinstance(partial, bytes):
                    partial = partial.decode("utf-8", errors="ignore")
                return 124, (partial + "\ncolab new timed out after 90s").strip()

        for cycle in range(cycles):
            for target_gpu in gpu_chain:
                for prof in candidates:
                    if (prof.name, target_gpu) in rejected_pairs:
                        continue
                    if not self.try_acquire_account_lease(prof.name):
                        print(
                            f"[pool] Skipping busy account '{prof.name}' "
                            "(leased by another active job)",
                            flush=True,
                        )
                        continue
                    allocated = False
                    try:
                        adopted_ep = self._try_adopt_browser_session(colab_bin, session, target_gpu, prof)
                        if adopted_ep:
                            if target_gpu != clean_gpu:
                                print(
                                    f"[pool] '{clean_gpu}' unavailable; attached to existing browser "
                                    f"'{target_gpu}' runtime ({adopted_ep}) on account '{prof.name}'",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"[pool] Attached to existing browser {target_gpu} runtime "
                                    f"({adopted_ep}) on account '{prof.name}'",
                                    flush=True,
                                )
                            allocated = True
                            return replace(prof, adopted_endpoint=adopted_ep, adopted_gpu=target_gpu)

                        has_proxy = bool((prof.proxy_url or fallback_proxy).strip())
                        env = prof.build_env(fallback_proxy=fallback_proxy, include_proxy=True)
                        rc, out = _try_new(target_gpu, env)
                        if (
                            rc != 0
                            and has_proxy
                            and any(
                                tok in out.lower()
                                for tok in (
                                    "proxyerror",
                                    "502 bad gateway",
                                    "tunnel connection failed",
                                    "cannot connect to proxy",
                                    "connection reset",
                                )
                            )
                        ):
                            print(f"[pool] Proxy error on '{prof.name}'; retrying '{target_gpu}' direct...", flush=True)
                            rc, out = _try_new(target_gpu, prof.build_env(fallback_proxy="", include_proxy=False))
                        if out:
                            print(out, flush=True)
                        if rc == 0:
                            actual_gpu = target_gpu
                            if target_gpu == "G4" and _resolve_colab_python(colab_bin):
                                try:
                                    sess_rows = self.list_active_sessions(prof.name, colab_bin)
                                    eps = [str(r.get("endpoint") or "").lower() for r in sess_rows]
                                    if any(ep.startswith("gpu-a100-") for ep in eps) and not any(
                                        ep.startswith("gpu-g4-") for ep in eps
                                    ):
                                        actual_gpu = "A100"
                                except Exception:
                                    pass
                            if actual_gpu != clean_gpu:
                                print(
                                    f"[pool] '{clean_gpu}' capacity unavailable; connected fallback "
                                    f"'{actual_gpu}' runtime on '{prof.name}'",
                                    flush=True,
                                )
                            else:
                                print(f"[pool] Allocated {actual_gpu} runtime on account '{prof.name}'", flush=True)
                            allocated = True
                            return replace(prof, adopted_gpu=actual_gpu)

                        low_out = out.lower()
                        if "allocation request for" in low_out and "timed out" in low_out:
                            reconcile_chain = ("G4", "A100") if target_gpu == "G4" else (target_gpu,)
                            for check_gpu in reconcile_chain:
                                reconciled_ep = self._try_adopt_browser_session(
                                    colab_bin, session, check_gpu, prof
                                )
                                if reconciled_ep:
                                    print(
                                        f"[pool] Reconciled server-assigned {check_gpu} runtime "
                                        f"({reconciled_ep}) on '{prof.name}' after client timeout",
                                        flush=True,
                                    )
                                    allocated = True
                                    return replace(prof, adopted_endpoint="", adopted_gpu=check_gpu)

                        lines = [l.strip() for l in out.splitlines() if l.strip()]
                        last_err = lines[-1] if lines else f"exit {rc}"
                        print(
                            f"[pool] Account '{prof.name}' failed to allocate {target_gpu} ({last_err})",
                            flush=True,
                        )
                        if "backend rejected accelerator" in low_out:
                            rejected_pairs.add((prof.name, target_gpu))
                        elif not any(
                            tok in low_out
                            for tok in (
                                "invalid_grant",
                                "expired or revoked",
                                "aborted",
                                "authorization",
                                "allocation refused",
                            )
                        ):
                            safe_stop_colab_session(colab_bin, session, prof.build_env(include_proxy=False))
                    finally:
                        if not allocated:
                            self.release_account_lease(prof.name)

            if cycle < cycles - 1 and cooldown_s > 0:
                print(
                    f"[pool] All {len(candidates)} account(s) busy/503; "
                    f"retrying in {cooldown_s:.0f}s (cycle {cycle + 2}/{cycles})...",
                    flush=True,
                )
                time.sleep(cooldown_s)

        if (clean_gpu in PAID_ONLY_GPUS or is_auto) and effective_free_fallback:
            if clean_account:
                print(
                    f"[pool] Paid {clean_gpu} unavailable on '{clean_account}'; "
                    "auto-falling back to Free T4 Pool...",
                    flush=True,
                )
            else:
                print(
                    f"[pool] Paid {clean_gpu} unavailable; auto-falling back to Free T4 Pool...",
                    flush=True,
                )
            return self.allocate_session(
                colab_bin=colab_bin,
                session=session,
                gpu="T4",
                wait_cycles=wait_cycles,
                cooldown_s=cooldown_s,
                fallback_proxy=fallback_proxy,
                start_offset=start_offset,
                allow_free_fallback=False,
                account=clean_account,
            )

        raise RuntimeError(
            f"Colab {clean_gpu} unavailable across {len(candidates)} account(s): {last_err}"
        )
