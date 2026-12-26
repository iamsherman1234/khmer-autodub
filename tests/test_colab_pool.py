"""Unit tests for Multi-Account Colab Pool isolation and 503 failover rotation."""

import base64
import io
import json
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from colab_pool import (
    ColabPool,
    ColabProfile,
    colab_config_args,
    colab_sessions_path_for_env,
    fetch_keyring_email,
    find_duplicate_emails,
    safe_stop_colab_session,
)


def _strip_cfg(cmd: list[str]) -> list[str]:
    """Strip leading global `--config <path>` so mock assertions inspect the subcommand cleanly."""
    if len(cmd) >= 3 and cmd[1] == "--config":
        return [cmd[0], *cmd[3:]]
    return cmd


class TestColabPool(unittest.TestCase):
    def test_profile_build_env_isolates_xdg_and_proxy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = ColabProfile(
                name="acc2",
                config_home=Path(tmp) / "cfg",
                data_home=Path(tmp) / "dat",
                proxy_url="http://127.0.0.1:8888",
            )
            env = p.build_env(base_env={"PATH": "/usr/bin"})
            self.assertEqual(env["XDG_CONFIG_HOME"], str(Path(tmp) / "cfg"))
            self.assertEqual(env["XDG_DATA_HOME"], str(Path(tmp) / "dat"))
            self.assertEqual(env["HTTPS_PROXY"], "http://127.0.0.1:8888")
            self.assertTrue((Path(tmp) / "cfg").is_dir())
            self.assertTrue((Path(tmp) / "dat").is_dir())

    def test_allocate_session_rotates_past_503_to_next_authenticated_account(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pool_dir = Path(tmp) / "pool"
            acc2_kr = pool_dir / "acc2" / "data" / "python_keyring" / "keyring_pass.cfg"
            acc2_kr.parent.mkdir(parents=True)
            acc2_kr.write_text("[google-colab-cli]\noauth=dummy_token_1234567890\n", encoding="utf-8")

            pool = ColabPool(pool_dir=pool_dir)
            seen_envs: list[str] = []

            def fake_run(cmd, env=None, **_kwargs):
                if _strip_cfg(cmd)[1] == "new":
                    xdg = (env or {}).get("XDG_DATA_HOME", "default")
                    seen_envs.append(xdg)
                    if xdg == "default":
                        return subprocess.CompletedProcess(cmd, 1, stdout="HTTP 503 capacity unavailable")
                    return subprocess.CompletedProcess(cmd, 0, stdout="[colab] Creating session...\n")
                return subprocess.CompletedProcess(cmd, 0, stdout="")

            with (
                patch.object(ColabProfile, "is_authenticated", return_value=True),
                patch("colab_pool.subprocess.run", side_effect=fake_run),
            ):
                chosen = pool.allocate_session("colab", "autodub_test", gpu="T4", wait_cycles=1)

            self.assertEqual(chosen.name, "acc2")
            self.assertEqual(seen_envs, ["default", str(pool_dir / "acc2" / "data")])

    def test_allocate_session_honors_start_offset_for_shard_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pool_dir = Path(tmp) / "pool"
            (pool_dir / "acc2" / "data" / "python_keyring").mkdir(parents=True)
            pool = ColabPool(pool_dir=pool_dir)
            seen_envs: list[str] = []

            def fake_run(cmd, env=None, **_kwargs):
                if _strip_cfg(cmd)[1] == "new":
                    seen_envs.append((env or {}).get("XDG_DATA_HOME", "default"))
                    return subprocess.CompletedProcess(cmd, 0, stdout="[colab] Creating session...\n")
                return subprocess.CompletedProcess(cmd, 0, stdout="")

            with (
                patch.object(ColabProfile, "is_authenticated", return_value=True),
                patch("colab_pool.subprocess.run", side_effect=fake_run),
            ):
                chosen = pool.allocate_session("colab", "s_shard2", gpu="T4", wait_cycles=1, start_offset=1)

            self.assertEqual(chosen.name, "acc2")
            self.assertEqual(seen_envs, [str(pool_dir / "acc2" / "data")])

    def test_allocate_session_uses_devnull_stdin_and_rotates_past_oauth_abort_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pool_dir = Path(tmp) / "pool"
            for name in ("acc2", "acc3"):
                kr = pool_dir / name / "data" / "python_keyring" / "keyring_pass.cfg"
                kr.parent.mkdir(parents=True)
                kr.write_text("[google-colab-cli]\noauth=dummy_token_1234567890\n", encoding="utf-8")

            pool = ColabPool(pool_dir=pool_dir)
            seen_calls: list[tuple[str, object, object]] = []
            stop_envs: list[str] = []

            def fake_run(cmd, env=None, **kwargs):
                xdg = (env or {}).get("XDG_DATA_HOME", "default")
                if _strip_cfg(cmd)[1] == "stop":
                    stop_envs.append(xdg)
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                seen_calls.append((xdg, kwargs.get("stdin"), kwargs.get("timeout")))
                if xdg == "default":
                    raise subprocess.TimeoutExpired(cmd, 150, output="still waiting")
                if xdg.endswith("acc2/data"):
                    return subprocess.CompletedProcess(
                        cmd,
                        1,
                        stdout="WARNING - Failed to refresh token: invalid_grant: Token has been expired or revoked.\nAborted.",
                    )
                return subprocess.CompletedProcess(cmd, 0, stdout="[colab] Session READY.\n")

            with (
                patch.object(ColabProfile, "is_authenticated", return_value=True),
                patch("colab_pool.subprocess.run", side_effect=fake_run),
            ):
                chosen = pool.allocate_session("colab", "autodub_test", gpu="T4", wait_cycles=1)

            self.assertEqual(chosen.name, "acc3")
            self.assertEqual(len(seen_calls), 3)
            for _, stdin_val, timeout_val in seen_calls:
                self.assertEqual(stdin_val, subprocess.DEVNULL)
                self.assertEqual(timeout_val, 90)
            # Timed-out default session receives a stop cleanup; aborted expired OAuth acc2 skips stop.
            self.assertEqual(stop_envs, ["default"])

    def test_profile_email_resolves_via_refresh_persists_and_survives_token_expiry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()
            pool_dir = Path(tmp) / "pool"
            acc2_kr = pool_dir / "acc2" / "data" / "python_keyring" / "keyring_pass.cfg"
            acc2_kr.parent.mkdir(parents=True)
            creds_payload = json.dumps(
                {
                    "token": "stale_tok",
                    "refresh_token": "rtok_1",
                    "client_id": "cid",
                    "client_secret": "csec",
                    "token_uri": "https://oauth2.googleapis.com/token",
                }
            )
            encoded = base64.b64encode(creds_payload.encode("utf-8")).decode("ascii")
            acc2_kr.write_text(f"[google-colab-cli]\noauth = {encoded}\n", encoding="utf-8")
            expired_marker = acc2_kr.with_name(acc2_kr.name + ".expired")
            expired_marker.write_text("expired", encoding="utf-8")

            seen_requests: list[tuple[str, str]] = []

            class FakeResp:
                def __init__(self, body: dict[str, object]) -> None:
                    self._raw = json.dumps(body).encode("utf-8")

                def read(self) -> bytes:
                    return self._raw

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return False

            class FakeOpener:
                def open(self, req, timeout=None):
                    url = req.full_url
                    auth = req.headers.get("Authorization", "")
                    seen_requests.append((url, auth))
                    if "userinfo" in url:
                        if auth == "Bearer stale_tok":
                            raise urllib.error.HTTPError(
                                url, 401, "Unauthorized", {}, io.BytesIO(b"")
                            )
                        if auth == "Bearer fresh_tok":
                            return FakeResp({"email": "acc2@example.com"})
                    if url == "https://oauth2.googleapis.com/token":
                        return FakeResp({"access_token": "fresh_tok"})
                    raise AssertionError(f"Unexpected request: {url} {auth}")

            pool = ColabPool(pool_dir=pool_dir)
            with (
                patch("colab_pool.Path.home", return_value=fake_home),
                patch("colab_pool.urllib.request.build_opener", return_value=FakeOpener()),
                patch(
                    "colab_pool.subprocess.run",
                    return_value=subprocess.CompletedProcess(["colab", "usage"], 0, stdout=""),
                ),
            ):
                prof = pool.register_account("acc2", "colab")

            self.assertEqual(prof.email, "acc2@example.com")
            self.assertEqual(
                (pool_dir / "acc2" / "email.txt").read_text(encoding="utf-8").strip(),
                "acc2@example.com",
            )
            self.assertFalse(expired_marker.exists())
            self.assertEqual(len(seen_requests), 3)

            # Simulate later token quarantine/expiry: cached email.txt survives with zero network calls.
            acc2_kr.rename(expired_marker)

            def fail_opener(*_args, **_kwargs):
                raise AssertionError("network should not be called when cached email.txt exists")

            with (
                patch("colab_pool.Path.home", return_value=fake_home),
                patch("colab_pool.urllib.request.build_opener", side_effect=fail_opener),
            ):
                cached_prof = pool.get_profile("acc2")
                listed = {p.name: p.email for p in pool.list_profiles()}

            self.assertEqual(cached_prof.email, "acc2@example.com")
            self.assertEqual(listed.get("acc2"), "acc2@example.com")

            # Dummy non-JSON keyring values never attempt network calls and return empty string.
            dummy_kr = Path(tmp) / "dummy.cfg"
            dummy_kr.write_text("[google-colab-cli]\noauth=dummy_token_1234567890\n", encoding="utf-8")
            with patch("colab_pool.urllib.request.build_opener", side_effect=fail_opener):
                self.assertEqual(fetch_keyring_email(dummy_kr), "")

    def test_remove_account_and_skip_duplicate_emails_in_allocate_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()
            pool_dir = Path(tmp) / "pool"
            pool_dir.mkdir(parents=True)
            (pool_dir / "default_email.txt").write_text("dup@example.com\n", encoding="utf-8")
            for name, email in (("acc2", "dup@example.com"), ("acc3", "dup@example.com"), ("acc4", "unique@example.com")):
                prof_dir = pool_dir / name
                kr = prof_dir / "data" / "python_keyring" / "keyring_pass.cfg"
                kr.parent.mkdir(parents=True)
                kr.write_text("[google-colab-cli]\noauth=dummy_token_1234567890\n", encoding="utf-8")
                (prof_dir / "email.txt").write_text(f"{email}\n", encoding="utf-8")

            pool = ColabPool(pool_dir=pool_dir)
            with self.assertRaises(ValueError):
                pool.remove_account("default")
            self.assertFalse(pool.remove_account("missing"))
            self.assertTrue(pool.remove_account("acc2"))
            self.assertFalse((pool_dir / "acc2").exists())

            seen_envs: list[str] = []

            def fake_run(cmd, env=None, **_kwargs):
                if _strip_cfg(cmd)[1] == "new":
                    xdg = (env or {}).get("XDG_DATA_HOME", "default")
                    seen_envs.append(xdg)
                    if xdg == "default":
                        return subprocess.CompletedProcess(cmd, 1, stdout="HTTP 503 capacity unavailable")
                    return subprocess.CompletedProcess(cmd, 0, stdout="[colab] Session READY.\n")
                return subprocess.CompletedProcess(cmd, 0, stdout="")

            stdout_buf = io.StringIO()
            with (
                patch("colab_pool.Path.home", return_value=fake_home),
                patch.object(ColabProfile, "is_authenticated", return_value=True),
                patch("colab_pool.subprocess.run", side_effect=fake_run),
                patch("sys.stdout", stdout_buf),
            ):
                chosen = pool.allocate_session("colab", "autodub_test", gpu="T4", wait_cycles=1)

            self.assertEqual(chosen.name, "acc4")
            self.assertEqual(seen_envs, ["default", str(pool_dir / "acc4" / "data")])
            self.assertIn("Skipping duplicate account 'acc3'", stdout_buf.getvalue())

            # Re-registering acc3 with an email already held by default warns loudly.
            (pool_dir / "acc3" / "email.txt").unlink()
            warn_buf = io.StringIO()
            with (
                patch("colab_pool.Path.home", return_value=fake_home),
                patch("colab_pool.fetch_keyring_email", return_value="dup@example.com"),
                patch(
                    "colab_pool.subprocess.run",
                    return_value=subprocess.CompletedProcess(["colab", "usage"], 0, stdout=""),
                ),
                patch("sys.stdout", warn_buf),
            ):
                reg = pool.register_account("acc3", "colab")

            self.assertEqual(reg.email, "dup@example.com")
            self.assertIn("[pool] WARNING: Account 'acc3' uses the same email", warn_buf.getvalue())
            self.assertEqual(
                find_duplicate_emails(
                    [
                        ColabProfile(name="default", email="dup@example.com"),
                        ColabProfile(name="acc3", email="DUP@example.com"),
                        ColabProfile(name="acc4", email=""),
                    ]
                ),
                {"acc3": "default"},
            )

    def test_paid_vs_free_tier_routing_and_known_paid_email(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()
            pool_dir = Path(tmp) / "pool"
            pool_dir.mkdir(parents=True)
            (pool_dir / "default_email.txt").write_text("free_main@example.com\n", encoding="utf-8")

            pro_dir = pool_dir / "pro1"
            kr = pro_dir / "data" / "python_keyring" / "keyring_pass.cfg"
            kr.parent.mkdir(parents=True)
            kr.write_text("[google-colab-cli]\noauth=dummy_token_1234567890\n", encoding="utf-8")
            (pro_dir / "email.txt").write_text("chumlayan95@gmail.com\n", encoding="utf-8")

            pool = ColabPool(pool_dir=pool_dir)
            with patch("colab_pool.Path.home", return_value=fake_home):
                pro_prof = pool.get_profile("pro1")
                def_prof = pool.get_profile("default")
                self.assertEqual(pro_prof.tier, "paid")
                self.assertEqual(def_prof.tier, "free")

                seen_calls: list[tuple[str, str, str, str]] = []

                def fake_run(cmd, env=None, **_kwargs):
                    xdg = (env or {}).get("XDG_DATA_HOME", "default")
                    gpu_flag = cmd[cmd.index("--gpu") + 1]
                    retries = (env or {}).get("COLAB_CLI_ASSIGN_RETRIES", "")
                    req_to = (env or {}).get("COLAB_CLI_REQUEST_TIMEOUT", "")
                    seen_calls.append((xdg, gpu_flag, retries, req_to))
                    return subprocess.CompletedProcess(cmd, 0, stdout="[colab] Session READY.\n")

                with (
                    patch.object(ColabProfile, "is_authenticated", return_value=True),
                    patch("colab_pool.subprocess.run", side_effect=fake_run),
                ):
                    picked_t4 = pool.allocate_session("colab", "s_t4", gpu="T4", wait_cycles=1, start_offset=1)
                    picked_l4 = pool.allocate_session("colab", "s_l4", gpu="L4", wait_cycles=1, start_offset=0)
                    picked_g4 = pool.allocate_session("colab", "s_g4", gpu="g4", wait_cycles=1, start_offset=0)

                self.assertEqual(picked_t4.name, "default")
                self.assertEqual(picked_l4.name, "pro1")
                self.assertEqual(picked_g4.name, "pro1")
                self.assertEqual(
                    seen_calls,
                    [
                        ("default", "T4", "0", "60"),
                        (str(pro_dir / "data"), "L4", "0", "60"),
                        (str(pro_dir / "data"), "G4", "0", "60"),
                    ],
                )

                # Verify G4 falls back automatically to A100 on HTTP 503 capacity error (staying on paid account).
                fb_calls: list[tuple[str, str]] = []

                def fake_fallback(cmd, env=None, **_kwargs):
                    if _strip_cfg(cmd)[1] == "stop":
                        return subprocess.CompletedProcess(cmd, 0, stdout="")
                    xdg = (env or {}).get("XDG_DATA_HOME", "default")
                    gpu_flag = cmd[cmd.index("--gpu") + 1]
                    fb_calls.append((xdg, gpu_flag))
                    if gpu_flag == "G4":
                        return subprocess.CompletedProcess(cmd, 1, stdout="HTTP 503 capacity unavailable")
                    return subprocess.CompletedProcess(cmd, 0, stdout="[colab] Session READY.\n")

                with (
                    patch.object(ColabProfile, "is_authenticated", return_value=True),
                    patch("colab_pool.subprocess.run", side_effect=fake_fallback),
                ):
                    picked_fb = pool.allocate_session("colab", "s_fb", gpu="G4", wait_cycles=1)
                self.assertEqual(picked_fb.name, "pro1")
                self.assertEqual(fb_calls, [(str(pro_dir / "data"), "G4"), (str(pro_dir / "data"), "A100")])

                pool.set_account_tier("pro1", "free")
                self.assertEqual(pool.get_profile("pro1").tier, "free")
                with (
                    patch.object(ColabProfile, "is_authenticated", return_value=True),
                    self.assertRaises(RuntimeError) as ctx,
                ):
                    pool.allocate_session("colab", "s_fail", gpu="G4", wait_cycles=1)
                self.assertIn("Paid account", str(ctx.exception))

    def test_start_and_finish_remote_oauth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pool_dir = Path(tmp) / "pool"
            pool = ColabPool(pool_dir=pool_dir)

            class _CaptureStdin(io.StringIO):
                def __init__(self) -> None:
                    super().__init__()
                    self.written = ""

                def close(self) -> None:
                    self.written = self.getvalue()
                    super().close()

            class _FakeProc:
                def __init__(self, target_kr: Path) -> None:
                    self._kr = target_kr
                    self.stdin = _CaptureStdin()
                    self.stdout = io.StringIO(
                        "To authorize colab-cli, visit:\n"
                        "  https://accounts.google.com/o/oauth2/auth?client_id=abc&scope=xyz\n"
                        "After approving, enter code:\n"
                    )
                    self.returncode = None

                def wait(self, timeout=None):
                    captured = self.stdin.written if self.stdin.closed else self.stdin.getvalue()
                    if "my_auth_code_99" in captured:
                        self._kr.parent.mkdir(parents=True, exist_ok=True)
                        self._kr.write_text("[google-colab-cli]\noauth=real_saved_token_abcdef\n", encoding="utf-8")
                        self.returncode = 0
                        return 0
                    self.returncode = 1
                    return 1

                def kill(self):
                    self.returncode = -9

            expected_kr = pool_dir / "pro_chumlayan" / "data" / "python_keyring" / "keyring_pass.cfg"
            fake_proc = _FakeProc(expected_kr)
            with patch("colab_pool.subprocess.Popen", return_value=fake_proc):
                proc, auth_url = pool.start_remote_oauth("pro_chumlayan", "colab", tier="paid")
            self.assertIn("https://accounts.google.com/o/oauth2/auth", auth_url)

            with patch("colab_pool.fetch_keyring_email", return_value="chumlayan95@gmail.com"):
                prof = pool.finish_remote_oauth("pro_chumlayan", proc, "my_auth_code_99", tier="")
            self.assertTrue(prof.is_authenticated())
            self.assertEqual(prof.email, "chumlayan95@gmail.com")
            self.assertEqual(prof.tier, "paid")

    def test_split_proxy_routing_and_proxy_fallback_to_direct(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()
            pool_dir = Path(tmp) / "pool"
            pool_dir.mkdir(parents=True)
            (pool_dir / "default_email.txt").write_text("free@example.com\n", encoding="utf-8")

            pro_dir = pool_dir / "pro1"
            kr = pro_dir / "data" / "python_keyring" / "keyring_pass.cfg"
            kr.parent.mkdir(parents=True)
            kr.write_text("[google-colab-cli]\noauth=dummy_token_1234567890\n", encoding="utf-8")
            (pro_dir / "email.txt").write_text("chumlayan95@gmail.com\n", encoding="utf-8")

            pool = ColabPool(pool_dir=pool_dir)
            with patch("colab_pool.Path.home", return_value=fake_home):
                p_set = pool.set_account_proxy("pro1", "http://127.0.0.1:7005")
                self.assertEqual(p_set.proxy_url, "http://127.0.0.1:7005")
                env_with_proxy = p_set.build_env(base_env={"PATH": "/usr/bin"}, include_proxy=True)
                env_direct = p_set.build_env(
                    base_env={"PATH": "/usr/bin", "HTTPS_PROXY": "http://stale:1"},
                    include_proxy=False,
                )
                self.assertEqual(env_with_proxy["HTTPS_PROXY"], "http://127.0.0.1:7005")
                self.assertNotIn("HTTPS_PROXY", env_direct)
                self.assertNotIn("HTTP_PROXY", env_direct)

                attempts: list[tuple[str, str]] = []

                def fake_proxy_fail_then_direct(cmd, env=None, **_kwargs):
                    px = (env or {}).get("HTTPS_PROXY", "")
                    gpu_flag = cmd[cmd.index("--gpu") + 1]
                    attempts.append((px, gpu_flag))
                    if px:
                        return subprocess.CompletedProcess(cmd, 1, stdout="ProxyError: 502 Bad Gateway")
                    return subprocess.CompletedProcess(cmd, 0, stdout="[colab] Session READY.\n")

                with (
                    patch.object(ColabProfile, "is_authenticated", return_value=True),
                    patch("colab_pool.subprocess.run", side_effect=fake_proxy_fail_then_direct),
                ):
                    picked = pool.allocate_session("colab", "s_split", gpu="A100", wait_cycles=1)
                self.assertEqual(picked.name, "pro1")
                self.assertEqual(attempts, [("http://127.0.0.1:7005", "A100"), ("", "A100")])

                p_cleared = pool.set_account_proxy("pro1", "")
                self.assertEqual(p_cleared.proxy_url, "")
                self.assertFalse((pro_dir / "proxy.txt").exists())

    def test_adopt_browser_session_and_keep_backend_on_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()
            fake_bin = Path(tmp) / "venv" / "bin"
            fake_bin.mkdir(parents=True)
            fake_colab = fake_bin / "colab"
            fake_py = fake_bin / "python3"
            fake_colab.touch()
            fake_py.touch()

            pool_dir = Path(tmp) / "pool"
            pro_dir = pool_dir / "pro1"
            kr = pro_dir / "data" / "python_keyring" / "keyring_pass.cfg"
            kr.parent.mkdir(parents=True)
            kr.write_text("[google-colab-cli]\noauth=dummy_token_1234567890\n", encoding="utf-8")
            (pro_dir / "email.txt").write_text("chumlayan95@gmail.com\n", encoding="utf-8")

            pool = ColabPool(pool_dir=pool_dir)
            recorded: list[tuple[str, str]] = []

            def fake_subproc(cmd, env=None, **_kwargs):
                if len(cmd) >= 5 and cmd[1] == "-c" and "sync_sessions" in cmd[2]:
                    target_gpu = cmd[4]
                    recorded.append(("adopt", target_gpu))
                    if target_gpu == "A100":
                        return subprocess.CompletedProcess(
                            cmd,
                            0,
                            stdout='{"adopted": true, "endpoint": "gpu-a100-hm-123", "accelerator": "A100"}\n',
                        )
                    return subprocess.CompletedProcess(cmd, 1, stdout="")
                if len(cmd) >= 4 and cmd[1] == "-c" and "shutdown_kernel=True" in cmd[2]:
                    recorded.append(("detach", cmd[3]))
                    self.assertNotIn("unassign", cmd[2])
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                scmd = _strip_cfg(cmd)
                if scmd[1] == "new":
                    gpu_flag = scmd[scmd.index("--gpu") + 1]
                    recorded.append(("new", gpu_flag))
                    return subprocess.CompletedProcess(cmd, 1, stdout="HTTP 503 capacity unavailable")
                if scmd[1] == "stop":
                    recorded.append(("stop", scmd[3]))
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with (
                patch("colab_pool.Path.home", return_value=fake_home),
                patch.object(ColabProfile, "is_authenticated", return_value=True),
                patch("colab_pool.subprocess.run", side_effect=fake_subproc),
            ):
                picked_a100 = pool.allocate_session(str(fake_colab), "s_adopt", gpu="A100", wait_cycles=1)
                self.assertEqual(picked_a100.name, "pro1")
                self.assertEqual(picked_a100.adopted_endpoint, "gpu-a100-hm-123")
                self.assertEqual(picked_a100.adopted_gpu, "A100")
                self.assertEqual(recorded, [("adopt", "A100")])

                recorded.clear()
                picked_fb = pool.allocate_session(str(fake_colab), "s_fb", gpu="G4", wait_cycles=1)
                self.assertEqual(picked_fb.name, "pro1")
                self.assertEqual(picked_fb.adopted_endpoint, "gpu-a100-hm-123")
                self.assertEqual(picked_fb.adopted_gpu, "A100")
                self.assertEqual(
                    recorded,
                    [("adopt", "G4"), ("new", "G4"), ("stop", "s_fb"), ("adopt", "A100")],
                )

                recorded.clear()
                env = picked_a100.build_env(include_proxy=False)
                safe_stop_colab_session(str(fake_colab), "s_adopt", env, keep_backend=True)
                safe_stop_colab_session(str(fake_colab), "s_ephemeral", env, keep_backend=False)
                self.assertEqual(recorded, [("detach", "s_adopt"), ("stop", "s_ephemeral")])

    def test_settings_live_sessions_disconnect_and_free_t4_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()
            fake_bin = Path(tmp) / "venv" / "bin"
            fake_bin.mkdir(parents=True)
            fake_colab = fake_bin / "colab"
            fake_py = fake_bin / "python3"
            fake_colab.touch()
            fake_py.touch()

            pool_dir = Path(tmp) / "pool"
            pool_dir.mkdir(parents=True)
            (pool_dir / "default_email.txt").write_text("free@example.com\n", encoding="utf-8")

            pool = ColabPool(pool_dir=pool_dir)
            self.assertEqual(
                pool.get_settings(),
                {"auto_disconnect_paid_gpu": True, "fallback_to_free_t4": True},
            )
            pool.update_settings(auto_disconnect_paid_gpu=False, fallback_to_free_t4=True)
            self.assertEqual(
                ColabPool(pool_dir=pool_dir).get_settings(),
                {"auto_disconnect_paid_gpu": False, "fallback_to_free_t4": True},
            )

            # Fallback when NO paid account exists yet -> picks free default T4 account
            def fake_t4_new(cmd, env=None, **_kwargs):
                if cmd[1] == "-c":
                    return subprocess.CompletedProcess(cmd, 1, stdout="")
                if _strip_cfg(cmd)[1] == "new":
                    return subprocess.CompletedProcess(cmd, 0, stdout="[colab] Session READY.\n")
                return subprocess.CompletedProcess(cmd, 0, stdout="")

            with (
                patch("colab_pool.Path.home", return_value=fake_home),
                patch.object(ColabProfile, "is_authenticated", return_value=True),
                patch("colab_pool.subprocess.run", side_effect=fake_t4_new),
            ):
                picked_nopaid = pool.allocate_session(
                    str(fake_colab),
                    "s_nopaid",
                    gpu="A100",
                    wait_cycles=1,
                    allow_free_fallback=True,
                )
            self.assertEqual(picked_nopaid.name, "default")
            self.assertEqual(picked_nopaid.adopted_gpu, "T4")

            # Add paid account whose A100/L4 return 503; verify live sessions, fallback to T4, and disconnect_all_paid
            pro_dir = pool_dir / "pro1"
            kr = pro_dir / "data" / "python_keyring" / "keyring_pass.cfg"
            kr.parent.mkdir(parents=True)
            kr.write_text("[google-colab-cli]\noauth=dummy_token_1234567890\n", encoding="utf-8")
            (pro_dir / "email.txt").write_text("chumlayan95@gmail.com\n", encoding="utf-8")

            seen_new: list[tuple[str, str]] = []
            disc_calls: list[tuple[str, str]] = []

            def fake_subproc(cmd, env=None, **_kwargs):
                xdg = (env or {}).get("XDG_DATA_HOME", "default")
                if len(cmd) >= 3 and cmd[1] == "-c":
                    script = cmd[2]
                    if "unassign" in script:
                        disc_calls.append((xdg, cmd[3] if len(cmd) > 3 else ""))
                        return subprocess.CompletedProcess(cmd, 0, stdout='{"disconnected": ["ep-a100-1"]}\n')
                    if "list_assignments" in script:
                        return subprocess.CompletedProcess(
                            cmd,
                            0,
                            stdout='{"sessions": [{"endpoint": "ep-a100-1", "accelerator": "A100", "shape": "HIGH_RAM", "variant": "GPU"}]}\n',
                        )
                    return subprocess.CompletedProcess(cmd, 1, stdout="")
                scmd = _strip_cfg(cmd)
                if scmd[1] == "new":
                    gpu_flag = scmd[scmd.index("--gpu") + 1]
                    seen_new.append((xdg, gpu_flag))
                    if gpu_flag in {"A100", "L4"}:
                        return subprocess.CompletedProcess(cmd, 1, stdout="HTTP 503 capacity unavailable")
                    return subprocess.CompletedProcess(cmd, 0, stdout="[colab] Session READY.\n")
                return subprocess.CompletedProcess(cmd, 0, stdout="")

            with (
                patch("colab_pool.Path.home", return_value=fake_home),
                patch.object(ColabProfile, "is_authenticated", return_value=True),
                patch("colab_pool.subprocess.run", side_effect=fake_subproc),
            ):
                live = pool.list_active_sessions("pro1", str(fake_colab))
                self.assertEqual(live[0]["endpoint"], "ep-a100-1")
                self.assertEqual(live[0]["accelerator"], "A100")

                picked_fb = pool.allocate_session(
                    str(fake_colab),
                    "s_fb2",
                    gpu="A100",
                    wait_cycles=1,
                    allow_free_fallback=True,
                )
                self.assertEqual(picked_fb.name, "default")
                self.assertEqual(picked_fb.adopted_gpu, "T4")
                self.assertEqual(
                    seen_new,
                    [
                        (str(pro_dir / "data"), "A100"),
                        (str(pro_dir / "data"), "L4"),
                        ("default", "T4"),
                    ],
                )

                disc = pool.disconnect_all_paid_sessions(str(fake_colab))
                self.assertEqual(disc, {"pro1": ["ep-a100-1"]})
                self.assertEqual(disc_calls, [(str(pro_dir / "data"), "")])

    def test_auto_gpu_best_to_t4_cascade_and_pinned_account(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()
            pool_dir = Path(tmp) / "pool"
            pool_dir.mkdir(parents=True)
            (pool_dir / "default_email.txt").write_text("free_main@example.com\n", encoding="utf-8")

            pro_dir = pool_dir / "pro_chumlayan"
            kr = pro_dir / "data" / "python_keyring" / "keyring_pass.cfg"
            kr.parent.mkdir(parents=True)
            kr.write_text("[google-colab-cli]\noauth=dummy_token_1234567890\n", encoding="utf-8")
            (pro_dir / "email.txt").write_text("chumlayan95@gmail.com\n", encoding="utf-8")
            # Intentionally mark tier.txt as 'free' on disk to verify account pinning overrides pool tier filtering.
            (pro_dir / "tier.txt").write_text("free\n", encoding="utf-8")

            paid_dir = pool_dir / "acc11"
            kr2 = paid_dir / "data" / "python_keyring" / "keyring_pass.cfg"
            kr2.parent.mkdir(parents=True)
            kr2.write_text("[google-colab-cli]\noauth=dummy_token_9999999999\n", encoding="utf-8")
            (paid_dir / "email.txt").write_text("paid_other@example.com\n", encoding="utf-8")
            (paid_dir / "tier.txt").write_text("paid\n", encoding="utf-8")

            pool = ColabPool(pool_dir=pool_dir)

            # 1) Pinned account AUTO cascade: H100 (400 rejected) -> G4 (503) -> A100 --high-mem (allocated)
            seen_1: list[tuple[str, str, bool]] = []
            stop_calls: list[str] = []

            def fake_run_1(cmd, env=None, **_kwargs):
                xdg = (env or {}).get("XDG_DATA_HOME", "default")
                if _strip_cfg(cmd)[1] == "stop":
                    stop_calls.append(xdg)
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                gpu_flag = cmd[cmd.index("--gpu") + 1]
                seen_1.append((xdg, gpu_flag, "--high-mem" in cmd))
                if gpu_flag == "H100":
                    return subprocess.CompletedProcess(
                        cmd, 1, stdout="[colab] Backend rejected accelerator 'H100'."
                    )
                if gpu_flag == "G4":
                    return subprocess.CompletedProcess(cmd, 1, stdout="HTTP 503 capacity unavailable")
                return subprocess.CompletedProcess(cmd, 0, stdout="[colab] Session READY.\n")

            with (
                patch("colab_pool.Path.home", return_value=fake_home),
                patch.object(ColabProfile, "is_authenticated", return_value=True),
                patch("colab_pool.subprocess.run", side_effect=fake_run_1),
            ):
                picked_a100 = pool.allocate_session(
                    "colab", "s_auto_1", gpu="AUTO", account="pro_chumlayan"
                )
            self.assertEqual(picked_a100.name, "pro_chumlayan")
            self.assertEqual(picked_a100.adopted_gpu, "A100")
            self.assertEqual(
                seen_1,
                [
                    (str(pro_dir / "data"), "H100", False),
                    (str(pro_dir / "data"), "G4", False),
                    (str(pro_dir / "data"), "A100", True),
                ],
            )
            # 400 Backend rejected skips stop cleanup; 503 G4 still calls stop cleanup.
            self.assertEqual(stop_calls, [str(pro_dir / "data")])

            # 1b) Post-timeout reconciliation: G4 client read times out while backend assigns A100
            def fake_timeout_reconcile(cmd, env=None, **_kwargs):
                gpu_flag = cmd[cmd.index("--gpu") + 1]
                if gpu_flag == "G4":
                    return subprocess.CompletedProcess(
                        cmd, 1, stdout="[colab] Allocation request for G4 timed out."
                    )
                raise AssertionError(f"Unexpected cmd: {cmd}")

            adopt_seq = iter(["", "", "gpu-a100-hm-reconciled"])
            with (
                patch("colab_pool.Path.home", return_value=fake_home),
                patch.object(ColabProfile, "is_authenticated", return_value=True),
                patch.object(ColabPool, "_try_adopt_browser_session", side_effect=lambda *_a: next(adopt_seq)),
                patch("colab_pool.subprocess.run", side_effect=fake_timeout_reconcile),
            ):
                picked_rec = pool.allocate_session(
                    "colab", "s_rec", gpu="G4", account="acc11", wait_cycles=1
                )
            self.assertEqual(picked_rec.name, "acc11")
            self.assertEqual(picked_rec.adopted_gpu, "A100")
            self.assertEqual(picked_rec.adopted_endpoint, "")

            # 2) Pinned account AUTO cascade all the way down to T4 on the SAME pinned account
            seen_2: list[tuple[str, str]] = []

            def fake_run_2(cmd, env=None, **_kwargs):
                if _strip_cfg(cmd)[1] == "stop":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                xdg = (env or {}).get("XDG_DATA_HOME", "default")
                gpu_flag = cmd[cmd.index("--gpu") + 1]
                seen_2.append((xdg, gpu_flag))
                if gpu_flag in {"H100", "G4", "A100", "L4"}:
                    return subprocess.CompletedProcess(cmd, 1, stdout="HTTP 503 capacity unavailable")
                return subprocess.CompletedProcess(cmd, 0, stdout="[colab] Session READY.\n")

            with (
                patch("colab_pool.Path.home", return_value=fake_home),
                patch.object(ColabProfile, "is_authenticated", return_value=True),
                patch("colab_pool.subprocess.run", side_effect=fake_run_2),
            ):
                picked_t4 = pool.allocate_session(
                    "colab", "s_auto_2", gpu="AUTO", account="pro_chumlayan"
                )
            self.assertEqual(picked_t4.name, "pro_chumlayan")
            self.assertEqual(picked_t4.adopted_gpu, "T4")
            self.assertEqual(
                seen_2,
                [
                    (str(pro_dir / "data"), "H100"),
                    (str(pro_dir / "data"), "G4"),
                    (str(pro_dir / "data"), "A100"),
                    (str(pro_dir / "data"), "L4"),
                    (str(pro_dir / "data"), "T4"),
                ],
            )

            # 3) Unpinned pool AUTO cascade: paid waterfall on acc11, T4 fallback to default free pool
            seen_3: list[tuple[str, str]] = []

            def fake_run_3(cmd, env=None, **_kwargs):
                if _strip_cfg(cmd)[1] == "stop":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                xdg = (env or {}).get("XDG_DATA_HOME", "default")
                gpu_flag = cmd[cmd.index("--gpu") + 1]
                seen_3.append((xdg, gpu_flag))
                if gpu_flag != "T4":
                    return subprocess.CompletedProcess(cmd, 1, stdout="HTTP 503 capacity unavailable")
                return subprocess.CompletedProcess(cmd, 0, stdout="[colab] Session READY.\n")

            with (
                patch("colab_pool.Path.home", return_value=fake_home),
                patch.object(ColabProfile, "is_authenticated", return_value=True),
                patch("colab_pool.subprocess.run", side_effect=fake_run_3),
            ):
                picked_pool = pool.allocate_session("colab", "s_auto_3", gpu="AUTO")
            self.assertEqual(picked_pool.name, "default")
            self.assertEqual(picked_pool.adopted_gpu, "T4")
            self.assertEqual(
                seen_3,
                [
                    (str(paid_dir / "data"), "H100"),
                    (str(paid_dir / "data"), "G4"),
                    (str(paid_dir / "data"), "A100"),
                    (str(paid_dir / "data"), "L4"),
                    ("default", "T4"),
                ],
            )

    def test_per_account_sessions_json_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            acc = ColabProfile(
                name="acc10",
                config_home=Path(tmp) / "acc10" / "config",
                data_home=Path(tmp) / "acc10" / "data",
            )
            default_prof = ColabProfile(name="default")
            expected_sp = str(Path(tmp) / "acc10" / "config" / "colab-cli" / "sessions.json")

            acc_env = acc.build_env(base_env={"PATH": "/usr/bin", "COLAB_CLI_CONFIG_PATH": "/stale/sessions.json"})
            self.assertEqual(acc_env["COLAB_CLI_CONFIG_PATH"], expected_sp)
            self.assertEqual(colab_sessions_path_for_env(acc_env), expected_sp)
            self.assertEqual(colab_config_args(acc_env), ["--config", expected_sp])
            self.assertTrue(Path(expected_sp).parent.is_dir())

            # Fallback derives from XDG_CONFIG_HOME when COLAB_CLI_CONFIG_PATH is omitted.
            xdg_only = {"XDG_CONFIG_HOME": str(Path(tmp) / "acc11" / "config")}
            self.assertEqual(
                colab_config_args(xdg_only),
                ["--config", str(Path(tmp) / "acc11" / "config" / "colab-cli" / "sessions.json")],
            )

            # Default profile clears stale COLAB_CLI_CONFIG_PATH and uses no --config flag.
            def_env = default_prof.build_env(base_env={"PATH": "/usr/bin", "COLAB_CLI_CONFIG_PATH": expected_sp})
            self.assertNotIn("COLAB_CLI_CONFIG_PATH", def_env)
            self.assertEqual(colab_config_args(def_env), [])

            # safe_stop_colab_session forwards --config for isolated accounts.
            seen_stop: list[list[str]] = []

            def fake_stop(cmd, **_kwargs):
                seen_stop.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout="")

            with patch("colab_pool.subprocess.run", side_effect=fake_stop):
                safe_stop_colab_session("colab", "autodub_abc", acc_env)
                safe_stop_colab_session("colab", "autodub_def", def_env)
            self.assertEqual(seen_stop[0], ["colab", "--config", expected_sp, "stop", "-s", "autodub_abc"])
            self.assertEqual(seen_stop[1], ["colab", "stop", "-s", "autodub_def"])

    def test_account_lease_cross_thread_cross_process_and_release_on_stop(self) -> None:
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            pool_dir = Path(tmp) / "pool"
            for name in ("acc2",):
                kr = pool_dir / name / "data" / "python_keyring" / "keyring_pass.cfg"
                kr.parent.mkdir(parents=True)
                kr.write_text("[google-colab-cli]\noauth=dummy_token_1234567890\n", encoding="utf-8")

            pool = ColabPool(pool_dir=pool_dir)
            self.assertTrue(pool.try_acquire_account_lease("default"))
            # Same-thread re-acquire allowed
            self.assertTrue(pool.try_acquire_account_lease("default"))

            # Another thread cannot acquire 'default' while held
            other_thread_results: list[bool] = []
            def _worker():
                other_thread_results.append(pool.try_acquire_account_lease("default"))
            th = threading.Thread(target=_worker)
            th.start()
            th.join()
            self.assertEqual(other_thread_results, [False])

            # Another OS process cannot acquire 'default' while held
            src_dir = str(Path(__file__).resolve().parents[1] / "src")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    f"import sys; from pathlib import Path; sys.path.insert(0, {src_dir!r}); "
                    f"from colab_pool import ColabPool; "
                    f"p = ColabPool(Path({str(pool_dir)!r})); "
                    f"print('ACQUIRED' if p.try_acquire_account_lease('default') else 'BUSY')",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.stdout.strip(), "BUSY")

            # allocate_session on another thread automatically skips leased 'default' and picks 'acc2'
            picked: list[str] = []
            def _alloc_worker():
                with (
                    patch.object(ColabProfile, "is_authenticated", return_value=True),
                    patch(
                        "colab_pool.subprocess.run",
                        return_value=subprocess.CompletedProcess(["colab"], 0, stdout="[colab] READY\n"),
                    ),
                ):
                    prof = pool.allocate_session("colab", "s2", gpu="T4", wait_cycles=1)
                    picked.append(prof.name)
                    pool.release_account_lease(prof.name)
            th2 = threading.Thread(target=_alloc_worker)
            th2.start()
            th2.join()
            self.assertEqual(picked, ["acc2"])

            # safe_stop_colab_session releases lease via COLAB_POOL_DIR / COLAB_POOL_ACCOUNT in env
            def_env = pool.get_profile("default", resolve_email=False).build_env()
            self.assertEqual(def_env["COLAB_POOL_ACCOUNT"], "default")
            self.assertEqual(def_env["COLAB_POOL_DIR"], str(pool_dir.resolve()))
            with patch(
                "colab_pool.subprocess.run",
                return_value=subprocess.CompletedProcess(["colab"], 0, stdout=""),
            ):
                safe_stop_colab_session("colab", "s1", def_env)

            proc2 = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    f"import sys; from pathlib import Path; sys.path.insert(0, {src_dir!r}); "
                    f"from colab_pool import ColabPool; "
                    f"p = ColabPool(Path({str(pool_dir)!r})); "
                    f"print('ACQUIRED' if p.try_acquire_account_lease('default') else 'BUSY')",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc2.stdout.strip(), "ACQUIRED")


if __name__ == "__main__":
    unittest.main()
