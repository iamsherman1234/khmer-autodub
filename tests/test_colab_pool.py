"""Unit tests for Multi-Account Colab Pool isolation and 503 failover rotation."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from colab_pool import ColabPool, ColabProfile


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
                if cmd[1] == "new":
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
                if cmd[1] == "new":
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
                if cmd[1] == "stop":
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
                self.assertEqual(timeout_val, 150)
            # Timed-out default session receives a stop cleanup; aborted expired OAuth acc2 skips stop.
            self.assertEqual(stop_envs, ["default"])


if __name__ == "__main__":
    unittest.main()
