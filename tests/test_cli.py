"""Dedicated CLI unit tests for frontier_radar.cli (argparse, dispatch, formatting, error propagation)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from frontier_radar import __version__
from frontier_radar.cli import build_parser, main as cli_main
from frontier_radar.config import RadarSettings, load_settings
from frontier_radar.dedupe import RadarStateStore
from frontier_radar.models import QuerySpec, RadarItem, RunReport
from frontier_radar.scout import LLMEndpoint


def _sample_report(**overrides: Any) -> RunReport:
    defaults: dict[str, Any] = {
        "run_date": "2026-11-28",
        "started_at": "2026-11-28T12:00:00+00:00",
        "finished_at": "2026-11-28T12:00:05+00:00",
        "dry_run": False,
        "collected_total": 10,
        "unique_total": 8,
        "deduped_state": 2,
        "deduped_kb": 1,
        "novel_count": 5,
        "high_roi_count": 2,
        "lane_counts": {"arxiv": 5, "huggingface": 5},
        "lane_errors": {},
        "scout_mode": "deterministic",
        "scout_model": "",
        "scout_error": "",
        "brief_path": "/tmp/briefs/2026-11-28-frontier-radar.md",
        "kb_sync_ok": None,
        "kb_sync_summary": "",
        "panel_path": "",
        "surfaced_ids": [],
        "surface_skipped_reason": "",
        "top_candidates": [],
    }
    defaults.update(overrides)
    return RunReport(**defaults)


class CliTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env_override = {
            "HOME": str(self.root),
            "XDG_CONFIG_HOME": str(self.root / "config"),
            "XDG_STATE_HOME": str(self.root / "state"),
            "FRONTIER_RADAR_CONFIG": "",
            "FRONTIER_RADAR_SEARCH_URL": "off",
            "FRONTIER_RADAR_LLM_URL": "",
            "FRONTIER_RADAR_LLM_MODEL": "",
            "FRONTIER_RADAR_LLM_PROFILE": "off",
            "FRONTIER_RADAR_LLM_FALLBACK_PROFILE": "off",
            "FRONTIER_RADAR_PROFILES_FILE": str(self.root / "missing-profiles.json"),
            "FRONTIER_RADAR_KB_DB_PATH": "off",
            "FRONTIER_RADAR_KB_SYNC_CMD": "off",
            "FRONTIER_RADAR_PANEL_PATH": "off",
            "FRONTIER_RADAR_SURFACE_CMD": "off",
            "FRONTIER_RADAR_BRIEF_DIR": str(self.root / "briefs"),
            "FRONTIER_RADAR_STATE_DIR": str(self.root / "state" / "frontier-radar"),
        }

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run_cli(self, argv: list[str], extra_env: dict[str, str] | None = None) -> tuple[int, str, str]:
        env = dict(self.env_override)
        if extra_env:
            env.update(extra_env)
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch.dict(os.environ, env, clear=False),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            rc = cli_main(argv)
        return rc, stdout.getvalue(), stderr.getvalue()

    def _run_cli_expect_exit(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch.dict(os.environ, self.env_override, clear=False),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            with self.assertRaises(SystemExit) as ctx:
                cli_main(argv)
        code = ctx.exception.code
        self.assertIsInstance(code, int)
        assert isinstance(code, int)
        return code, stdout.getvalue(), stderr.getvalue()

    def _isolated_settings(self, **extra_env: str) -> RadarSettings:
        env = dict(self.env_override)
        env.update(extra_env)
        return load_settings(config_path=self.root / "nonexistent.json", env=env)


class ArgparseSemanticsTests(CliTestBase):
    def test_no_args_exits_with_code_2_and_usage(self) -> None:
        code, stdout, stderr = self._run_cli_expect_exit([])
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("usage: frontier-radar", stderr)
        self.assertIn("required", stderr.lower())

    def test_unknown_command_exits_with_code_2(self) -> None:
        code, stdout, stderr = self._run_cli_expect_exit(["unknown-cmd"])
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("invalid choice", stderr)
        self.assertIn("unknown-cmd", stderr)

    def test_unknown_subcommand_flag_exits_with_code_2(self) -> None:
        code, _stdout, stderr = self._run_cli_expect_exit(["run", "--does-not-exist"])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments: --does-not-exist", stderr)

    def test_invalid_limit_type_exits_with_code_2(self) -> None:
        code, _stdout, stderr = self._run_cli_expect_exit(["history", "--limit", "not-an-int"])
        self.assertEqual(code, 2)
        self.assertIn("invalid int value", stderr)

    def test_top_level_help_exits_zero_and_lists_subcommands(self) -> None:
        code, stdout, stderr = self._run_cli_expect_exit(["--help"])
        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")
        self.assertIn("frontier-radar", stdout)
        for subcmd in ("run", "status", "history", "check", "init-config"):
            self.assertIn(subcmd, stdout)
        self.assertIn("--config", stdout)
        self.assertIn("--version", stdout)

    def test_subcommand_help_exits_zero(self) -> None:
        for subcmd, expected_flag in (
            ("run", "--dry-run"),
            ("status", "--json"),
            ("history", "--limit"),
            ("check", "--json"),
            ("init-config", "--force"),
        ):
            with self.subTest(subcmd=subcmd):
                code, stdout, stderr = self._run_cli_expect_exit([subcmd, "--help"])
                self.assertEqual(code, 0)
                self.assertEqual(stderr, "")
                self.assertIn(expected_flag, stdout)

    def test_version_flag_exits_zero_and_prints_version(self) -> None:
        code, stdout, stderr = self._run_cli_expect_exit(["--version"])
        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(stdout.strip(), f"frontier-radar {__version__}")

    def test_build_parser_returns_configured_parser(self) -> None:
        parser = build_parser()
        ns = parser.parse_args(["--config", "/tmp/custom.json", "run", "--dry-run", "--lanes", "arxiv"])
        self.assertEqual(ns.command, "run")
        self.assertEqual(ns.config, "/tmp/custom.json")
        self.assertTrue(ns.dry_run)
        self.assertEqual(ns.lanes, "arxiv")
        self.assertTrue(callable(ns.func))

    def test_module_entrypoint_help_and_no_args_subprocess(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        help_proc = subprocess.run(
            [sys.executable, "-m", "frontier_radar", "--help"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(help_proc.returncode, 0)
        self.assertIn("usage: frontier-radar", help_proc.stdout)

        no_args_proc = subprocess.run(
            [sys.executable, "-m", "frontier_radar"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(no_args_proc.returncode, 2)
        self.assertIn("usage: frontier-radar", no_args_proc.stderr)


class RunCommandTests(CliTestBase):
    def test_run_default_flags_forwarded_and_text_output(self) -> None:
        settings = self._isolated_settings()
        report = _sample_report(
            dry_run=False,
            scout_mode="llm",
            scout_model="local-mini",
            kb_sync_ok=True,
            kb_sync_summary="indexed 1",
            panel_path="/tmp/panels/11-radar.json",
            surfaced_ids=["arxiv:2611.00001", "hf:org/model"],
            lane_errors={
                "searxng": ["err1", "err2", "err3-truncated"],
                "arxiv": ["timeout"],
            },
        )
        with (
            mock.patch("frontier_radar.cli.load_settings", return_value=settings) as mock_load,
            mock.patch("frontier_radar.cli.run_radar", return_value=report) as mock_run,
        ):
            rc, stdout, stderr = self._run_cli(["run"])

        self.assertEqual(rc, 0)
        self.assertEqual(stderr, "")
        mock_load.assert_called_once_with(config_path=None)
        mock_run.assert_called_once_with(
            settings,
            dry_run=False,
            use_llm=True,
            sync_kb=True,
            enable_surface=True,
            include_seen=False,
            force_brief=False,
            lanes=None,
            run_date=None,
        )
        self.assertIn("Frontier Radar 2026-11-28\n", stdout)
        self.assertNotIn("[DRY-RUN]", stdout)
        self.assertIn("Collected: 10 (8 unique) | Deduped: 2 state, 1 KB | Novel: 5 | High-ROI: 2", stdout)
        self.assertIn("Scout: llm (local-mini)", stdout)
        self.assertIn("Brief: /tmp/briefs/2026-11-28-frontier-radar.md", stdout)
        self.assertIn("KB sync: OK (indexed 1)", stdout)
        self.assertIn("Panel: /tmp/panels/11-radar.json", stdout)
        self.assertIn("Surfaced: 2 candidate(s)", stdout)
        self.assertIn("Lane warnings: 2 lane(s) had partial errors", stdout)
        self.assertIn("    - arxiv: timeout", stdout)
        self.assertIn("    - searxng: err1", stdout)
        self.assertIn("    - searxng: err2", stdout)
        self.assertNotIn("err3-truncated", stdout)

    def test_run_dry_run_skipped_surface_and_kb_sync_failure_text_output(self) -> None:
        settings = self._isolated_settings()
        report = _sample_report(
            dry_run=True,
            scout_mode="deterministic",
            scout_model="",
            brief_path="",
            kb_sync_ok=False,
            kb_sync_summary="rc=1",
            surfaced_ids=[],
            surface_skipped_reason="disabled by --no-surface",
        )
        with (
            mock.patch("frontier_radar.cli.load_settings", return_value=settings),
            mock.patch("frontier_radar.cli.run_radar", return_value=report),
        ):
            rc, stdout, _stderr = self._run_cli(["run", "--dry-run", "--no-surface"])

        self.assertEqual(rc, 0)
        self.assertIn("Frontier Radar 2026-11-28 [DRY-RUN]", stdout)
        self.assertIn("Scout: deterministic (none)", stdout)
        self.assertNotIn("Brief:", stdout)
        self.assertIn("KB sync: FAILED (rc=1)", stdout)
        self.assertIn("Surface: skipped (disabled by --no-surface)", stdout)

    def test_run_all_flags_forwarded_and_json_output(self) -> None:
        settings = self._isolated_settings()
        report = _sample_report(dry_run=True, run_date="2026-11-25")
        cfg = self.root / "custom-config.json"

        with (
            mock.patch("frontier_radar.cli.load_settings", return_value=settings) as mock_load,
            mock.patch("frontier_radar.cli.run_radar", return_value=report) as mock_run,
        ):
            rc, stdout, stderr = self._run_cli(
                [
                    "--config",
                    str(cfg),
                    "run",
                    "--dry-run",
                    "--no-llm",
                    "--no-kb-sync",
                    "--no-surface",
                    "--include-seen",
                    "--force-brief",
                    "--lanes",
                    " Arxiv , HuggingFace , ",
                    "--date",
                    "2026-11-25",
                    "--json",
                ]
            )

        self.assertEqual(rc, 0)
        self.assertEqual(stderr, "")
        mock_load.assert_called_once_with(config_path=cfg)
        mock_run.assert_called_once_with(
            settings,
            dry_run=True,
            use_llm=False,
            sync_kb=False,
            enable_surface=False,
            include_seen=True,
            force_brief=True,
            lanes={"arxiv", "huggingface"},
            run_date="2026-11-25",
        )
        parsed = json.loads(stdout)
        self.assertEqual(parsed, report.to_dict())


class StatusHistoryCheckInitTests(CliTestBase):
    def test_status_json_and_text_modes(self) -> None:
        cfg_path = self.root / "cfg.json"
        rc_j, stdout_j, stderr_j = self._run_cli(["--config", str(cfg_path), "status", "--json"])
        self.assertEqual(rc_j, 0)
        self.assertEqual(stderr_j, "")
        payload = json.loads(stdout_j)
        self.assertEqual(payload["version"], __version__)
        self.assertEqual(payload["config_path"], str(cfg_path))
        self.assertFalse(payload["config_exists"])
        self.assertEqual(payload["resolved_llm_profiles"], [])
        self.assertEqual(payload["kb_docs_loaded"], 0)
        self.assertEqual(payload["state"]["total_runs"], 0)

        rc_t, stdout_t, _stderr_t = self._run_cli(["--config", str(cfg_path), "status"])
        self.assertEqual(rc_t, 0)
        self.assertIn(f"frontier-radar {__version__}", stdout_t)
        self.assertIn("(defaults)", stdout_t)
        self.assertIn("LLM scouts: deterministic-only", stdout_t)

        # Write config and mock an LLM endpoint to verify loaded + endpoint rendering
        cfg_path.write_text("{}\n", encoding="utf-8")
        ep = LLMEndpoint(
            profile_name="tactical",
            base_url="http://127.0.0.1:8010/v1",
            model="test-mini",
            effort="low",
        )
        with mock.patch("frontier_radar.cli.resolve_llm_endpoints", return_value=[ep]):
            rc_t2, stdout_t2, _ = self._run_cli(["--config", str(cfg_path), "status"])
        self.assertEqual(rc_t2, 0)
        self.assertIn("(loaded)", stdout_t2)
        self.assertIn("LLM scouts: tactical:test-mini", stdout_t2)

    def test_history_empty_and_populated_with_limit(self) -> None:
        rc_empty, out_empty, _ = self._run_cli(["history"])
        self.assertEqual(rc_empty, 0)
        self.assertEqual(out_empty.strip(), "No recorded runs yet.")

        rc_json_empty, out_json_empty, _ = self._run_cli(["history", "--json"])
        self.assertEqual(rc_json_empty, 0)
        self.assertEqual(json.loads(out_json_empty), {"runs": []})

        state_db = Path(self.env_override["FRONTIER_RADAR_STATE_DIR"]) / "state.db"
        with RadarStateStore(state_db) as state:
            state.record_run(
                run_date="2026-11-26",
                started_at="2026-11-26T10:00:00+00:00",
                finished_at="2026-11-26T10:00:10+00:00",
                collected_total=12,
                novel_count=4,
                high_roi_count=1,
                scout_mode="deterministic",
                scout_model="",
                brief_path="",
                surfaced_count=0,
            )
            state.record_run(
                run_date="2026-11-27",
                started_at="2026-11-27T10:00:00+00:00",
                finished_at="2026-11-27T10:00:12+00:00",
                collected_total=15,
                novel_count=6,
                high_roi_count=2,
                scout_mode="llm",
                scout_model="mini-v2",
                brief_path="/tmp/briefs/2026-11-27-frontier-radar.md",
                surfaced_count=1,
            )
            state.record_run(
                run_date="2026-11-28",
                started_at="2026-11-28T10:00:00+00:00",
                finished_at="2026-11-28T10:00:15+00:00",
                collected_total=20,
                novel_count=8,
                high_roi_count=3,
                scout_mode="llm",
                scout_model="mini-v2",
                brief_path="/tmp/briefs/2026-11-28-frontier-radar.md",
                surfaced_count=2,
            )

        rc_j, out_j, _ = self._run_cli(["history", "--limit", "2", "--json"])
        self.assertEqual(rc_j, 0)
        runs = json.loads(out_j)["runs"]
        self.assertEqual(len(runs), 2)
        self.assertEqual([r["run_date"] for r in runs], ["2026-11-28", "2026-11-27"])

        rc_t, out_t, _ = self._run_cli(["history", "--limit", "5"])
        self.assertEqual(rc_t, 0)
        lines = out_t.strip().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("brief=2026-11-28-frontier-radar.md", lines[0])
        self.assertIn("scout=llm:mini-v2", lines[0])
        self.assertIn("brief=-", lines[2])

    def test_check_all_ok_when_searxng_healthy_and_disabled(self) -> None:
        # 1. Disabled search_url + disabled kb_db_path -> all OK
        rc_dis, out_dis, _ = self._run_cli(["check", "--json"])
        self.assertEqual(rc_dis, 0)
        data_dis = json.loads(out_dis)
        self.assertTrue(data_dis["ok"])
        self.assertEqual(data_dis["checks"]["searxng"], {"ok": True, "detail": "disabled"})
        self.assertTrue(data_dis["checks"]["kb_dedupe"]["ok"])
        self.assertTrue(data_dis["checks"]["lanes"]["ok"])

        # 2. Enabled search_url returning 200 OK
        with mock.patch("frontier_radar.cli.loopback_http_get", return_value=(200, "OK", b"ok")) as mock_get:
            rc_ok, out_ok, _ = self._run_cli(
                ["check"],
                extra_env={"FRONTIER_RADAR_SEARCH_URL": "http://127.0.0.1:8880"},
            )
        self.assertEqual(rc_ok, 0)
        mock_get.assert_called_once_with("http://127.0.0.1:8880/healthz", timeout_sec=5.0)
        self.assertIn("[OK] searxng: HTTP 200 OK", out_ok)
        self.assertNotIn("[FAIL]", out_ok)

    def test_check_failure_exit_codes_for_searxng_kb_and_unknown_lanes(self) -> None:
        # 1. SearXNG HTTP 503
        with mock.patch("frontier_radar.cli.loopback_http_get", return_value=(503, "Service Unavailable", b"")):
            rc_503, out_503, _ = self._run_cli(
                ["check", "--json"],
                extra_env={"FRONTIER_RADAR_SEARCH_URL": "http://127.0.0.1:8880"},
            )
        self.assertEqual(rc_503, 1)
        data_503 = json.loads(out_503)
        self.assertFalse(data_503["ok"])
        self.assertFalse(data_503["checks"]["searxng"]["ok"])
        self.assertIn("HTTP 503", data_503["checks"]["searxng"]["detail"])

        # 2. SearXNG exception
        with mock.patch("frontier_radar.cli.loopback_http_get", side_effect=ConnectionRefusedError("refused")):
            rc_err, out_err, _ = self._run_cli(
                ["check"],
                extra_env={"FRONTIER_RADAR_SEARCH_URL": "http://127.0.0.1:8880"},
            )
        self.assertEqual(rc_err, 1)
        self.assertIn("[FAIL] searxng: ConnectionRefusedError: refused", out_err)

        # 3. Missing KB database path
        missing_kb = self.root / "nonexistent-kb.db"
        rc_kb, out_kb, _ = self._run_cli(
            ["check", "--json"],
            extra_env={"FRONTIER_RADAR_KB_DB_PATH": str(missing_kb)},
        )
        self.assertEqual(rc_kb, 1)
        data_kb = json.loads(out_kb)
        self.assertFalse(data_kb["ok"])
        self.assertFalse(data_kb["checks"]["kb_dedupe"]["ok"])
        self.assertEqual(data_kb["checks"]["kb_dedupe"]["detail"], "kb db missing or disabled")

        # 4. Unknown collector lanes in settings
        bad_settings = self._isolated_settings()
        bad_settings.queries = [
            QuerySpec(lane="bogus_b", query="q1", topic="t1"),
            QuerySpec(lane="bogus_a", query="q2", topic="t2"),
        ]
        with mock.patch("frontier_radar.cli.load_settings", return_value=bad_settings):
            rc_lanes, out_lanes, _ = self._run_cli(["check", "--json"])
        self.assertEqual(rc_lanes, 1)
        data_lanes = json.loads(out_lanes)
        self.assertFalse(data_lanes["ok"])
        self.assertFalse(data_lanes["checks"]["lanes"]["ok"])
        self.assertEqual(data_lanes["checks"]["lanes"]["detail"], "unknown lanes: bogus_a, bogus_b")

    def test_init_config_creates_0600_refuses_overwrite_and_supports_force(self) -> None:
        target = self.root / "nested" / "config.json"
        rc, stdout, stderr = self._run_cli(["--config", str(target), "init-config"])
        self.assertEqual(rc, 0)
        self.assertEqual(stderr, "")
        self.assertIn(str(target), stdout)
        self.assertTrue(target.is_file())
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)

        starter = json.loads(target.read_text(encoding="utf-8"))
        self.assertIn("hardware_tiers", starter)
        self.assertIn("queries", starter)
        self.assertGreater(len(starter["queries"]), 0)

        # Modify file and verify second init-config without --force fails and preserves contents
        sentinel = '{"sentinel": true}\n'
        target.write_text(sentinel, encoding="utf-8")
        rc_dup, stdout_dup, stderr_dup = self._run_cli(["--config", str(target), "init-config"])
        self.assertEqual(rc_dup, 1)
        self.assertEqual(stdout_dup, "")
        self.assertIn("--force", stderr_dup)
        self.assertEqual(target.read_text(encoding="utf-8"), sentinel)

        # With --force, overwrites and keeps 0600 permissions
        rc_force, stdout_force, stderr_force = self._run_cli(["--config", str(target), "init-config", "--force"])
        self.assertEqual(rc_force, 0)
        self.assertEqual(stderr_force, "")
        self.assertIn("Wrote starter config", stdout_force)
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
        refreshed = json.loads(target.read_text(encoding="utf-8"))
        self.assertNotIn("sentinel", refreshed)
        self.assertIn("queries", refreshed)

    def test_init_config_uses_default_xdg_path_when_config_flag_omitted(self) -> None:
        expected = self.root / "config" / "frontier-radar" / "config.json"
        rc, _stdout, stderr = self._run_cli(["init-config"])
        self.assertEqual(rc, 0)
        self.assertEqual(stderr, "")
        self.assertTrue(expected.is_file())


class ErrorPropagationTests(CliTestBase):
    def test_load_settings_failure_propagates_across_subcommands(self) -> None:
        for argv in (["run"], ["status"], ["history"], ["check"]):
            with self.subTest(argv=argv):
                with mock.patch("frontier_radar.cli.load_settings", side_effect=RuntimeError("config boom")):
                    with self.assertRaisesRegex(RuntimeError, "config boom"):
                        self._run_cli(argv)

    def test_run_radar_failure_propagates_from_cli_main(self) -> None:
        settings = self._isolated_settings()
        with (
            mock.patch("frontier_radar.cli.load_settings", return_value=settings),
            mock.patch("frontier_radar.cli.run_radar", side_effect=ValueError("pipeline boom")),
        ):
            with self.assertRaisesRegex(ValueError, "pipeline boom"):
                self._run_cli(["run", "--dry-run"])

    def test_rank_items_failure_propagates_through_cli_run_pipeline(self) -> None:
        sample_item = RadarItem(
            canonical_id="arxiv:2611.99999",
            lane="arxiv",
            topic="papers_agents",
            title="Test Ranking Failure Propagation",
            url="https://arxiv.org/abs/2611.99999",
            published="2026-11-28",
            summary="Synthetic item to reach rank_items.",
        )

        def fake_collect_all(_settings: RadarSettings, *, lanes: Any = None, now_utc: Any = None) -> Any:
            return [sample_item], {"arxiv": 1}, {}

        with (
            mock.patch("frontier_radar.pipeline.collect_all", side_effect=fake_collect_all),
            mock.patch("frontier_radar.pipeline.rank_items", side_effect=RuntimeError("rank_items exploded")) as mock_rank,
        ):
            with self.assertRaisesRegex(RuntimeError, "rank_items exploded"):
                self._run_cli(["run", "--dry-run", "--no-llm", "--no-kb-sync", "--no-surface"])

        mock_rank.assert_called_once()

    def test_malformed_config_json_warns_to_stderr_and_falls_back_to_defaults(self) -> None:
        bad_cfg = self.root / "broken.json"
        bad_cfg.write_text("{not valid json", encoding="utf-8")
        rc, stdout, stderr = self._run_cli(["--config", str(bad_cfg), "status", "--json"])
        self.assertEqual(rc, 0)
        self.assertIn("ignoring unreadable config", stderr)
        payload = json.loads(stdout)
        self.assertTrue(payload["config_exists"])
        self.assertGreater(payload["settings"]["query_count"], 0)


if __name__ == "__main__":
    unittest.main()
