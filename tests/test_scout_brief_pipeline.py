"""Tests for LLM scout grounding/fallback, brief generation, panel output, surfacing, and full pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path

from frontier_radar.cli import main as cli_main
from frontier_radar.config import load_settings
from frontier_radar.dedupe import RadarStateStore
from frontier_radar.models import RadarItem
from frontier_radar.pipeline import run_radar
from frontier_radar.scout import resolve_llm_endpoints, strip_emojis, synthesize_brief
from frontier_radar.scoring import rank_items


class ScoutAndPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.now = datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _sample_items(self) -> list[RadarItem]:
        return [
            RadarItem(
                canonical_id="ghrel:vllm-project/vllm@v0.35.0",
                lane="github_releases",
                topic="releases",
                title="vllm-project/vllm v0.35.0",
                url="https://github.com/vllm-project/vllm/releases/tag/v0.35.0",
                published="2026-11-24",
                summary="Adds native NVFP4 MoE kernels and speculative decoding improvements.",
                source_meta="github-release:vllm-project/vllm",
                tags=["release", "vllm"],
            ),
            RadarItem(
                canonical_id="hf:org/coder-14b-nvfp4",
                lane="huggingface",
                topic="local_models",
                title="org/Coder-14B-NVFP4",
                url="https://huggingface.co/org/Coder-14B-NVFP4",
                published="2026-11-23",
                summary="Est. weights ~8.2GB; fits tier_16gb, tier_24gb.",
                source_meta="hf:text-generation | 12000 dl | 340 likes",
                tags=["huggingface", "local_models", "nvfp4"],
                metrics={"downloads": 12000, "likes": 340},
                vram_gb=8.2,
                vram_source="safetensors",
                matched_tiers=["tier_16gb", "tier_24gb"],
            ),
            RadarItem(
                canonical_id="arxiv:2611.22222",
                lane="arxiv",
                topic="papers_agents",
                title="Deterministic Verification for Coding Agents",
                url="https://arxiv.org/abs/2611.22222",
                published="2026-11-23",
                summary="Evaluates coding agent tool use and MCP benchmark reliability.",
                source_meta="arxiv:cs.SE",
                tags=["arxiv", "papers_agents"],
            ),
        ]

    def test_resolve_llm_endpoints_from_profiles_json(self) -> None:
        profiles_path = self.root / "profiles.json"
        profiles_path.write_text(
            json.dumps(
                {
                    "profiles": {
                        "primary": {
                            "aliases": ["tactical"],
                            "base_url": "http://127.0.0.1:8010/v1",
                            "model": "test-mini",
                            "kind": "chat",
                            "supported_efforts": ["low", "medium"],
                            "fallback": "backup",
                        },
                        "backup": {
                            "aliases": ["fallback"],
                            "base_url": "http://127.0.0.1:8011/v1",
                            "model": "test-mini-gguf",
                            "kind": "chat",
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        settings = load_settings(
            config_path=self.root / "none.json",
            env={
                "HOME": str(self.root),
                "FRONTIER_RADAR_PROFILES_FILE": str(profiles_path),
            },
        )
        eps = resolve_llm_endpoints(settings)
        self.assertEqual([(e.profile_name, e.model) for e in eps], [("primary", "test-mini"), ("backup", "test-mini-gguf")])

    def test_scout_validates_grounding_strips_emojis_and_rejects_hallucinated_ids(self) -> None:
        settings = load_settings(
            config_path=self.root / "none.json",
            env={
                "HOME": str(self.root),
                "FRONTIER_RADAR_LLM_URL": "http://127.0.0.1:8010/v1",
                "FRONTIER_RADAR_LLM_MODEL": "local-scout",
            },
        )
        scored = rank_items(self._sample_items(), settings, now_utc=self.now)
        rocket = chr(0x1F680)

        def fake_completion(_ep, _messages, _timeout):
            payload = {
                "executive_summary": f"{rocket} vLLM v0.35.0 and Coder-14B-NVFP4 are top local upgrades.",
                "items": [
                    {"id": 1, "roi_tier": "high", "why_it_matters": f"{rocket} Native NVFP4 MoE speedup.", "recommended_action": "Benchmark on staging host."},
                    {"id": 999, "roi_tier": "high", "why_it_matters": "Hallucinated item", "recommended_action": "Ignore"},
                ],
                "upgrade_candidates": [
                    {"id": 1, "target_tier": "tier_24gb", "rationale": "Direct throughput lift.", "next_step": "Test upgrade"},
                    {"id": 999, "target_tier": "bogus", "rationale": "Invented", "next_step": "Nope"},
                ],
            }
            return f"<think>internal reasoning</think>\n```json\n{json.dumps(payload)}\n```", 125.0

        syn = synthesize_brief(scored, settings, use_llm=True, completion_fn=fake_completion)
        self.assertEqual(syn.mode, "llm")
        self.assertNotIn(rocket, syn.executive_summary)
        self.assertEqual(len(syn.upgrade_candidates), 1)
        self.assertEqual(syn.upgrade_candidates[0]["canonical_id"], scored[0].item.canonical_id)
        self.assertEqual(strip_emojis(f"Hello {rocket} World"), "Hello World")
        self.assertEqual(strip_emojis(f"Line1 {rocket}\n\nLine2"), "Line1 \n\nLine2")

    def test_rank_items_collapses_duplicate_hf_model_family_repacks(self) -> None:
        settings = load_settings(config_path=self.root / "none.json", env={"HOME": str(self.root)})
        repacks = [
            RadarItem(
                canonical_id=f"hf:org{i}/coolmodel-14b-gguf",
                lane="huggingface",
                topic="local_models",
                title=f"org{i}/CoolModel-14B-GGUF",
                url=f"https://huggingface.co/org{i}/CoolModel-14B-GGUF",
                published="2026-11-24",
                metrics={"downloads": 1000 * (i + 1), "likes": 10 * (i + 1)},
                vram_gb=8.5,
                matched_tiers=["tier_16gb", "tier_24gb"],
            )
            for i in range(5)
        ]
        ranked = rank_items(repacks, settings, now_utc=self.now, max_per_model_family=2)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0].item.title, "org4/CoolModel-14B-GGUF")

    def test_end_to_end_pipeline_writes_brief_panel_dedupes_and_surfaces_once(self) -> None:
        marker_file = self.root / "surface_calls.jsonl"
        sync_marker = self.root / "sync_called.txt"
        surface_py = self.root / "surface_hook.py"
        surface_py.write_text(
            "import json, os, sys\n"
            f"with open({str(marker_file)!r}, 'a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps({'title': os.environ.get('FRONTIER_RADAR_TITLE'), 'dedupe': os.environ.get('FRONTIER_RADAR_DEDUPE_KEY')}) + '\\n')\n",
            encoding="utf-8",
        )
        sync_py = self.root / "sync_hook.py"
        sync_py.write_text(
            f"with open({str(sync_marker)!r}, 'a', encoding='utf-8') as f:\n    f.write('synced\\n')\nprint('ok')\n",
            encoding="utf-8",
        )

        env = {
            "HOME": str(self.root),
            "XDG_STATE_HOME": str(self.root / "state"),
            "FRONTIER_RADAR_BRIEF_DIR": str(self.root / "radar"),
            "FRONTIER_RADAR_PANEL_PATH": str(self.root / "panels" / "11-radar.json"),
            "FRONTIER_RADAR_KB_DB_PATH": "off",
            "FRONTIER_RADAR_KB_SYNC_CMD": f"{sys.executable} {sync_py}",
            "FRONTIER_RADAR_SURFACE_CMD": f"{sys.executable} {surface_py}",
            "FRONTIER_RADAR_LLM_PROFILE": "off",
            "FRONTIER_RADAR_LLM_FALLBACK_PROFILE": "off",
        }
        settings = load_settings(config_path=self.root / "none.json", env=env)
        sample = self._sample_items()

        def fake_collector(_settings, *, lanes=None, now_utc=None):
            return list(sample), {"github_releases": 1, "huggingface": 1, "arxiv": 1}, {}

        # Run 1: novel items written, KB sync triggered, panel written, high-ROI surfaced
        r1 = run_radar(settings, use_llm=False, run_date="2026-11-24", now_utc=self.now, collector_fn=fake_collector)
        self.assertEqual(r1.novel_count, 3)
        self.assertGreaterEqual(r1.high_roi_count, 1)
        self.assertTrue(Path(r1.brief_path).is_file())
        self.assertTrue(r1.kb_sync_ok)
        self.assertTrue(sync_marker.is_file())
        self.assertTrue(Path(r1.panel_path).is_file())
        self.assertGreaterEqual(len(r1.surfaced_ids), 1)
        self.assertEqual(len(marker_file.read_text(encoding="utf-8").splitlines()), 1)

        brief_text = Path(r1.brief_path).read_text(encoding="utf-8")
        self.assertIn("date: 2026-11-24", brief_text)
        self.assertIn("vllm-project/vllm v0.35.0", brief_text)
        self.assertIn("org/Coder-14B-NVFP4", brief_text)

        panel_data = json.loads(Path(r1.panel_path).read_text(encoding="utf-8"))
        self.assertEqual(panel_data["title"], "Frontier Radar")
        self.assertIn("markdown", panel_data)
        self.assertIn("metrics", panel_data)

        # Run 2 (same items next day): 100% deduplicated, zero spam surface calls, no empty brief written
        r2 = run_radar(settings, use_llm=False, run_date="2026-11-25", now_utc=self.now, collector_fn=fake_collector)
        self.assertEqual(r2.novel_count, 0)
        self.assertEqual(r2.deduped_state, 3)
        self.assertEqual(r2.brief_path, "")
        self.assertEqual(r2.surfaced_ids, [])
        self.assertEqual(len(marker_file.read_text(encoding="utf-8").splitlines()), 1)

    def test_run_radar_derives_deterministic_utc_date_and_timestamps_near_midnight(self) -> None:
        env = {
            "HOME": str(self.root),
            "XDG_STATE_HOME": str(self.root / "state"),
            "FRONTIER_RADAR_BRIEF_DIR": str(self.root / "radar"),
            "FRONTIER_RADAR_KB_DB_PATH": "off",
            "FRONTIER_RADAR_LLM_PROFILE": "off",
            "FRONTIER_RADAR_LLM_FALLBACK_PROFILE": "off",
        }
        settings = load_settings(config_path=self.root / "none.json", env=env)
        sample = self._sample_items()

        def fake_collector(_settings, *, lanes=None, now_utc=None):
            return list(sample), {"github_releases": 1, "huggingface": 1, "arxiv": 1}, {}

        # Just after UTC midnight (still previous day in UTC-6 local time)
        after_midnight_utc = datetime(2026, 11, 29, 0, 15, 30, 500000, tzinfo=UTC)
        r_after = run_radar(
            settings,
            use_llm=False,
            sync_kb=False,
            enable_surface=False,
            now_utc=after_midnight_utc,
            collector_fn=fake_collector,
        )
        self.assertEqual(r_after.run_date, "2026-11-29")
        self.assertEqual(r_after.started_at, "2026-11-29T00:15:30+00:00")
        self.assertEqual(r_after.finished_at, "2026-11-29T00:15:30+00:00")
        self.assertEqual(Path(r_after.brief_path).name, "2026-11-29-frontier-radar.md")
        self.assertIn("date: 2026-11-29", Path(r_after.brief_path).read_text(encoding="utf-8"))

        with RadarStateStore(settings.state_db_path) as state:
            runs = state.recent_runs(limit=1)
        self.assertEqual(runs[0]["run_date"], "2026-11-29")
        self.assertEqual(runs[0]["started_at"], "2026-11-29T00:15:30+00:00")
        self.assertEqual(runs[0]["finished_at"], "2026-11-29T00:15:30+00:00")

        # Just before UTC midnight (next day in positive-offset timezones)
        before_midnight_utc = datetime(2026, 11, 28, 23, 59, 59, tzinfo=UTC)
        r_before = run_radar(
            settings,
            dry_run=True,
            use_llm=False,
            sync_kb=False,
            enable_surface=False,
            include_seen=True,
            now_utc=before_midnight_utc,
            collector_fn=fake_collector,
        )
        self.assertEqual(r_before.run_date, "2026-11-28")
        self.assertEqual(r_before.started_at, "2026-11-28T23:59:59+00:00")
        self.assertEqual(r_before.finished_at, "2026-11-28T23:59:59+00:00")
        self.assertEqual(Path(r_before.brief_path).name, "2026-11-28-frontier-radar.md")

        # Non-UTC offset crossing midnight normalizes to UTC date and ISO timestamps
        cst_late_evening = datetime(2026, 11, 28, 22, 30, 0, tzinfo=timezone(timedelta(hours=-6)))
        r_offset = run_radar(
            settings,
            dry_run=True,
            use_llm=False,
            sync_kb=False,
            enable_surface=False,
            include_seen=True,
            now_utc=cst_late_evening,
            collector_fn=fake_collector,
        )
        self.assertEqual(r_offset.run_date, "2026-11-29")
        self.assertEqual(r_offset.started_at, "2026-11-29T04:30:00+00:00")
        self.assertEqual(r_offset.finished_at, "2026-11-29T04:30:00+00:00")

        # Explicit run_date still overrides the UTC-derived date
        r_override = run_radar(
            settings,
            dry_run=True,
            use_llm=False,
            sync_kb=False,
            enable_surface=False,
            include_seen=True,
            run_date="2026-11-27",
            now_utc=after_midnight_utc,
            collector_fn=fake_collector,
        )
        self.assertEqual(r_override.run_date, "2026-11-27")
        self.assertEqual(r_override.started_at, "2026-11-29T00:15:30+00:00")
        self.assertEqual(Path(r_override.brief_path).name, "2026-11-27-frontier-radar.md")

    def test_cli_init_config_and_status(self) -> None:
        from unittest import mock

        cfg_path = self.root / "cfg" / "config.json"
        env_override = {
            "HOME": str(self.root),
            "XDG_CONFIG_HOME": str(self.root / "cfg"),
            "XDG_STATE_HOME": str(self.root / "state"),
            "FRONTIER_RADAR_KB_DB_PATH": "off",
        }
        with mock.patch.dict("os.environ", env_override, clear=False):
            rc = cli_main(["--config", str(cfg_path), "init-config"])
            self.assertEqual(rc, 0)
            self.assertTrue(cfg_path.is_file())
            rc2 = cli_main(["--config", str(cfg_path), "status", "--json"])
            self.assertEqual(rc2, 0)


if __name__ == "__main__":
    unittest.main()
