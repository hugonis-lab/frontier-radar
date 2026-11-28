"""Unit tests for frontier_radar.surface (panel writer, candidate selection, surfacing)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, UTC
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from frontier_radar.config import RadarSettings
from frontier_radar.dedupe import RadarStateStore
from frontier_radar.models import RadarItem, RunReport, ScoredItem
from frontier_radar.surface import (
    select_surfaceable_candidates,
    surface_high_roi_candidates,
    write_radar_panel,
)

ROCKET = chr(0x1F680)


def _settings(tmp_root: Path, **overrides):
    kwargs = dict(
        search_url=None,
        llm_url="",
        llm_model="",
        llm_api_key="",
        llm_profile="",
        llm_fallback_profile="",
        llm_effort="low",
        llm_timeout=90.0,
        llm_max_tokens=4096,
        profiles_file=tmp_root / "profiles.json",
        brief_dir=tmp_root / "briefs",
        state_dir=tmp_root / "state",
        state_db_path=tmp_root / "state" / "state.db",
        kb_db_path=None,
        kb_sync_cmd=[],
        panel_path=None,
        surface_cmd=[],
        high_roi_threshold=78.0,
        surface_cooldown_days=14,
        max_surface_items=3,
        days_back=14,
        http_timeout=15.0,
        max_workers=4,
        brief_title_prefix="Radar",
    )
    kwargs.update(overrides)
    return RadarSettings(**kwargs)


def _item(cid, topic="releases", title="Item", **kwargs):
    return RadarItem(
        canonical_id=cid,
        lane="test",
        topic=topic,
        title=title,
        url=f"https://example.com/{cid}",
        **kwargs,
    )


def _scored(cid, score=90.0, roi_tier="high", why_it_matters="", **kwargs):
    return ScoredItem(item=_item(cid, **kwargs), score=score, roi_tier=roi_tier, why_it_matters=why_it_matters)


def _report(**overrides):
    kwargs = dict(
        run_date="2026-11-24",
        started_at="2026-11-24T10:00:00+00:00",
        finished_at="2026-11-24T10:01:00+00:00",
        dry_run=False,
        collected_total=10,
        unique_total=8,
        deduped_state=2,
        deduped_kb=1,
        novel_count=5,
        high_roi_count=2,
        scout_mode="llm",
        scout_model="model-x",
    )
    kwargs.update(overrides)
    return RunReport(**kwargs)


class WriteRadarPanelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.now = datetime(2026, 11, 24, 12, 0, 0, microsecond=123456, tzinfo=UTC)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_creates_parent_dirs_writes_ascii_json_atomically(self) -> None:
        panel_path = self.root / "nested" / "dir" / "panel.json"
        report = _report()
        with mock.patch("frontier_radar.surface.os.replace", wraps=os.replace) as replace_mock:
            out = write_radar_panel(panel_path, report, [], now_utc=self.now)
            self.assertEqual(replace_mock.call_count, 1)
            src_arg, dst_arg = replace_mock.call_args[0]
            self.assertEqual(Path(src_arg).parent, panel_path.parent)
            self.assertIn(".tmp.", Path(src_arg).name)
            self.assertEqual(Path(dst_arg), panel_path)
        self.assertEqual(out, panel_path)
        self.assertTrue(panel_path.is_file())
        text = panel_path.read_text(encoding="utf-8")
        self.assertTrue(text.endswith("\n"))
        self.assertTrue(all(ord(c) < 128 for c in text))
        data = json.loads(text)
        self.assertEqual(data["id"], "frontier-radar")
        self.assertEqual(data["updatedAt"], "2026-11-24T12:00:00+00:00")
        self.assertNotIn("123456", data["updatedAt"])
        leftovers = [p for p in panel_path.parent.iterdir() if ".tmp." in p.name]
        self.assertEqual(leftovers, [])

    def test_badge_high_roi_even_with_novel(self) -> None:
        panel_path = self.root / "p.json"
        report = _report(high_roi_count=3, novel_count=4)
        write_radar_panel(panel_path, report, [], now_utc=self.now)
        data = json.loads(panel_path.read_text(encoding="utf-8"))
        self.assertEqual(data["badge"], "3 HIGH-ROI")
        self.assertEqual(data["badgeTone"], "info")

    def test_badge_new_when_no_high_roi(self) -> None:
        panel_path = self.root / "p.json"
        report = _report(high_roi_count=0, novel_count=4)
        write_radar_panel(panel_path, report, [], now_utc=self.now)
        data = json.loads(panel_path.read_text(encoding="utf-8"))
        self.assertEqual(data["badge"], "4 NEW")
        self.assertEqual(data["badgeTone"], "ok")

    def test_badge_quiet_when_both_zero(self) -> None:
        panel_path = self.root / "p.json"
        report = _report(high_roi_count=0, novel_count=0)
        write_radar_panel(panel_path, report, [], now_utc=self.now)
        data = json.loads(panel_path.read_text(encoding="utf-8"))
        self.assertEqual(data["badge"], "QUIET")
        self.assertEqual(data["badgeTone"], "muted")

    def test_metrics_values_and_tones(self) -> None:
        panel_path = self.root / "p.json"
        report = _report(novel_count=3, high_roi_count=1, deduped_state=2, deduped_kb=1, scout_mode="llm")
        write_radar_panel(panel_path, report, [], now_utc=self.now)
        data = json.loads(panel_path.read_text(encoding="utf-8"))
        metrics = {m["label"]: (m["value"], m["tone"]) for m in data["metrics"]}
        self.assertEqual(metrics["Novel"], (3, "ok"))
        self.assertEqual(metrics["High-ROI"], (1, "info"))
        self.assertEqual(metrics["Deduped"], (3, "muted"))
        self.assertEqual(metrics["Scout"], ("llm", "ok"))

    def test_metrics_deterministic_scout_and_zero_counts(self) -> None:
        panel_path = self.root / "p.json"
        report = _report(novel_count=0, high_roi_count=0, deduped_state=0, deduped_kb=0, scout_mode="deterministic")
        write_radar_panel(panel_path, report, [], now_utc=self.now)
        data = json.loads(panel_path.read_text(encoding="utf-8"))
        metrics = {m["label"]: (m["value"], m["tone"]) for m in data["metrics"]}
        self.assertEqual(metrics["Novel"], (0, "muted"))
        self.assertEqual(metrics["High-ROI"], (0, "muted"))
        self.assertEqual(metrics["Deduped"], (0, "muted"))
        self.assertEqual(metrics["Scout"], ("deterministic", "warn"))

    def test_brief_line_and_scout_model(self) -> None:
        panel_path = self.root / "p.json"
        brief = self.root / "sub" / "2026-11-24-frontier-radar.md"
        report = _report(brief_path=str(brief), scout_model="model-x")
        write_radar_panel(panel_path, report, [], now_utc=self.now)
        data = json.loads(panel_path.read_text(encoding="utf-8"))
        self.assertIn("**Brief**: `2026-11-24-frontier-radar.md`", data["markdown"])
        self.assertIn("`model-x`", data["markdown"])

    def test_brief_line_omitted_and_none_model(self) -> None:
        panel_path = self.root / "p.json"
        report = _report(brief_path="", scout_model="")
        write_radar_panel(panel_path, report, [], now_utc=self.now)
        data = json.loads(panel_path.read_text(encoding="utf-8"))
        self.assertNotIn("**Brief**", data["markdown"])
        self.assertIn("`none`", data["markdown"])

    def test_curated_upgrades_beat_high_and_top_candidates(self) -> None:
        panel_path = self.root / "p.json"
        report = _report(top_candidates=[{"title": "Watch", "url": "https://example.com/w", "score": 70}])
        high = [
            _scored("h1", score=91.0, title="High One", why_it_matters="why high"),
        ]
        curated = [
            {"title": f"{ROCKET} Curated One", "url": "https://example.com/c1", "target_tier": "tier_24gb", "score": 95, "rationale": "curated why"},
            {"title": "Curated Two", "url": "https://example.com/c2", "target_tier": "", "score": 90, "rationale": ""},
        ]
        write_radar_panel(panel_path, report, high, curated_upgrades=curated, now_utc=self.now)
        data = json.loads(panel_path.read_text(encoding="utf-8"))
        md = data["markdown"]
        self.assertIn("**Top Upgrade Candidates**", md)
        self.assertIn("Curated One", md)
        self.assertIn("[tier_24gb]", md)
        self.assertIn("curated why", md)
        self.assertIn("Curated Two", md)
        self.assertNotIn("High One", md)
        self.assertNotIn("**Watchlist Highlights**", md)

    def test_high_candidates_beat_top_candidates(self) -> None:
        panel_path = self.root / "p.json"
        report = _report(top_candidates=[{"title": "Watch", "url": "https://example.com/w", "score": 70}])
        high = [
            ScoredItem(
                item=_item("h1", title="High One", summary="summary high", matched_tiers=["tier_24gb"]),
                score=91.0,
                roi_tier="high",
                why_it_matters="",
            ),
        ]
        write_radar_panel(panel_path, report, high, now_utc=self.now)
        data = json.loads(panel_path.read_text(encoding="utf-8"))
        md = data["markdown"]
        self.assertIn("**Top Upgrade Candidates**", md)
        self.assertIn("High One", md)
        self.assertIn("[tier_24gb]", md)
        self.assertIn("summary high", md)  # why falls back to summary
        self.assertNotIn("**Watchlist Highlights**", md)

    def test_top_candidates_when_others_empty(self) -> None:
        panel_path = self.root / "p.json"
        report = _report(top_candidates=[{"title": "Watch", "url": "https://example.com/w", "score": 70}])
        write_radar_panel(panel_path, report, [], now_utc=self.now)
        data = json.loads(panel_path.read_text(encoding="utf-8"))
        md = data["markdown"]
        self.assertIn("**Watchlist Highlights**", md)
        self.assertIn("[Watch](https://example.com/w)", md)

    def test_empty_fallback_message(self) -> None:
        panel_path = self.root / "p.json"
        report = _report(top_candidates=[])
        write_radar_panel(panel_path, report, [], now_utc=self.now)
        data = json.loads(panel_path.read_text(encoding="utf-8"))
        self.assertIn("No new upgrade candidates today.", data["markdown"])

    def test_candidate_cap_three_and_truncation_and_emoji_strip(self) -> None:
        panel_path = self.root / "p.json"
        report = _report()
        curated = [
            {"title": f"C{i}", "url": "https://example.com/x", "target_tier": "", "score": 90, "rationale": f"{ROCKET} " + "r" * 200}
            for i in range(4)
        ]
        write_radar_panel(panel_path, report, [], curated_upgrades=curated, now_utc=self.now)
        data = json.loads(panel_path.read_text(encoding="utf-8"))
        md = data["markdown"]
        bullet_lines = [line for line in md.splitlines() if line.startswith("- **[")]
        self.assertEqual(len(bullet_lines), 3)
        self.assertNotIn(ROCKET, md)
        # 120-char truncation of rationale
        for line in bullet_lines:
            rationale = line.split("): ", 1)[1]
            self.assertEqual(len(rationale), 120)

        # Also verify 3-item cap for high_candidates and top_candidates
        high_five = [_scored(f"h{i}", score=90.0, title=f"H{i}", why_it_matters="w" * 150) for i in range(5)]
        write_radar_panel(panel_path, report, high_five, now_utc=self.now)
        md_high = json.loads(panel_path.read_text(encoding="utf-8"))["markdown"]
        high_bullets = [line for line in md_high.splitlines() if line.startswith("- **[")]
        self.assertEqual(len(high_bullets), 3)
        self.assertEqual(len(high_bullets[0].split("): ", 1)[1]), 120)

        top_five = [{"title": f"T{i}", "url": f"https://example.com/t{i}", "score": 70} for i in range(5)]
        write_radar_panel(panel_path, _report(top_candidates=top_five), [], now_utc=self.now)
        md_top = json.loads(panel_path.read_text(encoding="utf-8"))["markdown"]
        top_bullets = [line for line in md_top.splitlines() if line.startswith("- [")]
        self.assertEqual(len(top_bullets), 3)


class SelectSurfaceableCandidatesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.state = RadarStateStore(self.root / "state.db")
        self.now = datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC)

    def tearDown(self) -> None:
        self.state.close()
        self.tmp.cleanup()

    def _settings(self, **overrides):
        kwargs = dict(
            high_roi_threshold=78.0,
            surface_cooldown_days=14,
            max_surface_items=3,
        )
        kwargs.update(overrides)
        return _settings(self.root, **kwargs)

    def test_threshold_boundary(self) -> None:
        settings = self._settings()
        items = [
            _scored("a", score=78.0),
            _scored("b", score=77.9),
        ]
        selected = select_surfaceable_candidates(items, self.state, settings, now_utc=self.now)
        self.assertEqual([s.item.canonical_id for s in selected], ["a"])

    def test_roi_tier_filtering_with_preferred_exception(self) -> None:
        settings = self._settings()
        items = [
            _scored("a", score=90.0, roi_tier="high"),
            _scored("b", score=90.0, roi_tier="watch"),
            _scored("c", score=90.0, roi_tier="watch"),
            _scored("d", score=70.0, roi_tier="watch"),  # below threshold even if preferred
        ]
        # b is high-threshold + watch tier: excluded unless preferred; d is below threshold even if preferred
        selected = select_surfaceable_candidates(
            items, self.state, settings, preferred_ids=["c", "d"], now_utc=self.now
        )
        self.assertEqual([s.item.canonical_id for s in selected], ["c", "a"])

    def test_preferred_ordering_dedup_and_unknown_ignored(self) -> None:
        settings = self._settings()
        items = [
            _scored("a", score=90.0),
            _scored("b", score=90.0),
            _scored("c", score=90.0),
        ]
        selected = select_surfaceable_candidates(
            items, self.state, settings, preferred_ids=["b", "a", "a", "unknown"], now_utc=self.now
        )
        self.assertEqual([s.item.canonical_id for s in selected], ["b", "a", "c"])

    def test_cooldown_enforcement(self) -> None:
        settings = self._settings(surface_cooldown_days=14)
        recently = _scored("recently", score=90.0)
        self.state.record_reported([recently], "2026-11-24-frontier-radar.md", now_utc=self.now)
        self.state.mark_surfaced(["recently"], now_utc=self.now)

        blocked = select_surfaceable_candidates([recently], self.state, settings, now_utc=self.now + timedelta(days=1))
        self.assertEqual(blocked, [])

        past = select_surfaceable_candidates([recently], self.state, settings, now_utc=self.now + timedelta(days=15))
        self.assertEqual([s.item.canonical_id for s in past], ["recently"])

    def test_unsurfaced_item_allowed(self) -> None:
        settings = self._settings()
        item = _scored("fresh", score=90.0)
        self.state.record_reported([item], "2026-11-24-frontier-radar.md", now_utc=self.now)
        selected = select_surfaceable_candidates([item], self.state, settings, now_utc=self.now)
        self.assertEqual([s.item.canonical_id for s in selected], ["fresh"])

    def test_max_surface_items_cap(self) -> None:
        settings = self._settings(max_surface_items=2)
        items = [_scored(f"id{i}", score=90.0) for i in range(4)]
        selected = select_surfaceable_candidates(items, self.state, settings, now_utc=self.now)
        self.assertEqual(len(selected), 2)


class SurfaceHighRoiCandidatesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _settings(self, **overrides):
        kwargs = dict(surface_cmd=["run-hook"])
        kwargs.update(overrides)
        return _settings(self.root, **kwargs)

    def _candidates(self):
        return [
            ScoredItem(
                item=_item("cid-a", title=f"{ROCKET} Alpha", matched_tiers=["tier_24gb"]),
                score=91.0,
                roi_tier="high",
                why_it_matters="why a",
            ),
            ScoredItem(
                item=_item("cid-b", title="Beta", summary="summary b"),
                score=88.0,
                roi_tier="high",
                why_it_matters="",
            ),
        ]

    def test_empty_candidates(self) -> None:
        ids, msg = surface_high_roi_candidates([], run_date="2026-11-24", brief_path="", settings=self._settings())
        self.assertEqual(ids, [])
        self.assertEqual(msg, "no eligible high-ROI candidates")

    def test_empty_surface_cmd(self) -> None:
        settings = self._settings(surface_cmd=[])
        ids, msg = surface_high_roi_candidates(self._candidates(), run_date="2026-11-24", brief_path="", settings=settings)
        self.assertEqual(ids, [])
        self.assertEqual(msg, "surface_cmd not configured (panel + brief only)")

    def test_dry_run_without_subprocess(self) -> None:
        settings = self._settings()
        with mock.patch("frontier_radar.surface.subprocess.run") as run_mock:
            ids, msg = surface_high_roi_candidates(self._candidates(), run_date="2026-11-24", brief_path="", settings=settings, dry_run=True)
        self.assertEqual(ids, ["cid-a", "cid-b"])
        self.assertEqual(msg, "dry_run")
        self.assertFalse(run_mock.called)

    def test_placeholder_substitution_and_env(self) -> None:
        brief_path = str(self.root / "brief.md")
        cmd = [
            "run-hook",
            "--title={title}",
            "{message}",
            "{date}",
            "{dedupe_key}",
            "{brief_path}",
            "{count}",
        ]
        settings = self._settings(surface_cmd=cmd)
        captured = {}

        def fake_run(c, env=None, **kwargs):
            captured["cmd"] = c
            captured["env"] = env
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        with mock.patch("frontier_radar.surface.subprocess.run", side_effect=fake_run):
            ids, msg = surface_high_roi_candidates(
                self._candidates(), run_date="2026-11-24", brief_path=brief_path, settings=settings
            )
        self.assertEqual(ids, ["cid-a", "cid-b"])
        self.assertEqual(msg, "")
        expected_title = "Frontier Radar (2026-11-24): 2 high-ROI upgrade candidate(s)"
        self.assertEqual(captured["cmd"][0], "run-hook")
        self.assertEqual(captured["cmd"][1], f"--title={expected_title}")
        self.assertEqual(captured["cmd"][3], "2026-11-24")
        self.assertEqual(captured["cmd"][4], "frontier-radar:2026-11-24")
        self.assertEqual(captured["cmd"][5], brief_path)
        self.assertEqual(captured["cmd"][6], "2")
        env = captured["env"]
        self.assertEqual(env["FRONTIER_RADAR_TITLE"], expected_title)
        self.assertEqual(captured["cmd"][2], env["FRONTIER_RADAR_MESSAGE"])
        self.assertEqual(env["FRONTIER_RADAR_DATE"], "2026-11-24")
        self.assertEqual(env["FRONTIER_RADAR_DEDUPE_KEY"], "frontier-radar:2026-11-24")
        self.assertEqual(env["FRONTIER_RADAR_BRIEF_PATH"], brief_path)
        message = env["FRONTIER_RADAR_MESSAGE"]
        first_line = message.splitlines()[0]
        self.assertTrue(first_line.startswith("Frontier Radar 2026-11-24 (2 high-ROI candidate(s)):"))
        self.assertFalse(first_line.startswith("-"))
        self.assertIn(ROCKET, self._candidates()[0].item.title)  # rocket exists; message strips it
        self.assertNotIn(ROCKET, message)
        self.assertIn("Brief: " + brief_path, message)
        # 2 candidates + brief line + header line
        self.assertEqual(len(message.splitlines()), 4)
        # per-candidate summary/why truncation to 140 chars
        long_why_candidates = [
            ScoredItem(
                item=_item("cid-long", title="Long"),
                score=90.0,
                roi_tier="high",
                why_it_matters="y" * 200,
            )
        ]
        with mock.patch("frontier_radar.surface.subprocess.run", side_effect=fake_run):
            surface_high_roi_candidates(
                long_why_candidates, run_date="2026-11-24", brief_path="", settings=self._settings()
            )
        long_msg = captured["env"]["FRONTIER_RADAR_MESSAGE"]
        self.assertIn("y" * 140, long_msg)
        self.assertNotIn("y" * 141, long_msg)

    def test_message_omits_brief_line_when_empty(self) -> None:
        captured = {}
        def fake_run(c, env=None, **kwargs):
            captured["env"] = env
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        with mock.patch("frontier_radar.surface.subprocess.run", side_effect=fake_run):
            surface_high_roi_candidates(
                self._candidates(), run_date="2026-11-24", brief_path="", settings=self._settings()
            )
        message = captured["env"]["FRONTIER_RADAR_MESSAGE"]
        self.assertNotIn("Brief:", message)

    def test_success_returns_ids_empty_message(self) -> None:
        settings = self._settings()
        with mock.patch("frontier_radar.surface.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="done", stderr="")) as run_mock:
            ids, msg = surface_high_roi_candidates(self._candidates(), run_date="2026-11-24", brief_path="", settings=settings)
        self.assertEqual(ids, ["cid-a", "cid-b"])
        self.assertEqual(msg, "")
        self.assertTrue(run_mock.called)

    def test_real_subprocess_success(self) -> None:
        settings = self._settings(surface_cmd=[sys.executable, "-c", "pass"])
        ids, msg = surface_high_roi_candidates(self._candidates(), run_date="2026-11-24", brief_path="", settings=settings)
        self.assertEqual(ids, ["cid-a", "cid-b"])
        self.assertEqual(msg, "")

    def test_nonzero_exit_prefers_stderr(self) -> None:
        settings = self._settings()
        with mock.patch(
            "frontier_radar.surface.subprocess.run",
            return_value=SimpleNamespace(returncode=2, stdout="out", stderr="err"),
        ):
            ids, msg = surface_high_roi_candidates(self._candidates(), run_date="2026-11-24", brief_path="", settings=settings)
        self.assertEqual(ids, [])
        self.assertEqual(msg, "surface_cmd exited 2: err")

        with mock.patch(
            "frontier_radar.surface.subprocess.run",
            return_value=SimpleNamespace(returncode=5, stdout="o" * 250, stderr=""),
        ):
            ids2, msg2 = surface_high_roi_candidates(self._candidates(), run_date="2026-11-24", brief_path="", settings=settings)
        self.assertEqual(ids2, [])
        self.assertEqual(msg2, "surface_cmd exited 5: " + "o" * 200)

    def test_oserror_and_timeout_return_error_message(self) -> None:
        settings = self._settings()
        cases = (
            (PermissionError("denied"), "PermissionError"),
            (FileNotFoundError("missing"), "FileNotFoundError"),
            (subprocess.TimeoutExpired(cmd=["cmd"], timeout=20), "TimeoutExpired"),
        )
        for side_effect, exc_name in cases:
            with mock.patch("frontier_radar.surface.subprocess.run", side_effect=side_effect):
                ids, msg = surface_high_roi_candidates(self._candidates(), run_date="2026-11-24", brief_path="", settings=settings)
            self.assertEqual(ids, [])
            self.assertTrue(msg.startswith(f"surface_cmd error: {exc_name}: "), msg)


if __name__ == "__main__":
    unittest.main()
