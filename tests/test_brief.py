"""Unit tests for frontier_radar.brief (markdown rendering, atomic writer, KB sync trigger)."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from frontier_radar.brief import render_brief_markdown, trigger_kb_sync, write_brief_atomic
from frontier_radar.config import RadarSettings
from frontier_radar.models import HardwareTier, RadarItem, ScoredItem, ScoutSynthesis

ROCKET = chr(0x1F680)


def _tier(tid, max_gb, dual_gb=None):
    return HardwareTier(id=tid, label=f"label-{tid}", max_vram_gb=max_gb, dual_max_vram_gb=dual_gb)


class BriefTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _settings(self, **overrides) -> RadarSettings:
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
            profiles_file=self.root / "profiles.json",
            brief_dir=self.root / "briefs",
            state_dir=self.root / "state",
            state_db_path=self.root / "state" / "state.db",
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
            hardware_tiers=[_tier("tier_24gb", 24.0, 48.0)],
            brief_title_prefix=f"Radar {ROCKET}",
        )
        kwargs.update(overrides)
        return RadarSettings(**kwargs)

    def _item(self, cid, topic, title="Item", **kwargs):
        return RadarItem(
            canonical_id=cid,
            lane="test",
            topic=topic,
            title=title,
            url=f"https://example.com/{cid}",
            **kwargs,
        )

    def _scored(self, cid, topic, score=90.0, roi_tier="high", **item_kwargs):
        return ScoredItem(item=self._item(cid, topic, **item_kwargs), score=score, roi_tier=roi_tier)

    def _synthesis(self, **overrides):
        kwargs = dict(
            mode="llm",
            model="test-model",
            profile="test-profile",
            executive_summary="Plain summary.",
        )
        kwargs.update(overrides)
        return ScoutSynthesis(**kwargs)

    def _render(self, scored, synthesis, settings, **kwargs):
        kwargs.setdefault("lane_counts", {"hf": 2, "arxiv": 1})
        return render_brief_markdown(
            run_date="2026-11-24",
            scored_items=scored,
            synthesis=synthesis,
            settings=settings,
            collected_total=10,
            deduped_state=2,
            deduped_kb=1,
            **kwargs,
        )


class RenderBriefMarkdownTests(BriefTestBase):
    def test_frontmatter_structure_and_escaping(self) -> None:
        settings = self._settings(hardware_tiers=[_tier("tier_24gb", 24.0, 48.0)])
        scored = [self._scored("a", "local_models", title="A")]
        summary = f'He said "hi"\n{ROCKET}hello'
        synthesis = self._synthesis(executive_summary=summary)
        out = self._render(scored, synthesis, settings)
        lines = out.splitlines()
        self.assertEqual(lines[0], "---")
        self.assertEqual(lines[1], "date: 2026-11-24")
        self.assertEqual(lines[2], "status: active")
        self.assertIn("tags: [radar, frontier-ai, hardware, tier_24gb, local_models]", out)
        summary_line = next(line for line in lines if line.startswith("summary: "))
        self.assertTrue(summary_line.startswith('summary: "') and summary_line.endswith('"'))
        content = summary_line[len('summary: "'):-1]
        self.assertNotIn('"', content)
        self.assertNotIn("\n", content)
        self.assertNotIn(ROCKET, content)
        self.assertIn("He said 'hi' hello", content)
        self.assertIn("# Radar — 2026-11-24", out)
        self.assertNotIn(ROCKET, out)
        self.assertIn(
            "_Scout: `llm` (`test-model` via `test-profile`) | Collected: `10` | Deduped: `2` state + `1` KB | Novel: `1` | High-ROI: `1`_",
            out,
        )

    def test_summary_truncated_to_220_chars(self) -> None:
        settings = self._settings()
        scored = [self._scored("a", "local_models")]
        synthesis = self._synthesis(executive_summary="a" * 300)
        out = self._render(scored, synthesis, settings)
        summary_line = next(line for line in out.splitlines() if line.startswith("summary: "))
        content = summary_line[len('summary: "'):-1]
        self.assertEqual(len(content), 220)

    def test_tags_dedup_order_and_collisions(self) -> None:
        # tier id collides with base tag; duplicate tier ids; colliding topic.
        tiers = [_tier("hardware", 24.0, None), _tier("tier_16gb", 16.0, None), _tier("tier_16gb", 16.0, None)]
        settings = self._settings(hardware_tiers=tiers)
        scored = [
            self._scored("a", "local_models"),
            self._scored("b", "releases"),
            self._scored("c", "local_models"),
            self._scored("d", "radar"),  # topic collides with base tag
            self._scored("e", "tier_16gb"),  # topic collides with tier id
        ]
        synthesis = self._synthesis()
        out = self._render(scored, synthesis, settings)
        tags_line = next(line for line in out.splitlines() if line.startswith("tags: "))
        tags = tags_line[len("tags: ["):-1].split(", ")
        self.assertEqual(tags[:3], ["radar", "frontier-ai", "hardware"])
        self.assertEqual(tags[3], "tier_16gb")  # single entry, skipping base-colliding "hardware"
        self.assertEqual(tags[4:], ["local_models", "releases"])  # sorted unique topics, collisions skipped

    def test_high_roi_table_present_and_escaped(self) -> None:
        settings = self._settings()
        scored = [self._scored("a", "releases")]
        synthesis = self._synthesis(
            upgrade_candidates=[
                {
                    "title": f"{ROCKET} Great | Tool",
                    "url": "https://example.com/a",
                    "target_tier": "tier_24gb | dual",
                    "score": 91,
                    "rationale": "Fast | reliable",
                    "next_step": "Stage | Deploy",
                },
                {
                    "title": "No URL Candidate",
                    "url": "",
                    "target_tier": "",
                    "score": 80,
                    "rationale": "",
                    "next_step": "",
                },
            ]
        )
        out = self._render(scored, synthesis, settings)
        self.assertIn("## High-ROI Upgrade Candidates", out)
        self.assertIn(
            "| [Great / Tool](https://example.com/a) | `tier_24gb / dual` | 91 | Fast / reliable | Stage / Deploy |",
            out,
        )
        self.assertIn("| No URL Candidate | `` | 80 |  |  |", out)
        table_lines = [line for line in out.splitlines() if line.startswith("| ")]
        for line in table_lines[2:]:
            self.assertNotIn(ROCKET, line)

    def test_high_roi_table_omitted_when_empty(self) -> None:
        settings = self._settings()
        scored = [self._scored("a", "releases")]
        synthesis = self._synthesis(upgrade_candidates=[])
        out = self._render(scored, synthesis, settings)
        self.assertNotIn("## High-ROI Upgrade Candidates", out)

    def test_section_grouping_and_fallback(self) -> None:
        settings = self._settings()
        scored = [
            self._scored("a", "local_models"),
            self._scored("b", "releases"),
            self._scored("c", "papers_quant"),
            self._scored("d", "papers_agents"),
            self._scored("e", "web_signals"),
            self._scored("f", "custom_topic"),
        ]
        synthesis = self._synthesis()
        out = self._render(scored, synthesis, settings)
        self.assertIn("## Local Models & Quants (1)", out)
        self.assertIn("## Runtime & Ecosystem Releases (1)", out)
        self.assertIn("## Quantization & Inference Papers (1)", out)
        self.assertIn("## Agent & Evaluation Papers (1)", out)
        self.assertIn("## Web & Community Signals (2)", out)

    def test_empty_sections_omitted(self) -> None:
        settings = self._settings()
        scored = [self._scored("a", "local_models")]
        synthesis = self._synthesis()
        out = self._render(scored, synthesis, settings)
        self.assertIn("## Local Models & Quants (1)", out)
        self.assertNotIn("## Runtime & Ecosystem Releases", out)
        self.assertNotIn("## Quantization & Inference Papers", out)
        self.assertNotIn("## Agent & Evaluation Papers", out)

    def test_item_metadata_formatting(self) -> None:
        settings = self._settings()
        item = self._item(
            "a",
            "local_models",
            title=f"{ROCKET} Cool Model",
            published="2026-11-24",
            summary="Summary text",
            source_meta=f"hf:meta {ROCKET}",
            vram_gb=8.2,
            matched_tiers=["tier_16gb", "tier_24gb"],
        )
        s = ScoredItem(
            item=item,
            score=87.0,
            roi_tier="high",
            why_it_matters="Why it matters here",
            recommended_action="Do the thing",
        )
        synthesis = self._synthesis()
        out = self._render([s], synthesis, settings)
        self.assertIn("- **[Cool Model](https://example.com/a)**", out)
        self.assertIn("score `87`", out)
        self.assertIn("`HIGH`", out)
        self.assertIn("`2026-11-24`", out)
        self.assertIn("`~8.2GB`", out)
        self.assertIn("fits `tier_16gb, tier_24gb`", out)
        self.assertIn("hf:meta", out)
        self.assertIn("- *Signal*: Why it matters here", out)
        self.assertIn("- *Action*: Do the thing", out)

    def test_summary_fallback_and_neither(self) -> None:
        settings = self._settings()
        s_summary = self._scored("a", "releases", title="A", summary="Fallback summary")
        s_none = self._scored("b", "releases", title="B", summary="")
        s_none.why_it_matters = ""
        synthesis = self._synthesis()
        out = self._render([s_summary, s_none], synthesis, settings)
        self.assertIn("- *Summary*: Fallback summary", out)
        # s_none has no why_it_matters and no summary: only s_summary gets a summary line
        self.assertEqual(out.count("- *Summary*:"), 1)
        self.assertNotIn("- *Signal*:", out)

    def test_run_provenance_hardware_envelopes_and_lanes(self) -> None:
        tiers = [
            _tier("tier_single", 24.0, None),
            _tier("tier_distinct", 24.0, 48.0),
            _tier("tier_equal", 16.0, 16.0),
        ]
        settings = self._settings(hardware_tiers=tiers)
        scored = [self._scored("a", "releases")]
        synthesis = self._synthesis()
        out = self._render(scored, synthesis, settings)
        self.assertIn("tier_single (<=24GB)", out)
        self.assertIn("tier_distinct (<=24GB, dual <=48GB)", out)
        self.assertIn("tier_equal (<=16GB)", out)
        self.assertIn("## Run Provenance", out)
        self.assertIn("- **Collector lanes**: `arxiv=1, hf=2`", out)

    def test_run_provenance_empty_lanes_and_fallback_note(self) -> None:
        settings = self._settings()
        scored = [self._scored("a", "releases")]
        err = f"{ROCKET} " + "x" * 300
        synthesis = self._synthesis(error=err)
        out = self._render(scored, synthesis, settings, lane_counts={})
        self.assertIn("- **Collector lanes**: `none`", out)
        note_line = next(line for line in out.splitlines() if "Scout fallback note" in line)
        self.assertNotIn(ROCKET, note_line)
        note_content = note_line.split("`")[1]
        self.assertEqual(len(note_content), 240)

    def test_scout_fallback_note_omitted_when_no_error(self) -> None:
        settings = self._settings()
        scored = [self._scored("a", "releases")]
        synthesis = self._synthesis(error="")
        out = self._render(scored, synthesis, settings)
        self.assertNotIn("Scout fallback note", out)


class WriteBriefAtomicTests(BriefTestBase):
    def test_creates_nested_dir_and_writes_exact_content(self) -> None:
        brief_dir = self.root / "nested" / "deep" / "briefs"
        target = write_brief_atomic(brief_dir, "2026-11-24", "# Brief\nhello\n")
        self.assertEqual(target, brief_dir / "2026-11-24-frontier-radar.md")
        self.assertEqual(target.read_text(encoding="utf-8"), "# Brief\nhello\n")

    def test_overwrites_existing_content(self) -> None:
        brief_dir = self.root / "briefs"
        brief_dir.mkdir()
        target = brief_dir / "2026-11-24-frontier-radar.md"
        target.write_text("old content", encoding="utf-8")
        write_brief_atomic(brief_dir, "2026-11-24", "new content")
        self.assertEqual(target.read_text(encoding="utf-8"), "new content")

    def test_uses_atomic_tmp_and_os_replace(self) -> None:
        brief_dir = self.root / "briefs"
        with mock.patch("frontier_radar.brief.os.replace", wraps=os.replace) as replace_mock:
            target = write_brief_atomic(brief_dir, "2026-11-24", "data")
            self.assertEqual(replace_mock.call_count, 1)
            src_arg, dst_arg = replace_mock.call_args[0]
            self.assertEqual(Path(src_arg).parent, brief_dir)
            self.assertIn(".tmp.", Path(src_arg).name)
            self.assertEqual(Path(dst_arg), target)
        self.assertTrue(target.is_file())
        leftovers = [p for p in brief_dir.iterdir() if ".tmp." in p.name]
        self.assertEqual(leftovers, [])


class TriggerKbSyncTests(BriefTestBase):
    def test_empty_cmd_returns_disabled_without_subprocess(self) -> None:
        with mock.patch("frontier_radar.brief.subprocess.run") as run_mock:
            ok, msg = trigger_kb_sync([])
        self.assertTrue(ok)
        self.assertEqual(msg, "disabled")
        self.assertFalse(run_mock.called)

    def test_exit_zero_returns_stdout_truncated(self) -> None:
        with mock.patch(
            "frontier_radar.brief.subprocess.run",
            return_value=SimpleNamespace(returncode=0, stdout="x" * 500, stderr=""),
        ):
            ok, msg = trigger_kb_sync(["cmd"])
        self.assertTrue(ok)
        self.assertEqual(msg, "x" * 300)

    def test_exit_zero_falls_back_to_stderr_then_ok(self) -> None:
        with mock.patch(
            "frontier_radar.brief.subprocess.run",
            return_value=SimpleNamespace(returncode=0, stdout="", stderr="err-msg"),
        ):
            ok, msg = trigger_kb_sync(["cmd"])
        self.assertTrue(ok)
        self.assertEqual(msg, "err-msg")

        with mock.patch(
            "frontier_radar.brief.subprocess.run",
            return_value=SimpleNamespace(returncode=0, stdout="", stderr=""),
        ):
            ok, msg = trigger_kb_sync(["cmd"])
        self.assertTrue(ok)
        self.assertEqual(msg, "ok")

    def test_nonzero_exit_returns_exit_code_and_output(self) -> None:
        with mock.patch(
            "frontier_radar.brief.subprocess.run",
            return_value=SimpleNamespace(returncode=3, stdout="boom", stderr="ignored"),
        ):
            ok, msg = trigger_kb_sync(["cmd"])
        self.assertFalse(ok)
        self.assertEqual(msg, "exit 3: boom")

        with mock.patch(
            "frontier_radar.brief.subprocess.run",
            return_value=SimpleNamespace(returncode=2, stdout="", stderr="e" * 300),
        ):
            ok2, msg2 = trigger_kb_sync(["cmd"])
        self.assertFalse(ok2)
        self.assertEqual(msg2, "exit 2: " + "e" * 240)

    def test_file_not_found_returns_command_name(self) -> None:
        with mock.patch(
            "frontier_radar.brief.subprocess.run",
            side_effect=FileNotFoundError("no such command"),
        ):
            ok, msg = trigger_kb_sync(["missing-cmd", "arg"])
        self.assertFalse(ok)
        self.assertEqual(msg, "command not found: missing-cmd")

    def test_timeout_returns_timed_out_message(self) -> None:
        with mock.patch(
            "frontier_radar.brief.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["cmd"], timeout=1.5),
        ):
            ok, msg = trigger_kb_sync(["cmd"], timeout_sec=1.5)
        self.assertFalse(ok)
        self.assertEqual(msg, "timed out after 2s")

    def test_os_error_returns_exc_type_message(self) -> None:
        with mock.patch(
            "frontier_radar.brief.subprocess.run",
            side_effect=PermissionError("denied"),
        ):
            ok, msg = trigger_kb_sync(["cmd"])
        self.assertFalse(ok)
        self.assertTrue(msg.startswith("PermissionError: "))


if __name__ == "__main__":
    unittest.main()
