"""Unit tests for deterministic ROI scoring and diversity ranking."""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from frontier_radar.config import RadarSettings, load_settings
from frontier_radar.models import RadarItem
from frontier_radar.scoring import _age_days, rank_items, score_item


def _make_settings(**overrides: object) -> RadarSettings:
    with tempfile.TemporaryDirectory() as tmp:
        base = load_settings(
            config_path=Path(tmp) / "missing.json",
            env={"HOME": tmp, "XDG_STATE_HOME": f"{tmp}/state"},
        )
    return dataclasses.replace(base, **overrides)  # type: ignore[arg-type]


def _make_item(**overrides: object) -> RadarItem:
    defaults: dict[str, object] = {
        "canonical_id": "gh:org/project:v1.0.0",
        "lane": "github_releases",
        "topic": "releases",
        "title": "org/project v1.0.0",
        "url": "https://github.com/org/project/releases/tag/v1.0.0",
        "published": "2026-11-28",
        "summary": "Stable release",
        "tags": [],
        "metrics": {},
        "vram_gb": None,
        "matched_tiers": [],
    }
    defaults.update(overrides)
    return RadarItem(**defaults)  # type: ignore[arg-type]


class ScoringTests(unittest.TestCase):
    def test_age_days_handles_empty_and_malformed_dates(self) -> None:
        now = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
        self.assertIsNone(_age_days("", now))
        self.assertIsNone(_age_days("not-a-date", now))
        age = _age_days("2026-11-27", now)
        self.assertIsNotNone(age)
        assert age is not None
        self.assertAlmostEqual(age, 2.5, places=2)

    def test_score_item_recency_tiers_traction_and_penalties(self) -> None:
        settings = _make_settings(high_roi_threshold=78.0, watchlist_keywords=["vllm", "nvfp4"])
        now = datetime(2026, 11, 29, 0, 0, tzinfo=UTC)

        # 10-day-old release with stars and prerelease penalty
        rel = _make_item(
            published="2026-11-19",
            metrics={"stars": 1500, "prerelease": True},
            matched_tiers=["tier_24gb"],
        )
        scored_rel = score_item(rel, settings, now_utc=now)
        self.assertIn("fresh:<=14d", scored_rel.score_reasons)
        self.assertIn("fits:tier_24gb", scored_rel.score_reasons)
        self.assertIn("prerelease", scored_rel.score_reasons)

        # Dual-only hardware fit with watchlist keyword -> medium tier
        dual = _make_item(
            lane="huggingface",
            topic="local_models",
            title="org/Model-70B-Q4_K_M",
            summary="Runs cleanly on vLLM",
            published="",
            vram_gb=38.0,
            matched_tiers=["tier_24gb:dual"],
            metrics={"likes": 50, "downloads": 5000},
        )
        scored_dual = score_item(dual, settings, now_utc=now)
        self.assertIn("fits:tier_24gb:dual", scored_dual.score_reasons)
        self.assertEqual(scored_dual.roi_tier, "medium")

        # Unknown VRAM + low traction HuggingFace item drops into watch tier
        cold_hf = _make_item(
            lane="huggingface",
            topic="local_models",
            title="user/obscure-repack",
            published="2026-10-01",
            vram_gb=None,
            matched_tiers=[],
            metrics={"likes": 1, "downloads": 12},
        )
        scored_cold = score_item(cold_hf, settings, now_utc=now)
        self.assertIn("low_traction", scored_cold.score_reasons)
        self.assertEqual(scored_cold.roi_tier, "watch")

    def test_rank_items_backfills_from_overflow_and_respects_max_items(self) -> None:
        settings = _make_settings()
        now = datetime(2026, 11, 29, 0, 0, tzinfo=UTC)
        # 12 release items exceed the per-topic cap (8), exercising overflow backfill and break.
        items = [
            _make_item(
                canonical_id=f"gh:org/tool:v1.{i}.0",
                title=f"org/tool v1.{i}.0",
                url=f"https://github.com/org/tool/releases/tag/v1.{i}.0",
                published="2026-11-28",
                metrics={"stars": 100 + i},
            )
            for i in range(12)
        ]
        ranked = rank_items(items, settings, now_utc=now, max_items=10)
        self.assertEqual(len(ranked), 10)
        self.assertGreaterEqual(ranked[0].score, ranked[-1].score)


if __name__ == "__main__":
    unittest.main()
