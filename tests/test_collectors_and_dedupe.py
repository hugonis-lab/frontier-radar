"""Tests for collectors, cross-lane merging, SQLite state deduplication, and read-only KB deduplication."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from frontier_radar.collectors import (
    collect_arxiv,
    collect_github_releases,
    collect_huggingface,
    collect_npm_releases,
    collect_searxng,
)
from frontier_radar.config import load_settings
from frontier_radar.dedupe import RadarStateStore, VegaKBDeduplicator, merge_duplicate_items
from frontier_radar.models import QuerySpec, RadarItem, ScoredItem
from frontier_radar.scoring import rank_items


class CollectorParsingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.settings = load_settings(
            config_path=root / "missing.json",
            env={"HOME": str(root), "XDG_STATE_HOME": str(root / "state")},
        )
        self.now = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_searxng_filters_malformed_redirect_urls(self) -> None:
        payload = {
            "results": [
                {"title": "Broken", "url": "http:///go/v1/abc", "content": "bad"},
                {
                    "title": "vLLM v0.34.0 Released",
                    "url": "https://github.com/vllm-project/vllm/releases/tag/v0.34.0?utm_source=search",
                    "content": "Faster FP4 kernels",
                    "publishedDate": "2026-11-23T10:00:00Z",
                    "engines": ["github"],
                },
            ]
        }
        spec = QuerySpec(lane="searxng", query="vllm release", topic="web_signals", limit=5)
        with mock.patch(
            "frontier_radar.collectors.loopback_http_get",
            return_value=(200, "OK", json.dumps(payload).encode("utf-8")),
        ):
            items = collect_searxng(spec, self.settings, self.now)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].url, "https://github.com/vllm-project/vllm/releases/tag/v0.34.0")
        self.assertEqual(items[0].published, "2026-11-23")

    def test_arxiv_filters_old_entries_and_normalizes_id(self) -> None:
        atom = """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
          <entry>
            <id>http://arxiv.org/abs/2611.12345v2</id>
            <title>Fast NVFP4 KV-Cache Compression</title>
            <summary>Achieves 2.1x decode speedup on 24GB GPUs.</summary>
            <published>2026-11-22T08:00:00Z</published>
            <author><name>Jane Researcher</name></author>
            <arxiv:primary_category term="cs.LG"/>
          </entry>
          <entry>
            <id>http://arxiv.org/abs/2203.00001v1</id>
            <title>Ancient Paper</title>
            <summary>Too old.</summary>
            <published>2022-03-01T00:00:00Z</published>
            <arxiv:primary_category term="cs.CL"/>
          </entry>
        </feed>
        """.encode("utf-8")
        spec = QuerySpec(lane="arxiv", query="NVFP4", topic="papers_quant", limit=5)
        with mock.patch(
            "frontier_radar.collectors.public_http_get",
            return_value=(200, "OK", {}, atom, "https://export.arxiv.org/api/query"),
        ):
            items = collect_arxiv(spec, self.settings, self.now)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].canonical_id, "arxiv:2611.12345")
        self.assertEqual(items[0].url, "https://arxiv.org/abs/2611.12345v2")

    def test_huggingface_filters_oversized_and_classifies_vram_tiers(self) -> None:
        rows = [
            {
                "id": "org/Fast-14B-AWQ",
                "lastModified": "2026-11-23T12:00:00.000Z",
                "likes": 120,
                "downloads": 5000,
                "tags": ["awq", "text-generation"],
                "pipeline_tag": "text-generation",
            },
            {
                "id": "org/Giant-405B-BF16",
                "lastModified": "2026-11-23T12:00:00.000Z",
                "likes": 900,
                "downloads": 10000,
                "tags": ["bf16"],
                "pipeline_tag": "text-generation",
            },
        ]
        spec = QuerySpec(lane="huggingface", query="AWQ", topic="local_models", limit=5)
        with mock.patch(
            "frontier_radar.collectors.public_http_get",
            return_value=(200, "OK", {}, json.dumps(rows).encode("utf-8"), "https://huggingface.co/api/models"),
        ):
            items = collect_huggingface(spec, self.settings, self.now)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].canonical_id, "hf:org/fast-14b-awq")
        self.assertIn("tier_16gb", items[0].matched_tiers)
        self.assertIn("tier_24gb", items[0].matched_tiers)

    def test_github_and_npm_releases_collect_cleanly(self) -> None:
        gh_rows = [
            {
                "tag_name": "v0.35.0",
                "name": "vLLM 0.35.0",
                "published_at": "2026-11-23T18:00:00Z",
                "html_url": "https://github.com/vllm-project/vllm/releases/tag/v0.35.0",
                "body": "Adds NVFP4 MoE fused kernel.",
                "draft": False,
                "prerelease": False,
            }
        ]
        gh_spec = QuerySpec(lane="github_releases", query="vllm-project/vllm", topic="releases", limit=2)
        with mock.patch(
            "frontier_radar.collectors.public_http_get",
            return_value=(200, "OK", {}, json.dumps(gh_rows).encode("utf-8"), "https://api.github.com/repos/vllm-project/vllm/releases"),
        ):
            gh_items = collect_github_releases(gh_spec, self.settings, self.now)
        self.assertEqual(len(gh_items), 1)
        self.assertEqual(gh_items[0].canonical_id, "ghrel:vllm-project/vllm@v0.35.0")

        npm_data = {
            "description": "Coding agent CLI",
            "dist-tags": {"latest": "1.7.0"},
            "time": {"1.7.0": "2026-11-24T01:00:00.000Z"},
        }
        npm_spec = QuerySpec(lane="npm_releases", query="@example/coding-agent", topic="releases", limit=1)
        with mock.patch(
            "frontier_radar.collectors.public_http_get",
            return_value=(200, "OK", {}, json.dumps(npm_data).encode("utf-8"), "https://registry.npmjs.org/%40example%2Fcoding-agent"),
        ):
            npm_items = collect_npm_releases(npm_spec, self.settings, self.now)
        self.assertEqual(len(npm_items), 1)
        self.assertEqual(npm_items[0].canonical_id, "npm:@example/coding-agent@1.7.0")


class DedupeAndScoringTests(unittest.TestCase):
    def test_merge_prefers_direct_lane_over_searxng(self) -> None:
        web_item = RadarItem(
            canonical_id="url:https://arxiv.org/abs/2611.99999",
            lane="searxng",
            topic="web_signals",
            title="Web Snippet",
            url="https://arxiv.org/abs/2611.99999",
            summary="short",
            tags=["web"],
        )
        direct_item = RadarItem(
            canonical_id="arxiv:2611.99999",
            lane="arxiv",
            topic="papers_quant",
            title="Direct arXiv Paper",
            url="https://arxiv.org/abs/2611.99999",
            summary="Detailed abstract text.",
            tags=["arxiv"],
        )
        merged = merge_duplicate_items([web_item, direct_item])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].lane, "arxiv")
        self.assertIn("web", merged[0].tags)

    def test_state_store_and_kb_deduplication_precision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create synthetic vega-kb database matching exact vega-kb FTS5 schema
            kb_path = root / "kb.db"
            con = sqlite3.connect(str(kb_path))
            con.executescript(
                """
                CREATE TABLE docs (id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, rel TEXT, title TEXT, summary TEXT);
                CREATE VIRTUAL TABLE docs_fts USING fts5(title, summary, content, tags);
                INSERT INTO docs (id, path, rel, title, summary) VALUES (1, '/docs/a.md', 'research/a.md', 'Existing Notes', 'Notes');
                INSERT INTO docs_fts (rowid, title, summary, content, tags) VALUES (
                    1, 'Existing Notes', 'Notes',
                    'Covered vllm-project/vllm v0.34.0 and arxiv 2611.05611 and org/old-model-awq.',
                    'research'
                );
                """
            )
            con.commit()
            con.close()

            kb = VegaKBDeduplicator(kb_path)
            self.assertEqual(kb.doc_count, 1)

            old_rel = RadarItem("ghrel:vllm-project/vllm@v0.34.0", "github_releases", "releases", "vllm v0.34.0", "https://github.com/vllm-project/vllm/releases/tag/v0.34.0")
            new_rel = RadarItem("ghrel:vllm-project/vllm@v0.35.0", "github_releases", "releases", "vllm v0.35.0", "https://github.com/vllm-project/vllm/releases/tag/v0.35.0")
            old_paper = RadarItem("arxiv:2611.05611", "arxiv", "papers_quant", "Old Paper", "https://arxiv.org/abs/2611.05611")
            old_hf = RadarItem("hf:org/old-model-awq", "huggingface", "local_models", "org/old-model-awq", "https://huggingface.co/org/old-model-awq")

            self.assertEqual(kb.find_match(old_rel), "research/a.md")
            self.assertEqual(kb.find_match(new_rel), "")  # Newer tag must NOT be suppressed!
            self.assertEqual(kb.find_match(old_paper), "research/a.md")
            self.assertEqual(kb.find_match(old_hf), "research/a.md")

            # Verify SQLite state store reporting & cooldown tracking
            now = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)
            with RadarStateStore(root / "state.db") as st:
                self.assertEqual(st.is_previously_reported(new_rel), "")
                self.assertTrue(st.can_surface(new_rel.canonical_id, 14, now_utc=now))
                st.record_reported([ScoredItem(item=new_rel, score=88.0, roi_tier="high")], "2026-11-24-frontier-radar.md", now_utc=now)
                self.assertEqual(st.is_previously_reported(new_rel), "2026-11-24-frontier-radar.md")
                st.mark_surfaced([new_rel.canonical_id], now_utc=now)
                self.assertFalse(st.can_surface(new_rel.canonical_id, 14, now_utc=now))
                later = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
                self.assertTrue(st.can_surface(new_rel.canonical_id, 14, now_utc=later))

    def test_scoring_prioritizes_fresh_releases_and_16gb_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = load_settings(config_path=root / "none.json", env={"HOME": str(root)})
            now = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)
            items = [
                RadarItem(
                    canonical_id="ghrel:vllm-project/vllm@v0.35.0",
                    lane="github_releases",
                    topic="releases",
                    title="vllm-project/vllm v0.35.0",
                    url="https://github.com/vllm-project/vllm/releases/tag/v0.35.0",
                    published="2026-11-24",
                    summary="NVFP4 and speculative decoding speedup in vLLM.",
                ),
                RadarItem(
                    canonical_id="url:https://example.com/old-post",
                    lane="searxng",
                    topic="web_signals",
                    title="Generic Blog Post",
                    url="https://example.com/old-post",
                    published="2026-10-01",
                    summary="Some generic news.",
                ),
            ]
            ranked = rank_items(items, settings, now_utc=now)
            self.assertEqual(ranked[0].item.canonical_id, "ghrel:vllm-project/vllm@v0.35.0")
            self.assertEqual(ranked[0].roi_tier, "high")
            self.assertGreater(ranked[0].score, ranked[1].score)


if __name__ == "__main__":
    unittest.main()
