"""Unit tests for frontier_radar.scout (emoji stripping, endpoint resolution, JSON extraction, synthesis)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from typing import Any
from unittest import mock

from frontier_radar.config import RadarSettings
from frontier_radar.models import HardwareTier, RadarItem, ScoredItem
from frontier_radar.scout import (
    LLMEndpoint,
    _build_scout_messages,
    _call_chat_completion,
    _extract_json_object,
    _load_profiles_catalog,
    _lookup_profile,
    deterministic_synthesis,
    resolve_llm_endpoints,
    strip_emojis,
    synthesize_brief,
)

ROCKET = chr(0x1F680)
ZAP = chr(0x26A1)
CHECK = chr(0x2705)
VS16 = chr(0xFE0F)


def _tier(tid: str, max_gb: float, dual_gb: float | None = None) -> HardwareTier:
    return HardwareTier(id=tid, label=f"Tier {tid}", max_vram_gb=max_gb, dual_max_vram_gb=dual_gb)


def _scored(
    canonical_id: str,
    *,
    lane: str = "github_releases",
    topic: str = "releases",
    title: str = "Sample Signal",
    url: str = "https://example.test/signal",
    published: str = "2026-11-28",
    summary: str = "Concrete release summary.",
    source_meta: str = "github-release:org/repo",
    vram_gb: float | None = None,
    matched_tiers: list[str] | None = None,
    score: float = 82.0,
    roi_tier: str = "high",
) -> ScoredItem:
    return ScoredItem(
        item=RadarItem(
            canonical_id=canonical_id,
            lane=lane,
            topic=topic,
            title=title,
            url=url,
            published=published,
            summary=summary,
            source_meta=source_meta,
            vram_gb=vram_gb,
            matched_tiers=list(matched_tiers or []),
        ),
        score=score,
        roi_tier=roi_tier,
    )


class ScoutTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _settings(self, **overrides: Any) -> RadarSettings:
        kwargs: dict[str, Any] = {
            "search_url": None,
            "llm_url": "",
            "llm_model": "",
            "llm_api_key": "",
            "llm_profile": "",
            "llm_fallback_profile": "",
            "llm_effort": "low",
            "llm_timeout": 45.0,
            "llm_max_tokens": 4096,
            "profiles_file": self.root / "profiles.json",
            "brief_dir": self.root / "briefs",
            "state_dir": self.root / "state",
            "state_db_path": self.root / "state" / "state.db",
            "kb_db_path": None,
            "kb_sync_cmd": [],
            "panel_path": None,
            "surface_cmd": [],
            "high_roi_threshold": 78.0,
            "surface_cooldown_days": 14,
            "max_surface_items": 3,
            "days_back": 14,
            "http_timeout": 15.0,
            "max_workers": 4,
            "hardware_tiers": [
                _tier("tier_24gb", 24.0, 48.0),
                _tier("tier_16gb", 16.0, None),
            ],
        }
        kwargs.update(overrides)
        return RadarSettings(**kwargs)

    def _write_profiles(self, payload: Any) -> Path:
        path = self.root / "profiles.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path


class StripEmojisTests(unittest.TestCase):
    def test_strips_pictographs_symbols_dingbats_and_variation_selector(self) -> None:
        raw = f"{ROCKET} Release {ZAP}{VS16} ready {CHECK}"
        self.assertEqual(strip_emojis(raw), "Release ready")

    def test_collapses_horizontal_whitespace_while_preserving_newlines(self) -> None:
        raw = f"  Alpha   \t\t  {ROCKET}  Beta\n\nGamma   Delta  "
        self.assertEqual(strip_emojis(raw), "Alpha Beta\n\nGamma Delta")

    def test_handles_empty_whitespace_and_emoji_only_inputs(self) -> None:
        self.assertEqual(strip_emojis(""), "")
        self.assertEqual(strip_emojis("   \t  "), "")
        self.assertEqual(strip_emojis(f"{ROCKET}{VS16}{CHECK}"), "")
        self.assertEqual(strip_emojis(None), "")  # type: ignore[arg-type]


class ProfilesCatalogAndLookupTests(ScoutTestBase):
    def test_load_profiles_catalog_handles_missing_invalid_and_non_dict(self) -> None:
        self.assertEqual(_load_profiles_catalog(self.root / "missing.json"), {})

        bad_json = self.root / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        self.assertEqual(_load_profiles_catalog(bad_json), {})

        list_json = self.root / "list.json"
        list_json.write_text('["a", "b"]', encoding="utf-8")
        self.assertEqual(_load_profiles_catalog(list_json), {})

        good_json = self._write_profiles({"profiles": {"fast": {"model": "m1"}}})
        self.assertEqual(_load_profiles_catalog(good_json), {"profiles": {"fast": {"model": "m1"}}})

    def test_lookup_profile_matches_canonical_and_alias_case_insensitively(self) -> None:
        catalog: dict[str, Any] = {
            "profiles": {
                "broken": "not-a-dict",
                "PrimarySlot": {
                    "aliases": ["Fast-Local", "tactical"],
                    "base_url": "http://127.0.0.1:8010/v1",
                    "model": "scout-mini",
                },
            }
        }
        self.assertIsNone(_lookup_profile({}, "primaryslot"))
        self.assertIsNone(_lookup_profile({"profiles": []}, "primaryslot"))
        self.assertIsNone(_lookup_profile(catalog, ""))
        self.assertIsNone(_lookup_profile(catalog, "unknown"))

        found_canon = _lookup_profile(catalog, "  primaryslot ")
        self.assertIsNotNone(found_canon)
        assert found_canon is not None
        self.assertEqual(found_canon[0], "PrimarySlot")

        found_alias = _lookup_profile(catalog, "  FAST-LOCAL ")
        self.assertIsNotNone(found_alias)
        assert found_alias is not None
        self.assertEqual(found_alias[0], "PrimarySlot")


class ResolveLlmEndpointsTests(ScoutTestBase):
    def test_env_endpoint_takes_priority_and_partial_env_is_ignored(self) -> None:
        profiles = self._write_profiles(
            {
                "profiles": {
                    "primary": {
                        "base_url": "http://127.0.0.1:8011/v1/",
                        "model": "profile-model",
                        "kind": "chat",
                    }
                }
            }
        )
        settings = self._settings(
            llm_url="http://127.0.0.1:8010/v1/",
            llm_model="env-model",
            llm_api_key="env-secret",
            llm_effort="medium",
            llm_max_tokens=2048,
            llm_profile="primary",
            profiles_file=profiles,
        )
        eps = resolve_llm_endpoints(settings)
        self.assertEqual(len(eps), 2)
        self.assertEqual(
            eps[0],
            LLMEndpoint(
                profile_name="env",
                base_url="http://127.0.0.1:8010/v1",
                model="env-model",
                api_key="env-secret",
                effort="medium",
                temperature=0.2,
                top_p=0.95,
                max_tokens=2048,
            ),
        )
        self.assertEqual(eps[1].profile_name, "primary")
        self.assertEqual(eps[1].base_url, "http://127.0.0.1:8011/v1")

        # Partial env (url without model, or model without url) should not add an env endpoint.
        partial_url = self._settings(llm_url="http://127.0.0.1:8010/v1", llm_model="", profiles_file=profiles)
        partial_model = self._settings(llm_url="", llm_model="only-model", profiles_file=profiles)
        self.assertEqual(resolve_llm_endpoints(partial_url), [])
        self.assertEqual(resolve_llm_endpoints(partial_model), [])

    def test_effort_clamping_temp_zero_max_tokens_and_api_key_precedence(self) -> None:
        profiles = self._write_profiles(
            {
                "profiles": {
                    "clamped": {
                        "aliases": ["c1"],
                        "base_url": "http://127.0.0.1:8010/v1",
                        "model": "model-a",
                        "supported_efforts": ["low", "medium"],
                        "temperature": 0.0,
                        "top_p": 0.85,
                        "max_tokens": 1024,
                        "api_key": "profile-key",
                    },
                    "kept": {
                        "base_url": "http://127.0.0.1:8011/v1",
                        "model": "model-b",
                        "supported_efforts": ["low", "high"],
                        "max_tokens": 16384,
                    },
                }
            }
        )
        settings = self._settings(
            llm_profile="c1",
            llm_fallback_profile="kept",
            llm_effort="HIGH",
            llm_api_key="fallback-env-key",
            llm_max_tokens=4096,
            profiles_file=profiles,
        )
        eps = resolve_llm_endpoints(settings)
        self.assertEqual(len(eps), 2)

        # Clamped to supported_efforts[0], explicit 0.0 temperature preserved, max_tokens capped, profile api_key wins.
        self.assertEqual(eps[0].profile_name, "clamped")
        self.assertEqual(eps[0].effort, "low")
        self.assertEqual(eps[0].temperature, 0.0)
        self.assertEqual(eps[0].top_p, 0.85)
        self.assertEqual(eps[0].max_tokens, 1024)
        self.assertEqual(eps[0].api_key, "profile-key")

        # Case-insensitive match retains settings effort; defaults temp=0.3/top_p=0.95; inherits settings api_key.
        self.assertEqual(eps[1].profile_name, "kept")
        self.assertEqual(eps[1].effort, "HIGH")
        self.assertEqual(eps[1].temperature, 0.3)
        self.assertEqual(eps[1].top_p, 0.95)
        self.assertEqual(eps[1].max_tokens, 4096)
        self.assertEqual(eps[1].api_key, "fallback-env-key")

    def test_rejects_non_chat_and_incomplete_profiles(self) -> None:
        profiles = self._write_profiles(
            {
                "profiles": {
                    "embedder": {
                        "base_url": "http://127.0.0.1:11434/v1",
                        "model": "embed-small",
                        "kind": "embedding",
                    },
                    "no_url": {
                        "base_url": "   ",
                        "model": "missing-url-model",
                        "kind": "chat",
                    },
                    "no_model": {
                        "base_url": "http://127.0.0.1:8012/v1",
                        "model": "",
                        "kind": "chat",
                    },
                    "implicit_chat": {
                        "base_url": "http://127.0.0.1:8013/v1",
                        "model": "default-chat-kind",
                    },
                }
            }
        )
        for bad_name in ("embedder", "no_url", "no_model", "nonexistent"):
            eps = resolve_llm_endpoints(self._settings(llm_profile=bad_name, profiles_file=profiles))
            self.assertEqual(eps, [], msg=f"Expected {bad_name} to be rejected")

        good = resolve_llm_endpoints(
            self._settings(llm_profile="embedder", llm_fallback_profile="implicit_chat", profiles_file=profiles)
        )
        self.assertEqual([(e.profile_name, e.model) for e in good], [("implicit_chat", "default-chat-kind")])

    def test_dedupes_identical_base_url_and_model_but_keeps_distinct_models(self) -> None:
        profiles = self._write_profiles(
            {
                "profiles": {
                    "dup_env": {
                        "base_url": "http://127.0.0.1:8010/v1",
                        "model": "shared-model",
                        "kind": "chat",
                    },
                    "same_host_other_model": {
                        "base_url": "http://127.0.0.1:8010/v1/",
                        "model": "other-model",
                        "kind": "chat",
                    },
                }
            }
        )
        settings = self._settings(
            llm_url="http://127.0.0.1:8010/v1/",
            llm_model="shared-model",
            llm_profile="dup_env",
            llm_fallback_profile="same_host_other_model",
            profiles_file=profiles,
        )
        eps = resolve_llm_endpoints(settings)
        self.assertEqual(
            [(e.profile_name, e.base_url, e.model) for e in eps],
            [
                ("env", "http://127.0.0.1:8010/v1", "shared-model"),
                ("same_host_other_model", "http://127.0.0.1:8010/v1", "other-model"),
            ],
        )

    def test_profile_level_fallback_chain_ordering_dedupe_and_invalid_targets(self) -> None:
        profiles = self._write_profiles(
            {
                "profiles": {
                    "primary": {
                        "base_url": "http://127.0.0.1:8010/v1",
                        "model": "m-primary",
                        "kind": "chat",
                        "fallback": "chain-alias",
                    },
                    "chained": {
                        "aliases": ["chain-alias"],
                        "base_url": "http://127.0.0.1:8011/v1/",
                        "model": "m-chained",
                        "max_tokens": 2048,
                        "api_key": "chain-key",
                    },
                    "secondary": {
                        "base_url": "http://127.0.0.1:8012/v1",
                        "model": "m-secondary",
                        "fallback": "broken_fb",
                    },
                    "broken_fb": {
                        "base_url": "http://127.0.0.1:8013/v1",
                        "model": "",
                    },
                }
            }
        )
        settings = self._settings(
            llm_profile="primary",
            llm_fallback_profile="secondary",
            llm_max_tokens=4096,
            profiles_file=profiles,
        )
        eps = resolve_llm_endpoints(settings)
        self.assertEqual(
            [(e.profile_name, e.model, e.max_tokens, e.api_key) for e in eps],
            [
                ("primary", "m-primary", 4096, ""),
                ("chained", "m-chained", 2048, "chain-key"),
                ("secondary", "m-secondary", 4096, ""),
            ],
        )

        # If llm_fallback_profile points to the same profile already added via chain, it is deduped.
        deduped = resolve_llm_endpoints(
            self._settings(llm_profile="primary", llm_fallback_profile="chained", profiles_file=profiles)
        )
        self.assertEqual([e.profile_name for e in deduped], ["primary", "chained"])

    def test_returns_empty_when_no_env_or_profiles_configured(self) -> None:
        self.assertEqual(resolve_llm_endpoints(self._settings()), [])


class ExtractJsonObjectTests(unittest.TestCase):
    def test_parses_plain_json_object(self) -> None:
        self.assertEqual(
            _extract_json_object('{"executive_summary": "ok", "items": []}'),
            {"executive_summary": "ok", "items": []},
        )

    def test_strips_multiline_and_case_insensitive_think_blocks(self) -> None:
        raw = '<THINK>\nstep 1: analyze\n{"ignored": true}\n</THINK>\n{"executive_summary": "clean"}'
        self.assertEqual(_extract_json_object(raw), {"executive_summary": "clean"})

    def test_extracts_json_and_unlabeled_code_fences(self) -> None:
        raw_json = '<think>reasoning</think>\nIntro\n```JSON\n{"a": 1}\n```\nTrailing'
        self.assertEqual(_extract_json_object(raw_json), {"a": 1})

        raw_plain = '```\n{"b": 2}\n```'
        self.assertEqual(_extract_json_object(raw_plain), {"b": 2})

    def test_loose_object_fallback_extracts_embedded_dict(self) -> None:
        raw = 'Here is the synthesized output:\n{"executive_summary": "found", "nested": {"k": 1}}\nEnd of report.'
        self.assertEqual(
            _extract_json_object(raw),
            {"executive_summary": "found", "nested": {"k": 1}},
        )

    def test_returns_none_for_empty_non_dict_and_malformed_inputs(self) -> None:
        cases = [
            "",
            "   \n\t ",
            "<think>only thoughts here</think>",
            "[1, 2, 3]",
            "```json\n[1, 2, 3]\n```",
            "no braces anywhere",
            "prefix {not: valid json} suffix",
            "closing before opening } {",
        ]
        for raw in cases:
            self.assertIsNone(_extract_json_object(raw), msg=f"Expected None for {raw!r}")


class BuildScoutMessagesTests(ScoutTestBase):
    def test_builds_system_and_user_messages_with_tier_formatting_and_caps(self) -> None:
        settings = self._settings()
        items = [
            _scored(
                f"ghrel:org/repo@v{i}",
                title=f"T{i}-" + ("x" * 200),
                summary=f"S{i}-" + ("y" * 300),
                vram_gb=8.5,
                matched_tiers=["tier_16gb"],
                score=90.0 - i,
            )
            for i in range(1, 25)
        ]
        msgs = _build_scout_messages(items, settings)
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])
        self.assertIn("strict JSON", msgs[0]["content"])

        payload = json.loads(msgs[1]["content"])
        self.assertEqual(
            payload["hardware_tiers"],
            [
                "tier_24gb: Tier tier_24gb (single<=24GB, dual<=48GB)",
                "tier_16gb: Tier tier_16gb (single<=16GB)",
            ],
        )
        self.assertEqual(len(payload["items"]), 20)
        self.assertEqual(payload["items"][0]["id"], 1)
        self.assertEqual(payload["items"][-1]["id"], 20)
        self.assertEqual(len(payload["items"][0]["title"]), 140)
        self.assertEqual(len(payload["items"][0]["summary"]), 240)
        self.assertEqual(payload["items"][0]["ref"], "ghrel:org/repo@v1")


class CallChatCompletionTests(unittest.TestCase):
    def _mock_response(self, body: dict[str, Any]) -> mock.MagicMock:
        raw = json.dumps(body).encode("utf-8")
        cm = mock.MagicMock()
        cm.__enter__.return_value = io.BytesIO(raw)
        cm.__exit__.return_value = False
        return cm

    def test_sends_request_clamps_temperature_and_returns_content(self) -> None:
        ep = LLMEndpoint(
            profile_name="local",
            base_url="http://127.0.0.1:8010/v1/",
            model="scout-mini",
            api_key="tok-123",
            effort="medium",
            temperature=0.9,
            top_p=0.9,
            max_tokens=2048,
        )
        captured: dict[str, Any] = {}

        def fake_urlopen(req: Any, timeout: float) -> Any:
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return self._mock_response({"choices": [{"message": {"content": "  {\"ok\": true}  "}}]})

        with mock.patch("frontier_radar.scout.urllib.request.urlopen", side_effect=fake_urlopen):
            content, elapsed_ms = _call_chat_completion(ep, [{"role": "user", "content": "hi"}], 30.0)

        self.assertEqual(content, '{"ok": true}')
        self.assertGreaterEqual(elapsed_ms, 0.0)
        self.assertEqual(captured["url"], "http://127.0.0.1:8010/v1/chat/completions")
        self.assertEqual(captured["method"], "POST")
        self.assertEqual(captured["timeout"], 30.0)
        self.assertEqual(captured["headers"]["Authorization"], "Bearer tok-123")
        self.assertEqual(captured["body"]["model"], "scout-mini")
        self.assertEqual(captured["body"]["temperature"], 0.4)
        self.assertEqual(captured["body"]["reasoning_effort"], "medium")
        self.assertEqual(captured["body"]["max_tokens"], 2048)

    def test_omits_auth_and_effort_when_empty_and_floors_negative_temperature(self) -> None:
        ep = LLMEndpoint(
            profile_name="local",
            base_url="http://127.0.0.1:8010/v1",
            model="scout-mini",
            api_key="",
            effort="",
            temperature=-0.5,
        )
        captured: dict[str, Any] = {}

        def fake_urlopen(req: Any, timeout: float) -> Any:
            captured["headers"] = {k.lower(): v for k, v in req.header_items()}
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return self._mock_response({"choices": [{"message": {"content": "ok"}}]})

        with mock.patch("frontier_radar.scout.urllib.request.urlopen", side_effect=fake_urlopen):
            content, _ = _call_chat_completion(ep, [{"role": "user", "content": "hi"}], 10.0)

        self.assertEqual(content, "ok")
        self.assertNotIn("authorization", captured["headers"])
        self.assertNotIn("reasoning_effort", captured["body"])
        self.assertEqual(captured["body"]["temperature"], 0.0)

    def test_raises_value_error_on_empty_choices_or_blank_content(self) -> None:
        ep = LLMEndpoint(profile_name="local", base_url="http://127.0.0.1:8010/v1", model="scout-mini")
        bad_payloads: list[dict[str, Any]] = [
            {},
            {"choices": []},
            {"choices": "not-a-list"},
            {"choices": [{"message": {"content": "   "}}]},
            {"choices": [{"message": None}]},
        ]
        for payload in bad_payloads:
            with mock.patch(
                "frontier_radar.scout.urllib.request.urlopen",
                return_value=self._mock_response(payload),
            ):
                with self.assertRaises(ValueError):
                    _call_chat_completion(ep, [{"role": "user", "content": "hi"}], 10.0)


class DeterministicSynthesisTests(ScoutTestBase):
    def test_empty_input_returns_quiet_summary_and_preserves_error(self) -> None:
        syn = deterministic_synthesis([], self._settings(), error="upstream timeout")
        self.assertEqual(syn.mode, "deterministic")
        self.assertEqual(syn.model, "deterministic")
        self.assertEqual(syn.profile, "none")
        self.assertIn("No novel items", syn.executive_summary)
        self.assertEqual(syn.item_notes, {})
        self.assertEqual(syn.upgrade_candidates, [])
        self.assertEqual(syn.error, "upstream timeout")

    def test_topic_branches_exact_wording_and_optional_field_fallbacks(self) -> None:
        items = [
            _scored(
                "ghrel:org/runtime@v1",
                topic="releases",
                title=f"Runtime v1 {ROCKET}",
                published="2026-11-28",
                score=85.0,
                roi_tier="high",
            ),
            _scored(
                "ghrel:org/tool@v2",
                topic="releases",
                title="Tool v2",
                published="",
                score=65.0,
                roi_tier="medium",
            ),
            _scored(
                "hf:org/model-nvfp4",
                lane="huggingface",
                topic="local_models",
                title="org/Model-NVFP4",
                vram_gb=8.25,
                matched_tiers=["tier_16gb", "tier_24gb"],
                source_meta="hf:text-gen | 5000 dl",
                score=83.0,
                roi_tier="high",
            ),
            _scored(
                "hf:org/model-unknown",
                lane="huggingface",
                topic="local_models",
                title="org/Model-Unknown",
                vram_gb=None,
                matched_tiers=[],
                source_meta=f"hf:text-gen {ZAP}",
                score=60.0,
                roi_tier="watch",
            ),
            _scored(
                "arxiv:2611.00001",
                lane="arxiv",
                topic="papers_quant",
                title="FP4 Kernels",
                published="2026-11-27",
                score=72.0,
                roi_tier="medium",
            ),
            _scored(
                "arxiv:2611.00002",
                lane="arxiv",
                topic="papers_agents",
                title="Agent Benchmarks",
                published="",
                score=55.0,
                roi_tier="watch",
            ),
            _scored(
                "web:signal-1",
                lane="searxng",
                topic="web_signals",
                title="Inference Blog",
                source_meta="searxng:it | " + ("x" * 200),
                score=50.0,
                roi_tier="watch",
            ),
        ]
        syn = deterministic_synthesis(items, self._settings())

        self.assertIn(
            "Collected 7 novel signal(s): 2 release(s), "
            "2 local-hardware model/quant candidate(s), and 2 recent paper(s).",
            syn.executive_summary,
        )
        self.assertNotIn(ROCKET, syn.executive_summary)

        # Releases branch (dated vs fallback 'recent')
        self.assertEqual(
            syn.item_notes["ghrel:org/runtime@v1"]["why_it_matters"],
            "New upstream release (2026-11-28) matching tracked inference/agent stack.",
        )
        self.assertIn("(recent)", syn.item_notes["ghrel:org/tool@v2"]["why_it_matters"])

        # Local models branch (measured VRAM + tiers vs unmeasured + unclassified)
        self.assertEqual(
            syn.item_notes["hf:org/model-nvfp4"]["why_it_matters"],
            "Local weight footprint ~8.2GB (tier_16gb, tier_24gb); hf:text-gen | 5000 dl.",
        )
        self.assertEqual(
            syn.item_notes["hf:org/model-unknown"]["why_it_matters"],
            "Local weight footprint unmeasured VRAM (unclassified tier); hf:text-gen .",
        )
        self.assertNotIn(ZAP, syn.item_notes["hf:org/model-unknown"]["why_it_matters"])

        # Papers prefix branch (papers_quant + papers_agents)
        self.assertIn("Recent paper (2026-11-27)", syn.item_notes["arxiv:2611.00001"]["why_it_matters"])
        self.assertIn("Recent paper (recent)", syn.item_notes["arxiv:2611.00002"]["why_it_matters"])

        # Generic else branch + truncation
        web_note = syn.item_notes["web:signal-1"]
        self.assertTrue(web_note["why_it_matters"].startswith("Fresh web signal (searxng:it"))
        self.assertLessEqual(len(web_note["why_it_matters"]), 180)
        self.assertLessEqual(len(web_note["recommended_action"]), 140)

    def test_high_roi_filtering_caps_summary_and_upgrades_and_falls_back_target_tier(self) -> None:
        settings = self._settings(high_roi_threshold=80.0, max_surface_items=2)
        items = [
            _scored(
                "id:1",
                title=f"TopOne {ROCKET}",
                topic="local_models",
                matched_tiers=["tier_16gb"],
                score=95.0,
                roi_tier="high",
            ),
            _scored("id:2", title="TopTwo", topic="releases", matched_tiers=[], score=90.0, roi_tier="high"),
            _scored("id:3", title="TopThree", topic="releases", score=86.0, roi_tier="high"),
            _scored("id:4", title="TopFour", topic="releases", score=82.0, roi_tier="high"),
            _scored("id:5", title="WatchOne", topic="web_signals", score=50.0, roi_tier="watch"),
        ]
        syn = deterministic_synthesis(items, settings)

        # Summary includes threshold and first 3 high-ROI titles (emoji stripped), excluding the 4th.
        self.assertIn(
            "4 high-ROI candidate(s) crossed threshold (80): TopOne ; TopTwo; TopThree.",
            syn.executive_summary,
        )
        self.assertNotIn(ROCKET, syn.executive_summary)
        self.assertNotIn("TopFour", syn.executive_summary)

        # Upgrade candidates capped at max_surface_items=2, emojis stripped, target_tier falls back to topic.
        self.assertEqual(len(syn.upgrade_candidates), 2)
        self.assertEqual(syn.upgrade_candidates[0]["canonical_id"], "id:1")
        self.assertEqual(syn.upgrade_candidates[0]["title"], "TopOne")
        self.assertEqual(syn.upgrade_candidates[0]["target_tier"], "tier_16gb")
        self.assertEqual(syn.upgrade_candidates[1]["canonical_id"], "id:2")
        self.assertEqual(syn.upgrade_candidates[1]["target_tier"], "releases")

    def test_no_high_roi_candidates_sets_watch_message_and_empty_upgrades(self) -> None:
        items = [
            _scored("id:m", topic="releases", score=70.0, roi_tier="medium"),
            _scored("id:w", topic="web_signals", score=45.0, roi_tier="watch"),
        ]
        syn = deterministic_synthesis(items, self._settings())
        self.assertIn("No candidates crossed the high-ROI upgrade alert threshold", syn.executive_summary)
        self.assertEqual(syn.upgrade_candidates, [])


class SynthesizeBriefTests(ScoutTestBase):
    def test_empty_items_or_use_llm_false_skips_completion_fn(self) -> None:
        settings = self._settings(llm_url="http://127.0.0.1:8010/v1", llm_model="scout-mini")
        called = False

        def fail_if_called(*_args: Any, **_kwargs: Any) -> tuple[str, float]:
            nonlocal called
            called = True
            raise AssertionError("completion_fn should not be invoked")

        syn_empty = synthesize_brief([], settings, use_llm=True, completion_fn=fail_if_called)
        self.assertEqual(syn_empty.mode, "deterministic")
        self.assertEqual(syn_empty.error, "")

        syn_disabled = synthesize_brief([_scored("id:1")], settings, use_llm=False, completion_fn=fail_if_called)
        self.assertEqual(syn_disabled.mode, "deterministic")
        self.assertEqual(syn_disabled.error, "")
        self.assertFalse(called)

    def test_no_endpoints_configured_falls_back_with_explicit_error(self) -> None:
        syn = synthesize_brief([_scored("id:1")], self._settings(), use_llm=True)
        self.assertEqual(syn.mode, "deterministic")
        self.assertEqual(syn.error, "no local LLM endpoint configured")
        self.assertIn("id:1", syn.item_notes)

    def test_llm_success_path_merges_ref_id_safety_floor_and_upgrade_rules(self) -> None:
        settings = self._settings(
            llm_url="http://127.0.0.1:8010/v1",
            llm_model="scout-mini",
            high_roi_threshold=78.0,
            max_surface_items=2,
        )
        items = [
            _scored("ghrel:org/fast@v1", title=f"Fast v1 {ROCKET}", topic="releases", score=86.0, roi_tier="high"),
            _scored(
                "hf:org/borderline",
                topic="local_models",
                matched_tiers=["tier_16gb"],
                score=70.0,
                roi_tier="medium",
            ),
            _scored("arxiv:2611.99999", topic="papers_quant", score=69.5, roi_tier="watch"),
            _scored("web:untouched", topic="web_signals", score=62.0, roi_tier="watch"),
        ]

        def fake_completion(ep: LLMEndpoint, _messages: list[dict[str, str]], _timeout: float) -> tuple[str, float]:
            self.assertEqual(ep.model, "scout-mini")
            payload = {
                "executive_summary": f"{ROCKET} Fast v1 ships major throughput improvements.",
                "items": [
                    "ignore-non-dict",
                    # Resolved via case-insensitive ref; LLM downgrades high -> watch; blank action keeps deterministic
                    {
                        "ref": "GHREL:ORG/FAST@V1",
                        "roi_tier": "watch",
                        "why_it_matters": f"{ZAP} Faster kernel dispatch.",
                        "recommended_action": "",
                    },
                    # Resolved via numeric id; score == threshold - 8.0 (70.0) is allowed to be high
                    {
                        "id": "2",
                        "roi_tier": "high",
                        "why_it_matters": "",
                        "recommended_action": "Run isolated quant benchmark.",
                    },
                    # Score 69.5 < threshold - 8.0 (70.0): promotion to "high" must clamp to "medium"
                    {
                        "ref": "arxiv:2611.99999",
                        "roi_tier": "high",
                        "why_it_matters": "Interesting paper.",
                        "recommended_action": "Skim tables.",
                    },
                    # Missing both ref and id, unknown ref & invalid id ignored
                    {"roi_tier": "high"},
                    {"ref": "unknown:ref", "id": "not-an-int", "roi_tier": "high"},
                    {"id": 999, "roi_tier": "high"},
                ],
                "upgrade_candidates": [
                    "not-a-dict",
                    # Low-score item (69.5 < 70.0) rejected from upgrade_candidates
                    {"ref": "arxiv:2611.99999", "target_tier": "tier_24gb", "rationale": "Spam"},
                    # Valid item 1 via ref
                    {
                        "ref": "ghrel:org/fast@v1",
                        "target_tier": f"tier_24gb {CHECK}",
                        "rationale": "Real speedup",
                        "next_step": "Stage upgrade",
                    },
                    # Duplicate item 1 via numeric id must be skipped
                    {"id": 1, "target_tier": "dup", "rationale": "Dup"},
                    # Valid item 2 at exact 70.0 boundary; omitted target_tier/rationale/next_step fall back cleanly
                    {"id": 2},
                ],
            }
            return json.dumps(payload), 142.5

        syn = synthesize_brief(items, settings, use_llm=True, completion_fn=fake_completion)
        self.assertEqual(syn.mode, "llm")
        self.assertEqual(syn.model, "scout-mini")
        self.assertEqual(syn.profile, "env")
        self.assertEqual(syn.latency_ms, 142.5)
        self.assertEqual(syn.error, "")
        self.assertEqual(syn.executive_summary, "Fast v1 ships major throughput improvements.")

        # Item 1: downgraded to watch, emoji stripped, empty action kept deterministic fallback
        n1 = syn.item_notes["ghrel:org/fast@v1"]
        self.assertEqual(n1["roi_tier"], "watch")
        self.assertEqual(n1["why_it_matters"], "Faster kernel dispatch.")
        self.assertIn("Inspect changelog", n1["recommended_action"])

        # Item 2: exact boundary score 70.0 allowed as high, blank why kept deterministic fallback
        n2 = syn.item_notes["hf:org/borderline"]
        self.assertEqual(n2["roi_tier"], "high")
        self.assertIn("Local weight footprint", n2["why_it_matters"])
        self.assertEqual(n2["recommended_action"], "Run isolated quant benchmark.")

        # Item 3: below safety floor (69.5 < 70.0) clamped from high -> medium
        n3 = syn.item_notes["arxiv:2611.99999"]
        self.assertEqual(n3["roi_tier"], "medium")

        # Item 4: omitted by LLM, retains deterministic note
        self.assertIn("Fresh web signal", syn.item_notes["web:untouched"]["why_it_matters"])

        # Upgrade candidates: low-score rejected, duplicate skipped, fallbacks filled
        self.assertEqual(
            [u["canonical_id"] for u in syn.upgrade_candidates],
            ["ghrel:org/fast@v1", "hf:org/borderline"],
        )
        self.assertEqual(syn.upgrade_candidates[0]["title"], "Fast v1")
        self.assertEqual(syn.upgrade_candidates[0]["target_tier"], "tier_24gb")
        self.assertEqual(syn.upgrade_candidates[1]["target_tier"], "tier_16gb")
        self.assertEqual(syn.upgrade_candidates[1]["rationale"], n2["why_it_matters"])
        self.assertEqual(syn.upgrade_candidates[1]["next_step"], "Run isolated quant benchmark.")

    def test_llm_invalid_roi_tier_falls_back_and_empty_upgrades_preserves_deterministic(self) -> None:
        settings = self._settings(
            llm_url="http://127.0.0.1:8010/v1",
            llm_model="scout-mini",
            max_surface_items=1,
        )
        items = [
            _scored("id:high1", score=92.0, roi_tier="high"),
            _scored("id:high2", score=88.0, roi_tier="high"),
        ]

        def fake_completion(_ep: LLMEndpoint, _messages: list[dict[str, str]], _timeout: float) -> tuple[str, float]:
            payload = {
                "executive_summary": "Two strong releases landed today.",
                "items": [
                    {"ref": "id:high1", "roi_tier": "critical-invalid", "why_it_matters": "Major kernel rewrite."},
                ],
                "upgrade_candidates": [],
            }
            return json.dumps(payload), 55.0

        syn = synthesize_brief(items, settings, use_llm=True, completion_fn=fake_completion)
        self.assertEqual(syn.mode, "llm")
        self.assertEqual(syn.item_notes["id:high1"]["roi_tier"], "high")
        self.assertEqual(syn.item_notes["id:high1"]["why_it_matters"], "Major kernel rewrite.")
        # Deterministic upgrade_candidates preserved and capped at max_surface_items=1.
        self.assertEqual([u["canonical_id"] for u in syn.upgrade_candidates], ["id:high1"])

    def test_llm_upgrade_candidates_enforces_max_surface_items_cap(self) -> None:
        settings = self._settings(
            llm_url="http://127.0.0.1:8010/v1",
            llm_model="scout-mini",
            max_surface_items=1,
        )
        items = [
            _scored("id:1", score=90.0, roi_tier="high"),
            _scored("id:2", score=88.0, roi_tier="high"),
        ]

        def fake_completion(_ep: LLMEndpoint, _messages: list[dict[str, str]], _timeout: float) -> tuple[str, float]:
            payload = {
                "executive_summary": "Multiple candidates.",
                "upgrade_candidates": [
                    {"id": 1, "rationale": "First"},
                    {"id": 2, "rationale": "Second"},
                ],
            }
            return json.dumps(payload), 40.0

        syn = synthesize_brief(items, settings, use_llm=True, completion_fn=fake_completion)
        self.assertEqual([u["canonical_id"] for u in syn.upgrade_candidates], ["id:1"])

    def test_falls_back_to_second_endpoint_when_primary_errors(self) -> None:
        profiles = self._write_profiles(
            {
                "profiles": {
                    "primary": {
                        "base_url": "http://127.0.0.1:8010/v1",
                        "model": "primary-model",
                        "fallback": "backup",
                    },
                    "backup": {
                        "base_url": "http://127.0.0.1:8011/v1",
                        "model": "backup-model",
                    },
                }
            }
        )
        settings = self._settings(llm_profile="primary", profiles_file=profiles)
        seen_profiles: list[str] = []

        def flaky_completion(ep: LLMEndpoint, _messages: list[dict[str, str]], _timeout: float) -> tuple[str, float]:
            seen_profiles.append(ep.profile_name)
            if ep.profile_name == "primary":
                raise urllib.error.URLError("connection refused")
            return json.dumps({"executive_summary": "Recovered on backup slot."}), 88.0

        syn = synthesize_brief([_scored("id:1")], settings, use_llm=True, completion_fn=flaky_completion)
        self.assertEqual(seen_profiles, ["primary", "backup"])
        self.assertEqual(syn.mode, "llm")
        self.assertEqual(syn.profile, "backup")
        self.assertEqual(syn.model, "backup-model")
        self.assertEqual(syn.error, "")
        self.assertEqual(syn.executive_summary, "Recovered on backup slot.")

    def test_all_endpoints_fail_merges_errors_into_deterministic_fallback(self) -> None:
        profiles = self._write_profiles(
            {
                "profiles": {
                    "slot1": {
                        "base_url": "http://127.0.0.1:8010/v1",
                        "model": "model-1",
                        "fallback": "slot2",
                    },
                    "slot2": {
                        "base_url": "http://127.0.0.1:8011/v1",
                        "model": "model-2",
                    },
                    "slot3": {
                        "base_url": "http://127.0.0.1:8012/v1",
                        "model": "model-3",
                    },
                }
            }
        )
        settings = self._settings(
            llm_profile="slot1",
            llm_fallback_profile="slot3",
            profiles_file=profiles,
        )

        def failing_completion(ep: LLMEndpoint, _messages: list[dict[str, str]], _timeout: float) -> tuple[str, float]:
            if ep.profile_name == "slot1":
                raise TimeoutError("request timed out")
            if ep.profile_name == "slot2":
                return "not valid json at all", 12.0
            return json.dumps({"executive_summary": f"  {ROCKET}  "}), 15.0

        syn = synthesize_brief(
            [_scored("id:1", score=88.0, roi_tier="high")],
            settings,
            use_llm=True,
            completion_fn=failing_completion,
        )
        self.assertEqual(syn.mode, "deterministic")
        self.assertEqual(syn.model, "deterministic")
        self.assertEqual(syn.profile, "none")
        self.assertIn("slot1(model-1): TimeoutError: request timed out", syn.error)
        self.assertIn("slot2(model-2): ValueError: LLM scout returned non-JSON synthesis payload", syn.error)
        self.assertIn("slot3(model-3): ValueError: LLM scout omitted executive_summary", syn.error)
        self.assertEqual(syn.error.count("; "), 2)
        self.assertEqual(len(syn.upgrade_candidates), 1)
        self.assertEqual(syn.upgrade_candidates[0]["canonical_id"], "id:1")


if __name__ == "__main__":
    unittest.main()
