"""Zero-cost local OpenAI-compatible LLM scout with strict grounding & deterministic fallback."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import RadarSettings
from .models import ScoredItem, ScoutSynthesis

_RE_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_RE_CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
# Strip Unicode pictographs / emoji blocks to keep briefs and panels strictly emoji-free.
_RE_EMOJI = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000026FF"
    "\U00002700-\U000027BF"
    "\U0000FE0F"
    "]+",
    flags=re.UNICODE,
)


@dataclass(frozen=True)
class LLMEndpoint:
    """Resolved local OpenAI-compatible chat endpoint."""

    profile_name: str
    base_url: str
    model: str
    api_key: str = ""
    effort: str = "low"
    temperature: float = 0.2
    top_p: float = 0.95
    max_tokens: int = 4096


def strip_emojis(text: str) -> str:
    cleaned = _RE_EMOJI.sub("", str(text or ""))
    # Collapse horizontal multi-spaces while preserving intentional line breaks.
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def _load_profiles_catalog(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _lookup_profile(catalog: dict[str, Any], name: str) -> tuple[str, dict[str, Any]] | None:
    profiles = catalog.get("profiles")
    if not isinstance(profiles, dict) or not name:
        return None
    target = name.strip().lower()
    for pname, cfg in profiles.items():
        if not isinstance(cfg, dict):
            continue
        if pname.lower() == target:
            return pname, cfg
        aliases = cfg.get("aliases")
        if isinstance(aliases, list) and any(str(a).strip().lower() == target for a in aliases):
            return pname, cfg
    return None


def resolve_llm_endpoints(settings: RadarSettings) -> list[LLMEndpoint]:
    """Resolve primary and fallback OpenAI-compatible endpoints from settings and profiles.json."""
    endpoints: list[LLMEndpoint] = []
    seen_urls: set[tuple[str, str]] = set()

    def _add(ep: LLMEndpoint) -> None:
        key = (ep.base_url.rstrip("/"), ep.model)
        if ep.base_url and ep.model and key not in seen_urls:
            seen_urls.add(key)
            endpoints.append(ep)

    if settings.llm_url and settings.llm_model:
        _add(
            LLMEndpoint(
                profile_name="env",
                base_url=settings.llm_url.rstrip("/"),
                model=settings.llm_model,
                api_key=settings.llm_api_key,
                effort=settings.llm_effort,
                max_tokens=settings.llm_max_tokens,
            )
        )

    catalog = _load_profiles_catalog(settings.profiles_file)
    for prof_name in (settings.llm_profile, settings.llm_fallback_profile):
        if not prof_name:
            continue
        found = _lookup_profile(catalog, prof_name)
        if not found:
            continue
        canon_name, cfg = found
        if str(cfg.get("kind") or "chat").lower() != "chat":
            continue
        base_url = str(cfg.get("base_url") or "").strip().rstrip("/")
        model = str(cfg.get("model") or "").strip()
        if not base_url or not model:
            continue
        supported_efforts = cfg.get("supported_efforts")
        effort = settings.llm_effort
        if isinstance(supported_efforts, list) and supported_efforts:
            allowed = [str(x).lower() for x in supported_efforts]
            if effort.lower() not in allowed:
                effort = allowed[0]
        temp_raw = cfg.get("temperature")
        top_p_raw = cfg.get("top_p")
        _add(
            LLMEndpoint(
                profile_name=canon_name,
                base_url=base_url,
                model=model,
                api_key=str(cfg.get("api_key") or settings.llm_api_key or ""),
                effort=effort,
                temperature=float(temp_raw) if temp_raw is not None else 0.3,
                top_p=float(top_p_raw) if top_p_raw is not None else 0.95,
                max_tokens=min(settings.llm_max_tokens, int(cfg.get("max_tokens") or settings.llm_max_tokens)),
            )
        )
        # Also honor profile-level fallback chain.
        fb = str(cfg.get("fallback") or "").strip()
        if fb:
            fb_found = _lookup_profile(catalog, fb)
            if fb_found:
                fb_name, fb_cfg = fb_found
                fb_url = str(fb_cfg.get("base_url") or "").strip().rstrip("/")
                fb_model = str(fb_cfg.get("model") or "").strip()
                if fb_url and fb_model:
                    _add(
                        LLMEndpoint(
                            profile_name=fb_name,
                            base_url=fb_url,
                            model=fb_model,
                            api_key=str(fb_cfg.get("api_key") or settings.llm_api_key or ""),
                            effort=settings.llm_effort,
                            max_tokens=min(settings.llm_max_tokens, int(fb_cfg.get("max_tokens") or settings.llm_max_tokens)),
                        )
                    )

    return endpoints


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    cleaned = _RE_THINK_BLOCK.sub("", str(raw_text or "")).strip()
    if not cleaned:
        return None
    m_fence = _RE_CODE_FENCE.search(cleaned)
    if m_fence:
        cleaned = m_fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _build_scout_messages(scored_items: list[ScoredItem], settings: RadarSettings) -> list[dict[str, str]]:
    tiers_desc = [
        f"{t.id}: {t.label} (single<={t.max_vram_gb:.0f}GB"
        + (f", dual<={t.dual_max_vram_gb:.0f}GB" if t.dual_max_vram_gb else "")
        + ")"
        for t in settings.hardware_tiers
    ]
    compact_items = []
    for idx, s in enumerate(scored_items[:20], 1):
        it = s.item
        compact_items.append(
            {
                "id": idx,
                "ref": it.canonical_id,
                "lane": it.lane,
                "topic": it.topic,
                "title": it.title[:140],
                "published": it.published,
                "vram_gb": it.vram_gb,
                "matched_tiers": it.matched_tiers,
                "score": s.score,
                "summary": it.summary[:240],
            }
        )

    system_prompt = (
        "You are a concise, technical AI infrastructure and local-hardware scout. "
        "Synthesize ONLY the provided JSON items into actionable engineering intelligence. "
        "Never invent URLs, numbers, benchmarks, refs, or item IDs. Use zero emojis. "
        "In prose fields (executive_summary, why_it_matters, rationale, next_step), always refer to items by their title or repo name, never by numeric id.\n"
        "Return strict JSON matching this schema:\n"
        "{\n"
        '  "executive_summary": "2-3 concrete sentences summarizing today\'s highest-value signals.",\n'
        '  "items": [\n'
        '    {"ref": "<exact item ref>", "roi_tier": "high|medium|watch", "why_it_matters": "<=160 chars", "recommended_action": "<=120 chars"}\n'
        "  ],\n"
        '  "upgrade_candidates": [\n'
        '    {"ref": "<exact item ref>", "target_tier": "tier id or runtime", "rationale": "<=160 chars", "next_step": "<=120 chars"}\n'
        "  ]\n"
        "}\n"
        "Include at most 3 items in upgrade_candidates — ONLY genuine, actionable releases or local-hardware-fitting upgrades."
    )
    user_payload = {
        "hardware_tiers": tiers_desc,
        "items": compact_items,
    }
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=True)},
    ]


def _call_chat_completion(
    endpoint: LLMEndpoint,
    messages: list[dict[str, str]],
    timeout_sec: float,
) -> tuple[str, float]:
    url = f"{endpoint.base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": endpoint.model,
        "messages": messages,
        "max_tokens": endpoint.max_tokens,
        "temperature": min(0.4, max(0.0, endpoint.temperature)),
        "top_p": endpoint.top_p,
    }
    if endpoint.effort:
        payload["reasoning_effort"] = endpoint.effort

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "frontier-radar-scout/0.1",
    }
    if endpoint.api_key:
        headers["Authorization"] = f"Bearer {endpoint.api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read(2 * 1024 * 1024).decode("utf-8", errors="replace")
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    data = json.loads(raw)
    choices = data.get("choices") if isinstance(data, dict) else []
    if not isinstance(choices, list) or not choices:
        raise ValueError("Empty choices in LLM response")
    msg = choices[0].get("message") if isinstance(choices[0], dict) else {}
    content = str((msg or {}).get("content") or "").strip()
    if not content:
        raise ValueError("Empty assistant message content in LLM response")
    return content, elapsed_ms


def deterministic_synthesis(
    scored_items: list[ScoredItem],
    settings: RadarSettings,
    *,
    error: str = "",
) -> ScoutSynthesis:
    """Zero-LLM deterministic synthesis fallback guaranteeing reliable daily briefs."""
    if not scored_items:
        return ScoutSynthesis(
            mode="deterministic",
            model="deterministic",
            profile="none",
            executive_summary="No novel items cleared deduplication across configured radar lanes today.",
            error=error,
        )

    high = [s for s in scored_items if s.roi_tier == "high"]
    releases = [s for s in scored_items if s.item.topic == "releases"]
    models = [s for s in scored_items if s.item.topic == "local_models"]
    papers = [s for s in scored_items if s.item.topic.startswith("papers")]

    summary_parts = [
        f"Collected {len(scored_items)} novel signal(s): {len(releases)} release(s), "
        f"{len(models)} local-hardware model/quant candidate(s), and {len(papers)} recent paper(s)."
    ]
    if high:
        top_titles = "; ".join(s.item.title for s in high[:3])
        summary_parts.append(f"{len(high)} high-ROI candidate(s) crossed threshold ({settings.high_roi_threshold:.0f}): {top_titles}.")
    else:
        summary_parts.append("No candidates crossed the high-ROI upgrade alert threshold; review watch items in the brief.")

    item_notes: dict[str, dict[str, str]] = {}
    for s in scored_items:
        it = s.item
        if it.topic == "releases":
            why = f"New upstream release ({it.published or 'recent'}) matching tracked inference/agent stack."
            act = "Inspect changelog for breaking flags or throughput/tool-use gains before upgrading."
        elif it.topic == "local_models":
            vram_txt = f"~{it.vram_gb:.1f}GB" if it.vram_gb is not None else "unmeasured VRAM"
            fit_txt = ", ".join(it.matched_tiers) if it.matched_tiers else "unclassified tier"
            why = f"Local weight footprint {vram_txt} ({fit_txt}); {it.source_meta}."
            act = "Benchmark quality and tok/s in an isolated slot before promoting."
        elif it.topic.startswith("papers"):
            why = f"Recent paper ({it.published or 'recent'}) relevant to quantization, inference speed, or agentic workflows."
            act = "Skim abstract and evaluation tables; archive if directly applicable to serving or evals."
        else:
            why = f"Fresh web signal ({it.source_meta}) matching radar watchlist."
            act = "Verify primary upstream release notes or benchmark artifact before acting."
        item_notes[it.canonical_id] = {
            "roi_tier": s.roi_tier,
            "why_it_matters": strip_emojis(why)[:180],
            "recommended_action": strip_emojis(act)[:140],
        }

    upgrades: list[dict[str, Any]] = []
    for s in high[: settings.max_surface_items]:
        it = s.item
        target = ", ".join(it.matched_tiers) if it.matched_tiers else it.topic
        upgrades.append(
            {
                "canonical_id": it.canonical_id,
                "title": strip_emojis(it.title),
                "url": it.url,
                "score": s.score,
                "target_tier": target,
                "rationale": item_notes[it.canonical_id]["why_it_matters"],
                "next_step": item_notes[it.canonical_id]["recommended_action"],
            }
        )

    return ScoutSynthesis(
        mode="deterministic",
        model="deterministic",
        profile="none",
        executive_summary=strip_emojis(" ".join(summary_parts)),
        item_notes=item_notes,
        upgrade_candidates=upgrades,
        error=error,
    )


def synthesize_brief(
    scored_items: list[ScoredItem],
    settings: RadarSettings,
    *,
    use_llm: bool = True,
    completion_fn: Any = None,
) -> ScoutSynthesis:
    """Run local LLM scout synthesis with strict grounding validation and graceful fallback."""
    if not scored_items or not use_llm:
        return deterministic_synthesis(scored_items, settings)

    endpoints = resolve_llm_endpoints(settings)
    if not endpoints:
        return deterministic_synthesis(scored_items, settings, error="no local LLM endpoint configured")

    messages = _build_scout_messages(scored_items, settings)
    id_to_scored = {idx: s for idx, s in enumerate(scored_items[:20], 1)}
    ref_to_scored = {s.item.canonical_id.lower(): s for s in scored_items[:20]}

    def _resolve_entry(entry: dict[str, Any]) -> ScoredItem | None:
        ref = str(entry.get("ref") or "").strip().lower()
        if ref and ref in ref_to_scored:
            return ref_to_scored[ref]
        raw_id = entry.get("id")
        if raw_id is None:
            return None
        try:
            item_id = int(raw_id)
        except (TypeError, ValueError):
            return None
        return id_to_scored.get(item_id)

    call_fn = completion_fn or _call_chat_completion
    errors: list[str] = []

    for ep in endpoints:
        try:
            raw_content, latency_ms = call_fn(ep, messages, settings.llm_timeout)
            parsed = _extract_json_object(raw_content)
            if not parsed:
                raise ValueError("LLM scout returned non-JSON synthesis payload")

            exec_summary = strip_emojis(str(parsed.get("executive_summary") or ""))[:600]
            if not exec_summary:
                raise ValueError("LLM scout omitted executive_summary")

            # Start from deterministic notes so every item always has grounded fields.
            base = deterministic_synthesis(scored_items, settings)
            item_notes = dict(base.item_notes)

            raw_items = parsed.get("items")
            if isinstance(raw_items, list):
                for entry in raw_items:
                    if not isinstance(entry, dict):
                        continue
                    scored = _resolve_entry(entry)
                    if scored is None:
                        continue
                    why = strip_emojis(str(entry.get("why_it_matters") or ""))[:200]
                    act = strip_emojis(str(entry.get("recommended_action") or ""))[:160]
                    tier = str(entry.get("roi_tier") or scored.roi_tier).strip().lower()
                    if tier not in ("high", "medium", "watch"):
                        tier = scored.roi_tier
                    # Keep deterministic high threshold authoritative for surfacing safety,
                    # allowing LLM to downgrade noisy items but not arbitrarily spam low-score items.
                    if tier == "high" and scored.score < (settings.high_roi_threshold - 8.0):
                        tier = "medium"
                    item_notes[scored.item.canonical_id] = {
                        "roi_tier": tier,
                        "why_it_matters": why or item_notes[scored.item.canonical_id]["why_it_matters"],
                        "recommended_action": act or item_notes[scored.item.canonical_id]["recommended_action"],
                    }

            upgrades: list[dict[str, Any]] = []
            seen_up: set[str] = set()
            raw_up = parsed.get("upgrade_candidates")
            if isinstance(raw_up, list):
                for entry in raw_up:
                    if not isinstance(entry, dict):
                        continue
                    scored = _resolve_entry(entry)
                    if scored is None or scored.item.canonical_id in seen_up:
                        continue
                    if scored.score < (settings.high_roi_threshold - 8.0):
                        continue
                    seen_up.add(scored.item.canonical_id)
                    upgrades.append(
                        {
                            "canonical_id": scored.item.canonical_id,
                            "title": strip_emojis(scored.item.title),
                            "url": scored.item.url,
                            "score": scored.score,
                            "target_tier": strip_emojis(
                                str(entry.get("target_tier") or (", ".join(scored.item.matched_tiers) or scored.item.topic))
                            )[:60],
                            "rationale": strip_emojis(str(entry.get("rationale") or item_notes[scored.item.canonical_id]["why_it_matters"]))[:200],
                            "next_step": strip_emojis(str(entry.get("next_step") or item_notes[scored.item.canonical_id]["recommended_action"]))[:160],
                        }
                    )
                    if len(upgrades) >= settings.max_surface_items:
                        break

            # If LLM omitted upgrade_candidates despite high-score items, preserve deterministic ones.
            if not upgrades and base.upgrade_candidates:
                upgrades = base.upgrade_candidates[: settings.max_surface_items]

            return ScoutSynthesis(
                mode="llm",
                model=ep.model,
                profile=ep.profile_name,
                executive_summary=exec_summary,
                item_notes=item_notes,
                upgrade_candidates=upgrades,
                latency_ms=latency_ms,
                error="",
            )
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
            errors.append(f"{ep.profile_name}({ep.model}): {type(exc).__name__}: {exc}")

    return deterministic_synthesis(scored_items, settings, error="; ".join(errors))
