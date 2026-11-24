"""Deterministic relevance, hardware-fit, recency, and ROI scoring for radar candidates."""

from __future__ import annotations

import math
from datetime import datetime, timezone

from .config import RadarSettings
from .models import RadarItem, ScoredItem

_LANE_BASE_SCORE: dict[str, float] = {
    "github_releases": 56.0,
    "npm_releases": 54.0,
    "pypi_releases": 52.0,
    "huggingface": 46.0,
    "arxiv": 44.0,
    "github_search": 40.0,
    "searxng": 34.0,
}


def _age_days(date_str: str, now_utc: datetime) -> float | None:
    if not date_str:
        return None
    try:
        dt = datetime.strptime(date_str[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return max(0.0, (now_utc - dt).total_seconds() / 86400.0)


def score_item(
    item: RadarItem,
    settings: RadarSettings,
    *,
    now_utc: datetime | None = None,
) -> ScoredItem:
    """Compute a transparent 0-100 deterministic ROI score for one radar item."""
    now = now_utc or datetime.now(timezone.utc)
    score = _LANE_BASE_SCORE.get(item.lane, 35.0)
    reasons: list[str] = [f"lane:{item.lane}"]

    # 1. Recency boost
    age = _age_days(item.published, now)
    if age is not None:
        if age <= 2.5:
            score += 18.0
            reasons.append("fresh:<=2d")
        elif age <= 7.5:
            score += 12.0
            reasons.append("fresh:<=7d")
        elif age <= 14.5:
            score += 6.0
            reasons.append("fresh:<=14d")
        else:
            score -= min(12.0, (age - 14.0) * 0.4)

    # 2. Local hardware tier fit
    if item.matched_tiers:
        single_fits = [t for t in item.matched_tiers if ":dual" not in t]
        if len(single_fits) >= 2:
            score += 18.0
            reasons.append(f"fits:{','.join(item.matched_tiers)}")
        elif single_fits:
            score += 14.0
            reasons.append(f"fits:{','.join(item.matched_tiers)}")
        else:
            score += 10.0
            reasons.append(f"fits:{','.join(item.matched_tiers)}")
    elif item.lane == "huggingface" and item.vram_gb is None:
        score -= 4.0

    # 3. Watchlist keyword alignment
    haystack = f"{item.title} {item.summary} {' '.join(item.tags)}".lower()
    matched_kw = [kw for kw in settings.watchlist_keywords if kw.lower() in haystack]
    if matched_kw:
        kw_boost = min(18.0, 6.0 + 4.0 * (len(matched_kw) - 1))
        score += kw_boost
        reasons.append(f"watch:{','.join(matched_kw[:3])}")

    # 4. Community traction (bounded log boost so old giants do not crowd out fresh releases)
    likes = int(item.metrics.get("likes") or 0)
    downloads = int(item.metrics.get("downloads") or 0)
    stars = int(item.metrics.get("stars") or 0)
    if likes > 0:
        score += min(10.0, math.log10(likes + 1) * 3.2)
    if downloads > 0:
        score += min(8.0, math.log10(downloads + 1) * 1.4)
    if stars > 0:
        score += min(10.0, math.log10(stars + 1) * 2.5)

    # 5. Penalize prereleases slightly unless explicitly high signal
    if item.metrics.get("prerelease"):
        score -= 6.0
        reasons.append("prerelease")

    clamped = round(max(0.0, min(100.0, score)), 1)
    if clamped >= settings.high_roi_threshold:
        roi_tier = "high"
    elif clamped >= 60.0:
        roi_tier = "medium"
    else:
        roi_tier = "watch"

    return ScoredItem(
        item=item,
        score=clamped,
        score_reasons=reasons,
        roi_tier=roi_tier,
    )


def rank_items(
    items: list[RadarItem],
    settings: RadarSettings,
    *,
    now_utc: datetime | None = None,
    max_items: int = 24,
) -> list[ScoredItem]:
    """Score and rank novel items while preserving cross-lane diversity."""
    now = now_utc or datetime.now(timezone.utc)
    scored = [score_item(it, settings, now_utc=now) for it in items]
    scored.sort(key=lambda s: (s.score, s.item.published, s.item.title.lower()), reverse=True)

    # Ensure balanced coverage across topics without letting one noisy lane monopolize the brief.
    topic_caps: dict[str, int] = {
        "releases": 8,
        "local_models": 8,
        "papers_quant": 5,
        "papers_agents": 5,
        "web_signals": 4,
    }
    topic_counts: dict[str, int] = {}
    selected: list[ScoredItem] = []
    overflow: list[ScoredItem] = []

    for s in scored:
        cap = topic_caps.get(s.item.topic, 6)
        cnt = topic_counts.get(s.item.topic, 0)
        if cnt < cap and len(selected) < max_items:
            selected.append(s)
            topic_counts[s.item.topic] = cnt + 1
        else:
            overflow.append(s)

    for s in overflow:
        if len(selected) >= max_items:
            break
        selected.append(s)

    selected.sort(key=lambda s: (s.score, s.item.published), reverse=True)
    return selected
