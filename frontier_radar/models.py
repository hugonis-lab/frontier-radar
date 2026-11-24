"""Core data models for frontier-radar."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class HardwareTier:
    """Target local inference hardware VRAM envelope."""

    id: str
    label: str
    max_vram_gb: float
    dual_max_vram_gb: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "max_vram_gb": self.max_vram_gb,
            "dual_max_vram_gb": self.dual_max_vram_gb,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class QuerySpec:
    """One declarative collection specification for a lane."""

    lane: str
    query: str
    topic: str
    limit: int = 8
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RadarItem:
    """Normalized signal collected from any read-only radar lane."""

    canonical_id: str
    lane: str
    topic: str
    title: str
    url: str
    published: str = ""
    summary: str = ""
    source_meta: str = ""
    tags: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    vram_gb: float | None = None
    vram_source: str = ""
    matched_tiers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_id": self.canonical_id,
            "lane": self.lane,
            "topic": self.topic,
            "title": self.title,
            "url": self.url,
            "published": self.published,
            "summary": self.summary,
            "source_meta": self.source_meta,
            "tags": list(self.tags),
            "metrics": dict(self.metrics),
            "vram_gb": self.vram_gb,
            "vram_source": self.vram_source,
            "matched_tiers": list(self.matched_tiers),
        }


@dataclass
class ScoredItem:
    """A deduplicated radar item enriched with deterministic ROI score and optional scout analysis."""

    item: RadarItem
    score: float
    score_reasons: list[str] = field(default_factory=list)
    roi_tier: str = "watch"  # high | medium | watch
    why_it_matters: str = ""
    recommended_action: str = ""
    is_new: bool = True
    kb_match: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "item": self.item.to_dict(),
            "score": round(self.score, 2),
            "score_reasons": list(self.score_reasons),
            "roi_tier": self.roi_tier,
            "why_it_matters": self.why_it_matters,
            "recommended_action": self.recommended_action,
            "is_new": self.is_new,
            "kb_match": self.kb_match,
        }


@dataclass
class ScoutSynthesis:
    """Structured output returned by the local LLM scout or deterministic fallback."""

    mode: str  # "llm" or "deterministic"
    model: str
    profile: str
    executive_summary: str
    item_notes: dict[str, dict[str, str]] = field(default_factory=dict)
    upgrade_candidates: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    error: str = ""


@dataclass
class RunReport:
    """Structured summary of a complete radar run."""

    run_date: str
    started_at: str
    finished_at: str
    dry_run: bool
    collected_total: int
    unique_total: int
    deduped_state: int
    deduped_kb: int
    novel_count: int
    high_roi_count: int
    lane_counts: dict[str, int] = field(default_factory=dict)
    lane_errors: dict[str, list[str]] = field(default_factory=dict)
    scout_mode: str = "deterministic"
    scout_model: str = ""
    scout_error: str = ""
    brief_path: str = ""
    kb_sync_ok: bool | None = None
    kb_sync_summary: str = ""
    panel_path: str = ""
    surfaced_ids: list[str] = field(default_factory=list)
    surface_skipped_reason: str = ""
    top_candidates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_date": self.run_date,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "dry_run": self.dry_run,
            "collected_total": self.collected_total,
            "unique_total": self.unique_total,
            "deduped_state": self.deduped_state,
            "deduped_kb": self.deduped_kb,
            "novel_count": self.novel_count,
            "high_roi_count": self.high_roi_count,
            "lane_counts": dict(self.lane_counts),
            "lane_errors": {k: list(v) for k, v in self.lane_errors.items()},
            "scout_mode": self.scout_mode,
            "scout_model": self.scout_model,
            "scout_error": self.scout_error,
            "brief_path": self.brief_path,
            "kb_sync_ok": self.kb_sync_ok,
            "kb_sync_summary": self.kb_sync_summary,
            "panel_path": self.panel_path,
            "surfaced_ids": list(self.surfaced_ids),
            "surface_skipped_reason": self.surface_skipped_reason,
            "top_candidates": list(self.top_candidates),
        }
