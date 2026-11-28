"""End-to-end daily radar orchestration pipeline."""

from __future__ import annotations

from datetime import datetime, UTC
from pathlib import Path
from typing import Any

from .brief import render_brief_markdown, trigger_kb_sync, write_brief_atomic
from .collectors import collect_all
from .config import RadarSettings
from .dedupe import RadarStateStore, VegaKBDeduplicator, merge_duplicate_items
from .models import RadarItem, RunReport, ScoredItem
from .scoring import rank_items
from .scout import synthesize_brief
from .surface import select_surfaceable_candidates, surface_high_roi_candidates, write_radar_panel


def run_radar(
    settings: RadarSettings,
    *,
    dry_run: bool = False,
    use_llm: bool = True,
    sync_kb: bool = True,
    enable_surface: bool = True,
    include_seen: bool = False,
    force_brief: bool = False,
    lanes: set[str] | None = None,
    run_date: str | None = None,
    now_utc: datetime | None = None,
    collector_fn: Any = None,
    completion_fn: Any = None,
) -> RunReport:
    """Execute one bounded, read-only daily Frontier Radar run."""
    if now_utc is None:
        now = datetime.now(UTC)
    elif now_utc.tzinfo is None:
        now = now_utc.replace(tzinfo=UTC)
    else:
        now = now_utc.astimezone(UTC)
    started_iso = now.replace(microsecond=0).isoformat()
    effective_date = run_date or now.strftime("%Y-%m-%d")

    # 1. Collect concurrently across configured read-only lanes
    if collector_fn is not None:
        raw_items, lane_counts, lane_errors = collector_fn(settings, lanes=lanes, now_utc=now)
    else:
        raw_items, lane_counts, lane_errors = collect_all(settings, lanes=lanes, now_utc=now)

    # 2. Cross-lane in-run deduplication
    unique_items: list[RadarItem] = merge_duplicate_items(raw_items)

    # 3. Persistent state + read-only vega-kb deduplication
    deduped_state = 0
    deduped_kb = 0
    novel_items: list[RadarItem] = []

    kb_dedupe = VegaKBDeduplicator(settings.kb_db_path)
    with RadarStateStore(settings.state_db_path) as state:
        for item in unique_items:
            if not include_seen:
                prior_brief = state.is_previously_reported(item)
                if prior_brief:
                    deduped_state += 1
                    continue
                kb_match = kb_dedupe.find_match(item)
                if kb_match:
                    deduped_kb += 1
                    continue
            novel_items.append(item)

        # 4. Deterministic scoring & balanced ranking
        scored: list[ScoredItem] = rank_items(novel_items, settings, now_utc=now, max_items=24)

        # 5. Local LLM scout synthesis (with deterministic fallback)
        synthesis = synthesize_brief(
            scored,
            settings,
            use_llm=use_llm,
            completion_fn=completion_fn,
        )

        # Apply validated synthesis annotations back onto scored items
        for s in scored:
            note = synthesis.item_notes.get(s.item.canonical_id)
            if note:
                s.roi_tier = note.get("roi_tier", s.roi_tier)
                s.why_it_matters = note.get("why_it_matters", "")
                s.recommended_action = note.get("recommended_action", "")

        high_items = [s for s in scored if s.roi_tier == "high"]

        # 6. Write concise Markdown brief (skip on quiet day unless force_brief)
        brief_path_str = ""
        kb_sync_ok: bool | None = None
        kb_sync_summary = ""

        if scored or force_brief:
            markdown = render_brief_markdown(
                run_date=effective_date,
                scored_items=scored,
                synthesis=synthesis,
                settings=settings,
                collected_total=len(raw_items),
                deduped_state=deduped_state,
                deduped_kb=deduped_kb,
                lane_counts=lane_counts,
            )
            if dry_run:
                brief_path_str = str(settings.brief_dir / f"{effective_date}-frontier-radar.md")
            else:
                written: Path = write_brief_atomic(settings.brief_dir, effective_date, markdown)
                brief_path_str = str(written)
                state.record_reported(scored, written.name, now_utc=now)
                # Also mark evaluated overflow/repack-collapsed items so they do not resurface tomorrow.
                reported_cids = {s.item.canonical_id for s in scored}
                overflow_scored = [
                    ScoredItem(item=it, score=0.0, roi_tier="watch")
                    for it in novel_items
                    if it.canonical_id not in reported_cids
                ]
                if overflow_scored:
                    state.record_reported(overflow_scored, f"filtered:{written.name}", now_utc=now)
                if sync_kb and settings.kb_sync_cmd:
                    kb_sync_ok, kb_sync_summary = trigger_kb_sync(settings.kb_sync_cmd)

        # 7. Non-spammy high-ROI upgrade candidate surfacing
        preferred_cids = [str(c.get("canonical_id") or "") for c in synthesis.upgrade_candidates if c.get("canonical_id")]
        surface_candidates = select_surfaceable_candidates(
            scored, state, settings, preferred_ids=preferred_cids, now_utc=now
        )
        surfaced_ids: list[str] = []
        surface_skipped = ""
        if enable_surface:
            surfaced_ids, surface_skipped = surface_high_roi_candidates(
                surface_candidates,
                run_date=effective_date,
                brief_path=brief_path_str,
                settings=settings,
                dry_run=dry_run,
            )
            if surfaced_ids and not dry_run:
                state.mark_surfaced(surfaced_ids, now_utc=now)
        else:
            surface_skipped = "disabled by --no-surface"

        finished_now = now if now_utc is not None else datetime.now(UTC)
        finished_iso = finished_now.replace(microsecond=0).isoformat()
        report = RunReport(
            run_date=effective_date,
            started_at=started_iso,
            finished_at=finished_iso,
            dry_run=dry_run,
            collected_total=len(raw_items),
            unique_total=len(unique_items),
            deduped_state=deduped_state,
            deduped_kb=deduped_kb,
            novel_count=len(scored),
            high_roi_count=len(high_items),
            lane_counts=lane_counts,
            lane_errors=lane_errors,
            scout_mode=synthesis.mode,
            scout_model=synthesis.model,
            scout_error=synthesis.error,
            brief_path=brief_path_str,
            kb_sync_ok=kb_sync_ok,
            kb_sync_summary=kb_sync_summary,
            surfaced_ids=surfaced_ids,
            surface_skipped_reason=surface_skipped,
            top_candidates=[
                {
                    "canonical_id": s.item.canonical_id,
                    "title": s.item.title,
                    "url": s.item.url,
                    "lane": s.item.lane,
                    "topic": s.item.topic,
                    "score": s.score,
                    "roi_tier": s.roi_tier,
                    "vram_gb": s.item.vram_gb,
                    "matched_tiers": s.item.matched_tiers,
                }
                for s in scored[:8]
            ],
        )

        # 8. Calm read-first live status panel update
        if settings.panel_path is not None and not dry_run:
            written_panel = write_radar_panel(
                settings.panel_path,
                report,
                high_items,
                curated_upgrades=synthesis.upgrade_candidates,
                now_utc=now,
            )
            report.panel_path = str(written_panel)

        if not dry_run:
            state.record_run(
                run_date=effective_date,
                started_at=started_iso,
                finished_at=finished_iso,
                collected_total=len(raw_items),
                novel_count=len(scored),
                high_roi_count=len(high_items),
                scout_mode=synthesis.mode,
                scout_model=synthesis.model,
                brief_path=brief_path_str,
                surfaced_count=len(surfaced_ids),
            )

    return report
