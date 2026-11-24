"""Calm read-first status panel publisher and non-spammy high-ROI upgrade surfacing."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import RadarSettings
from .dedupe import RadarStateStore
from .models import RunReport, ScoredItem
from .scout import strip_emojis


def write_radar_panel(
    panel_path: Path,
    report: RunReport,
    high_candidates: list[ScoredItem],
    *,
    curated_upgrades: list[dict[str, Any]] | None = None,
    now_utc: datetime | None = None,
) -> Path:
    """Atomically publish a calm read-first status panel (zero emojis, panel.schema.json compliant)."""
    now = now_utc or datetime.now(timezone.utc)
    updated_iso = now.replace(microsecond=0).isoformat()

    if report.high_roi_count > 0:
        badge = f"{report.high_roi_count} HIGH-ROI"
        badge_tone = "info"
    elif report.novel_count > 0:
        badge = f"{report.novel_count} NEW"
        badge_tone = "ok"
    else:
        badge = "QUIET"
        badge_tone = "muted"

    md_lines: list[str] = [
        f"**Last run**: `{report.run_date}` · **Scout**: `{report.scout_mode}` (`{report.scout_model or 'none'}`)",
        f"**Signals**: `{report.collected_total}` scanned · `{report.novel_count}` novel · "
        f"`{report.deduped_state + report.deduped_kb}` deduped (`{report.deduped_kb}` KB)",
    ]
    if report.brief_path:
        md_lines.append(f"**Brief**: `{Path(report.brief_path).name}`")
    if curated_upgrades:
        md_lines.append("")
        md_lines.append("**Top Upgrade Candidates**")
        for c in curated_upgrades[:3]:
            title = strip_emojis(str(c.get("title") or ""))
            url = str(c.get("url") or "")
            target = strip_emojis(str(c.get("target_tier") or ""))
            score = c.get("score", "")
            why = strip_emojis(str(c.get("rationale") or ""))[:120]
            fit = f" [{target}]" if target else ""
            md_lines.append(f"- **[{title}]({url})**{fit} (`{score}`): {why}")
    elif high_candidates:
        md_lines.append("")
        md_lines.append("**Top Upgrade Candidates**")
        for s in high_candidates[:3]:
            it = s.item
            fit = f" [{', '.join(it.matched_tiers)}]" if it.matched_tiers else ""
            title = strip_emojis(it.title)
            why = strip_emojis(s.why_it_matters or it.summary)[:120]
            md_lines.append(f"- **[{title}]({it.url})**{fit} (`{s.score:.0f}`): {why}")
    elif report.top_candidates:
        md_lines.append("")
        md_lines.append("**Watchlist Highlights**")
        for c in report.top_candidates[:3]:
            title = strip_emojis(str(c.get("title") or ""))
            url = str(c.get("url") or "")
            score = c.get("score", "")
            md_lines.append(f"- [{title}]({url}) (`{score}`)")
    else:
        md_lines.append("")
        md_lines.append("No new upgrade candidates today.")

    panel_obj: dict[str, Any] = {
        "id": "frontier-radar",
        "title": "Frontier Radar",
        "subtitle": "Daily AI models, quants, releases & papers",
        "badge": badge,
        "badgeTone": badge_tone,
        "updatedAt": updated_iso,
        "metrics": [
            {"label": "Novel", "value": report.novel_count, "tone": "ok" if report.novel_count else "muted"},
            {"label": "High-ROI", "value": report.high_roi_count, "tone": "info" if report.high_roi_count else "muted"},
            {"label": "Deduped", "value": report.deduped_state + report.deduped_kb, "tone": "muted"},
            {"label": "Scout", "value": report.scout_mode, "tone": "ok" if report.scout_mode == "llm" else "warn"},
        ],
        "markdown": strip_emojis("\n".join(md_lines)),
    }

    panel_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = panel_path.parent / f".{panel_path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(panel_obj, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp, panel_path)
    return panel_path


def select_surfaceable_candidates(
    scored_items: list[ScoredItem],
    state: RadarStateStore,
    settings: RadarSettings,
    *,
    preferred_ids: list[str] | None = None,
    now_utc: datetime | None = None,
) -> list[ScoredItem]:
    """Select strictly non-spammy, cooldown-eligible high-ROI candidates."""
    by_cid = {s.item.canonical_id: s for s in scored_items}
    ordered: list[ScoredItem] = []
    seen: set[str] = set()
    for cid in preferred_ids or []:
        if cid in by_cid and cid not in seen:
            ordered.append(by_cid[cid])
            seen.add(cid)
    for s in scored_items:
        if s.item.canonical_id not in seen:
            ordered.append(s)
            seen.add(s.item.canonical_id)

    eligible: list[ScoredItem] = []
    for s in ordered:
        if s.score < settings.high_roi_threshold:
            continue
        if s.roi_tier != "high" and s.item.canonical_id not in set(preferred_ids or []):
            continue
        if not state.can_surface(s.item.canonical_id, settings.surface_cooldown_days, now_utc=now_utc):
            continue
        eligible.append(s)
        if len(eligible) >= settings.max_surface_items:
            break
    return eligible


def surface_high_roi_candidates(
    candidates: list[ScoredItem],
    *,
    run_date: str,
    brief_path: str,
    settings: RadarSettings,
    dry_run: bool = False,
) -> tuple[list[str], str]:
    """Invoke the optional configured surface hook for eligible high-ROI candidates.

    Strictly rate-limited and deduplicated: does nothing when no candidates clear the
    high-ROI threshold and cooldown, or when `surface_cmd` is unset.
    """
    if not candidates:
        return [], "no eligible high-ROI candidates"
    if not settings.surface_cmd:
        return [], "surface_cmd not configured (panel + brief only)"
    if dry_run:
        return [c.item.canonical_id for c in candidates], "dry_run"

    title = strip_emojis(f"Frontier Radar ({run_date}): {len(candidates)} high-ROI upgrade candidate(s)")
    # Lead with non-dash line so strict CLI option parsers never misread `--message` as a flag.
    msg_lines: list[str] = [f"Frontier Radar {run_date} ({len(candidates)} high-ROI candidate(s)):"]
    for c in candidates:
        it = c.item
        fit = f" [{', '.join(it.matched_tiers)}]" if it.matched_tiers else ""
        msg_lines.append(
            f"* {strip_emojis(it.title)}{fit} (score {c.score:.0f}): {strip_emojis(c.why_it_matters or it.summary)[:140]} ({it.url})"
        )
    if brief_path:
        msg_lines.append(f"Brief: {brief_path}")
    message = "\n".join(msg_lines)
    dedupe_key = f"frontier-radar:{run_date}"

    placeholders = {
        "{title}": title,
        "{message}": message,
        "{date}": run_date,
        "{dedupe_key}": dedupe_key,
        "{brief_path}": brief_path,
        "{count}": str(len(candidates)),
    }
    cmd: list[str] = []
    for tok in settings.surface_cmd:
        replaced = tok
        for k, v in placeholders.items():
            replaced = replaced.replace(k, v)
        cmd.append(replaced)

    env = dict(os.environ)
    env["FRONTIER_RADAR_TITLE"] = title
    env["FRONTIER_RADAR_MESSAGE"] = message
    env["FRONTIER_RADAR_DATE"] = run_date
    env["FRONTIER_RADAR_DEDUPE_KEY"] = dedupe_key
    env["FRONTIER_RADAR_BRIEF_PATH"] = brief_path

    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=20.0, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [], f"surface_cmd error: {type(exc).__name__}: {exc}"

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[:200]
        return [], f"surface_cmd exited {proc.returncode}: {err}"

    return [c.item.canonical_id for c in candidates], ""
