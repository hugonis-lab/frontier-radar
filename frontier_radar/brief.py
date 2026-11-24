"""Markdown radar brief generator, atomic writer, and vega-kb auto-index trigger."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from .config import RadarSettings
from .models import ScoredItem, ScoutSynthesis
from .scout import strip_emojis


def _yaml_escape(text: str) -> str:
    clean = strip_emojis(text).replace('"', "'").replace("\n", " ").strip()
    return f'"{clean}"'


def render_brief_markdown(
    *,
    run_date: str,
    scored_items: list[ScoredItem],
    synthesis: ScoutSynthesis,
    settings: RadarSettings,
    collected_total: int,
    deduped_state: int,
    deduped_kb: int,
    lane_counts: dict[str, int],
) -> str:
    """Render a concise, KB-friendly Markdown radar brief (zero emojis)."""
    high_items = [s for s in scored_items if s.roi_tier == "high"]
    tags = ["radar", "frontier-ai", "hardware"]
    for t in settings.hardware_tiers:
        if t.id not in tags:
            tags.append(t.id)
    for topic in sorted({s.item.topic for s in scored_items}):
        if topic not in tags:
            tags.append(topic)

    summary_line = strip_emojis(synthesis.executive_summary)[:220]
    lines: list[str] = [
        "---",
        f"date: {run_date}",
        "status: active",
        f"tags: [{', '.join(tags)}]",
        f"summary: {_yaml_escape(summary_line)}",
        "---",
        "",
        f"# {strip_emojis(settings.brief_title_prefix)} — {run_date}",
        "",
        f"_Scout: `{synthesis.mode}` (`{synthesis.model}` via `{synthesis.profile}`) | "
        f"Collected: `{collected_total}` | Deduped: `{deduped_state}` state + `{deduped_kb}` KB | "
        f"Novel: `{len(scored_items)}` | High-ROI: `{len(high_items)}`_",
        "",
        "## Executive Summary",
        "",
        strip_emojis(synthesis.executive_summary),
        "",
    ]

    # High-ROI Upgrade Candidates
    if synthesis.upgrade_candidates:
        lines.append("## High-ROI Upgrade Candidates")
        lines.append("")
        lines.append("| Candidate | Target | Score | Why It Matters | Next Step |")
        lines.append("| --- | --- | ---: | --- | --- |")
        for c in synthesis.upgrade_candidates:
            title = strip_emojis(str(c.get("title") or "")).replace("|", "/")
            url = str(c.get("url") or "")
            target = strip_emojis(str(c.get("target_tier") or "")).replace("|", "/")
            score = c.get("score", "")
            rationale = strip_emojis(str(c.get("rationale") or "")).replace("|", "/")
            next_step = strip_emojis(str(c.get("next_step") or "")).replace("|", "/")
            link = f"[{title}]({url})" if url else title
            lines.append(f"| {link} | `{target}` | {score} | {rationale} | {next_step} |")
        lines.append("")

    # Grouped sections
    sections: list[tuple[str, list[ScoredItem]]] = [
        ("Local Models & Quants", [s for s in scored_items if s.item.topic == "local_models"]),
        ("Runtime & Ecosystem Releases", [s for s in scored_items if s.item.topic == "releases"]),
        ("Quantization & Inference Papers", [s for s in scored_items if s.item.topic == "papers_quant"]),
        ("Agent & Evaluation Papers", [s for s in scored_items if s.item.topic == "papers_agents"]),
        (
            "Web & Community Signals",
            [s for s in scored_items if s.item.topic not in ("local_models", "releases", "papers_quant", "papers_agents")],
        ),
    ]

    for heading, group in sections:
        if not group:
            continue
        lines.append(f"## {heading} ({len(group)})")
        lines.append("")
        for s in group:
            it = s.item
            title = strip_emojis(it.title)
            meta_parts: list[str] = [f"score `{s.score:.0f}`", f"`{s.roi_tier.upper()}`"]
            if it.published:
                meta_parts.append(f"`{it.published}`")
            if it.vram_gb is not None:
                meta_parts.append(f"`~{it.vram_gb:.1f}GB`")
            if it.matched_tiers:
                meta_parts.append(f"fits `{', '.join(it.matched_tiers)}`")
            if it.source_meta:
                meta_parts.append(strip_emojis(it.source_meta))
            lines.append(f"- **[{title}]({it.url})** — {' · '.join(meta_parts)}")
            if s.why_it_matters:
                lines.append(f"  - *Signal*: {strip_emojis(s.why_it_matters)}")
            elif it.summary:
                lines.append(f"  - *Summary*: {strip_emojis(it.summary)}")
            if s.recommended_action:
                lines.append(f"  - *Action*: {strip_emojis(s.recommended_action)}")
        lines.append("")

    # Compact operational provenance
    lane_summary = ", ".join(f"{k}={v}" for k, v in sorted(lane_counts.items())) or "none"
    tier_summary = "; ".join(
        f"{t.id} (<={t.max_vram_gb:.0f}GB"
        + (f", dual <={t.dual_max_vram_gb:.0f}GB" if t.dual_max_vram_gb and t.dual_max_vram_gb != t.max_vram_gb else "")
        + ")"
        for t in settings.hardware_tiers
    )
    lines.append("## Run Provenance")
    lines.append("")
    lines.append(f"- **Hardware envelopes**: {strip_emojis(tier_summary)}")
    lines.append(f"- **Collector lanes**: `{lane_summary}`")
    if synthesis.error:
        lines.append(f"- **Scout fallback note**: `{strip_emojis(synthesis.error)[:240]}`")
    lines.append("")
    return "\n".join(lines)


def write_brief_atomic(brief_dir: Path, run_date: str, markdown: str) -> Path:
    """Atomically write the daily radar brief into brief_dir/YYYY-MM-DD-frontier-radar.md."""
    brief_dir.mkdir(parents=True, exist_ok=True)
    target = brief_dir / f"{run_date}-frontier-radar.md"
    tmp = brief_dir / f".{run_date}-frontier-radar.md.tmp.{os.getpid()}"
    tmp.write_text(markdown, encoding="utf-8")
    os.replace(tmp, target)
    return target


def trigger_kb_sync(cmd: list[str], *, timeout_sec: float = 45.0) -> tuple[bool, str]:
    """Run configured KB sync command (e.g. `vega-kb sync --json`) after writing a brief."""
    if not cmd:
        return True, "disabled"
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except FileNotFoundError:
        return False, f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout_sec:.0f}s"
    except OSError as exc:
        return False, f"{type(exc).__name__}: {exc}"

    out = (proc.stdout or proc.stderr or "").strip()
    if proc.returncode == 0:
        return True, out[:300] or "ok"
    return False, f"exit {proc.returncode}: {out[:240]}"
