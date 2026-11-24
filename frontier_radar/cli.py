"""Command-line interface for frontier-radar."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .collectors import COLLECTOR_REGISTRY
from .config import default_config_path, default_hardware_tiers, default_queries, load_settings
from .dedupe import RadarStateStore, VegaKBDeduplicator
from .net import loopback_http_get
from .pipeline import run_radar
from .scout import resolve_llm_endpoints


def _cmd_run(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).expanduser() if args.config else None
    settings = load_settings(config_path=cfg_path)
    lanes = {x.strip().lower() for x in args.lanes.split(",") if x.strip()} if args.lanes else None

    report = run_radar(
        settings,
        dry_run=args.dry_run,
        use_llm=not args.no_llm,
        sync_kb=not args.no_kb_sync,
        enable_surface=not args.no_surface,
        include_seen=args.include_seen,
        force_brief=args.force_brief,
        lanes=lanes,
        run_date=args.date,
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=True))
    else:
        mode_tag = " [DRY-RUN]" if report.dry_run else ""
        print(f"Frontier Radar {report.run_date}{mode_tag}")
        print(
            f"  Collected: {report.collected_total} ({report.unique_total} unique) | "
            f"Deduped: {report.deduped_state} state, {report.deduped_kb} KB | "
            f"Novel: {report.novel_count} | High-ROI: {report.high_roi_count}"
        )
        print(f"  Scout: {report.scout_mode} ({report.scout_model or 'none'})")
        if report.brief_path:
            print(f"  Brief: {report.brief_path}")
        if report.kb_sync_ok is not None:
            print(f"  KB sync: {'OK' if report.kb_sync_ok else 'FAILED'} ({report.kb_sync_summary})")
        if report.panel_path:
            print(f"  Panel: {report.panel_path}")
        if report.surfaced_ids:
            print(f"  Surfaced: {len(report.surfaced_ids)} candidate(s)")
        elif report.surface_skipped_reason:
            print(f"  Surface: skipped ({report.surface_skipped_reason})")
        if report.lane_errors:
            print(f"  Lane warnings: {len(report.lane_errors)} lane(s) had partial errors")
            for lane, errs in sorted(report.lane_errors.items()):
                for err in errs[:2]:
                    print(f"    - {lane}: {err}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).expanduser() if args.config else None
    settings = load_settings(config_path=cfg_path)
    endpoints = resolve_llm_endpoints(settings)
    with RadarStateStore(settings.state_db_path) as state:
        st = state.stats()
    kb = VegaKBDeduplicator(settings.kb_db_path)
    payload: dict[str, Any] = {
        "version": __version__,
        "config_path": str(cfg_path or default_config_path()),
        "config_exists": (cfg_path or default_config_path()).is_file(),
        "settings": settings.to_redacted_dict(),
        "resolved_llm_profiles": [{"profile": e.profile_name, "model": e.model} for e in endpoints],
        "kb_docs_loaded": kb.doc_count,
        "state": st,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
    else:
        print(f"frontier-radar {__version__}")
        print(f"  Config: {payload['config_path']} ({'loaded' if payload['config_exists'] else 'defaults'})")
        print(f"  Lanes: {', '.join(payload['settings']['lanes'])} ({payload['settings']['query_count']} specs)")
        print(f"  LLM scouts: {', '.join(f'{e.profile_name}:{e.model}' for e in endpoints) or 'deterministic-only'}")
        print(f"  KB dedupe docs: {payload['kb_docs_loaded']}")
        print(
            f"  State: {st['total_seen']} seen | {st['total_reported']} reported | "
            f"{st['total_surfaced']} surfaced | {st['total_runs']} runs"
        )
    return 0


def _cmd_history(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).expanduser() if args.config else None
    settings = load_settings(config_path=cfg_path)
    with RadarStateStore(settings.state_db_path) as state:
        runs = state.recent_runs(limit=args.limit)
    if args.json:
        print(json.dumps({"runs": runs}, indent=2, ensure_ascii=True))
    else:
        if not runs:
            print("No recorded runs yet.")
            return 0
        for r in runs:
            print(
                f"{r['run_date']} | collected={r['collected_total']} novel={r['novel_count']} "
                f"high_roi={r['high_roi_count']} scout={r['scout_mode']}:{r['scout_model']} "
                f"surfaced={r['surfaced_count']} brief={Path(r['brief_path']).name if r['brief_path'] else '-'}"
            )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).expanduser() if args.config else None
    settings = load_settings(config_path=cfg_path)
    checks: dict[str, dict[str, Any]] = {}

    # 1. SearXNG loopback health
    if settings.search_url:
        try:
            st, reason, _body = loopback_http_get(f"{settings.search_url}/healthz", timeout_sec=5.0)
            checks["searxng"] = {"ok": st < 400, "detail": f"HTTP {st} {reason}".strip()}
        except Exception as exc:  # noqa: BLE001
            checks["searxng"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    else:
        checks["searxng"] = {"ok": True, "detail": "disabled"}

    # 2. Local LLM scout resolution
    endpoints = resolve_llm_endpoints(settings)
    checks["llm_scout"] = {
        "ok": True,
        "detail": ", ".join(f"{e.profile_name}({e.model})" for e in endpoints) or "deterministic fallback only",
    }

    # 3. KB dedupe readability
    kb = VegaKBDeduplicator(settings.kb_db_path)
    checks["kb_dedupe"] = {
        "ok": settings.kb_db_path is None or settings.kb_db_path.is_file(),
        "detail": f"{kb.doc_count} docs readable" if settings.kb_db_path and settings.kb_db_path.is_file() else "kb db missing or disabled",
    }

    # 4. Registered lanes
    unknown = sorted({q.lane for q in settings.queries if q.lane not in COLLECTOR_REGISTRY})
    checks["lanes"] = {
        "ok": not unknown,
        "detail": f"{len(settings.queries)} specs valid" if not unknown else f"unknown lanes: {', '.join(unknown)}",
    }

    all_ok = all(v["ok"] for v in checks.values())
    if args.json:
        print(json.dumps({"ok": all_ok, "checks": checks}, indent=2, ensure_ascii=True))
    else:
        for name, res in checks.items():
            mark = "OK" if res["ok"] else "FAIL"
            print(f"[{mark}] {name}: {res['detail']}")
    return 0 if all_ok else 1


def _cmd_init_config(args: argparse.Namespace) -> int:
    target = Path(args.config).expanduser() if args.config else default_config_path()
    if target.exists() and not args.force:
        print(f"Config already exists at {target} (pass --force to overwrite).", file=sys.stderr)
        return 1
    starter = {
        "search_url": "http://127.0.0.1:8880",
        "llm_profile": "tactical",
        "llm_fallback_profile": "fallback",
        "llm_effort": "low",
        "high_roi_threshold": 78,
        "surface_cooldown_days": 14,
        "max_surface_items": 3,
        "days_back": 14,
        "hardware_tiers": [t.to_dict() for t in default_hardware_tiers()],
        "queries": [
            {"lane": q.lane, "query": q.query, "topic": q.topic, "limit": q.limit, "extra": q.extra}
            for q in default_queries()
        ],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(starter, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.chmod(target, 0o600)
    print(f"Wrote starter config (mode 0600): {target}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frontier-radar",
        description="Zero-cost daily frontier AI, local model quantization, release, and paper scout.",
    )
    parser.add_argument("--version", action="version", version=f"frontier-radar {__version__}")
    parser.add_argument("--config", help="Override config JSON path (default: $XDG_CONFIG_HOME/frontier-radar/config.json)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a daily read-only radar scout cycle.")
    p_run.add_argument("--dry-run", action="store_true", help="Collect, dedupe, score, and synthesize without writing state/briefs.")
    p_run.add_argument("--no-llm", action="store_true", help="Use deterministic synthesis instead of querying the local LLM scout.")
    p_run.add_argument("--no-kb-sync", action="store_true", help="Skip running the configured KB sync command after writing.")
    p_run.add_argument("--no-surface", action="store_true", help="Skip invoking the optional high-ROI surface command.")
    p_run.add_argument("--include-seen", action="store_true", help="Ignore prior seen-state and KB deduplication.")
    p_run.add_argument("--force-brief", action="store_true", help="Write a brief even when 0 novel items are found.")
    p_run.add_argument("--lanes", help="Comma-separated subset of collector lanes to execute.")
    p_run.add_argument("--date", help="Override brief date (YYYY-MM-DD).")
    p_run.add_argument("--json", action="store_true", help="Emit JSON run report.")
    p_run.set_defaults(func=_cmd_run)

    p_status = sub.add_parser("status", help="Show resolved configuration, LLM scouts, and state stats.")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=_cmd_status)

    p_hist = sub.add_parser("history", help="Show recent radar runs from SQLite state.")
    p_hist.add_argument("--limit", type=int, default=10)
    p_hist.add_argument("--json", action="store_true")
    p_hist.set_defaults(func=_cmd_history)

    p_check = sub.add_parser("check", help="Run read-only preflight health checks.")
    p_check.add_argument("--json", action="store_true")
    p_check.set_defaults(func=_cmd_check)

    p_init = sub.add_parser("init-config", help="Generate a starter mode-0600 local config file outside Git.")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=_cmd_init_config)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
