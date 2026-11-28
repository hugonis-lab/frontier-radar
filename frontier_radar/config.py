"""12-Factor runtime configuration resolution for frontier-radar.

Zero hardcoded usernames, hostnames, private IPs, or machine-specific paths.
Resolution priority (highest first):
  1. Explicit overrides (CLI flags)
  2. Environment variables (`FRONTIER_RADAR_*`, `LOCAL_AGENTS_SEARCH_URL`, `VEGA_PANELS_DIR`)
  3. Machine-local config JSON (`$XDG_CONFIG_HOME/frontier-radar/config.json`, mode 0600, outside Git)
  4. Generic portable built-in defaults
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import HardwareTier, QuerySpec

DEFAULT_SEARCH_URL = "http://127.0.0.1:8880"
DEFAULT_DAYS_BACK = 14
DEFAULT_HTTP_TIMEOUT = 15.0
DEFAULT_LLM_TIMEOUT = 90.0
DEFAULT_LLM_MAX_TOKENS = 4096
DEFAULT_MAX_WORKERS = 4
DEFAULT_HIGH_ROI_THRESHOLD = 78.0
DEFAULT_SURFACE_COOLDOWN_DAYS = 14
DEFAULT_MAX_SURFACE_ITEMS = 3


def xdg_config_home(env: Mapping[str, str] | None = None) -> Path:
    e = env if env is not None else os.environ
    raw = (e.get("XDG_CONFIG_HOME") or "").strip()
    if raw:
        return Path(raw).expanduser()
    home = Path(e.get("HOME") or str(Path.home())).expanduser()
    return home / ".config"


def xdg_state_home(env: Mapping[str, str] | None = None) -> Path:
    e = env if env is not None else os.environ
    raw = (e.get("XDG_STATE_HOME") or "").strip()
    if raw:
        return Path(raw).expanduser()
    home = Path(e.get("HOME") or str(Path.home())).expanduser()
    return home / ".local" / "state"


def default_config_path(env: Mapping[str, str] | None = None) -> Path:
    e = env if env is not None else os.environ
    raw = (e.get("FRONTIER_RADAR_CONFIG") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return xdg_config_home(e) / "frontier-radar" / "config.json"


def default_hardware_tiers() -> list[HardwareTier]:
    return [
        HardwareTier(
            id="tier_24gb",
            label="<=24GB Single-GPU / <=48GB Dual-24GB Class",
            max_vram_gb=24.0,
            dual_max_vram_gb=48.0,
            notes="Single 24GB GPU or dual 24GB serving host",
        ),
        HardwareTier(
            id="tier_16gb",
            label="<=16GB Local Workstation Class",
            max_vram_gb=16.0,
            dual_max_vram_gb=16.0,
            notes="16GB combined VRAM local workstation",
        ),
    ]


def default_queries() -> list[QuerySpec]:
    """Generic, portable default radar lanes covering models, releases, and papers."""
    return [
        # HuggingFace local model & quantization lanes
        QuerySpec(
            lane="huggingface",
            query="NVFP4",
            topic="local_models",
            limit=10,
            extra={"sort": "lastModified"},
        ),
        QuerySpec(
            lane="huggingface",
            query="W4A16",
            topic="local_models",
            limit=10,
            extra={"sort": "lastModified"},
        ),
        QuerySpec(
            lane="huggingface",
            query="GGUF",
            topic="local_models",
            limit=12,
            extra={"sort": "trendingScore"},
        ),
        QuerySpec(
            lane="huggingface",
            query="AWQ",
            topic="local_models",
            limit=10,
            extra={"sort": "lastModified"},
        ),
        # GitHub direct release tracking
        QuerySpec(
            lane="github_releases",
            query="vllm-project/vllm",
            topic="releases",
            limit=3,
        ),
        QuerySpec(
            lane="github_releases",
            query="ggml-org/llama.cpp",
            topic="releases",
            limit=2,
        ),
        QuerySpec(
            lane="github_releases",
            query="modelcontextprotocol/modelcontextprotocol",
            topic="releases",
            limit=2,
        ),
        QuerySpec(
            lane="github_releases",
            query="modelcontextprotocol/python-sdk",
            topic="releases",
            limit=2,
        ),
        QuerySpec(
            lane="github_releases",
            query="modelcontextprotocol/typescript-sdk",
            topic="releases",
            limit=2,
        ),
        # arXiv direct recent papers (sorted by submittedDate descending, field-prefixed for precision)
        QuerySpec(
            lane="arxiv",
            query='(ti:quantization OR abs:NVFP4 OR abs:MXFP8 OR abs:FP4 OR abs:GPTQ OR abs:AWQ OR abs:"KV cache") AND (abs:LLM OR abs:"language model")',
            topic="papers_quant",
            limit=8,
            extra={"categories": ["cs.LG", "cs.CL", "cs.AI", "cs.DC"]},
        ),
        QuerySpec(
            lane="arxiv",
            query='(ti:"speculative decoding" OR abs:"speculative decoding" OR abs:"multi-token prediction") AND (abs:LLM OR abs:inference)',
            topic="papers_quant",
            limit=6,
            extra={"categories": ["cs.LG", "cs.CL", "cs.AI"]},
        ),
        QuerySpec(
            lane="arxiv",
            query='(ti:"coding agent" OR abs:"coding agent" OR abs:"Model Context Protocol" OR ti:"tool use") AND (abs:benchmark OR abs:evaluation OR abs:LLM)',
            topic="papers_agents",
            limit=8,
            extra={"categories": ["cs.SE", "cs.AI", "cs.CL", "cs.LG"]},
        ),
        # SearXNG loopback metasearch discovery (it/news/science categories yield clean canonical URLs)
        QuerySpec(
            lane="searxng",
            query="vLLM FP4 NVFP4 quantization",
            topic="web_signals",
            limit=6,
            extra={"categories": "it,news"},
        ),
        QuerySpec(
            lane="searxng",
            query="Model Context Protocol coding agent local LLM",
            topic="web_signals",
            limit=6,
            extra={"categories": "it,news"},
        ),
    ]


@dataclass
class RadarSettings:
    """Resolved runtime configuration for frontier-radar."""

    search_url: str | None
    llm_url: str
    llm_model: str
    llm_api_key: str
    llm_profile: str
    llm_fallback_profile: str
    llm_effort: str
    llm_timeout: float
    llm_max_tokens: int
    profiles_file: Path
    brief_dir: Path
    state_dir: Path
    state_db_path: Path
    kb_db_path: Path | None
    kb_sync_cmd: list[str]
    panel_path: Path | None
    surface_cmd: list[str]
    high_roi_threshold: float
    surface_cooldown_days: int
    max_surface_items: int
    days_back: int
    http_timeout: float
    max_workers: int
    hardware_tiers: list[HardwareTier] = field(default_factory=default_hardware_tiers)
    queries: list[QuerySpec] = field(default_factory=default_queries)
    watchlist_keywords: list[str] = field(default_factory=list)
    brief_title_prefix: str = "Frontier AI & Hardware Radar"

    def to_redacted_dict(self) -> dict[str, Any]:
        return {
            "search_url": self.search_url,
            "llm_url": self.llm_url or None,
            "llm_model": self.llm_model or None,
            "llm_profile": self.llm_profile or None,
            "llm_fallback_profile": self.llm_fallback_profile or None,
            "llm_effort": self.llm_effort,
            "brief_dir": str(self.brief_dir),
            "state_db_path": str(self.state_db_path),
            "kb_db_path": str(self.kb_db_path) if self.kb_db_path else None,
            "kb_sync_enabled": bool(self.kb_sync_cmd),
            "panel_path": str(self.panel_path) if self.panel_path else None,
            "surface_enabled": bool(self.surface_cmd),
            "high_roi_threshold": self.high_roi_threshold,
            "surface_cooldown_days": self.surface_cooldown_days,
            "max_surface_items": self.max_surface_items,
            "days_back": self.days_back,
            "hardware_tiers": [t.to_dict() for t in self.hardware_tiers],
            "query_count": len(self.queries),
            "lanes": sorted({q.lane for q in self.queries}),
        }


def _load_json_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"frontier-radar warning: ignoring unreadable config {path}: {exc}", file=sys.stderr)
        return {}
    return data if isinstance(data, dict) else {}


def _is_disabled(val: str | None) -> bool:
    return (val or "").strip().lower() in ("off", "none", "false", "0", "disabled")


def _parse_cmd(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x).strip()]
    text = str(raw).strip()
    if not text or _is_disabled(text):
        return []
    return shlex.split(text)


def _parse_hardware_tiers(raw: Any) -> list[HardwareTier]:
    if not isinstance(raw, list) or not raw:
        return default_hardware_tiers()
    tiers: list[HardwareTier] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        tid = str(entry.get("id") or "").strip()
        label = str(entry.get("label") or tid).strip()
        if not tid or not label:
            continue
        try:
            max_vram = float(entry["max_vram_gb"])
        except (KeyError, TypeError, ValueError):
            continue
        dual_raw = entry.get("dual_max_vram_gb")
        dual_vram: float | None = None
        if dual_raw is not None:
            try:
                dual_vram = float(dual_raw)
            except (TypeError, ValueError):
                dual_vram = None
        tiers.append(
            HardwareTier(
                id=tid,
                label=label,
                max_vram_gb=max_vram,
                dual_max_vram_gb=dual_vram,
                notes=str(entry.get("notes") or "").strip(),
            )
        )
    return tiers or default_hardware_tiers()


def _parse_queries(raw: Any) -> list[QuerySpec]:
    if not isinstance(raw, list) or not raw:
        return default_queries()
    specs: list[QuerySpec] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        lane = str(entry.get("lane") or "").strip().lower()
        query = str(entry.get("query") or "").strip()
        topic = str(entry.get("topic") or "general").strip()
        if not lane or not query:
            continue
        try:
            limit = max(1, min(30, int(entry.get("limit") or 8)))
        except (TypeError, ValueError):
            limit = 8
        extra_raw = entry.get("extra")
        extra = extra_raw if isinstance(extra_raw, dict) else {}
        specs.append(QuerySpec(lane=lane, query=query, topic=topic, limit=limit, extra=dict(extra)))
    return specs or default_queries()


def _expand_path(raw: str, env: dict[str, str]) -> Path:
    expanded = raw
    home = env.get("HOME") or str(Path.home())
    xdg_state = str(xdg_state_home(env))
    xdg_cfg = str(xdg_config_home(env))
    expanded = expanded.replace("$HOME", home).replace("${HOME}", home)
    expanded = expanded.replace("$XDG_STATE_HOME", xdg_state).replace("${XDG_STATE_HOME}", xdg_state)
    expanded = expanded.replace("$XDG_CONFIG_HOME", xdg_cfg).replace("${XDG_CONFIG_HOME}", xdg_cfg)
    return Path(expanded).expanduser()


def load_settings(
    *,
    config_path: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> RadarSettings:
    """Resolve runtime settings from env, local JSON config, and portable defaults."""
    e = dict(os.environ) if env is None else dict(env)
    cfg_path = config_path if config_path is not None else default_config_path(e)
    local = _load_json_file(cfg_path)
    home = Path(e.get("HOME") or str(Path.home())).expanduser()

    def _pick_str(key: str, env_names: tuple[str, ...], default: str = "") -> str:
        for env_name in env_names:
            val = e.get(env_name)
            if val is not None and str(val).strip() != "":
                return str(val).strip()
        raw = local.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        return default

    def _pick_float(key: str, env_name: str, default: float, lo: float, hi: float) -> float:
        raw = e.get(env_name)
        if raw is None or not str(raw).strip():
            raw = local.get(key)
        try:
            val = float(raw) if raw is not None and str(raw).strip() != "" else default
        except (TypeError, ValueError):
            val = default
        return max(lo, min(hi, val))

    def _pick_int(key: str, env_name: str, default: int, lo: int, hi: int) -> int:
        raw = e.get(env_name)
        if raw is None or not str(raw).strip():
            raw = local.get(key)
        try:
            val = int(raw) if raw is not None and str(raw).strip() != "" else default
        except (TypeError, ValueError):
            val = default
        return max(lo, min(hi, val))

    raw_search = _pick_str("search_url", ("FRONTIER_RADAR_SEARCH_URL", "LOCAL_AGENTS_SEARCH_URL"), DEFAULT_SEARCH_URL)
    search_url: str | None = None if _is_disabled(raw_search) else raw_search.rstrip("/")

    llm_url = _pick_str("llm_url", ("FRONTIER_RADAR_LLM_URL",), "")
    if _is_disabled(llm_url):
        llm_url = ""
    llm_model = _pick_str("llm_model", ("FRONTIER_RADAR_LLM_MODEL",), "")
    llm_api_key = _pick_str("llm_api_key", ("FRONTIER_RADAR_LLM_API_KEY",), "")
    llm_profile = _pick_str("llm_profile", ("FRONTIER_RADAR_LLM_PROFILE",), "tactical")
    if _is_disabled(llm_profile):
        llm_profile = ""
    llm_fallback_profile = _pick_str("llm_fallback_profile", ("FRONTIER_RADAR_LLM_FALLBACK_PROFILE",), "fallback")
    if _is_disabled(llm_fallback_profile):
        llm_fallback_profile = ""
    llm_effort = _pick_str("llm_effort", ("FRONTIER_RADAR_LLM_EFFORT",), "low")
    llm_timeout = _pick_float("llm_timeout", "FRONTIER_RADAR_LLM_TIMEOUT", DEFAULT_LLM_TIMEOUT, 5.0, 300.0)
    llm_max_tokens = _pick_int("llm_max_tokens", "FRONTIER_RADAR_LLM_MAX_TOKENS", DEFAULT_LLM_MAX_TOKENS, 256, 32768)

    profiles_raw = _pick_str(
        "profiles_file",
        ("FRONTIER_RADAR_PROFILES_FILE", "LOCAL_AGENTS_PROFILES_FILE"),
        str(xdg_config_home(e) / "local-agents" / "profiles.json"),
    )
    profiles_file = _expand_path(profiles_raw, e)

    brief_dir_raw = _pick_str(
        "brief_dir",
        ("FRONTIER_RADAR_BRIEF_DIR",),
        str(home / "Documents" / "research" / "radar"),
    )
    brief_dir = _expand_path(brief_dir_raw, e)

    state_dir_raw = _pick_str(
        "state_dir",
        ("FRONTIER_RADAR_STATE_DIR",),
        str(xdg_state_home(e) / "frontier-radar"),
    )
    state_dir = _expand_path(state_dir_raw, e)

    kb_db_raw = _pick_str(
        "kb_db_path",
        ("FRONTIER_RADAR_KB_DB_PATH", "LOCAL_AGENTS_KB_DB_PATH"),
        str(xdg_state_home(e) / "vega-kb" / "kb.db"),
    )
    kb_db_path: Path | None = None if _is_disabled(kb_db_raw) else _expand_path(kb_db_raw, e)

    kb_sync_env = e.get("FRONTIER_RADAR_KB_SYNC_CMD")
    if kb_sync_env is not None:
        kb_sync_cmd = _parse_cmd(kb_sync_env)
    elif "kb_sync_cmd" in local:
        kb_sync_cmd = _parse_cmd(local.get("kb_sync_cmd"))
    else:
        kb_sync_cmd = ["vega-kb", "sync", "--json"]

    panels_dir_env = (e.get("VEGA_PANELS_DIR") or "").strip()
    default_panel = (
        str(Path(panels_dir_env).expanduser() / "11-radar.json")
        if panels_dir_env
        else str(xdg_state_home(e) / "vega" / "panels" / "11-radar.json")
    )
    panel_raw = _pick_str("panel_path", ("FRONTIER_RADAR_PANEL_PATH",), default_panel)
    panel_path: Path | None = None if _is_disabled(panel_raw) else _expand_path(panel_raw, e)

    surface_env = e.get("FRONTIER_RADAR_SURFACE_CMD")
    if surface_env is not None:
        surface_cmd = _parse_cmd(surface_env)
    else:
        surface_cmd = _parse_cmd(local.get("surface_cmd"))

    high_roi_threshold = _pick_float(
        "high_roi_threshold", "FRONTIER_RADAR_HIGH_ROI_THRESHOLD", DEFAULT_HIGH_ROI_THRESHOLD, 1.0, 100.0
    )
    surface_cooldown_days = _pick_int(
        "surface_cooldown_days", "FRONTIER_RADAR_SURFACE_COOLDOWN_DAYS", DEFAULT_SURFACE_COOLDOWN_DAYS, 1, 365
    )
    max_surface_items = _pick_int(
        "max_surface_items", "FRONTIER_RADAR_MAX_SURFACE_ITEMS", DEFAULT_MAX_SURFACE_ITEMS, 1, 10
    )
    days_back = _pick_int("days_back", "FRONTIER_RADAR_DAYS_BACK", DEFAULT_DAYS_BACK, 1, 90)
    http_timeout = _pick_float("http_timeout", "FRONTIER_RADAR_HTTP_TIMEOUT", DEFAULT_HTTP_TIMEOUT, 2.0, 60.0)
    max_workers = _pick_int("max_workers", "FRONTIER_RADAR_MAX_WORKERS", DEFAULT_MAX_WORKERS, 1, 8)

    hardware_tiers = _parse_hardware_tiers(local.get("hardware_tiers"))
    queries = _parse_queries(local.get("queries"))

    raw_watchlist = local.get("watchlist_keywords")
    if isinstance(raw_watchlist, list):
        watchlist = [str(x).strip() for x in raw_watchlist if str(x).strip()]
    else:
        watchlist = ["vllm", "llama.cpp", "mcp", "nvfp4", "mxfp8", "w4a16", "speculative decoding", "coding agent"]

    brief_title_prefix = _pick_str("brief_title_prefix", ("FRONTIER_RADAR_TITLE_PREFIX",), "Frontier AI & Hardware Radar")

    return RadarSettings(
        search_url=search_url,
        llm_url=llm_url,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        llm_profile=llm_profile,
        llm_fallback_profile=llm_fallback_profile,
        llm_effort=llm_effort,
        llm_timeout=llm_timeout,
        llm_max_tokens=llm_max_tokens,
        profiles_file=profiles_file,
        brief_dir=brief_dir,
        state_dir=state_dir,
        state_db_path=state_dir / "state.db",
        kb_db_path=kb_db_path,
        kb_sync_cmd=kb_sync_cmd,
        panel_path=panel_path,
        surface_cmd=surface_cmd,
        high_roi_threshold=high_roi_threshold,
        surface_cooldown_days=surface_cooldown_days,
        max_surface_items=max_surface_items,
        days_back=days_back,
        http_timeout=http_timeout,
        max_workers=max_workers,
        hardware_tiers=hardware_tiers,
        queries=queries,
        watchlist_keywords=watchlist,
        brief_title_prefix=brief_title_prefix,
    )
