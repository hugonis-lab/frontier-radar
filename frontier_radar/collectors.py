"""Pluggable, strictly read-only radar collectors across SearXNG, arXiv, HF, GitHub, npm, and PyPI."""

from __future__ import annotations

import concurrent.futures
import json
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, UTC
from typing import Any
from collections.abc import Callable

from .config import RadarSettings
from .models import QuerySpec, RadarItem
from .net import (
    NetworkSafetyError,
    check_outbound_hygiene,
    loopback_http_get,
    public_http_get,
    sanitize_public_url,
)
from .vram import classify_hardware_tiers, estimate_model_vram_gb, max_supported_vram_gb

_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_RE_ARXIV_ID = re.compile(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}|[a-z-]+/[0-9]{7})(?:v\d+)?", re.IGNORECASE)
_RE_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")

CollectorFn = Callable[[QuerySpec, RadarSettings, datetime], list[RadarItem]]
COLLECTOR_REGISTRY: dict[str, CollectorFn] = {}


def register_collector(lane: str, fn: CollectorFn) -> None:
    """Register a custom collector lane function."""
    COLLECTOR_REGISTRY[lane.strip().lower()] = fn


def _clean_text(text: str, max_len: int = 320) -> str:
    compact = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(compact) > max_len:
        return compact[: max_len - 3].rstrip() + "..."
    return compact


def _extract_date(raw: str) -> str:
    m = _RE_DATE.search(str(raw or ""))
    return m.group(1) if m else ""


def _is_within_days(date_str: str, now_utc: datetime, days_back: int) -> bool:
    if not date_str:
        return True
    try:
        dt = datetime.strptime(date_str[:10], "%Y-%m-%d").replace(tzinfo=UTC)
    except ValueError:
        return True
    cutoff = now_utc - timedelta(days=max(1, int(days_back)))
    return dt >= cutoff.replace(hour=0, minute=0, second=0, microsecond=0)


def collect_searxng(spec: QuerySpec, settings: RadarSettings, now_utc: datetime) -> list[RadarItem]:
    """Query loopback SearXNG JSON API with strict URL hygiene filtering."""
    search_url = settings.search_url
    if not search_url:
        return []
    hygiene_err = check_outbound_hygiene(spec.query, context="searxng query")
    if hygiene_err:
        raise NetworkSafetyError(hygiene_err)

    time_range = str(spec.extra.get("time_range") or "").strip()
    categories = str(spec.extra.get("categories") or "").strip()

    def _fetch(tr: str) -> list[dict[str, Any]]:
        params: dict[str, str] = {"q": spec.query, "format": "json"}
        if tr in ("day", "week", "month", "year"):
            params["time_range"] = tr
        if categories:
            params["categories"] = categories
        url = f"{search_url.rstrip('/')}/search?{urllib.parse.urlencode(params)}"
        status, reason, body = loopback_http_get(url, timeout_sec=settings.http_timeout)
        if status >= 400:
            raise RuntimeError(f"SearXNG returned HTTP {status} {reason}".strip())
        data = json.loads(body.decode("utf-8", errors="replace"))
        rows = data.get("results") if isinstance(data, dict) else []
        return rows if isinstance(rows, list) else []

    def _parse(rows: list[dict[str, Any]]) -> list[RadarItem]:
        out: list[RadarItem] = []
        seen_urls: set[str] = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            clean_url = sanitize_public_url(str(row.get("url") or ""))
            if not clean_url or clean_url in seen_urls:
                continue
            seen_urls.add(clean_url)
            title = _clean_text(str(row.get("title") or ""), 160)
            if not title:
                continue
            published = _extract_date(str(row.get("publishedDate") or row.get("pubdate") or ""))
            if published and not _is_within_days(published, now_utc, max(settings.days_back, 30)):
                continue
            engines = row.get("engines")
            engine_str = (
                ",".join(str(e) for e in engines[:3])
                if isinstance(engines, list)
                else str(row.get("engine") or "searxng")
            )
            snippet = _clean_text(str(row.get("content") or ""), 300)
            m_arxiv = _RE_ARXIV_ID.search(clean_url)
            canonical_id = f"arxiv:{m_arxiv.group(1).lower()}" if m_arxiv else f"url:{clean_url.lower()}"
            out.append(
                RadarItem(
                    canonical_id=canonical_id,
                    lane="searxng",
                    topic=spec.topic,
                    title=title,
                    url=clean_url,
                    published=published,
                    summary=snippet,
                    source_meta=f"searxng:{engine_str}",
                    tags=["web", spec.topic],
                )
            )
            if len(out) >= spec.limit:
                break
        return out

    items = _parse(_fetch(time_range))
    # Many self-hosted SearXNG engines return 0 results with strict time_range filters; retry once unfiltered.
    if not items and time_range:
        items = _parse(_fetch(""))
    return items


def collect_arxiv(spec: QuerySpec, settings: RadarSettings, now_utc: datetime) -> list[RadarItem]:
    """Query direct arXiv Atom API sorted by submittedDate descending."""
    hygiene_err = check_outbound_hygiene(spec.query, context="arxiv query")
    if hygiene_err:
        raise NetworkSafetyError(hygiene_err)

    search_q = spec.query.strip()
    cats = spec.extra.get("categories")
    if isinstance(cats, list) and cats:
        cat_expr = " OR ".join(f"cat:{str(c).strip()}" for c in cats if str(c).strip())
        if cat_expr:
            search_q = f"({search_q}) AND ({cat_expr})"

    params = urllib.parse.urlencode(
        {
            "search_query": search_q,
            "start": "0",
            "max_results": str(min(25, max(spec.limit * 2, spec.limit))),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    api_url = f"https://export.arxiv.org/api/query?{params}"
    status, reason, _hdrs, body, _final = public_http_get(
        api_url,
        accept="application/atom+xml, application/xml, text/xml",
        timeout_sec=settings.http_timeout,
    )
    if status >= 400:
        raise RuntimeError(f"arXiv API returned HTTP {status} {reason}".strip())

    root = ET.fromstring(body.decode("utf-8", errors="replace"))
    items: list[RadarItem] = []
    days_window = int(spec.extra.get("days_back") or settings.days_back)

    for entry in root.findall("atom:entry", _ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
        title = _clean_text(entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "", 180)
        summary = _clean_text(entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or "", 320)
        published = _extract_date(entry.findtext("atom:published", default="", namespaces=_ATOM_NS) or "")
        if not raw_id or not title:
            continue
        if published and not _is_within_days(published, now_utc, days_window):
            continue
        canonical_url = raw_id.replace("http://arxiv.org/", "https://arxiv.org/")
        clean_url = sanitize_public_url(canonical_url)
        if not clean_url:
            continue
        m_id = _RE_ARXIV_ID.search(clean_url)
        base_id = m_id.group(1).lower() if m_id else clean_url.lower()
        authors = [
            _clean_text(a.findtext("atom:name", default="", namespaces=_ATOM_NS) or "", 60)
            for a in entry.findall("atom:author", _ATOM_NS)
        ]
        authors = [a for a in authors if a]
        primary_el = entry.find("arxiv:primary_category", _ATOM_NS)
        primary_cat = str(primary_el.attrib.get("term") or "").strip() if primary_el is not None else ""
        auth_prefix = f"{', '.join(authors[:3])}{' et al.' if len(authors) > 3 else ''}: " if authors else ""

        items.append(
            RadarItem(
                canonical_id=f"arxiv:{base_id}",
                lane="arxiv",
                topic=spec.topic,
                title=title,
                url=clean_url,
                published=published,
                summary=_clean_text(auth_prefix + summary, 320),
                source_meta=f"arxiv:{primary_cat or 'paper'}",
                tags=[t for t in ("arxiv", primary_cat.lower(), spec.topic) if t],
                metrics={"authors_count": len(authors), "primary_category": primary_cat},
            )
        )
        if len(items) >= spec.limit:
            break
    return items


def collect_huggingface(spec: QuerySpec, settings: RadarSettings, now_utc: datetime) -> list[RadarItem]:
    """Query direct HuggingFace Hub models API with exact safetensors/GGUF VRAM fit classification."""
    hygiene_err = check_outbound_hygiene(spec.query, context="huggingface query")
    if hygiene_err:
        raise NetworkSafetyError(hygiene_err)

    sort_key = str(spec.extra.get("sort") or "lastModified").strip()
    if sort_key not in ("lastModified", "likes", "downloads", "trendingScore"):
        sort_key = "lastModified"
    fetch_limit = min(40, max(spec.limit * 3, 15))
    params = [
        ("search", spec.query),
        ("limit", str(fetch_limit)),
        ("sort", sort_key),
        ("direction", "-1"),
        ("expand[]", "safetensors"),
        ("expand[]", "gguf"),
        ("expand[]", "likes"),
        ("expand[]", "downloads"),
        ("expand[]", "lastModified"),
        ("expand[]", "tags"),
        ("expand[]", "pipeline_tag"),
    ]
    api_url = f"https://huggingface.co/api/models?{urllib.parse.urlencode(params)}"
    status, reason, _hdrs, body, _final = public_http_get(
        api_url,
        accept="application/json",
        timeout_sec=settings.http_timeout,
    )
    if status >= 400:
        raise RuntimeError(f"HuggingFace API returned HTTP {status} {reason}".strip())

    rows = json.loads(body.decode("utf-8", errors="replace"))
    if not isinstance(rows, list):
        return []

    days_window = int(spec.extra.get("days_back") or settings.days_back)
    max_cap_gb = max_supported_vram_gb(settings.hardware_tiers)
    require_fit = bool(spec.extra.get("require_hardware_fit", True))
    min_likes = int(spec.extra.get("min_likes") or 0)
    min_downloads = int(spec.extra.get("min_downloads") or 0)

    items: list[RadarItem] = []
    for entry in rows:
        if not isinstance(entry, dict):
            continue
        repo_id = str(entry.get("id") or entry.get("modelId") or "").strip()
        if not repo_id:
            continue
        modified = _extract_date(str(entry.get("lastModified") or ""))
        if modified and not _is_within_days(modified, now_utc, days_window):
            continue
        likes = int(entry.get("likes") or 0)
        downloads = int(entry.get("downloads") or 0)
        if likes < min_likes and downloads < min_downloads:
            continue
        tags = [str(t) for t in (entry.get("tags") or []) if isinstance(t, str)]
        vram_gb, vram_src = estimate_model_vram_gb(
            repo_id,
            tags=tags,
            safetensors=entry.get("safetensors") if isinstance(entry.get("safetensors"), dict) else None,
            gguf=entry.get("gguf") if isinstance(entry.get("gguf"), dict) else None,
        )
        matched_tiers = classify_hardware_tiers(vram_gb, settings.hardware_tiers)
        if require_fit and vram_gb is not None and vram_gb > max_cap_gb:
            continue

        clean_url = sanitize_public_url(f"https://huggingface.co/{repo_id}")
        if not clean_url:
            continue
        pipe = str(entry.get("pipeline_tag") or "").strip()
        vram_label = f"~{vram_gb:.1f}GB ({vram_src})" if vram_gb is not None else "size unknown"
        tier_label = ", ".join(matched_tiers) if matched_tiers else "unclassified"
        interesting_tags = [t for t in tags if not t.startswith(("arxiv:", "region:", "base_model:", "license:"))][:6]
        summary = f"Est. weights {vram_label}; fits: {tier_label}. Downloads: {downloads}, Likes: {likes}."
        if interesting_tags:
            summary += f" Tags: {', '.join(interesting_tags)}."

        items.append(
            RadarItem(
                canonical_id=f"hf:{repo_id.lower()}",
                lane="huggingface",
                topic=spec.topic,
                title=repo_id,
                url=clean_url,
                published=modified,
                summary=_clean_text(summary, 320),
                source_meta=f"hf:{pipe or 'model'} | {downloads} dl | {likes} likes",
                tags=["huggingface", spec.topic] + [t.lower() for t in matched_tiers],
                metrics={"downloads": downloads, "likes": likes, "pipeline_tag": pipe},
                vram_gb=vram_gb,
                vram_source=vram_src,
                matched_tiers=matched_tiers,
            )
        )
        if len(items) >= spec.limit:
            break
    return items


def collect_github_releases(spec: QuerySpec, settings: RadarSettings, now_utc: datetime) -> list[RadarItem]:
    """Query direct GitHub Releases API for one owner/repo."""
    repo = spec.query.strip().strip("/")
    if "/" not in repo or len(repo.split("/")) != 2:
        raise ValueError(f"github_releases query must be 'owner/repo', got {repo!r}")
    hygiene_err = check_outbound_hygiene(repo, context="github repo")
    if hygiene_err:
        raise NetworkSafetyError(hygiene_err)

    api_url = f"https://api.github.com/repos/{repo}/releases?per_page={min(10, max(1, spec.limit))}"
    status, reason, _hdrs, body, _final = public_http_get(
        api_url,
        accept="application/vnd.github+json",
        extra_headers={"X-GitHub-Api-Version": "2022-11-28"},
        timeout_sec=settings.http_timeout,
    )
    if status == 404:
        return []
    if status >= 400:
        raise RuntimeError(f"GitHub releases API for {repo} returned HTTP {status} {reason}".strip())

    rows = json.loads(body.decode("utf-8", errors="replace"))
    if not isinstance(rows, list):
        return []

    days_window = int(spec.extra.get("days_back") or max(settings.days_back, 30))
    include_prerelease = bool(spec.extra.get("include_prerelease", False))
    latest_only = bool(spec.extra.get("latest_only", True))
    max_take = 1 if latest_only else spec.limit
    items: list[RadarItem] = []

    for rel in rows:
        if not isinstance(rel, dict) or rel.get("draft"):
            continue
        if rel.get("prerelease") and not include_prerelease:
            continue
        tag = str(rel.get("tag_name") or "").strip()
        if not tag:
            continue
        published = _extract_date(str(rel.get("published_at") or rel.get("created_at") or ""))
        if published and not _is_within_days(published, now_utc, days_window):
            continue
        html_url = sanitize_public_url(str(rel.get("html_url") or f"https://github.com/{repo}/releases/tag/{tag}"))
        if not html_url:
            continue
        rel_name = _clean_text(str(rel.get("name") or ""), 120)
        title = f"{repo} {tag}" + (f" ({rel_name})" if rel_name and tag.lower() not in rel_name.lower() else "")
        body_snip = _clean_text(re.sub(r"[#`*>\[\]]+", " ", str(rel.get("body") or "")), 300)
        items.append(
            RadarItem(
                canonical_id=f"ghrel:{repo.lower()}@{tag.lower()}",
                lane="github_releases",
                topic=spec.topic,
                title=title,
                url=html_url,
                published=published,
                summary=body_snip or f"Release {tag} published for {repo}.",
                source_meta=f"github-release:{repo}",
                tags=["release", "github", repo.split("/")[-1].lower(), spec.topic],
                metrics={"repo": repo, "tag": tag, "prerelease": bool(rel.get("prerelease"))},
            )
        )
        if len(items) >= max_take:
            break
    return items


def collect_github_search(spec: QuerySpec, settings: RadarSettings, now_utc: datetime) -> list[RadarItem]:
    """Query direct GitHub repository search API sorted by recent update."""
    hygiene_err = check_outbound_hygiene(spec.query, context="github search query")
    if hygiene_err:
        raise NetworkSafetyError(hygiene_err)

    params = urllib.parse.urlencode(
        {
            "q": spec.query,
            "sort": str(spec.extra.get("sort") or "updated"),
            "order": "desc",
            "per_page": str(min(15, max(1, spec.limit))),
        }
    )
    api_url = f"https://api.github.com/search/repositories?{params}"
    status, reason, _hdrs, body, _final = public_http_get(
        api_url,
        accept="application/vnd.github+json",
        extra_headers={"X-GitHub-Api-Version": "2022-11-28"},
        timeout_sec=settings.http_timeout,
    )
    if status >= 400:
        raise RuntimeError(f"GitHub search API returned HTTP {status} {reason}".strip())

    data = json.loads(body.decode("utf-8", errors="replace"))
    raw_items = data.get("items") if isinstance(data, dict) else []
    if not isinstance(raw_items, list):
        return []

    days_window = int(spec.extra.get("days_back") or settings.days_back)
    min_stars = int(spec.extra.get("min_stars") or 5)
    items: list[RadarItem] = []

    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        full_name = str(entry.get("full_name") or "").strip()
        stars = int(entry.get("stargazers_count") or 0)
        if not full_name or stars < min_stars:
            continue
        pushed = _extract_date(str(entry.get("pushed_at") or entry.get("updated_at") or ""))
        if pushed and not _is_within_days(pushed, now_utc, days_window):
            continue
        html_url = sanitize_public_url(str(entry.get("html_url") or f"https://github.com/{full_name}"))
        if not html_url:
            continue
        lang = str(entry.get("language") or "").strip()
        desc = _clean_text(str(entry.get("description") or ""), 280)
        items.append(
            RadarItem(
                canonical_id=f"ghrepo:{full_name.lower()}",
                lane="github_search",
                topic=spec.topic,
                title=full_name,
                url=html_url,
                published=pushed,
                summary=desc or f"GitHub repository {full_name} ({stars} stars).",
                source_meta=f"github:{lang or 'repo'} | {stars} stars",
                tags=["github", spec.topic] + ([lang.lower()] if lang else []),
                metrics={"stars": stars, "language": lang, "repo": full_name},
            )
        )
        if len(items) >= spec.limit:
            break
    return items


def collect_npm_releases(spec: QuerySpec, settings: RadarSettings, now_utc: datetime) -> list[RadarItem]:
    """Query direct npm registry metadata for a package's latest release."""
    pkg = spec.query.strip()
    hygiene_err = check_outbound_hygiene(pkg, context="npm package")
    if hygiene_err:
        raise NetworkSafetyError(hygiene_err)

    encoded = urllib.parse.quote(pkg, safe="")
    api_url = f"https://registry.npmjs.org/{encoded}"
    status, reason, _hdrs, body, _final = public_http_get(
        api_url,
        accept="application/json",
        timeout_sec=settings.http_timeout,
    )
    if status == 404:
        return []
    if status >= 400:
        raise RuntimeError(f"npm registry API for {pkg} returned HTTP {status} {reason}".strip())

    data = json.loads(body.decode("utf-8", errors="replace"))
    if not isinstance(data, dict):
        return []
    dist_tags_raw = data.get("dist-tags")
    dist_tags = dist_tags_raw if isinstance(dist_tags_raw, dict) else {}
    latest = str(dist_tags.get("latest") or "").strip()
    if not latest:
        return []
    times_raw = data.get("time")
    times = times_raw if isinstance(times_raw, dict) else {}
    published = _extract_date(str(times.get(latest) or times.get("modified") or ""))
    days_window = int(spec.extra.get("days_back") or max(settings.days_back, 30))
    if published and not _is_within_days(published, now_utc, days_window):
        return []
    desc = _clean_text(str(data.get("description") or ""), 280)
    npm_url = sanitize_public_url(f"https://www.npmjs.com/package/{pkg}")
    if not npm_url:
        return []
    return [
        RadarItem(
            canonical_id=f"npm:{pkg.lower()}@{latest.lower()}",
            lane="npm_releases",
            topic=spec.topic,
            title=f"{pkg}@{latest}",
            url=npm_url,
            published=published,
            summary=desc or f"npm package {pkg} latest version {latest}.",
            source_meta=f"npm:v{latest}",
            tags=["release", "npm", spec.topic],
            metrics={"package": pkg, "version": latest},
        )
    ]


def collect_pypi_releases(spec: QuerySpec, settings: RadarSettings, now_utc: datetime) -> list[RadarItem]:
    """Query direct PyPI JSON API for a package's latest release."""
    pkg = spec.query.strip()
    hygiene_err = check_outbound_hygiene(pkg, context="pypi package")
    if hygiene_err:
        raise NetworkSafetyError(hygiene_err)

    api_url = f"https://pypi.org/pypi/{urllib.parse.quote(pkg, safe='')}/json"
    status, reason, _hdrs, body, _final = public_http_get(
        api_url,
        accept="application/json",
        timeout_sec=settings.http_timeout,
    )
    if status == 404:
        return []
    if status >= 400:
        raise RuntimeError(f"PyPI API for {pkg} returned HTTP {status} {reason}".strip())

    data = json.loads(body.decode("utf-8", errors="replace"))
    if not isinstance(data, dict):
        return []
    info_raw = data.get("info")
    info = info_raw if isinstance(info_raw, dict) else {}
    ver = str(info.get("version") or "").strip()
    if not ver:
        return []
    urls_raw = data.get("urls")
    urls = urls_raw if isinstance(urls_raw, list) else []
    upload_time = ""
    for u in urls:
        if isinstance(u, dict) and u.get("upload_time_iso_8601"):
            upload_time = str(u["upload_time_iso_8601"])
            break
    published = _extract_date(upload_time)
    days_window = int(spec.extra.get("days_back") or max(settings.days_back, 30))
    if published and not _is_within_days(published, now_utc, days_window):
        return []
    pkg_url = sanitize_public_url(str(info.get("package_url") or f"https://pypi.org/project/{pkg}/"))
    if not pkg_url:
        return []
    summary = _clean_text(str(info.get("summary") or ""), 280)
    return [
        RadarItem(
            canonical_id=f"pypi:{pkg.lower()}@{ver.lower()}",
            lane="pypi_releases",
            topic=spec.topic,
            title=f"{pkg} {ver}",
            url=pkg_url,
            published=published,
            summary=summary or f"PyPI package {pkg} release {ver}.",
            source_meta=f"pypi:v{ver}",
            tags=["release", "pypi", spec.topic],
            metrics={"package": pkg, "version": ver},
        )
    ]


# Register built-in collectors.
register_collector("searxng", collect_searxng)
register_collector("arxiv", collect_arxiv)
register_collector("huggingface", collect_huggingface)
register_collector("github_releases", collect_github_releases)
register_collector("github_search", collect_github_search)
register_collector("npm_releases", collect_npm_releases)
register_collector("pypi_releases", collect_pypi_releases)


def collect_all(
    settings: RadarSettings,
    *,
    lanes: set[str] | None = None,
    now_utc: datetime | None = None,
) -> tuple[list[RadarItem], dict[str, int], dict[str, list[str]]]:
    """Execute configured collector specs concurrently with per-lane error isolation."""
    now = now_utc or datetime.now(UTC)
    selected_specs = [
        spec
        for spec in settings.queries
        if (lanes is None or spec.lane in lanes)
    ]

    lane_counts: dict[str, int] = {}
    lane_errors: dict[str, list[str]] = {}
    collected: list[RadarItem] = []

    def _run_one(spec: QuerySpec) -> tuple[QuerySpec, list[RadarItem], str | None]:
        fn = COLLECTOR_REGISTRY.get(spec.lane)
        if fn is None:
            return spec, [], f"Unknown collector lane: {spec.lane!r}"
        try:
            return spec, fn(spec, settings, now), None
        except Exception as exc:  # noqa: BLE001
            return spec, [], f"{type(exc).__name__}: {exc}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, settings.max_workers)) as pool:
        futures = [pool.submit(_run_one, spec) for spec in selected_specs]
        for fut in concurrent.futures.as_completed(futures):
            spec, items, err = fut.result()
            if err:
                lane_errors.setdefault(spec.lane, []).append(f"[{spec.query[:60]}] {err}")
            else:
                lane_counts[spec.lane] = lane_counts.get(spec.lane, 0) + len(items)
                collected.extend(items)

    return collected, lane_counts, lane_errors
