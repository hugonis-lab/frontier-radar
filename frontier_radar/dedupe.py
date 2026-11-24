"""Deduplication against persistent SQLite state and read-only local knowledge base (vega-kb)."""

from __future__ import annotations

import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .models import RadarItem, ScoredItem
from .net import sanitize_public_url

_RE_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize_url(url: str) -> str:
    clean = sanitize_public_url(url) or (url or "").strip()
    return clean.rstrip("/").lower()


def normalize_title(title: str) -> str:
    return _RE_NON_ALNUM.sub(" ", (title or "").lower()).strip()


def merge_duplicate_items(items: list[RadarItem]) -> list[RadarItem]:
    """Deduplicate items collected across multiple lanes within a single run.

    Prefers direct API lanes (github_releases, npm_releases, pypi_releases, huggingface, arxiv)
    over generic web search snippets when canonical IDs or normalized URLs collide.
    """
    lane_priority = {
        "github_releases": 6,
        "npm_releases": 6,
        "pypi_releases": 6,
        "huggingface": 5,
        "arxiv": 5,
        "github_search": 4,
        "searxng": 1,
    }
    by_key: dict[str, RadarItem] = {}
    url_to_key: dict[str, str] = {}

    for item in items:
        cid = item.canonical_id.lower()
        nurl = normalize_url(item.url)
        existing_key = cid if cid in by_key else url_to_key.get(nurl)
        if existing_key is None:
            by_key[cid] = item
            if nurl:
                url_to_key[nurl] = cid
            continue

        prev = by_key[existing_key]
        prev_prio = lane_priority.get(prev.lane, 0)
        new_prio = lane_priority.get(item.lane, 0)
        if new_prio > prev_prio or (new_prio == prev_prio and len(item.summary) > len(prev.summary)):
            merged_tags = sorted(set(prev.tags) | set(item.tags))
            item.tags = merged_tags
            by_key[existing_key] = item
        else:
            prev.tags = sorted(set(prev.tags) | set(item.tags))
        if nurl:
            url_to_key[nurl] = existing_key

    return list(by_key.values())


class RadarStateStore:
    """SQLite WAL state store for seen items, surfacing cooldowns, and run history."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(self.db_path), timeout=15.0)
        self._con.row_factory = sqlite3.Row
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute("PRAGMA busy_timeout=10000")
        self._init_schema()
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    def _init_schema(self) -> None:
        self._con.executescript(
            """
            CREATE TABLE IF NOT EXISTS seen_items (
                canonical_id TEXT PRIMARY KEY,
                normalized_url TEXT NOT NULL,
                title_norm TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                lane TEXT NOT NULL,
                topic TEXT NOT NULL,
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                last_score REAL NOT NULL DEFAULT 0.0,
                reported_in_brief TEXT NOT NULL DEFAULT '',
                surfaced_at TEXT NOT NULL DEFAULT '',
                surface_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_seen_url ON seen_items(normalized_url);
            CREATE INDEX IF NOT EXISTS idx_seen_title ON seen_items(title_norm);

            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_date TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT NOT NULL,
                collected_total INTEGER NOT NULL,
                novel_count INTEGER NOT NULL,
                high_roi_count INTEGER NOT NULL,
                scout_mode TEXT NOT NULL,
                scout_model TEXT NOT NULL,
                brief_path TEXT NOT NULL,
                surfaced_count INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        self._con.commit()

    def close(self) -> None:
        try:
            self._con.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> RadarStateStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def is_previously_reported(self, item: RadarItem) -> str:
        """Return brief path/marker if item was already reported in a prior radar brief."""
        cid = item.canonical_id.lower()
        nurl = normalize_url(item.url)
        row = self._con.execute(
            """
            SELECT reported_in_brief FROM seen_items
            WHERE (canonical_id = ? OR normalized_url = ?) AND reported_in_brief != ''
            LIMIT 1
            """,
            (cid, nurl),
        ).fetchone()
        if row and row["reported_in_brief"]:
            return str(row["reported_in_brief"])
        return ""

    def can_surface(self, canonical_id: str, cooldown_days: int, now_utc: datetime | None = None) -> bool:
        now = now_utc or datetime.now(timezone.utc)
        row = self._con.execute(
            "SELECT surfaced_at FROM seen_items WHERE canonical_id = ?",
            (canonical_id.lower(),),
        ).fetchone()
        if not row or not row["surfaced_at"]:
            return True
        try:
            last = datetime.fromisoformat(str(row["surfaced_at"]))
            if last.tzinfo is None:
                last = last.replace(tzinfo=timezone.utc)
        except ValueError:
            return True
        return (now - last) >= timedelta(days=max(1, int(cooldown_days)))

    def record_reported(
        self,
        scored_items: list[ScoredItem],
        brief_ref: str,
        *,
        now_utc: datetime | None = None,
    ) -> None:
        now_iso = (now_utc or datetime.now(timezone.utc)).replace(microsecond=0).isoformat()
        for s in scored_items:
            it = s.item
            cid = it.canonical_id.lower()
            nurl = normalize_url(it.url)
            tnorm = normalize_title(it.title)
            self._con.execute(
                """
                INSERT INTO seen_items (
                    canonical_id, normalized_url, title_norm, title, url, lane, topic,
                    first_seen_at, last_seen_at, last_score, reported_in_brief
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(canonical_id) DO UPDATE SET
                    last_seen_at = excluded.last_seen_at,
                    last_score = excluded.last_score,
                    reported_in_brief = CASE
                        WHEN seen_items.reported_in_brief = '' THEN excluded.reported_in_brief
                        ELSE seen_items.reported_in_brief
                    END
                """,
                (cid, nurl, tnorm, it.title, it.url, it.lane, it.topic, now_iso, now_iso, float(s.score), brief_ref),
            )
        self._con.commit()

    def mark_surfaced(self, canonical_ids: list[str], *, now_utc: datetime | None = None) -> None:
        if not canonical_ids:
            return
        now_iso = (now_utc or datetime.now(timezone.utc)).replace(microsecond=0).isoformat()
        for cid in canonical_ids:
            self._con.execute(
                """
                UPDATE seen_items
                SET surfaced_at = ?, surface_count = surface_count + 1
                WHERE canonical_id = ?
                """,
                (now_iso, cid.lower()),
            )
        self._con.commit()

    def record_run(
        self,
        *,
        run_date: str,
        started_at: str,
        finished_at: str,
        collected_total: int,
        novel_count: int,
        high_roi_count: int,
        scout_mode: str,
        scout_model: str,
        brief_path: str,
        surfaced_count: int,
    ) -> None:
        self._con.execute(
            """
            INSERT INTO runs (
                run_date, started_at, finished_at, collected_total, novel_count,
                high_roi_count, scout_mode, scout_model, brief_path, surfaced_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_date,
                started_at,
                finished_at,
                int(collected_total),
                int(novel_count),
                int(high_roi_count),
                scout_mode,
                scout_model,
                brief_path,
                int(surfaced_count),
            ),
        )
        self._con.commit()

    def recent_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        rows = self._con.execute(
            "SELECT * FROM runs ORDER BY id DESC LIMIT ?",
            (max(1, min(100, int(limit))),),
        ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        total_seen = int(self._con.execute("SELECT COUNT(*) FROM seen_items").fetchone()[0])
        reported = int(self._con.execute("SELECT COUNT(*) FROM seen_items WHERE reported_in_brief != ''").fetchone()[0])
        surfaced = int(self._con.execute("SELECT COUNT(*) FROM seen_items WHERE surface_count > 0").fetchone()[0])
        total_runs = int(self._con.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
        last_run = self._con.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        return {
            "total_seen": total_seen,
            "total_reported": reported,
            "total_surfaced": surfaced,
            "total_runs": total_runs,
            "last_run": dict(last_run) if last_run else None,
        }


class VegaKBDeduplicator:
    """Read-only deduplication against local vega-kb SQLite FTS5 knowledge base."""

    def __init__(self, kb_db_path: Path | None) -> None:
        self.kb_db_path = kb_db_path
        self._docs: list[tuple[str, str, str]] = []  # (rel, title_norm, body_lower)
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self.kb_db_path is None or not self.kb_db_path.is_file():
            return
        uri = f"file:{self.kb_db_path}?mode=ro"
        con: sqlite3.Connection | None = None
        try:
            con = sqlite3.connect(uri, uri=True, timeout=5.0)
            # Load compact rel/title/body from docs + docs_fts (fast for local KBs of hundreds of docs).
            has_fts = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='docs_fts'"
            ).fetchone()
            rows = None
            if has_fts:
                # Prefer exact vega-kb schema: docs(id, rel, title, summary) + docs_fts(rowid, title, summary, content, tags).
                for sql in (
                    """
                    SELECT d.rel, d.title, COALESCE(f.content, d.summary, '')
                    FROM docs d
                    LEFT JOIN docs_fts f ON f.rowid = d.id
                    """,
                    """
                    SELECT d.rel, d.title, COALESCE(f.body, d.summary, '')
                    FROM docs d
                    LEFT JOIN docs_fts f ON f.path = d.path
                    """,
                ):
                    try:
                        rows = con.execute(sql).fetchall()
                        break
                    except sqlite3.Error:
                        continue
            if rows is None:
                rows = con.execute("SELECT rel, title, COALESCE(summary, '') FROM docs").fetchall()
            for rel, title, body in rows:
                self._docs.append((str(rel or ""), normalize_title(str(title or "")), str(body or "").lower()))
        except sqlite3.Error:
            self._docs = []
        finally:
            if con is not None:
                try:
                    con.close()
                except Exception:  # noqa: BLE001
                    pass

    @property
    def doc_count(self) -> int:
        self._load()
        return len(self._docs)

    def find_match(self, item: RadarItem) -> str:
        """Return relative KB doc path if item is already covered in vega-kb, else empty string."""
        self._load()
        if not self._docs:
            return ""

        nurl = normalize_url(item.url)
        cid = item.canonical_id.lower()
        tnorm = normalize_title(item.title)

        # Build exact high-precision match needles per lane to avoid false-positive suppression.
        arxiv_id = cid.split("arxiv:", 1)[1] if cid.startswith("arxiv:") else ""
        hf_repo = cid.split("hf:", 1)[1] if cid.startswith("hf:") else ""
        gh_repo = ""
        gh_tag = ""
        if cid.startswith("ghrel:") and "@" in cid:
            gh_repo, gh_tag = cid.split("ghrel:", 1)[1].split("@", 1)
        npm_pkg = ""
        npm_ver = ""
        if cid.startswith("npm:") and "@" in cid:
            npm_pkg, npm_ver = cid.split("npm:", 1)[1].rsplit("@", 1)

        for rel, doc_title_norm, body_low in self._docs:
            # 1. Exact URL already cited in KB
            if nurl and nurl in body_low:
                return rel
            # 2. Exact arXiv paper ID already cited in KB
            if arxiv_id and arxiv_id in body_low:
                return rel
            # 3. Exact versioned GitHub release (both repo and exact tag in same doc)
            if gh_repo and gh_tag and gh_repo in body_low and gh_tag in body_low:
                return rel
            # 4. Exact versioned npm release (both package and exact version in same doc)
            if npm_pkg and npm_ver and npm_pkg in body_low and npm_ver in body_low:
                return rel
            # 5. Exact HuggingFace repo ID already documented in KB
            if hf_repo and hf_repo in body_low:
                return rel
            # 6. Near-exact title match (for long paper/article titles >= 28 chars)
            if len(tnorm) >= 28 and (tnorm == doc_title_norm or tnorm in body_low):
                return rel

        return ""
