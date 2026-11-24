# Frontier Radar

Zero-cost daily scout for local AI models, quantization releases, runtime updates, and research papers, backed by loopback SearXNG, direct public API lanes, and local LLM synthesis.

Built with Python 3.11+ stdlib only (zero pip dependencies) and strict 12-Factor separation between portable code and machine-local hardware config.

## What It Does

- **Multi-lane read-only collection** via a pluggable collector registry (`COLLECTOR_REGISTRY`):
  - `searxng`: loopback-only SearXNG JSON API with strict public-URL sanitization.
  - `arxiv`: direct Atom API sorted by `submittedDate` descending within a configurable recency window.
  - `huggingface`: direct Hub API with `safetensors` and `gguf` metadata parsing to estimate weight VRAM footprints (`<=16GB`, `<=24GB`, `<=48GB` dual-GPU envelopes).
  - `github_releases` and `github_search`: direct GitHub REST release and repository lanes.
  - `npm_releases` and `pypi_releases`: direct package registry version checks.
- **Two-layer deduplication**:
  - Persistent SQLite WAL state ledger (`$XDG_STATE_HOME/frontier-radar/state.db`, mode `0600`) tracks canonical IDs, normalized URLs, and per-item surfacing cooldowns.
  - Read-only knowledge base deduplication (`?mode=ro` against local SQLite FTS5 KB such as `vega-kb`) skips URLs, arXiv IDs, model repos, and exact versioned releases already documented.
- **Zero-cost local LLM synthesis with deterministic fallback**:
  - Sends a compact JSON shortlist to any local OpenAI-compatible `/v1/chat/completions` endpoint (directly or resolved via `$XDG_CONFIG_HOME/local-agents/profiles.json`), validates all returned item IDs against the grounded input, and falls back deterministically when offline.
- **Actionable briefs and calm surfacing**:
  - Atomically writes concise Markdown briefs with YAML frontmatter to `$FRONTIER_RADAR_BRIEF_DIR/YYYY-MM-DD-frontier-radar.md` and triggers `vega-kb sync` for immediate hybrid indexing.
  - Publishes a read-first status panel JSON (`panel.schema.json` compatible, zero emojis) and optionally invokes a cooldown-gated surfacing command only when new candidates clear the high-ROI score threshold.

## Security & Read-Only Invariants

- Strictly read-only: never downloads model weights, executes external code, sends cookies/credentials to public APIs, or mutates remote services.
- SSRF-hardened pinned-IP HTTP GET validates public global IPv4/IPv6 addresses on every hop and refuses loopback, RFC1918, CGNAT, link-local, and tailnet destinations for external fetches.
- Outbound query and URL hygiene checks prevent private paths, secrets, and machine-local terms from leaving the host.

## Installation

```bash
chmod +x bin/frontier-radar
ln -sf "$PWD/bin/frontier-radar" "$HOME/.local/bin/frontier-radar"
```

Generate a machine-local config outside Git (mode `0600`):

```bash
frontier-radar init-config
frontier-radar check
```

## Configuration

All runtime settings resolve in priority order: CLI flags, environment variables (documented in [`.env.example`](.env.example)), `$XDG_CONFIG_HOME/frontier-radar/config.json`, and portable defaults.

Key environment variables:

| Variable | Purpose | Default |
| --- | --- | --- |
| `FRONTIER_RADAR_SEARCH_URL` | Loopback SearXNG base URL (`off` disables) | `http://127.0.0.1:8880` |
| `FRONTIER_RADAR_LLM_PROFILE` | Local chat profile name in `profiles.json` | `tactical` |
| `FRONTIER_RADAR_LLM_URL` | Direct OpenAI-compatible `/v1` base URL override | unset |
| `FRONTIER_RADAR_BRIEF_DIR` | Directory for daily Markdown briefs | `$HOME/Documents/research/radar` |
| `FRONTIER_RADAR_STATE_DIR` | SQLite deduplication state directory | `$XDG_STATE_HOME/frontier-radar` |
| `FRONTIER_RADAR_KB_DB_PATH` | Read-only SQLite KB path for deduplication | `$XDG_STATE_HOME/vega-kb/kb.db` |
| `FRONTIER_RADAR_KB_SYNC_CMD` | Command run after writing a brief (`off` disables) | `vega-kb sync --json` |
| `FRONTIER_RADAR_PANEL_PATH` | Read-first status panel JSON path (`off` disables) | `$XDG_STATE_HOME/vega/panels/11-radar.json` |
| `FRONTIER_RADAR_SURFACE_CMD` | Optional cooldown-gated command for high-ROI alerts | unset |
| `FRONTIER_RADAR_HIGH_ROI_THRESHOLD` | Minimum score (`0-100`) for high-ROI surfacing | `78` |

## Daily Systemd User Timer (06:30 America/Chicago)

Install the bundled generic systemd user units:

```bash
mkdir -p "$HOME/.config/systemd/user"
cp systemd/frontier-radar.{service,timer} "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user enable --now frontier-radar.timer
systemctl --user list-timers frontier-radar.timer
```

## CLI Usage

```bash
frontier-radar check
frontier-radar run --dry-run --json
frontier-radar run
frontier-radar status
frontier-radar history --limit 10
```

## Extending With Custom Collectors

Register additional read-only lanes in Python via `frontier_radar.collectors.register_collector(name, fn)`.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
