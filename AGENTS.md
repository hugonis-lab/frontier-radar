# Frontier Radar Agent Contract

Zero-cost daily scout for local AI models, quantization releases, runtime updates, and research papers backed by loopback SearXNG, direct public API lanes, two-layer SQLite/KB deduplication, and local LLM synthesis with deterministic fallback.

Repo-local invariants that are not obvious from reading a single file. Update this file in the same commit whenever an invariant changes.

## 1. Zero Runtime Dependencies

Keep `dependencies = []` in [`pyproject.toml`](pyproject.toml). Every module under `frontier_radar/`, `bin/frontier-radar`, and `tests/` must run on Python `>= 3.11` standard library only.

**Why:** Frontier Radar executes unattended from a daily `systemd --user` timer where zero third-party packages eliminate dependency drift and supply-chain exposure.

## 2. Strictly Read-Only Collection & SSRF Boundary

- Collectors registered in `frontier_radar/collectors.py` (`COLLECTOR_REGISTRY`) must remain strictly read-only: never download model weights, execute remote code, transmit credentials to public APIs, or mutate remote services.
- Route all external HTTP fetches through `frontier_radar/net.py` so pinned global-IP SSRF validation and outbound query sanitization stay enforced on every hop.
- Open local knowledge-base SQLite databases strictly read-only (`?mode=ro`) in `frontier_radar/dedupe.py`.

**Why:** Automated daily scouting queries untrusted public feeds alongside local KB indexes; strict read-only and SSRF boundaries prevent network pivoting or KB corruption.

## 3. Grounded Synthesis & Deterministic Offline Fallback

- Validate all LLM-selected item IDs against the grounded collected shortlist in `frontier_radar/scout.py`.
- Preserve full offline operation with deterministic fallback synthesis whenever no local OpenAI-compatible endpoint is reachable.
- Write Markdown briefs and `$XDG_STATE_HOME/frontier-radar/state.db` (`0600`) atomically outside the Git working tree.

**Why:** Unattended runs must remain accurate and reliable even during local inference maintenance without hallucinating URLs or dirtying the repository.

## 4. Tier-0 Autonomy & Verification Status

- **Tier-0 (safe, reversible local execution):** Unit tests, CLI smoke checks, `--dry-run` checks, and strict `repo-guard` hygiene audits run completely offline with zero external network calls or state mutations. Live scheduled runs are strictly read-only collection plus local atomic brief output.
- **Externally gated:** Public repository pushes and any outbound publishing of generated briefs require explicit operator approval.

## 5. 12-Factor, Privacy & Zero-Emoji Hygiene

- Load search URLs, LLM endpoints, profile paths, state directories, and surfacing commands strictly from environment variables documented in [`.env.example`](.env.example) or `$XDG_CONFIG_HOME` (`0600`).
- Never commit `.env` files, machine-local configs, personal names, hardcoded user home directory paths, private hostnames, tailnet domains, private LAN IPs, or secrets.
- Keep CLI output, Markdown briefs, status panel JSON, and documentation free of Unicode emojis, and never bypass Git hooks with `--no-verify`.
- Record user-visible additions, changes, and fixes under `## [Unreleased]` in [`CHANGELOG.md`](CHANGELOG.md), and follow [`CONTRIBUTING.md`](CONTRIBUTING.md).

**Why:** Keeps Frontier Radar clean, portable, and ready for open-source distribution under strict automated audits.

## Verification

Run the offline unit test suite, CLI smoke check, and strict hygiene audit (matching `.forgejo/workflows/ci.yml`, `.github/workflows/ci.yml`, and `CONTRIBUTING.md`):

```bash
python3 -m unittest discover -s tests -v
python3 bin/frontier-radar --help >/dev/null
repo-guard audit-repo --strict .
```
