# Contributing to Frontier Radar

Thank you for contributing to Frontier Radar. This guide covers local setup, tests, CI workflows, code conventions, and pull request expectations.

## Prerequisites

- Python `>= 3.11` (declared in [`pyproject.toml`](pyproject.toml); CI verifies Python 3.11, 3.12, and 3.13)
- Git
- Zero third-party Python packages. Runtime and unit tests use the Python standard library only.

## Local Setup

Clone the repository and make the CLI wrapper executable:

```bash
git clone https://github.com/hugonis-lab/frontier-radar.git
cd frontier-radar
chmod +x bin/frontier-radar
```

Optionally symlink the wrapper into `$HOME/.local/bin` or install in editable mode:

```bash
ln -sf "$PWD/bin/frontier-radar" "$HOME/.local/bin/frontier-radar"
```

Review [`.env.example`](.env.example) to configure `FRONTIER_RADAR_SEARCH_URL`, `FRONTIER_RADAR_LLM_URL`, or XDG state paths outside Git. You can initialize a local config outside the repository with `frontier-radar init-config`.

## Running Tests and Audits

Run the full offline unit test suite and CLI entrypoint check before opening a pull request:

```bash
python3 -m unittest discover -s tests -v
python3 bin/frontier-radar --help >/dev/null
```

Run the strict open-source hygiene audit when `repo-guard` is available:

```bash
repo-guard audit-repo --strict .
```

Both CI workflows in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and [`.forgejo/workflows/ci.yml`](.forgejo/workflows/ci.yml) run these exact test and CLI checks on every push and pull request; the Forgejo workflow also runs `repo-guard audit-repo --strict .`.

## Repository Layout

- `bin/frontier-radar`: standalone CLI entry point
- `frontier_radar/cli.py`: argument parser and subcommands (`init-config`, `check`, `run`, `status`, `history`)
- `frontier_radar/config.py`: 12-Factor environment, XDG config, and profile resolution
- `frontier_radar/collectors.py`: pluggable read-only collector registry (`searxng`, `arxiv`, `huggingface`, `github_releases`, `github_search`, `npm_releases`, `pypi_releases`)
- `frontier_radar/net.py`: SSRF-hardened pinned-IP HTTP GET client and outbound query hygiene guards
- `frontier_radar/vram.py`: `safetensors` and `gguf` metadata VRAM estimator
- `frontier_radar/dedupe.py`: SQLite WAL cooldown ledger and read-only knowledge base deduplication
- `frontier_radar/scoring.py`, `frontier_radar/scout.py`, `frontier_radar/brief.py`, `frontier_radar/surface.py`, `frontier_radar/pipeline.py`: ranking, local LLM synthesis with deterministic fallback, Markdown brief writer, and status panel/surfacing hooks
- `systemd/`: portable `systemd --user` service and daily timer templates
- `tests/`: standard library `unittest` suites

## Style and Hygiene Rules

1. **Standard library only**: Keep `dependencies = []` in [`pyproject.toml`](pyproject.toml). Do not add third-party packages for runtime or unit tests.
2. **Strictly read-only collection**: Collectors must never download model weights, execute remote code, send credentials to public APIs, or mutate remote services.
3. **SSRF and outbound hygiene invariants**: Route external fetches through `frontier_radar/net.py` so pinned global IP validation and query sanitization remain enforced on every hop.
4. **Grounded synthesis and deterministic fallback**: Validate LLM-selected item IDs against collected inputs and preserve full offline operation when no model endpoint is reachable.
5. **12-Factor portability**: Load endpoints, state paths, and surfacing commands from environment variables or `$XDG_CONFIG_HOME`. Never commit personal details, `/home/<user>` paths, private hostnames, LAN/tailnet IPs, `.env` files, or secrets, and never pass `--no-verify`.
6. **Zero emojis**: Keep CLI output, Markdown briefs, status panel JSON, and documentation free of Unicode emojis.
7. **Changelog discipline**: Record user-visible additions, changes, and fixes under `## [Unreleased]` in [`CHANGELOG.md`](CHANGELOG.md).

## Pull Requests

1. Create a focused branch from `main` for one logical change.
2. Write concise Conventional Commit subjects (for example, `fix(net): reject link-local IPv6 redirect hops` or `test(vram): cover sharded safetensors index headers`).
3. Add or update unit tests covering any new collector, scoring rule, or bug fix.
4. Confirm `python3 -m unittest discover -s tests -v`, `python3 bin/frontier-radar --help`, and `repo-guard audit-repo --strict .` exit `0`.
5. Contributions are licensed under the MIT License in [`LICENSE`](LICENSE).

## Security and Community

- Report vulnerabilities privately according to [`SECURITY.md`](SECURITY.md).
- Follow the community standards in [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
