# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial `frontier-radar` daily AI, hardware, release, and research paper scout.
- Forgejo and GitHub Actions CI workflows.
- Unit tests for brief generation and output surface modules.
- Root open-source community and security policies (`CONTRIBUTING.md`, `SECURITY.md`, and `CODE_OF_CONDUCT.md`).
- Root repository agent contract (`AGENTS.md`) capturing invariants, Tier-0 status, verification commands, and strict `repo-guard` hygiene rules.
- Branch coverage configuration (`[tool.coverage.run]` and `[tool.coverage.report]` with `fail_under = 80`) in `pyproject.toml`, `coverage` dev extra, `Makefile` (`make test`, `make coverage`), CI coverage floor gates in `.github/workflows/ci.yml` and `.forgejo/workflows/ci.yml`, and expanded unit tests for `frontier_radar.scoring` and `frontier_radar.vram`.

### Fixed
- Calibrated scoring diversity, SearXNG categories, arXiv identifier prefixes, and surface formatting.
- Keyed LLM synthesis by canonical reference and persisted overflow deduplication state.
