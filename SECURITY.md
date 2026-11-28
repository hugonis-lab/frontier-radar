# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` / `main` | Yes |
| `< 0.1.0` | No |

## Threat Model

Frontier Radar is a read-only local research scout. It queries public APIs, an optional loopback SearXNG instance, and an optional local LLM server.

- **SSRF boundary (`frontier_radar/net.py`)**: Public HTTP fetches resolve DNS and pin connections to global IPv4 or IPv6 addresses. Initial requests and redirects reject loopback, RFC1918, CGNAT, link-local, and private tailnet hosts.
- **Outbound query hygiene**: Outbound queries and URLs are checked so local paths, private hostnames, and secrets never leave the host.
- **Local state and command hooks**: Deduplication state lives in `$XDG_STATE_HOME/frontier-radar/state.db` (`0600`). KB deduplication opens SQLite read-only (`?mode=ro`). Optional hooks (`FRONTIER_RADAR_KB_SYNC_CMD`, `FRONTIER_RADAR_SURFACE_CMD`) run operator commands.
- **Untrusted external metadata**: arXiv feeds, HuggingFace manifests, GitHub releases, and SearXNG snippets are untrusted text rendered into briefs and prompts.

## What Counts as a Security Issue

Report issues privately when they involve any of the following:

- **SSRF or redirect bypasses**: External collectors reaching loopback, RFC1918, CGNAT, link-local, or private tailnet hosts via DNS rebinding, IPv6 tricks, or redirects.
- **Command or argument injection**: Untrusted titles, URLs, or release tags injecting shell commands or flags into post-run sync or surfacing hooks.
- **Path traversal or unsafe file writes**: External feed content writing outside `FRONTIER_RADAR_BRIEF_DIR` or `FRONTIER_RADAR_STATE_DIR`, or leaking secrets into briefs and panels.
- **Credential or private data leakage**: API keys, local profile tokens, or private hostnames sent to public APIs or written to logs unredacted.

## Reporting a Vulnerability

Do **not** open a public issue or pull request with exploit payloads, SSRF targets, or real credentials.

- **Upstream repository (GitHub)**: Send a private report via [GitHub Private Vulnerability Reporting](https://github.com/hugonis-lab/frontier-radar/security/advisories/new).
- **Self-hosted Forgejo mirrors**: Contact the maintainers privately instead of opening a public issue. Maintainers coordinate fixes before public disclosure.

Include these details in your report:

1. The affected module or collector (`frontier_radar/net.py`, `collectors.py`, `surface.py`, or another file).
2. Minimal reproduction steps with placeholder values (`example.com`, RFC 5737 `192.0.2.x`, fake keys — never live secrets or private hostnames).
3. Observed vs. expected output, along with your Python version and OS.

## Disclosure Process

- Maintainers aim to reply to private reports within 3 business days.
- Confirmed bugs get regression tests and an entry in [`CHANGELOG.md`](CHANGELOG.md).
- Keep details private until a fix ships or a disclosure date is agreed upon.

## Operational Hygiene Reminders

- Keep local config files and `profiles.json` outside Git with `0600` permissions.
- Keep `FRONTIER_RADAR_SEARCH_URL` on loopback (`127.0.0.1`) and point hooks only at trusted local binaries.
- Never bypass Git hygiene hooks with `git commit --no-verify` or `git push --no-verify`.
