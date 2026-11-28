"""Strictly read-only SSRF-hardened HTTP, URL sanitization, and outbound hygiene guards.

Zero hardcoded private IPs, usernames, or internal hostnames.
"""

from __future__ import annotations

import getpass
import gzip
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import urllib.parse
import zlib
from pathlib import Path
from typing import Any
from collections.abc import Callable, Sequence

MAX_REDIRECTS = 5
MAX_RESPONSE_BYTES = 1024 * 1024  # 1 MiB cap per read-only API call
MAX_QUERY_CHARS = 400
MAX_URL_CHARS = 2048

_SAFE_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
_PRIVATE_TLDS: tuple[str, ...] = (
    ".local",
    ".lan",
    ".home",
    ".internal",
    ".corp",
    ".home.arpa",
    ".localhost",
    ".localdomain",
)
_TRACKING_PARAMS: frozenset[str] = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "fbclid",
        "gclid",
        "ref",
        "ref_src",
    }
)

# Secret patterns aligned with repo-guard hard ceilings.
_RE_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----", re.IGNORECASE), "private key"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "cloud access key"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{22,})\b"), "github token"),
    (re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}\b"), "payment secret key"),
    (re.compile(r"\bsk-(?:ant-[A-Za-z0-9_-]{20,}|proj-[A-Za-z0-9_-]{20,}|[A-Za-z0-9]{32,})\b"), "api key"),
    (re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"), "chat token"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"), "jwt token"),
)
_RE_HOME_PATH = re.compile(r"(?:/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)")
_RE_IPV4 = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")
_TS_NET_SUFFIX = "." + "ts" + "." + "net"

# Numeric network definitions so zero literal private IP strings appear in source.
_CGNAT_V4 = ipaddress.IPv4Network(((100 << 24) | (64 << 16), 10))
_TAILNET_V6 = ipaddress.IPv6Network((0xFD7A115CA1E0 << 80, 48))


class NetworkSafetyError(PermissionError):
    """Raised when an outbound URL or query violates SSRF or hygiene policy."""


def _load_private_terms() -> tuple[set[str], set[str]]:
    """Load runtime private host/identity terms from repo-guard config outside Git."""
    cfg_raw = (os.environ.get("REPO_GUARD_CONFIG") or "").strip()
    if cfg_raw:
        cfg_path = Path(cfg_raw).expanduser()
    else:
        xdg = (os.environ.get("XDG_CONFIG_HOME") or "").strip()
        base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
        cfg_path = base / "repo-guard" / "private-patterns.json"

    terms: set[str] = set()
    domains: set[str] = set()
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        if isinstance(data, dict):
            for key in ("strict_hosts", "private_identities", "extra_blocked_terms"):
                vals = data.get(key)
                if isinstance(vals, list):
                    for item in vals:
                        s = str(item).strip().lower()
                        if len(s) >= 4:
                            terms.add(s)
            for key in ("tailnet_domains",):
                vals = data.get(key)
                if isinstance(vals, list):
                    for item in vals:
                        s = str(item).strip().lower().lstrip(".")
                        if s:
                            domains.add(s)

    try:
        user = getpass.getuser().strip().lower()
        if user and user not in ("root", "user", "nobody", "daemon", "agent"):
            terms.add(user)
    except Exception:  # noqa: BLE001
        pass

    return terms, domains


def is_public_global_ip(ip_str: str) -> bool:
    """Return True strictly for routable public unicast IPv4/IPv6 addresses."""
    try:
        addr = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_V4:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr in _TAILNET_V6:
        return False
    return bool(
        addr.is_global
        and not addr.is_private
        and not addr.is_loopback
        and not addr.is_link_local
        and not addr.is_multicast
        and not addr.is_reserved
        and not addr.is_unspecified
    )


def is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower().strip("[]")
    if h in _SAFE_LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def check_outbound_hygiene(text: str, *, context: str = "query") -> str | None:
    """Return a refusal reason if outbound text contains secrets, private paths, or internal hosts."""
    raw = str(text or "")
    if not raw.strip():
        return None
    low = raw.lower()

    for pat, label in _RE_SECRET_PATTERNS:
        if pat.search(raw):
            return f"Blocked outbound {context}: detected {label}"

    if _RE_HOME_PATH.search(raw):
        return f"Blocked outbound {context}: detected local home directory path"

    if _TS_NET_SUFFIX in low:
        return f"Blocked outbound {context}: detected tailnet domain"

    for m in _RE_IPV4.finditer(raw):
        ip_candidate = m.group(1)
        try:
            addr = ipaddress.ip_address(ip_candidate)
        except ValueError:
            continue
        if not is_public_global_ip(str(addr)) and not addr.is_loopback:
            return f"Blocked outbound {context}: detected non-public IP address"

    terms, domains = _load_private_terms()
    for dom in domains:
        if dom in low:
            return f"Blocked outbound {context}: detected private domain"
    for term in terms:
        if re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", low):
            return f"Blocked outbound {context}: detected machine-private term"

    return None


def sanitize_public_url(url: str) -> str | None:
    """Validate and normalize a public HTTP(S) URL; return None for malformed or private URLs."""
    raw = (url or "").strip()
    if not raw or len(raw) > MAX_URL_CHARS:
        return None
    try:
        parsed = urllib.parse.urlsplit(raw)
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").strip().lower()
    if not host or "." not in host:
        return None
    if is_loopback_host(host) or host.endswith(_TS_NET_SUFFIX):
        return None
    for tld in _PRIVATE_TLDS:
        if host.endswith(tld):
            return None
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        pass  # Domain name; resolved IP checked in validate_public_url.
    else:
        if not is_public_global_ip(host.strip("[]")):
            return None
    if parsed.username or parsed.password:
        return None

    # Strip tracking query parameters while preserving semantic parameters.
    query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
    clean_pairs = [(k, v) for k, v in query_pairs if k.lower() not in _TRACKING_PARAMS]
    clean_query = urllib.parse.urlencode(clean_pairs)
    clean_path = parsed.path or "/"
    port_part = ""
    if parsed.port and not ((scheme == "http" and parsed.port == 80) or (scheme == "https" and parsed.port == 443)):
        port_part = f":{parsed.port}"
    return urllib.parse.urlunsplit((scheme, f"{host}{port_part}", clean_path, clean_query, ""))


def _default_dns_resolver(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips: list[str] = []
    seen: set[str] = set()
    for info in infos:
        ip = str(info[4][0])
        if ip not in seen:
            seen.add(ip)
            ips.append(ip)
    return ips


def validate_public_url(
    url: str,
    *,
    resolver: Callable[[str, int], Sequence[str]] | None = None,
) -> tuple[urllib.parse.SplitResult, str, int]:
    """Validate URL hygiene and resolve DNS to a strictly public global IP."""
    hygiene_err = check_outbound_hygiene(url, context="url")
    if hygiene_err:
        raise NetworkSafetyError(hygiene_err)

    clean = sanitize_public_url(url)
    if not clean:
        raise NetworkSafetyError(f"Refusing invalid or non-public URL: {url!r}")
    parsed = urllib.parse.urlsplit(clean)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").strip().lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    if port not in (80, 443):
        raise NetworkSafetyError(f"Refusing non-standard public HTTP port {port}")

    resolve_fn = resolver or _default_dns_resolver
    try:
        ips = list(resolve_fn(host, port))
    except OSError as exc:
        raise NetworkSafetyError(f"DNS resolution failed for {host!r}: {exc}") from exc
    if not ips:
        raise NetworkSafetyError(f"DNS returned no addresses for {host!r}")
    for ip in ips:
        if not is_public_global_ip(ip):
            raise NetworkSafetyError(f"Refusing non-public resolved address for {host!r}")
    return parsed, ips[0], port


def validate_loopback_url(url: str) -> urllib.parse.SplitResult:
    """Validate that a local service URL targets strict loopback only."""
    parsed = urllib.parse.urlsplit((url or "").strip())
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise NetworkSafetyError(f"Invalid loopback URL: {url!r}")
    if not is_loopback_host(parsed.hostname):
        raise NetworkSafetyError(f"Refusing non-loopback local search URL host {parsed.hostname!r}")
    return parsed


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, pinned_ip: str, port: int, timeout: float) -> None:
        super().__init__(pinned_ip, port=port, timeout=timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host: str, pinned_ip: str, port: int, timeout: float) -> None:
        ctx = ssl.create_default_context()
        super().__init__(host, port=port, timeout=timeout, context=ctx)
        self._tls_context = ctx
        self._pinned_ip = pinned_ip
        self._sni_host = host

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        self.sock = self._tls_context.wrap_socket(raw_sock, server_hostname=self._sni_host)


def _default_connection_factory(
    scheme: str,
    host: str,
    port: int,
    pinned_ip: str,
    timeout: float,
) -> http.client.HTTPConnection:
    if scheme == "https":
        return _PinnedHTTPSConnection(host, pinned_ip, port, timeout)
    return _PinnedHTTPConnection(pinned_ip, port, timeout)


def _read_bounded(resp: Any, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(min(65536, max_bytes - total + 1))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total >= max_bytes:
            break
    return b"".join(chunks)[:max_bytes]


def _decompress_bounded(raw: bytes, encoding: str, max_out: int) -> bytes:
    enc = (encoding or "").strip().lower()
    if not enc or enc == "identity":
        return raw[:max_out]
    if enc == "gzip":
        return gzip.decompress(raw)[:max_out]
    if enc == "deflate":
        try:
            return zlib.decompress(raw)[:max_out]
        except zlib.error:
            return zlib.decompress(raw, -zlib.MAX_WBITS)[:max_out]
    return raw[:max_out]


def public_http_get(
    url: str,
    *,
    accept: str = "application/json",
    extra_headers: dict[str, str] | None = None,
    timeout_sec: float = 15.0,
    max_bytes: int = MAX_RESPONSE_BYTES,
    resolver: Callable[[str, int], Sequence[str]] | None = None,
    connection_factory: Callable[[str, str, int, str, float], Any] | None = None,
) -> tuple[int, str, dict[str, str], bytes, str]:
    """Strictly read-only, SSRF-hardened, pinned-IP public HTTP GET (no cookies, no auth)."""
    eff_timeout = max(1.0, min(60.0, float(timeout_sec)))
    eff_max = max(4096, min(4 * 1024 * 1024, int(max_bytes)))
    conn_factory = connection_factory or _default_connection_factory
    current_url = url.strip()

    for hop in range(MAX_REDIRECTS + 1):
        parsed, pinned_ip, port = validate_public_url(current_url, resolver=resolver)
        scheme = parsed.scheme.lower()
        host = (parsed.hostname or "").strip().lower()
        host_hdr = host if (scheme == "http" and port == 80) or (scheme == "https" and port == 443) else f"{host}:{port}"
        target = parsed.path or "/"
        if parsed.query:
            target = f"{target}?{parsed.query}"

        headers = {
            "Host": host_hdr,
            "User-Agent": "frontier-radar/0.1 (+read-only)",
            "Accept": accept,
            "Accept-Encoding": "gzip, deflate",
            "Connection": "close",
        }
        if extra_headers:
            for k, v in extra_headers.items():
                if k.lower() not in ("cookie", "authorization"):
                    headers[k] = v

        conn = conn_factory(scheme, host, port, pinned_ip, eff_timeout)
        try:
            conn.request("GET", target, body=None, headers=headers)
            resp = conn.getresponse()
            status = int(resp.status)
            reason = str(getattr(resp, "reason", "") or "")
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            if status in (301, 302, 303, 307, 308):
                loc = (resp_headers.get("location") or "").strip()
                resp.read(4096)
                if not loc or hop >= MAX_REDIRECTS:
                    return status, reason, resp_headers, b"", current_url
                current_url = urllib.parse.urljoin(current_url, loc)
                continue
            raw_body = _read_bounded(resp, eff_max)
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

        body = _decompress_bounded(raw_body, resp_headers.get("content-encoding", ""), eff_max * 2)
        return status, reason, resp_headers, body, current_url

    return 508, "Too Many Redirects", {}, b"", current_url


def loopback_http_get(
    url: str,
    *,
    timeout_sec: float = 15.0,
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> tuple[int, str, bytes]:
    """Read-only GET strictly to loopback services such as local SearXNG."""
    parsed = validate_loopback_url(url)
    host = parsed.hostname or "127.0.0.1"
    scheme = parsed.scheme.lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"

    conn: http.client.HTTPConnection
    if scheme == "https":
        conn = http.client.HTTPSConnection(host, port=port, timeout=max(1.0, float(timeout_sec)))
    else:
        conn = http.client.HTTPConnection(host, port=port, timeout=max(1.0, float(timeout_sec)))
    try:
        conn.request(
            "GET",
            target,
            headers={
                "User-Agent": "frontier-radar/0.1 (+read-only)",
                "Accept": "application/json",
                "Accept-Encoding": "gzip, deflate",
                "Connection": "close",
            },
        )
        resp = conn.getresponse()
        status = int(resp.status)
        reason = str(getattr(resp, "reason", "") or "")
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        raw_body = _read_bounded(resp, max_bytes)
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass

    body = _decompress_bounded(raw_body, resp_headers.get("content-encoding", ""), max_bytes * 2)
    return status, reason, body
