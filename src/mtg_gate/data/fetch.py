"""Download and cache source data with version/date stamps.

Every downloaded file is recorded in ``data/raw/manifest.json`` with its source
URL, fetch time, SHA-256, and a source-specific version string (the CR
effective-date stamp, or Scryfall's ``updated_at``). Files are fetched by
script at build time and never committed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urljoin

import httpx

DATA_DIR = Path(os.environ.get("MTG_GATE_DATA_DIR", "data"))
RAW_DIR = DATA_DIR / "raw"
MANIFEST = RAW_DIR / "manifest.json"

CR_INDEX_URL = "https://magic.wizards.com/en/rules"
SCRYFALL_BULK_URL = "https://api.scryfall.com/bulk-data"
SCRYFALL_TYPES = ("oracle_cards", "rulings")


def _headers() -> dict[str, str]:
    # Scryfall requires an identifying User-Agent and an Accept header.
    return {
        "User-Agent": os.environ.get("MTG_GATE_USER_AGENT", "mtg-gate-eval/0.1"),
        "Accept": "application/json;q=0.9,*/*;q=0.8",
    }


@dataclass
class ManifestEntry:
    name: str
    path: str
    url: str
    version: str
    fetched_at: str
    sha256: str
    bytes: int


def load_manifest() -> dict[str, ManifestEntry]:
    if not MANIFEST.exists():
        return {}
    raw = json.loads(MANIFEST.read_text())
    return {k: ManifestEntry(**v) for k, v in raw.items()}


def _save_manifest(entries: dict[str, ManifestEntry]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({k: asdict(v) for k, v in entries.items()}, indent=2))


def _download(client: httpx.Client, url: str, dest: Path) -> tuple[str, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    n = 0
    with client.stream("GET", url) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
                h.update(chunk)
                n += len(chunk)
    tmp.replace(dest)
    return h.hexdigest(), n


def _record(entries: dict[str, ManifestEntry], name: str, dest: Path, url: str,
            version: str, sha: str, size: int) -> ManifestEntry:
    e = ManifestEntry(name=name, path=str(dest), url=url, version=version,
                      fetched_at=datetime.now(timezone.utc).isoformat(),
                      sha256=sha, bytes=size)
    entries[name] = e
    _save_manifest(entries)
    return e


def find_cr_txt_url(html: str, base: str = CR_INDEX_URL) -> tuple[str, str]:
    """Return (url, yyyymmdd stamp) of the newest Comprehensive Rules TXT link."""
    links = re.findall(r'(?:href=")?([^"\s>]*MagicCompRules[^"<>]*?(\d{8})\.txt)', html)
    if not links:
        raise RuntimeError("No Comprehensive Rules .txt link found on the rules page")
    url, stamp = max(links, key=lambda t: t[1])
    url = urljoin(base, url)
    # The published URL contains a literal space; percent-encode the path only.
    scheme, rest = url.split("://", 1)
    host, _, path = rest.partition("/")
    return f"{scheme}://{host}/{quote(path)}", stamp


def fetch_comprehensive_rules(client: httpx.Client, force: bool = False) -> ManifestEntry:
    entries = load_manifest()
    html = client.get(CR_INDEX_URL).text
    url, stamp = find_cr_txt_url(html)
    dest = RAW_DIR / f"MagicCompRules_{stamp}.txt"
    cur = entries.get("comprehensive_rules")
    if cur and cur.version == stamp and Path(cur.path).exists() and not force:
        return cur
    sha, size = _download(client, url, dest)
    return _record(entries, "comprehensive_rules", dest, url, stamp, sha, size)


def fetch_scryfall_bulk(client: httpx.Client, kind: str, force: bool = False) -> ManifestEntry:
    entries = load_manifest()
    listing = client.get(SCRYFALL_BULK_URL).json()["data"]
    item = next((d for d in listing if d["type"] == kind), None)
    if item is None:
        raise RuntimeError(f"Scryfall bulk type {kind!r} not found")
    # Scryfall now serves gzipped JSONL; keep a fallback for the older JSON field.
    url = item.get("jsonl_download_uri") or item["download_uri"]
    version = item["updated_at"]
    suffix = ".jsonl.gz" if url.endswith(".jsonl.gz") else Path(url).suffix
    dest = RAW_DIR / f"scryfall_{kind}{suffix}"
    cur = entries.get(f"scryfall_{kind}")
    if cur and cur.version == version and Path(cur.path).exists() and not force:
        return cur
    sha, size = _download(client, url, dest)
    return _record(entries, f"scryfall_{kind}", dest, url, version, sha, size)


def fetch_all(force: bool = False) -> dict[str, ManifestEntry]:
    with httpx.Client(headers=_headers(), follow_redirects=True, timeout=120) as client:
        fetch_comprehensive_rules(client, force=force)
        for kind in SCRYFALL_TYPES:
            fetch_scryfall_bulk(client, kind, force=force)
    return load_manifest()
