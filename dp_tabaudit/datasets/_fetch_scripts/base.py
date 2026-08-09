"""Common download helper for dataset fetch scripts.

Targets `data/raw/<dest_filename>` (relative to repo root). Idempotent: skips
the download when the file already exists with a matching SHA256.
"""
from __future__ import annotations
import hashlib
import urllib.request
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[3]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_to_raw(
    url: str,
    dest_filename: str,
    sha256: Optional[str] = None,
    *,
    timeout: int = 120,
) -> Path:
    """Download `url` to data/raw/<dest_filename>. Skips if SHA matches.

    If `sha256` is provided, the local file is verified after download (and on
    skip). When the SHA does not match, the file is re-downloaded once.
    """
    raw_dir = REPO_ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / dest_filename
    if dest.exists():
        if sha256:
            actual = _sha256(dest)
            if actual == sha256:
                return dest
            print(f"[fetch] SHA mismatch ({actual[:8]} != {sha256[:8]}); re-downloading {dest_filename}")
        else:
            return dest
    print(f"[fetch] downloading {url}\n        -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "dp-tabaudit/0.1 (+research)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    if sha256:
        actual = _sha256(dest)
        if actual != sha256:
            raise RuntimeError(
                f"SHA mismatch after download: expected={sha256} got={actual}"
            )
    return dest
