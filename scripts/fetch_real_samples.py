"""Helper script to download official public manufacturer catalog PDFs for local regression testing."""

from __future__ import annotations

import urllib.request
from pathlib import Path

SAMPLES: dict[str, str] = {
    "maxon_re35.pdf": "https://www.maxongroup.com/medias/sys_master/root/8888169398302/EN-21-151.pdf",
    "faulhaber_2342_cr.pdf": "https://www.faulhaber.com/fileadmin/Import/Media/EN_2342_CR_DFF.pdf",
}


def main() -> None:
    target_dir = Path(__file__).resolve().parent.parent / "samples" / "real"
    target_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in SAMPLES.items():
        dest = target_dir / filename
        if dest.is_file():
            print(f"[skip] {dest.name} already exists")
            continue
        print(f"[fetch] {url} -> {dest}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "datasheet-to-sim/0.2"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = resp.read()
            if not payload.startswith(b"%PDF-"):
                raise ValueError(f"Downloaded response is not a valid PDF (missing %PDF- magic header; got {payload[:16]!r})")
            dest.write_bytes(payload)
            print(f"[ok] saved {dest.name} ({dest.stat().st_size:,} bytes)")
        except Exception as exc:
            print(f"[warn] Could not download {filename}: {exc}")
            print(f"       Please download manually from the manufacturer portal and save to: {dest}")


if __name__ == "__main__":
    main()
