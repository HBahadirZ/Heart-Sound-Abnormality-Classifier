#!/usr/bin/env python3
"""Download PhysioNet CinC 2016 training-a REFERENCE.csv and a range of .wav files.

Full database: https://physionet.org/content/challenge-2016/1.0.0/

Usage (from repo root):
  python scripts/download_physionet_sample.py
  python scripts/download_physionet_sample.py --count 500
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

""" You can change the base URL to download the data from a different folder. """
BASE = "https://physionet.org/files/challenge-2016/1.0.0/training-a"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "training-a"


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "CMPT340-project/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory")
    p.add_argument("--count", type=int, default=25, help="Number of a0001..aNNN .wav files")
    p.add_argument("--skip-reference", action="store_true", help="Do not re-download REFERENCE.csv")
    args = p.parse_args()

    out: Path = args.out
    if not args.skip_reference:
        ref_url = f"{BASE}/REFERENCE.csv"
        ref_path = out / "REFERENCE.csv"
        print(f"Downloading {ref_url} -> {ref_path}")
        fetch(ref_url, ref_path)
        print(f"  wrote {ref_path.stat().st_size} bytes")

    n = max(1, args.count)
    for i in range(1, n + 1):
        name = f"a{i:04d}.wav"
        dest = out / name
        if dest.exists():
            print(f"skip existing {dest.name}")
            continue
        url = f"{BASE}/{name}"
        print(f"Downloading {url}")
        fetch(url, dest)
        print(f"  -> {dest.stat().st_size} bytes")

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
