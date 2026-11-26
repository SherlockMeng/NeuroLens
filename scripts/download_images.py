#!/usr/bin/env python3
"""Download figure images from the PMC Open Access S3 bucket.

Uses the 2026 PMC Cloud Service layout:
  https://pmc-oa-opendata.s3.amazonaws.com/PMCxxxxx.1/<image>

The script resolves the article version from S3, lists its objects, and
downloads only the hrefs referenced by the local manifest.
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

S3 = "https://pmc-oa-opendata.s3.amazonaws.com"


def _get(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "NeuroLens/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _version_prefix(pmcid: str) -> str:
    url = f"{S3}/?list-type=2&prefix={urllib.parse.quote(pmcid + '.')}&delimiter=/"
    root = ET.fromstring(_get(url))
    prefixes = [item.text for item in root.iter() if item.tag.endswith("Prefix") and item.text]
    if not prefixes:
        raise FileNotFoundError(f"No S3 article prefix for {pmcid}")
    return sorted(prefixes)[-1]


def _objects(prefix: str) -> Dict[str, str]:
    url = f"{S3}/?list-type=2&prefix={urllib.parse.quote(prefix)}"
    root = ET.fromstring(_get(url))
    objects = {}
    for item in root.iter():
        if not item.tag.endswith("Contents"):
            continue
        key = next((child.text for child in item if child.tag.endswith("Key")), None)
        if key:
            objects[key.rsplit("/", 1)[-1]] = key
    return objects


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/figures.jsonl")
    parser.add_argument("--out-dir", default="data/raw/pmc_images")
    args = parser.parse_args()

    figures = [
        json.loads(line)
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_paper: Dict[str, List[dict]] = {}
    for figure in figures:
        by_paper.setdefault(figure["paper_id"], []).append(figure)

    output = Path(args.out_dir)
    downloaded = 0
    missing = 0
    for pmcid, items in sorted(by_paper.items()):
        try:
            prefix = _version_prefix(pmcid)
            objects = _objects(prefix)
        except Exception as exc:
            print(f"{pmcid}: failed to list S3 objects: {exc}")
            missing += len(items)
            continue

        for item in items:
            hrefs = item.get("metadata", {}).get("graphic_hrefs", [])
            if not hrefs:
                print(f"{item['figure_id']}: no graphic href")
                missing += 1
                continue
            key = objects.get(hrefs[0])
            if not key:
                print(f"{item['figure_id']}: missing {hrefs[0]} in S3")
                missing += 1
                continue
            target = output / pmcid / hrefs[0]
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.stat().st_size > 0:
                print(f"{item['figure_id']}: exists")
                downloaded += 1
                continue
            try:
                data = _get(f"{S3}/{urllib.parse.quote(key, safe='/')}")
                target.write_bytes(data)
                print(f"{item['figure_id']}: {len(data)} bytes -> {target}")
                downloaded += 1
            except Exception as exc:
                print(f"{item['figure_id']}: download failed: {exc}")
                missing += 1

    print(f"Downloaded/present: {downloaded}; missing: {missing}")


if __name__ == "__main__":
    main()
