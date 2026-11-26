#!/usr/bin/env python3
"""Build paper + figure manifests from local PMC JATS XML files.

Example:
    PYTHONPATH=src python scripts/build_manifest.py \
        --xml-dir data/raw/pmc_xml \
        --image-dir data/raw/pmc_images \
        --out-dir data/processed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurolens.ingest.pmc import parse_pmc_article


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml-dir", default="data/raw/pmc_xml")
    parser.add_argument("--image-dir", default="data/raw/pmc_images")
    parser.add_argument("--out-dir", default="data/processed")
    args = parser.parse_args()

    xml_dir = Path(args.xml_dir)
    image_dir = Path(args.image_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(xml_dir.glob("*.xml"))
    if not xml_files:
        raise SystemExit(f"No XML files found in {xml_dir}")

    papers = []
    figures = []
    for xml_path in xml_files:
        paper = parse_pmc_article(xml_path, image_dir=image_dir)
        papers.append(paper.to_dict())
        figures.extend(figure.to_dict() for figure in paper.figures)
        print(f"{paper.paper_id}: {len(paper.figures)} figures")

    (out_dir / "papers.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in papers) + "\n",
        encoding="utf-8",
    )
    (out_dir / "figures.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in figures) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(papers)} papers and {len(figures)} figures to {out_dir}")


if __name__ == "__main__":
    main()
