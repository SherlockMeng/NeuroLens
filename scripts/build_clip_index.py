#!/usr/bin/env python3
"""Build CLIP image + caption embeddings for the pilot manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neurolens.retrieve.clip import CLIPEmbedder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/figures.jsonl")
    parser.add_argument("--out", default="data/index/clip_pilot.npz")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    args = parser.parse_args()

    figures = [
        json.loads(line)
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    missing = [item["figure_id"] for item in figures if not Path(item["image_path"]).exists()]
    if missing:
        raise SystemExit(f"Missing images: {missing}")

    embedder = CLIPEmbedder(args.model)
    image_embeddings = embedder.embed_images([item["image_path"] for item in figures])
    caption_texts = [
        " ".join([item.get("title", ""), item.get("caption", "")]).strip() for item in figures
    ]
    caption_embeddings = embedder.embed_texts(caption_texts)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        ids=np.array([item["figure_id"] for item in figures]),
        image_embeddings=image_embeddings,
        caption_embeddings=caption_embeddings,
    )
    print(f"Wrote {out}: {len(figures)} images, dim={image_embeddings.shape[1]}")


if __name__ == "__main__":
    main()
