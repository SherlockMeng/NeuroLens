# Data contract

This directory is local-only. Do not commit raw figures, PDFs, or API outputs.

## Source

v0 uses the **PMC Open Access subset** and its JATS XML, because JATS usually gives us:

- article metadata
- `<fig>` elements
- figure labels and captions
- `<graphic>` references to the image file

Start with the six-paper pilot in [`candidates.csv`](candidates.csv), verify alignment by hand, then scale to 30–50 papers / 100–200 figures. Distinguish **all figure records** from **fMRI brain-map figures**; `brain_map_figures.csv` is the manually audited subset.

Do **not** use patient data, DICOM, or raw NIfTI volumes in v0.

## Download figures

The pilot XMLs are local. Figure images can be downloaded from the PMC Open Access S3 bucket:

```bash
PYTHONPATH=src python scripts/download_images.py \
  --manifest data/processed/figures.jsonl \
  --out-dir data/raw/pmc_images
```

Images stay local and are ignored by git. Each paper gets its own subdirectory to avoid filename collisions.

## Enrich figures

After `figures.jsonl` and images exist:

```bash
PYTHONPATH=src python scripts/extract_ocr.py
PYTHONPATH=src python scripts/extract_panels.py
```

`extract_ocr.py` writes `ocr.jsonl` and adds `ocr_text` / `ocr_blocks` to each
figure. `extract_panels.py` writes conservative panel crops under
`data/raw/panels/` and adds `panels` metadata. Re-running `build_manifest.py`
resets these enrichment fields.

## Layout

```text
data/
  raw/
    pmc_xml/        # one JATS XML per paper
    pmc_images/     # figure images referenced by the XML
  processed/
    figures.jsonl   # one FigureRecord per line; see src/neurolens/schema.py
    papers.jsonl    # one PaperRecord per line
  index/
    figures.faiss
    figure_ids.json
  eval/
    questions.jsonl # 30 questions, gold figure IDs, answerability
  candidates.csv    # pilot paper list with licenses and figure counts
  brain_map_figures.csv # manually audited fMRI brain-map subset
```

## Figure manifest fields

Each `FigureRecord` includes:

- `figure_id` — stable ID, e.g. `PMC1234567_fig_2`
- `paper_id` — PMC ID
- `image_path` — local path
- `caption`
- `context` — nearby paragraph / results text
- `title`, `year`, `doi`, `source_url`, `license`
- `metadata` — arbitrary fields such as panel labels or keywords

## Licensing

Record the license for every paper. Do not redistribute figures in the repository; link to the source and keep local copies for analysis only. A public demo should show thumbnails only where the license permits it, or link back to PMC.
