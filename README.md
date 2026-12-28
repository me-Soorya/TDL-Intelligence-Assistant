# TIA (TDL Intelligence Assistant) — Milestone 1: PDF Ingestion Engine

Local-first document extraction and quality validation foundation for **TIA**, a private AI assistant specialised in **Tally Definition Language (TDL)** targeting **Tally.ERP 9** (*TDL Reference Manual, April 2017*).

> **Milestone 1 scope:** PDF extraction, metadata capture, JSONL export, extraction reporting, quality validation, and synthetic tests only. Semantic chunking, embeddings, vector databases, retrieval, Ollama LLM inference, and chat UI are intentionally deferred to later milestones.

## Local Personal-Use Configuration

- All PDF extraction, validation, and storage run **100% locally**.
- No cloud APIs, external uploads, or automatic OCR services are used.
- Original PDF metadata (title, author, subject, creator, dates) is preserved in extracted records and reports.
- Do not publicly distribute the private knowledge base or extracted manual content.

## Existing Project Structure

```text
TIA (TDL Intelligence Assistant)/
├── app/                     # Reserved for future UI/API
├── document/source/         # Place local TDL Reference Manual PDF here
├── embeddings/              # Reserved for future embeddings
├── ingestion/
│   ├── __init__.py
│   ├── pdf_extractor.py     # Milestone 1: PyMuPDF page extractor CLI & module
│   ├── reporting.py         # Milestone 1: Extraction report builder & writer
│   ├── validate_extraction.py # Milestone 1: Inspection & quality validation CLI
│   ├── chunker.py           # Reserved (empty placeholder)
│   ├── code_extractor.py    # Reserved (empty placeholder)
│   └── structure_parser.py  # Reserved (empty placeholder)
├── knowledge_base/
│   ├── chunks/              # Reserved for Milestone 2+
│   ├── metadata/            # Extraction JSON reports
│   └── raw/                 # Page-level JSONL output (created on run)
├── llm/                     # Reserved for local Ollama integration (Qwen 2.5 Coder 3B)
├── retrieval/               # Reserved for future retrieval
├── tests/
│   ├── fixtures/            # Reproducible synthetic test PDFs
│   ├── generate_synthetic_pdfs.py
│   └── test_pdf_extractor.py
├── requirements.txt
└── README.md
```

## Setup

Using the existing virtual environment (`.venv`):

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Dependency: standalone `pymupdf>=1.24,<2` (no unnecessary frameworks or optional ONNX/LLM extras). Tests use Python's built-in `unittest` module.

## Extracting a PDF

Place your local copy of the manual at:

`document/source/TDL_Reference_Manual_April_2017.pdf`

Then run:

```powershell
.\.venv\Scripts\python.exe -m ingestion.pdf_extractor
```

Default outputs:

- JSONL page records: `knowledge_base/raw/tdl_reference_pages.jsonl`
- Extraction report: `knowledge_base/metadata/tdl_reference_extraction_report.json`

All paths and quality thresholds are configurable:

```powershell
.\.venv\Scripts\python.exe -m ingestion.pdf_extractor `
  --input path\to\manual.pdf `
  --output knowledge_base\raw\tdl_reference_pages.jsonl `
  --report knowledge_base\metadata\tdl_reference_extraction_report.json `
  --min-chars 50 `
  --min-words 10 `
  --image-coverage-threshold 0.25
```

Optional flags: `--pages 1-20`, `--password <pw>` (never written to reports), `--document-id`, `--document-name`, `--edition`, `--product-scope`.

### What Each Page Record Contains

- Metadata: `document_id`, `document_name`, `edition`, `product_scope` (`Tally.ERP 9`), `source_file`, `pdf_metadata`
- Page numbering: `pdf_page_number` (1-based) and `printed_page_number` (strictly conservative header/footer detection, `null` when uncertain — never assumed equal to `pdf_page_number`), plus `printed_page_confidence` and `printed_page_source`
- Text representations:
  - `original_order_text`: PyMuPDF content-stream order (`sort=False`, whitespace preserved, dehyphenation disabled)
  - `sorted_text`: PyMuPDF geometric order (`sort=True`, whitespace preserved, dehyphenation disabled)
  - `extracted_text`: Indentation-preserved, geometrically ordered text reconstructed from span coordinates (handles both intra-block and split monospace TDL blocks without normalizing `@`, `@@`, `#`, `##`, `$`, `$$`, `+`, `;`, `!`, `*`, `_`, or `[Report : My Report]` constructs)
- Layout & font data: `text_blocks` with `bbox`, `lines`, `indent_px`, `indent_spaces`, and per-span `font`, `size`, `flags`, `is_bold`, `is_italic`, `is_monospace`, `color`
- Image & quality flags: `image_count`, `image_coverage_ratio`, `has_images`, `images`, `requires_manual_inspection`, `extraction_status`, `extraction_warnings`

No automatic OCR is ever run. Empty, low-text, image-heavy, or potentially scanned pages are flagged with `requires_manual_inspection: true` and `visual_inspection_recommended_no_ocr`.

## Validating & Inspecting Extraction Output

Inspect a specific page (metadata, text, blocks, font summaries, and diff):

```powershell
.\.venv\Scripts\python.exe -m ingestion.validate_extraction `
  --input knowledge_base\raw\tdl_reference_pages.jsonl `
  --page 3 --metadata --text --blocks --diff
```

List only pages with warnings, suspicious characters, or indentation diagnostics:

```powershell
.\.venv\Scripts\python.exe -m ingestion.validate_extraction --issues-only
```

Additional flags: `--pages 1,3-5`, `--full-spans`, `--diff-extracted`, `--json`.

## Running Synthetic Tests

Regenerate fixtures (optional — already included under `tests/fixtures/`) and run tests:

```powershell
.\.venv\Scripts\python.exe -m tests.generate_synthetic_pdfs
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Known Extraction Limitations

1. **No OCR:** Scanned pages or embedded diagrams/screenshots with text inside images are flagged for manual visual inspection rather than OCR'd.
2. **Heuristic indentation reconstruction:** PDFs encode indentation visually via `x0` positions rather than spaces. Space-width estimation works cleanly for monospace blocks and standard layouts, but unusual proportional fonts, tabs, or multi-column tables can produce imperfect column spacing.
3. **Printed page number detection:** Intentionally conservative; headers/footers with non-standard formatting, rotated margins, or conflicting numbers return `printed_page_number: null`.
4. **Multi-column layouts & complex tables:** Geometric row grouping handles standard single-column manual pages and aligned labels well, but complex nested tables or sidebars may show reading-order differences (`order_divergence_detected`) and should be checked with `validate_extraction.py --diff`.
5. **Font-encoding quirks:** PDFs with broken `ToUnicode` CMap tables can emit replacement characters (`\ufffd`) or private-use glyphs; these are flagged rather than silently rewritten.

## Milestone 4 — Local LLM Integration & Terminal Assistant

TIA connects the hybrid retrieval engine to `qwen2.5-coder:3b` via local Ollama:

```powershell
# Start interactive terminal chat (streaming enabled by default)
.\.venv\Scripts\python.exe -m app.cli

# Single-query test
.\.venv\Scripts\python.exe -m app.cli --query "What is a Collection in TDL? Explain with an example."
```

Interactive commands: `/clear`, `/health`, `/model [name]`, `/paste` (end with `/end`), `/exit`.

Configurable via `TIA_*` environment variables (`TIA_OLLAMA_HOST`, `TIA_LLM_MODEL`, `TIA_EMBED_MODEL`, `TIA_VECTOR_TOP_K`, `TIA_BM25_TOP_K`, `TIA_FINAL_TOP_K`, `TIA_RRF_K`, `TIA_CONTEXT_TOKEN_BUDGET`, `TIA_TEMPERATURE`, `TIA_NUM_PREDICT`, `TIA_MAX_HISTORY_TURNS`, `TIA_STREAMING`).


