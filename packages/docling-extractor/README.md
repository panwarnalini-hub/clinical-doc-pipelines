# Docling Extractor

Structured document extraction with Docling v2, stable output records, and resilient PDF fallbacks.

**Release candidate:** 2.0.0. The source package is staged on the `release/docling-extractor-2.0.0` branch; it has not yet been published to PyPI.

## Why 2.0.0

The original 1.0.0 release shipped December 2025. Docling has continued evolving; the current upstream release checked for this refresh is 2.156.0 (December 2, 2026). Docling now supports a much broader set of document formats and new model-backed document understanding capabilities. This release updates the integration boundary while keeping the original dictionary-oriented extraction entry point.

## Install

```bash
pip install "docling-extractor==2.0.0"
```

Install the current Docling v2 integration:

```bash
pip install "docling-extractor[docling]==2.0.0"
```

Install OCR support too (Tesseract must also be installed as an operating-system package):

```bash
pip install "docling-extractor[full]==2.0.0"
```

Python 3.10+ is required for the Docling v2 integration. Base PDF fallback dependencies remain lighter than the full Docling stack.

## Quick start

```python
from docling_extractor import extract_single_document

result = extract_single_document(
    input_path="./protocol.pdf",
    output_dir="./extracted",
    document_id="protocol-001",
)
print(result["registry"]["processing_status"])
print(result["registry"]["tools_used"])
print(len(result["pages"]), len(result["tables"]))
```

The stable output contains `registry`, `pages`, `sections`, `tables`, `images`, and `formulas`. The 1.0.0 registry fields are retained: `protocol_id`, `document_id`, `source_path`, lowercase `processing_status`, `page_count`, `error_count`, `processed_at`, `tools_used`, and `error_message`. Version 2.0 adds `input_path`, `extracted_at`, and structured `errors` without removing the existing fields.

## Supported processing modes

| Mode | Behaviour |
|---|---|
| Docling installed | Structured extraction using Docling v2; supports Docling's configured formats |
| PDF fallback | PyMuPDF text/image extraction and pdfplumber table extraction |
| OCR | Optional Tesseract OCR for image-based/low-text PDF pages |

Docling is loaded lazily. Each document runs in a separate isolated worker subprocess. The parent enforces a hard wall-clock timeout (90 seconds by default), terminates a stuck worker, and returns `processing_status=timeout`. The Docling PDF pipeline also receives its native timeout where supported. The worker boundary is intentional: a blocked native extension cannot be reliably stopped by a Python thread timeout. The package can still perform PDF fallback extraction without installing the full Docling dependency. OCR is opt-in because it requires system-level Tesseract installation and has different resource characteristics from digital-text extraction.

## API

- `extract_single_document(input_path, output_dir, document_id=None, config=None)` — backward-compatible function.
- `DoclingExtractor(output_dir, config=None).extract(path, doc_id=None)` — reusable extractor instance.
- `ExtractionConfig(enable_docling=True, enable_ocr=False, save_markdown=True, save_document_json=False, timeout_seconds=90.0)` — runtime configuration.
- `is_scanned_pdf(path)` — heuristic scan detection, not a compliance or OCR-quality guarantee.

## Databricks guidance

For high-volume or distributed processing, consider running Docling Serve as a separately scaled service rather than loading large OCR/VLM models into every Spark worker. Keep document bytes and credentials within approved storage boundaries. This package's local API does not silently upload documents to a remote service.

## Release validation

CI runs unit tests on Python 3.10–3.13 and a Docling integration lane on Python 3.12 for generated DOCX, PPTX, XLSX, HTML, digital PDF, and scanned PDF OCR fixtures. Field-level comparison with representative 1.0.0 clinical-pipeline outputs remains required before claiming production equivalence. The process-timeout unit test proves parent-side termination of a deliberately stalled worker; a controlled real-document stall test remains a release gate. Do not treat an upstream Docling version bump as proof of semantic equivalence.

## License

MIT