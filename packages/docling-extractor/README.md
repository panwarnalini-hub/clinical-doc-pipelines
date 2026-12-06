# Docling Extractor

Structured document extraction with Docling v2, stable output records, and resilient PDF fallbacks.

**Release candidate:** 1.1.0. The source package is staged on the `release/docling-extractor-1.1.0` branch; it has not yet been published to PyPI.

## Why 1.1.0

The original 1.0.0 release shipped December 2025. Docling has continued evolving; the current upstream release checked for this refresh is 2.156.0 (December 2, 2026). Docling now supports a much broader set of document formats and new model-backed document understanding capabilities. This release updates the integration boundary while keeping the original dictionary-oriented extraction entry point.

## Install

```bash
pip install "docling-extractor==1.1.0"
```

Install the current Docling v2 integration:

```bash
pip install "docling-extractor[docling]==1.1.0"
```

Install OCR support too (Tesseract must also be installed as an operating-system package):

```bash
pip install "docling-extractor[full]==1.1.0"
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

The stable output contains `registry`, `pages`, `sections`, `tables`, `images`, and `formulas`. `registry` includes processing status, tools used, timestamps, and errors.

## Supported processing modes

| Mode | Behaviour |
|---|---|
| Docling installed | Structured extraction using Docling v2; supports Docling's configured formats |
| PDF fallback | PyMuPDF text extraction and pdfplumber table extraction |
| OCR | Optional Tesseract OCR for image-based/low-text PDF pages |

Docling is loaded lazily. The package can still perform PDF fallback extraction without installing the full Docling dependency. OCR is opt-in because it requires system-level Tesseract installation and has different resource characteristics from digital-text extraction.

## API

- `extract_single_document(input_path, output_dir, document_id=None, config=None)` — backward-compatible function.
- `DoclingExtractor(output_dir, config=None).extract(path, doc_id=None)` — reusable extractor instance.
- `ExtractionConfig(enable_docling=True, enable_ocr=False, save_markdown=True, save_document_json=False)` — runtime configuration.
- `is_scanned_pdf(path)` — heuristic scan detection, not a compliance or OCR-quality guarantee.

## Databricks guidance

For high-volume or distributed processing, consider running Docling Serve as a separately scaled service rather than loading large OCR/VLM models into every Spark worker. Keep document bytes and credentials within approved storage boundaries. This package's local API does not silently upload documents to a remote service.

## Release validation

Before publishing, run the CI matrix against supported Python versions and validate representative digital PDFs, scanned PDFs, DOCX, PPTX, XLSX, and HTML fixtures. Compare extraction quality and resource consumption against the 1.0.0 baseline. Do not treat an upstream Docling version bump as proof of semantic equivalence.

## License

MIT