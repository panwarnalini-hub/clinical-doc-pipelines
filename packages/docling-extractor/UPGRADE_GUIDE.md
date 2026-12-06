# Docling Extractor 2.0.0 upgrade guide

## Why this is a major release

Version 2.0.0 raises the Python floor to 3.10 so the package can use current Docling v2 releases. The published 1.0.0 package remains available and is not overwritten.

## API compatibility

The `extract_single_document(input_path, output_dir, document_id=...)` entry point and the top-level result keys (`registry`, `pages`, `sections`, `tables`, `images`, `formulas`) are retained. New code should use `ExtractionConfig` and `DoclingExtractor` for explicit runtime configuration.

## Behaviour changes requiring validation

- Docling is loaded lazily and is an optional extra; PDF fallback works without the full Docling stack.
- OCR is opt-in (`enable_ocr=True`) because it requires the Tesseract system binary and additional runtime resources.
- Docling v2.156.0 supports a wider range of document formats than the original PDF-focused package.
- The 2.0.0 candidate currently does not reproduce the original package's claimed 90-second process-termination timeout. Do not publish it for workloads that rely on hard per-document termination until an isolated worker/service timeout is implemented and tested.
- The candidate preserves the output dictionary shape but needs golden-file comparisons against representative documents before production use.

## Release checklist

- [ ] Run package tests on Python 3.10–3.13.
- [ ] Add golden fixtures for digital PDF, scanned PDF, DOCX, PPTX, XLSX, and HTML.
- [ ] Verify table extraction, page provenance, image paths, and malformed-file handling.
- [ ] Implement and test hard timeout/isolation if that guarantee is required.
- [ ] Verify memory/CPU behaviour with representative multi-page files.
- [ ] Configure PyPI Trusted Publishing for this GitHub repository and the publish workflow.
- [ ] Build and inspect the wheel and source distribution.
- [ ] Publish 2.0.0 only after the checklist is satisfied.