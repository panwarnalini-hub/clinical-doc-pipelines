# Docling Extractor 2.0.0 upgrade guide

## Why this is a major release

Version 2.0.0 raises the Python floor to 3.10 so the package can use current Docling v2 releases. The published 1.0.0 package remains available and is not overwritten.

## API compatibility

The `extract_single_document(input_path, output_dir, document_id=...)` entry point and the top-level result keys (`registry`, `pages`, `sections`, `tables`, `images`, `formulas`) are retained. New code should use `ExtractionConfig` and `DoclingExtractor` for explicit runtime configuration.

## Behaviour changes requiring validation

- Docling is loaded lazily and is an optional extra; PDF fallback works without the full Docling stack.
- OCR is opt-in (`enable_ocr=True`) because it requires the Tesseract system binary and additional runtime resources.
- Docling v2.156.0 supports a wider range of document formats than the original PDF-focused package.
- Extraction now runs in a separate isolated worker subprocess by default. The parent enforces a hard wall-clock timeout (90 seconds by default), terminates the worker on expiry, and returns `processing_status=timeout`.
- The Docling PDF pipeline also receives its native `document_timeout` setting where supported. This is an additional cooperative limit; the parent process termination is the hard boundary.
- Process isolation adds a small interpreter startup cost. It uses a separate subprocess rather than Python multiprocessing, so it also works from notebook and Spark worker contexts without requiring a multiprocessing main guard.
- The candidate preserves the output dictionary shape but needs golden-file comparisons against representative documents before production use.

## Release checklist

- [ ] Run package tests on Python 3.10–3.13.
- [x] Add generated DOCX, PPTX, XLSX, and HTML integration smoke fixtures.
- [x] Add generated digital PDF and scanned PDF OCR integration fixtures.
- [ ] Compare field-level output against representative production 1.0.0 clinical-pipeline documents before production rollout.
- [ ] Verify table extraction, page provenance, image paths, and malformed-file handling.
- [x] Implement and unit-test hard worker termination at the configured timeout.
- [x] Test hard process-group termination, including a worker and child process that ignore SIGTERM.
- [ ] Verify memory/CPU behaviour with representative multi-page files.
- [ ] Configure PyPI Trusted Publishing for this GitHub repository and the publish workflow.
- [ ] Build and inspect the wheel and source distribution.
- [ ] Publish 2.0.0 only after the checklist is satisfied.