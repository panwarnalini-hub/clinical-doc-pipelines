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
- Process isolation adds startup overhead and requires callers to use normal Python multiprocessing-safe entry points (for example, protect script entry points with `if __name__ == "__main__":` on Windows).
- The candidate preserves the output dictionary shape but needs golden-file comparisons against representative documents before production use.

## Release checklist

- [ ] Run package tests on Python 3.10–3.13.
- [x] Add generated DOCX, PPTX, XLSX, and HTML integration smoke fixtures.
- [ ] Add golden fixtures for digital PDF and scanned PDF, including field-level comparison with the 1.0.0 clinical pipeline.
- [ ] Verify table extraction, page provenance, image paths, and malformed-file handling.
- [x] Implement and unit-test hard worker termination at the configured timeout.
- [ ] Verify timeout behaviour under a real stalled Docling/native-extension workload in a controlled integration environment.
- [ ] Verify memory/CPU behaviour with representative multi-page files.
- [ ] Configure PyPI Trusted Publishing for this GitHub repository and the publish workflow.
- [ ] Build and inspect the wheel and source distribution.
- [ ] Publish 2.0.0 only after the checklist is satisfied.