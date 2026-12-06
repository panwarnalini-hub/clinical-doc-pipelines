# Changelog

## 2.0.0 — 2026-12-06 (release candidate)

- Add a canonical, reproducible package source tree under `packages/docling-extractor`.
- Target Docling v2.156.0 through an optional integration extra.
- Preserve the 1.0 functional entry point, dictionary output shape, and legacy clinical registry columns.
- Enforce a 90-second default hard worker-process timeout with explicit timeout status.
- Add lazy Docling initialization and a PDF fallback path that preserves text, table, and image records.
- Replace quadratic page/item iteration with a single pass over document items.
- Add optional OCR and structured JSON export.
- Raise the package Python floor to 3.10.
- Add CI and a Trusted Publishing workflow template.

## 1.0.0

Initial published release.