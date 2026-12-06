"""Docling Extractor public API."""

from .extractor import DoclingExtractor, ExtractionConfig, extract_single_document, is_scanned_pdf

__version__ = "2.0.0"
__all__ = ["DoclingExtractor", "ExtractionConfig", "extract_single_document", "is_scanned_pdf"]