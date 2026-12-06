from pathlib import Path

from docling_extractor import ExtractionConfig, DoclingExtractor, extract_single_document


def test_missing_file_returns_stable_failure_contract(tmp_path: Path):
    result = extract_single_document(str(tmp_path / "missing.pdf"), str(tmp_path / "out"))
    assert result["registry"]["processing_status"] == "FAILED"
    assert "pages" in result and "sections" in result and "tables" in result
    assert result["registry"]["errors"]


def test_document_id_is_sanitized_and_ocr_defaults_off(tmp_path: Path):
    extractor = DoclingExtractor(str(tmp_path / "out"), ExtractionConfig())
    assert extractor.config.enable_ocr is False
    result = extractor.extract(str(tmp_path / "not-here.pdf"), "../../unsafe id")
    assert result["registry"]["document_id"] == "unsafe_id"