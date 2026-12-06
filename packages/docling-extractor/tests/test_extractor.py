from pathlib import Path

from docling_extractor import ExtractionConfig, DoclingExtractor, extract_single_document


def test_missing_file_returns_stable_failure_contract(tmp_path: Path):
    result = extract_single_document(str(tmp_path / "missing.pdf"), str(tmp_path / "out"))
    assert result["registry"]["processing_status"] == "failed"
    assert set(result) == {"registry", "pages", "sections", "tables", "images", "formulas"}
    assert {"protocol_id", "document_id", "source_path", "processing_status", "page_count", "error_count", "processed_at", "tools_used", "error_message"} <= set(result["registry"])
    assert "pages" in result and "sections" in result and "tables" in result
    assert result["registry"]["errors"]
    assert result["registry"]["protocol_id"] == result["registry"]["document_id"]
    assert result["registry"]["source_path"] == str(tmp_path / "missing.pdf")
    assert result["registry"]["page_count"] == 0
    assert result["registry"]["error_count"] >= 1
    assert result["registry"]["processed_at"]


def test_document_id_is_sanitized_and_ocr_defaults_off(tmp_path: Path):
    extractor = DoclingExtractor(str(tmp_path / "out"), ExtractionConfig())
    assert extractor.config.enable_ocr is False
    result = extractor.extract(str(tmp_path / "not-here.pdf"), "../../unsafe id")
    assert result["registry"]["document_id"] == "unsafe_id"

def _sleeping_worker(send_conn, delay):
    import time
    time.sleep(delay)
    send_conn.send(("ok", "finished"))
    send_conn.close()


def test_hard_timeout_terminates_worker_process():
    import time
    from docling_extractor.extractor import _run_isolated

    started = time.monotonic()
    state, payload = _run_isolated(_sleeping_worker, (10,), 1.0)
    elapsed = time.monotonic() - started
    assert state == "timeout"
    assert payload is None
    assert elapsed < 6.0


def test_pdf_fallback_runs_in_isolated_worker(tmp_path: Path):
    import fitz

    source = tmp_path / "sample.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Clinical protocol extraction smoke test")
    pdf.save(source)
    pdf.close()

    config = ExtractionConfig(enable_docling=False, timeout_seconds=20)
    result = DoclingExtractor(str(tmp_path / "out"), config).extract(str(source))
    assert result["registry"]["processing_status"] == "partial_success"
    assert "Clinical protocol extraction smoke test" in result["pages"][0]["text"]
