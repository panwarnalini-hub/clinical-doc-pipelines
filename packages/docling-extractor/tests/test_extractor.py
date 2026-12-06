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

def test_hard_timeout_terminates_worker_process_group():
    import sys
    import time
    from docling_extractor.extractor import _run_worker_process

    started = time.monotonic()
    state, return_code = _run_worker_process(
        [sys.executable, "-c", "import signal,subprocess,sys,time; child='import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(10)'; subprocess.Popen([sys.executable, '-c', child]); signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(10)"], 1.0
    )
    elapsed = time.monotonic() - started
    assert state == "timeout"
    assert return_code is None
    assert elapsed < 6.0


def test_pdf_fallback_runs_in_isolated_worker(tmp_path: Path):
    import fitz

    source = tmp_path / "sample.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Clinical protocol extraction smoke test")
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 16, 16), 0)
    pixmap.clear_with(255)
    page.insert_image(fitz.Rect(100, 100, 200, 200), stream=pixmap.tobytes("png"))
    pdf.save(source)
    pdf.close()

    config = ExtractionConfig(enable_docling=False, timeout_seconds=20)
    result = DoclingExtractor(str(tmp_path / "out"), config).extract(str(source))
    assert result["registry"]["processing_status"] == "partial_success"
    assert "Clinical protocol extraction smoke test" in result["pages"][0]["text"]
    assert len(result["images"]) == 1
    assert result["images"][0]["protocol_id"] == result["registry"]["protocol_id"]
    assert Path(result["images"][0]["image_path"]).is_file()
