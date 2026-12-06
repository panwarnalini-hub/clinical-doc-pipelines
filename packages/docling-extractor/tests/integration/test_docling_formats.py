"""End-to-end Docling format smoke tests. Run with the [docling] extra installed."""
from pathlib import Path

import pytest

pytest.importorskip("docling")

from docling_extractor import DoclingExtractor, ExtractionConfig


def _make_input(tmp_path: Path, extension: str) -> Path:
    target = tmp_path / f"sample.{extension}"
    if extension == "docx":
        docx = pytest.importorskip("docx")
        document = docx.Document()
        document.add_heading("Protocol overview", level=1)
        document.add_paragraph("Patient eligibility and study procedures.")
        document.save(target)
    elif extension == "pptx":
        pptx = pytest.importorskip("pptx")
        presentation = pptx.Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[1])
        slide.shapes.title.text = "Protocol overview"
        slide.placeholders[1].text = "Patient eligibility and study procedures."
        presentation.save(target)
    elif extension == "xlsx":
        openpyxl = pytest.importorskip("openpyxl")
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.append(["Field", "Value"])
        sheet.append(["Study", "Protocol Alpha"])
        workbook.save(target)
    elif extension == "html":
        target.write_text(
            "<html><body><h1>Protocol overview</h1>"
            "<p>Patient eligibility and study procedures.</p></body></html>",
            encoding="utf-8",
        )
    else:
        raise AssertionError(f"Unsupported integration fixture: {extension}")
    return target


@pytest.mark.parametrize("extension", ["docx", "pptx", "xlsx", "html"])
def test_docling_extracts_supported_office_and_html_formats(tmp_path: Path, extension: str):
    source = _make_input(tmp_path, extension)
    extractor = DoclingExtractor(
        str(tmp_path / "output"),
        ExtractionConfig(enable_docling=True, timeout_seconds=180),
    )
    result = extractor.extract(str(source))
    assert result["registry"]["processing_status"] == "SUCCESS", result["registry"]["errors"]
    assert result["registry"]["tools_used"] == ["docling"]
    assert (tmp_path / "output" / source.stem / f"{source.stem}.md").is_file()
