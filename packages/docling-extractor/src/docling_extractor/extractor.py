from __future__ import annotations

import html
import logging
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExtractionConfig:
    enable_docling: bool = True
    enable_ocr: bool = False
    save_markdown: bool = True
    save_document_json: bool = False
    image_scale: float = 1.5
    timeout_seconds: float = 90.0


def _run_worker_process(command: list[str], timeout_seconds: float):
    """Run an isolated interpreter and kill its process group at the hard deadline."""
    kwargs = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if os.name == "posix":
        kwargs["start_new_session"] = True
    elif os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    process = subprocess.Popen(command, **kwargs)
    try:
        process.wait(timeout=timeout_seconds)
        return ("finished", process.returncode)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            # Kill any stubborn descendants that remain in the worker's process group.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        else:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        return ("timeout", None)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_document_id(value: str | None, input_path: Path) -> str:
    raw = value or input_path.stem
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    return safe[:120] or "document"


def _empty_result(document_id: str, input_path: str) -> dict[str, Any]:
    now = _utc_now()
    return {
        "registry": {
            # 1.0.0 clinical-pipeline registry fields retained for downstream Delta schemas.
            "protocol_id": document_id,
            "document_id": document_id,
            "source_path": input_path,
            "processing_status": "failed",
            "page_count": 0,
            "error_count": 0,
            "processed_at": now,
            "tools_used": [],
            "error_message": "",
            # Additive 2.0 fields.
            "input_path": input_path,
            "errors": [],
            "extracted_at": now,
        },
        "pages": [], "sections": [], "tables": [], "images": [], "formulas": [],
    }


def _finalize_result(result: dict[str, Any]) -> dict[str, Any]:
    registry = result["registry"]
    registry["protocol_id"] = registry.get("protocol_id") or registry.get("document_id")
    registry["document_id"] = registry.get("document_id") or registry["protocol_id"]
    registry["source_path"] = registry.get("source_path") or registry.get("input_path", "")
    registry["page_count"] = len(result.get("pages", []))
    registry["error_count"] = len(registry.get("errors", []))
    registry["error_message"] = "; ".join(str(error) for error in registry.get("errors", []))
    registry["processed_at"] = registry.get("extracted_at") or registry.get("processed_at") or _utc_now()
    return result


def is_scanned_pdf(path: str, sample_pages: int = 3, text_threshold: int = 100) -> bool:
    """Heuristically detect image-based PDFs; detection failure is not treated as scanned."""
    try:
        import fitz
        with fitz.open(path) as document:
            if document.page_count == 0:
                return False
            page_count = min(max(sample_pages, 1), document.page_count)
            chars = 0
            images = 0
            for page in document[:page_count]:
                chars += len(page.get_text().strip())
                images += len(page.get_images(full=True))
            return (chars / page_count) < text_threshold and images > 0
    except Exception as exc:
        logger.debug("Scanned-PDF detection failed for %s: %s", path, exc)
        return False


class DoclingExtractor:
    """Extract structured content while preserving a stable dictionary output contract.

    Docling is loaded lazily. Install the optional `docling` or `full` extra to enable
    multi-format structured extraction. PDF fallbacks remain available without Docling.
    """

    def __init__(self, output_dir: str, config: ExtractionConfig | None = None):
        self.output_dir = Path(output_dir)
        self.config = config or ExtractionConfig()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract(self, path: str, doc_id: str | None = None) -> dict[str, Any]:
        source = Path(path)
        document_id = _safe_document_id(doc_id, source)
        result = _empty_result(document_id, str(source))
        if not source.is_file():
            result["registry"]["errors"].append(f"Input file does not exist: {source}")
            return _finalize_result(result)
        if self.config.timeout_seconds <= 0:
            result["registry"]["errors"].append("timeout_seconds must be greater than zero")
            return _finalize_result(result)
        try:
            with tempfile.TemporaryDirectory(prefix="docling-extractor-") as worker_dir:
                request_path = Path(worker_dir) / "request.json"
                response_path = Path(worker_dir) / "response.json"
                request_path.write_text(json.dumps({
                    "source_path": str(source),
                    "output_dir": str(self.output_dir),
                    "document_id": document_id,
                    "config": {
                        "enable_docling": self.config.enable_docling,
                        "enable_ocr": self.config.enable_ocr,
                        "save_markdown": self.config.save_markdown,
                        "save_document_json": self.config.save_document_json,
                        "image_scale": self.config.image_scale,
                        "timeout_seconds": self.config.timeout_seconds,
                    },
                }), encoding="utf-8")
                state, return_code = _run_worker_process(
                    [sys.executable, "-m", "docling_extractor._worker",
                     str(request_path), str(response_path)],
                    self.config.timeout_seconds,
                )
                if state == "timeout":
                    result["registry"].update({"processing_status": "timeout", "tools_used": ["isolated-worker"]})
                    result["registry"]["errors"].append(
                        f"Extraction exceeded the hard timeout of {self.config.timeout_seconds:g} seconds; worker process group was terminated."
                    )
                    return _finalize_result(result)
                if not response_path.is_file():
                    result["registry"]["errors"].append(
                        f"Isolated extraction worker exited with code {return_code} without writing a result."
                    )
                    return _finalize_result(result)
                worker_result = json.loads(response_path.read_text(encoding="utf-8"))
                if worker_result.get("state") == "ok":
                    return _finalize_result(worker_result["result"])
                result["registry"]["errors"].append(
                    f"Isolated extraction worker failed: {worker_result.get('error', 'unknown error')}"
                )
                return _finalize_result(result)
        except Exception as exc:
            result["registry"]["errors"].append(
                f"Could not start isolated extraction worker: {type(exc).__name__}: {exc}"
            )
            return _finalize_result(result)

    def _extract_impl(self, path: str, doc_id: str | None = None) -> dict[str, Any]:
        source = Path(path)
        document_id = _safe_document_id(doc_id, source)
        result = _empty_result(document_id, str(source))
        if not source.is_file():
            result["registry"]["errors"].append(f"Input file does not exist: {source}")
            return result

        docling_error = None
        if self.config.enable_docling:
            try:
                return self._extract_with_docling(source, document_id, result)
            except ImportError as exc:
                docling_error = f"Docling is not installed: {exc}"
            except Exception as exc:
                docling_error = f"Docling extraction failed: {type(exc).__name__}: {exc}"
                logger.exception("Docling extraction failed for %s", source)

        if source.suffix.lower() == ".pdf":
            fallback = self._extract_pdf_fallback(source, document_id, result)
            if docling_error:
                fallback["registry"]["errors"].insert(0, docling_error)
            return fallback

        if docling_error:
            result["registry"]["errors"].append(docling_error)
        else:
            result["registry"]["errors"].append(
                "No extractor is configured for this format. Install docling-extractor[docling]."
            )
        return result

    def _build_converter(self, suffix: str):
        from docling.document_converter import DocumentConverter
        if suffix != ".pdf":
            return DocumentConverter()
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import PdfFormatOption
        options = PdfPipelineOptions()
        options.images_scale = self.config.image_scale
        options.generate_page_images = False
        options.generate_picture_images = True
        options.do_ocr = self.config.enable_ocr
        options.do_table_structure = True
        if hasattr(options, "document_timeout"):
            options.document_timeout = self.config.timeout_seconds
        return DocumentConverter(format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options)
        })

    def _extract_with_docling(self, source: Path, document_id: str, result: dict[str, Any]) -> dict[str, Any]:
        from docling_core.types.doc.document import PictureItem, SectionHeaderItem, TableItem
        converter = self._build_converter(source.suffix.lower())
        conversion = converter.convert(str(source))
        document = conversion.document
        output_dir = self.output_dir / document_id
        output_dir.mkdir(parents=True, exist_ok=True)
        pages_text: dict[int, list[str]] = {}
        sections = []
        for item, _level in document.iterate_items():
            text = (getattr(item, "text", None) or "").strip()
            provenance = getattr(item, "prov", None) or []
            page_number = int(provenance[0].page_no) if provenance else None
            if text and page_number is not None:
                pages_text.setdefault(page_number, []).append(text)
            if not text or isinstance(item, (TableItem, PictureItem)):
                continue
            label = getattr(getattr(item, "label", None), "value", None)
            if isinstance(item, SectionHeaderItem):
                section_type = "heading"
                heading_level = getattr(item, "level", None)
            else:
                section_type = self._map_label(label)
                heading_level = None
            bbox = [None, None, None, None]
            if provenance and getattr(provenance[0], "bbox", None):
                box = provenance[0].bbox
                bbox = [box.l, box.t, box.r, box.b]
            sections.append({
                "section_id": f"{document_id}_s{len(sections) + 1:05d}",
                "document_id": document_id, "protocol_id": document_id, "page_number": page_number or 0,
                "sequence_number": len(sections) + 1, "section_type": section_type,
                "content_text": text, "heading_level": heading_level,
                "bbox_x0": bbox[0], "bbox_y0": bbox[1], "bbox_x1": bbox[2], "bbox_y1": bbox[3],
                "source_path": str(source),
            })

        page_numbers = set(getattr(document, "pages", {}).keys()) | set(pages_text.keys())
        pages = [{
            "document_id": document_id, "protocol_id": document_id, "page_number": int(page_no),
            "text": "\n".join(pages_text.get(page_no, [])), "source_path": str(source),
        } for page_no in sorted(page_numbers)]
        tables = []
        for index, item in enumerate(getattr(document, "tables", []), start=1):
            provenance = getattr(item, "prov", None) or []
            page_no = int(provenance[0].page_no) if provenance else 0
            data = getattr(item, "data", None)
            rows = getattr(data, "num_rows", 0) if data else 0
            cols = getattr(data, "num_cols", 0) if data else 0
            try:
                table_html = item.export_to_html()
            except Exception:
                table_html = ""
            try:
                table_md = item.export_to_markdown()
            except Exception:
                table_md = ""
            tables.append({
                "table_id": f"{document_id}_tbl{index:04d}", "document_id": document_id,
                "protocol_id": document_id, "page_number": page_no, "html": table_html, "markdown": table_md,
                "row_count": rows, "column_count": cols, "source_path": str(source),
            })

        images = []
        for index, item in enumerate(getattr(document, "pictures", []), start=1):
            provenance = getattr(item, "prov", None) or []
            page_no = int(provenance[0].page_no) if provenance else 0
            image_path = None
            width = height = None
            image_ref = getattr(item, "image", None)
            pil_image = getattr(image_ref, "pil_image", None) if image_ref else None
            if pil_image is not None:
                width, height = pil_image.size
                image_path = output_dir / f"page_{page_no:04d}_image_{index:04d}.png"
                pil_image.save(image_path, format="PNG")
                image_path = str(image_path)
            images.append({
                "image_id": f"{document_id}_img{index:04d}", "document_id": document_id,
                "protocol_id": document_id, "page_number": page_no, "image_format": "PNG", "image_path": image_path,
                "width": width, "height": height, "source_path": str(source),
            })

        markdown_path = None
        if self.config.save_markdown:
            markdown_path = output_dir / f"{document_id}.md"
            markdown_path.write_text(document.export_to_markdown(), encoding="utf-8")
        json_path = None
        if self.config.save_document_json:
            import json
            json_path = output_dir / f"{document_id}.json"
            json_path.write_text(json.dumps(document.export_to_dict(), ensure_ascii=False), encoding="utf-8")

        result.update({"pages": pages, "sections": sections, "tables": tables, "images": images})
        result["registry"].update({
            "processing_status": "success", "tools_used": ["docling"],
            "extracted_at": _utc_now(), "markdown_path": str(markdown_path) if markdown_path else None,
            "document_json_path": str(json_path) if json_path else None,
        })
        return result

    def _extract_pdf_fallback(self, source: Path, document_id: str, result: dict[str, Any]) -> dict[str, Any]:
        tools = []
        errors = result["registry"]["errors"]
        pages = []
        images = []
        try:
            import fitz
            image_output_dir = self.output_dir / document_id
            image_output_dir.mkdir(parents=True, exist_ok=True)
            image_sequence = 0
            with fitz.open(source) as pdf:
                for index, page in enumerate(pdf, start=1):
                    text = page.get_text("text") or ""
                    if self.config.enable_ocr and len(text.strip()) < 40:
                        try:
                            import pytesseract
                            from PIL import Image
                            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                            text = pytesseract.image_to_string(image) or text
                            if "tesseract" not in tools:
                                tools.append("tesseract")
                        except Exception as exc:
                            errors.append(f"OCR unavailable on page {index}: {exc}")
                    pages.append({"document_id": document_id, "protocol_id": document_id,
                                  "page_number": index, "text": text, "source_path": str(source)})
                    for image_info in page.get_images(full=True):
                        try:
                            image_sequence += 1
                            extracted_image = pdf.extract_image(image_info[0])
                            extension = extracted_image.get("ext", "png")
                            image_path = image_output_dir / f"page_{index:04d}_image_{image_sequence:04d}.{extension}"
                            image_path.write_bytes(extracted_image["image"])
                            images.append({
                                "image_id": f"{document_id}_p{index:04d}_img{image_sequence:04d}",
                                "document_id": document_id, "protocol_id": document_id,
                                "page_number": index, "image_format": extension.upper(),
                                "image_path": str(image_path), "width": extracted_image.get("width"),
                                "height": extracted_image.get("height"), "source_path": str(source),
                            })
                        except Exception as exc:
                            errors.append(f"Image extraction failed on page {index}: {exc}")
            tools.insert(0, "pymupdf")
        except Exception as exc:
            errors.append(f"PyMuPDF fallback failed: {exc}")

        tables = []
        try:
            import pdfplumber
            with pdfplumber.open(source) as pdf:
                for page_no, page in enumerate(pdf.pages, start=1):
                    for table_no, rows in enumerate(page.extract_tables() or [], start=1):
                        normalized = [[cell or "" for cell in row] for row in rows]
                        markdown = ""
                        if normalized:
                            header = normalized[0]
                            markdown = "| " + " | ".join(header) + " |\n"
                            markdown += "| " + " | ".join(["---"] * len(header)) + " |\n"
                            markdown += "\n".join("| " + " | ".join(row) + " |" for row in normalized[1:])
                        table_html = "<table>" + "".join(
                            "<tr>" + "".join("<td>" + html.escape(str(cell)) + "</td>" for cell in row) + "</tr>"
                            for row in normalized
                        ) + "</table>"
                        tables.append({"table_id": f"{document_id}_p{page_no}_t{table_no}",
                                       "document_id": document_id, "protocol_id": document_id, "page_number": page_no,
                                       "html": table_html, "markdown": markdown,
                                       "row_count": len(normalized),
                                       "column_count": max((len(row) for row in normalized), default=0),
                                       "source_path": str(source)})
            tools.append("pdfplumber")
        except Exception as exc:
            errors.append(f"pdfplumber fallback failed: {exc}")

        result["pages"] = pages
        result["tables"] = tables
        result["images"] = images
        result["sections"] = [{"section_id": f"{document_id}_p{p['page_number']}",
                               "document_id": document_id, "protocol_id": document_id, "page_number": p["page_number"],
                               "sequence_number": p["page_number"], "section_type": "page_text",
                               "content_text": p["text"], "source_path": str(source)}
                              for p in pages if p["text"].strip()]
        result["registry"].update({
            "processing_status": "partial_success" if pages or tables else "failed",
            "tools_used": tools, "extracted_at": _utc_now(),
        })
        if not pages and not tables and not errors:
            errors.append("No extractable text or tables were found.")
        return result

    @staticmethod
    def _map_label(label: str | None) -> str:
        mapping = {"title": "title", "document_index": "toc", "section_header": "heading",
                   "paragraph": "paragraph", "text": "paragraph", "list_item": "list_item",
                   "caption": "caption", "formula": "equation", "footnote": "footnote"}
        return mapping.get((label or "paragraph").lower(), "paragraph")


def extract_single_document(
    input_path: str | None = None,
    output_dir: str = "./output",
    document_id: str | None = None,
    path: str | None = None,
    config: ExtractionConfig | None = None,
) -> dict[str, Any]:
    """Backward-compatible functional entry point used by the 1.0 API."""
    selected_path = input_path or path
    if not selected_path:
        result = _empty_result("document", "")
        result["registry"]["errors"].append("input_path is required")
        return _finalize_result(result)
    return DoclingExtractor(output_dir, config).extract(selected_path, document_id)