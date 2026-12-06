"""Private subprocess entry point used to enforce the extractor's hard timeout."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from docling_extractor.extractor import DoclingExtractor, ExtractionConfig


def main() -> int:
    if len(sys.argv) != 3:
        return 2
    request_path = Path(sys.argv[1])
    response_path = Path(sys.argv[2])
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
        config = ExtractionConfig(**request["config"])
        extractor = DoclingExtractor(request["output_dir"], config)
        result = extractor._extract_impl(request["source_path"], request["document_id"])
        response = {"state": "ok", "result": result}
    except BaseException as exc:
        response = {"state": "error", "error": f"{type(exc).__name__}: {exc}"}

    temporary_path = response_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary_path, response_path)
    return 0 if response["state"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
