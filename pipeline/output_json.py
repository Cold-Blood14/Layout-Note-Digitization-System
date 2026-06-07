"""
output_json.py
Produces the hierarchical machine-readable JSON output that the proposal's
Objective 4 requires:

    {
      "source": "<original filename>",
      "generated_at": "<ISO timestamp>",
      "system": "Layout-Aware Multilingual Note Digitization v0.1",
      "pages": [
        {
          "page_number": 1,
          "image_size": [width, height],
          "regions": [
            {
              "region_id":  "p1_r0",
              "type":       "Text|Title|List|Table|Figure|Formula|Unclassified",
              "bbox":       [x1, y1, x2, y2],
              "score":      0.83,
              "content": {
                  // exactly one of the following will be present:
                  "text":   "...",          "script": "english|bangla", "engine": "trocr|tesseract",
                  "latex":  "...",
                  "image":  "<data URI or relative path>"
              }
            },
            ...
          ]
        },
        ...
      ]
    }

The image field is either a data URI (when used directly inside HTML)
or a relative path to a saved PNG (when crops are written to disk).
"""

from __future__ import annotations
from typing import List, Dict, Any
from datetime import datetime, timezone
import json


SCHEMA_VERSION = "0.1"


def build_document(source: str,
                   pages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Construct the top-level document dict.

    Args:
        source: Original file name or path of the input document.
        pages: List of per-page dicts already populated with regions.
    """
    return {
        "source": source,
        "schema_version": SCHEMA_VERSION,
        "system": "Layout-Aware Multilingual Note Digitization",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec='seconds'),
        "pages": pages,
    }


def build_page(page_number: int,
               image_size: tuple,
               regions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Construct a single page entry."""
    return {
        "page_number": page_number,
        "image_size": [image_size[0], image_size[1]],
        "regions": regions,
    }


def make_region_id(page_number: int, region_index: int) -> str:
    return f"p{page_number}_r{region_index}"


def write_json(document: Dict[str, Any], path: str) -> None:
    """Serialize to disk with UTF-8 and indentation."""
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(document, f, indent=2, ensure_ascii=False)
