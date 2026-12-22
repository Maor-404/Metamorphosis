"""End-to-end headless tests for the Retro Black HUD, interactive book, notebook, and README."""

from __future__ import annotations

import ast
import html
import json
from pathlib import Path
import re
from typing import Any

from fastapi.testclient import TestClient

from metamorphosis_core.router import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_DIR = REPO_ROOT / "src" / "metamorphosis_core" / "ui"
BOOK_DIR = REPO_ROOT / "src" / "metamorphosis_core" / "book"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "01_metamorphosis_quickstart.ipynb"
README_PATH = REPO_ROOT / "README.md"

UI_FILES = ("index.html", "style.css", "app.js")
BOOK_FILES = ("index.html", "book.css", "book.js")
EXTERNAL_URL_RE = re.compile(r"https?://", re.IGNORECASE)
BOOK_TITLE = "AI & Generative LLMs for Idiots"
RETRO_BLACK_COLORS = ("#1F1F1F", "#272727", "#3A3A3A")
REQUIRED_NOTEBOOK_SYMBOLS = (
    "probe",
    "bench",
    "plan",
    "build_load_plan",
    "pack_hybrid",
    "build_kv_offload_config",
    "experimental_cuda_status",
)


def _cell_source(cell: dict[str, Any]) -> str:
    """Return notebook cell source as a single UTF-8 string."""
    raw = cell.get("source", "")
    if isinstance(raw, list):
        return "".join(str(line) for line in raw)
    assert isinstance(raw, str), f"Unexpected cell source type: {type(raw)!r}"
    return raw


def _is_shell_or_magic_cell(source: str) -> bool:
    """Return True when the first non-blank, non-comment line is shell/magic."""
    for line in source.splitlines():
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        return stripped.startswith(("!", "%"))
    return False


def test_hud_root_and_assets_retro_black_offline() -> None:
    with TestClient(create_app()) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "text/html" in root_resp.headers.get("content-type", "").lower()
        assert "/book" in root_resp.text
        assert "style.css" in root_resp.text
        assert "app.js" in root_resp.text

        css_resp = client.get("/style.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers.get("content-type", "").lower()
        css_upper = css_resp.text.upper()
        for color in RETRO_BLACK_COLORS:
            assert color in css_upper, f"Missing Retro Black palette color {color} in style.css"
        assert "#1F1F1F" in root_resp.text.upper() or "#1F1F1F" in css_upper

        js_resp = client.get("/app.js")
        assert js_resp.status_code == 200
        assert "javascript" in js_resp.headers.get("content-type", "").lower()
        assert js_resp.text.strip() != ""

    for filename in UI_FILES:
        asset_path = UI_DIR / filename
        assert asset_path.is_file(), f"Missing UI asset: {asset_path}"
        content = asset_path.read_text(encoding="utf-8")
        assert not EXTERNAL_URL_RE.search(content), (
            f"External URL found in UI asset {filename}"
        )


def test_book_routes_chapters_quiz_and_offline_assets() -> None:
    with TestClient(create_app()) as client:
        book_resp = client.get("/book", follow_redirects=True)
        assert book_resp.status_code == 200
        assert "text/html" in book_resp.headers.get("content-type", "").lower()

        decoded_html = html.unescape(book_resp.text)
        title_match = re.search(
            r"<title[^>]*>(.*?)</title>",
            decoded_html,
            flags=re.IGNORECASE | re.DOTALL,
        )
        assert title_match is not None, "Book HTML is missing a <title> element"
        assert BOOK_TITLE in title_match.group(1)

        assert "book.css" in book_resp.text
        assert "book.js" in book_resp.text

        for chapter_num in range(1, 7):
            assert re.search(
                rf"\bchapter\s+{chapter_num}\b",
                decoded_html,
                flags=re.IGNORECASE,
            ), f"Missing Chapter {chapter_num} in interactive book"

        assert re.search(
            r"self[- ]check\s+quiz",
            decoded_html,
            flags=re.IGNORECASE,
        ), "Missing Self-Check Quiz section in interactive book"

        css_resp = client.get("/book/book.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers.get("content-type", "").lower()
        css_upper = css_resp.text.upper()
        for color in RETRO_BLACK_COLORS:
            assert color in css_upper, f"Missing Retro Black palette color {color} in book.css"

        js_resp = client.get("/book/book.js")
        assert js_resp.status_code == 200
        assert "javascript" in js_resp.headers.get("content-type", "").lower()
        assert js_resp.text.strip() != ""

    for filename in BOOK_FILES:
        asset_path = BOOK_DIR / filename
        assert asset_path.is_file(), f"Missing book asset: {asset_path}"
        content = asset_path.read_text(encoding="utf-8")
        assert not EXTERNAL_URL_RE.search(content), (
            f"External URL found in book asset {filename}"
        )


def test_api_status_reports_ui_and_book_available() -> None:
    with TestClient(create_app()) as client:
        resp = client.get("/api/status")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["ui_available"] is True
        assert payload["book_available"] is True


def test_quickstart_notebook_structure_syntax_and_sdk_coverage() -> None:
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}"
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    assert notebook.get("nbformat") == 4
    cells = notebook.get("cells")
    assert isinstance(cells, list) and len(cells) > 0

    cell_ids: list[str] = []
    markdown_count = 0
    code_count = 0
    parsed_python_cells = 0
    code_sources: list[str] = []

    for index, cell in enumerate(cells):
        assert isinstance(cell, dict), f"Cell {index} must be a JSON object"
        cell_id = cell.get("id")
        assert isinstance(cell_id, str) and cell_id.strip() != "", (
            f"Cell {index} is missing a non-empty string id"
        )
        cell_ids.append(cell_id)

        cell_type = cell.get("cell_type")
        source = _cell_source(cell)
        if cell_type == "markdown":
            markdown_count += 1
        elif cell_type == "code":
            code_count += 1
            code_sources.append(source)
            if not _is_shell_or_magic_cell(source):
                ast.parse(source, filename=f"{NOTEBOOK_PATH.name}:{cell_id}")
                parsed_python_cells += 1

    assert len(cell_ids) == len(set(cell_ids)), "Notebook cell IDs must be unique"
    assert markdown_count > 0, "Notebook must contain markdown cells"
    assert code_count > 0, "Notebook must contain code cells"
    assert parsed_python_cells > 0, "Notebook must contain parseable pure-Python code cells"

    combined_code = "\n".join(code_sources)
    for symbol in REQUIRED_NOTEBOOK_SYMBOLS:
        assert symbol in combined_code, (
            f"Notebook code cells must reference '{symbol}'"
        )


def test_readme_faq_and_easter_egg() -> None:
    assert README_PATH.is_file(), f"Missing README: {README_PATH}"
    content = README_PATH.read_text(encoding="utf-8")
    assert content.strip() != ""
    assert re.search(r"^##\s+FAQ\b", content, flags=re.MULTILINE), (
        "README.md must include a '## FAQ' section"
    )
    lower = content.lower()
    assert "jevil" in lower, "README.md FAQ must mention Jevil"
    assert "deltarune" in lower, "README.md FAQ must mention Deltarune"
    assert "2012 toaster" in lower, "README.md FAQ must include the 2012 toaster joke question"
