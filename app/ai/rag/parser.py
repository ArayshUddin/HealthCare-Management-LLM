"""PDF -> ordered heading / paragraph / table blocks.

Security: text a reader cannot see (tiny or near-white spans) is dropped,
because hidden text is a common prompt-injection carrier.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import pymupdf

from app.ai.rag.schemas import ParsedBlock, ParsedDocument
from app.ai.rag.text import normalize_text

MAX_PAGES = 200
MIN_VISIBLE_FONT_SIZE = 4.0
NEAR_WHITE_CHANNEL = 235
MARGIN_FRACTION = 0.10
HEADING_SIZE_RATIO = 1.15
MIN_TEXT_CHARS = 20

_DIGITS = re.compile(r"\d+")
_PAGE_NUMBER = re.compile(r"^(page\s*)?#(\s*(of|/)\s*#)?$", re.IGNORECASE)
_BULLET = re.compile(r"^[•●▪–\-*]\s*")


class DocumentParseError(ValueError):
    """The file cannot be turned into searchable text. Message is user-safe."""


@dataclass
class _Line:
    page: int
    text: str
    x0: float
    y0: float
    y1: float
    size: float
    block: int
    in_margin: bool


@dataclass
class _Table:
    page: int
    y0: float
    x0: float
    markdown: str


def parse_pdf(data: bytes) -> ParsedDocument:
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # pymupdf raises several internal types
        raise DocumentParseError("The file is not a readable PDF.") from exc

    with doc:
        if doc.needs_pass:
            raise DocumentParseError("The PDF is password protected.")
        if doc.page_count == 0:
            raise DocumentParseError("The PDF has no pages.")
        if doc.page_count > MAX_PAGES:
            raise DocumentParseError(f"The PDF has more than {MAX_PAGES} pages.")

        lines: list[_Line] = []
        tables: list[_Table] = []
        hidden = 0
        for page in doc:
            page_lines, page_tables, page_hidden = _extract_page(page)
            lines.extend(page_lines)
            tables.extend(page_tables)
            hidden += page_hidden
        page_count = doc.page_count

    text_chars = sum(len(line.text) for line in lines) + sum(len(t.markdown) for t in tables)
    if text_chars < MIN_TEXT_CHARS:
        raise DocumentParseError(
            "No text layer found (scanned image). Upload a text PDF or run OCR first."
        )

    body_size = _body_font_size(lines)
    lines, removed = _remove_margin_noise(lines, page_count, body_size)
    blocks = _assemble_blocks(lines, tables, body_size)
    if not blocks:
        raise DocumentParseError("No readable text was found in the PDF.")

    return ParsedDocument(
        page_count=page_count,
        blocks=blocks,
        removed_hidden_spans=hidden,
        removed_repeated_lines=removed,
    )


def _extract_page(page: pymupdf.Page) -> tuple[list[_Line], list[_Table], int]:
    number = page.number + 1
    height = page.rect.height
    table_rects: list[pymupdf.Rect] = []
    tables: list[_Table] = []
    # Largest first, so a cell region detected as its own "table" is discarded.
    found = sorted(page.find_tables().tables, key=lambda t: -abs(pymupdf.Rect(t.bbox)))
    for table in found:
        rect = pymupdf.Rect(table.bbox)
        if any(abs(rect & outer) >= 0.8 * abs(rect) for outer in table_rects):
            continue
        markdown = _table_markdown(table.extract())
        if markdown:
            table_rects.append(rect)
            tables.append(_Table(number, rect.y0, rect.x0, markdown))

    lines: list[_Line] = []
    hidden = 0
    content = page.get_text("dict", sort=True)
    for block_index, block in enumerate(content["blocks"]):
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            visible = []
            for span in line["spans"]:
                if not span["text"].strip():
                    continue
                if span["size"] < MIN_VISIBLE_FONT_SIZE or _is_near_white(span["color"]):
                    hidden += 1
                    continue
                visible.append(span)
            if not visible:
                continue
            text = normalize_text("".join(span["text"] for span in visible))
            if not text:
                continue
            x0, y0, x1, y1 = line["bbox"]
            center = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
            if any(center in rect for rect in table_rects):
                continue
            lines.append(
                _Line(
                    page=number,
                    text=text,
                    x0=x0,
                    y0=y0,
                    y1=y1,
                    size=round(max(span["size"] for span in visible) * 2) / 2,
                    block=block_index,
                    in_margin=y1 < height * MARGIN_FRACTION or y0 > height * (1 - MARGIN_FRACTION),
                )
            )
    return lines, tables, hidden


def _is_near_white(color: int) -> bool:
    red, green, blue = (color >> 16) & 0xFF, (color >> 8) & 0xFF, color & 0xFF
    return min(red, green, blue) >= NEAR_WHITE_CHANNEL


def _table_markdown(rows: list[list[str | None]]) -> str:
    cleaned = [
        [normalize_text(cell or "").replace("\n", " ").replace("|", "/") for cell in row]
        for row in rows
    ]
    cleaned = [row for row in cleaned if any(cell for cell in row)]
    if not cleaned:
        return ""
    header, *body = cleaned
    out = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    out.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(out)


def _body_font_size(lines: list[_Line]) -> float:
    sizes: Counter[float] = Counter()
    for line in lines:
        sizes[line.size] += len(line.text)
    return sizes.most_common(1)[0][0] if sizes else 0.0


def _remove_margin_noise(
    lines: list[_Line], page_count: int, body_size: float
) -> tuple[list[_Line], int]:
    """Drop headers/footers: lines in the top/bottom margin that repeat across
    pages, are bare page numbers, or are set smaller than the body text."""

    def key(line: _Line) -> str:
        return _DIGITS.sub("#", line.text.lower())

    pages_by_key: dict[str, set[int]] = defaultdict(set)
    for line in lines:
        if line.in_margin:
            pages_by_key[key(line)].add(line.page)

    threshold = max(2, math.ceil(page_count * 0.5))
    repeated = {k for k, pages in pages_by_key.items() if page_count >= 2 and len(pages) >= threshold}

    kept: list[_Line] = []
    removed = 0
    for line in lines:
        k = key(line)
        small = body_size > 0 and line.size < body_size * 0.9
        if line.in_margin and (k in repeated or _PAGE_NUMBER.match(k) or small):
            removed += 1
            continue
        kept.append(line)
    return kept, removed


def _assemble_blocks(
    lines: list[_Line], tables: list[_Table], body_size: float
) -> list[ParsedBlock]:
    sizes = {line.size for line in lines}
    heading_sizes = sorted({s for s in sizes if body_size and s >= body_size * HEADING_SIZE_RATIO}, reverse=True)
    level_of = {size: index + 1 for index, size in enumerate(heading_sizes)}

    items: list[tuple[int, float, float, object]] = [(l.page, l.y0, l.x0, l) for l in lines]
    items += [(t.page, t.y0, t.x0, t) for t in tables]
    items.sort(key=lambda item: (item[0], item[1], item[2]))

    blocks: list[ParsedBlock] = []
    current: list[_Line] = []

    def flush() -> None:
        if not current:
            return
        first = current[0]
        level = level_of.get(first.size, 0)
        if level:
            text = " ".join(line.text for line in current)
            blocks.append(ParsedBlock(kind="heading", text=text, page=first.page, level=level))
        else:
            parts: list[str] = []
            for line in current:
                if _BULLET.match(line.text) or not parts:
                    parts.append(_BULLET.sub("- ", line.text, count=1) if _BULLET.match(line.text) else line.text)
                else:
                    parts[-1] = f"{parts[-1]} {line.text}"
            blocks.append(ParsedBlock(kind="paragraph", text="\n".join(parts), page=first.page))
        current.clear()

    for _, _, _, item in items:
        if isinstance(item, _Table):
            flush()
            blocks.append(ParsedBlock(kind="table", text=item.markdown, page=item.page))
            continue
        line = item  # type: ignore[assignment]
        if current:
            prev = current[-1]
            same_kind = level_of.get(prev.size, 0) == level_of.get(line.size, 0)
            if prev.page != line.page or prev.block != line.block or not same_kind:
                flush()
        current.append(line)
    flush()
    return blocks
