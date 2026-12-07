"""Heading-aware chunking.

Chunks follow document sections. Small neighbouring sections are merged (with
their headings kept inline) so chunks are neither tiny nor oversized. Tables
are kept whole; an oversized table is split by rows with its header repeated.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field

from app.ai.rag.schemas import Chunk, ParsedBlock, ParsedDocument

_SENTENCE_END = re.compile(r"(?<=[.!?۔])\s+")


@dataclass
class _Piece:
    path: list[str]
    units: list[str] = field(default_factory=list)
    page_start: int = 0
    page_end: int = 0

    @property
    def text(self) -> str:
        return "\n".join(self.units)


def chunk_document(document: ParsedDocument, *, max_chars: int, min_chars: int) -> list[Chunk]:
    pieces = _split_pieces(_sections(document.blocks), max_chars)
    groups = _merge_small(pieces, max_chars, min_chars)
    return [_to_chunk(index, group) for index, group in enumerate(groups)]


def _sections(blocks: list[ParsedBlock]) -> list[_Piece]:
    stack: list[tuple[int, str]] = []
    sections: list[_Piece] = []
    current: _Piece | None = None
    for block in blocks:
        if block.kind == "heading":
            while stack and stack[-1][0] >= block.level:
                stack.pop()
            stack.append((block.level, block.text))
            current = None
            continue
        if current is None:
            current = _Piece(path=[text for _, text in stack], page_start=block.page)
            sections.append(current)
        current.units.append(block.text)
        current.page_end = block.page
    return sections


def _split_pieces(sections: list[_Piece], max_chars: int) -> list[_Piece]:
    """Pack each section's units into pieces no longer than max_chars."""
    out: list[_Piece] = []
    for section in sections:
        piece = _Piece(path=section.path, page_start=section.page_start, page_end=section.page_end)
        for unit in _bounded_units(section.units, max_chars):
            if piece.units and len(piece.text) + 1 + len(unit) > max_chars:
                out.append(piece)
                piece = _Piece(path=section.path, page_start=section.page_start, page_end=section.page_end)
            piece.units.append(unit)
        if piece.units:
            out.append(piece)
    return out


def _bounded_units(units: list[str], max_chars: int) -> list[str]:
    bounded: list[str] = []
    for unit in units:
        if len(unit) <= max_chars:
            bounded.append(unit)
        elif unit.startswith("|"):
            bounded.extend(_split_table(unit, max_chars))
        else:
            bounded.extend(_split_sentences(unit, max_chars))
    return bounded


def _split_table(table: str, max_chars: int) -> list[str]:
    header, separator, *rows = table.split("\n")
    prefix = f"{header}\n{separator}"
    parts: list[str] = []
    current: list[str] = []
    for row in rows:
        if current and len(prefix) + sum(len(r) + 1 for r in current) + len(row) > max_chars:
            parts.append("\n".join([prefix, *current]))
            current = []
        current.append(row)
    if current:
        parts.append("\n".join([prefix, *current]))
    return parts


def _split_sentences(text: str, max_chars: int) -> list[str]:
    """Split on sentence boundaries, carrying one sentence of overlap."""
    sentences = [s for s in _SENTENCE_END.split(text) if s]
    parts: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        while len(sentence) > max_chars:  # pathological sentence: hard wrap
            parts.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(" ".join(current)) + 1 + len(sentence) > max_chars:
            parts.append(" ".join(current))
            current = current[-1:] if len(current[-1]) + 1 + len(sentence) <= max_chars else []
        current.append(sentence)
    if current:
        parts.append(" ".join(current))
    return parts


def _merge_small(pieces: list[_Piece], max_chars: int, min_chars: int) -> list[list[_Piece]]:
    groups: list[list[_Piece]] = []
    for piece in pieces:
        if groups:
            last = groups[-1]
            size = _rendered_length(last + [piece])
            if (_rendered_length(last) < min_chars or len(piece.text) < min_chars) and size <= max_chars:
                last.append(piece)
                continue
        groups.append([piece])

    # Rebalance a small trailing group by pulling pieces back from the one before.
    while (
        len(groups) >= 2
        and len(groups[-2]) > 1
        and _rendered_length(groups[-1]) < min_chars
        and _rendered_length([groups[-2][-1], *groups[-1]]) <= max_chars
    ):
        groups[-1].insert(0, groups[-2].pop())
    return groups


def _common_path(group: list[_Piece]) -> list[str]:
    path = list(group[0].path)
    for piece in group[1:]:
        length = 0
        while length < min(len(path), len(piece.path)) and path[length] == piece.path[length]:
            length += 1
        path = path[:length]
    return path


def _render(group: list[_Piece]) -> str:
    if len(group) == 1:
        return group[0].text
    common = len(_common_path(group))
    blocks = []
    for piece in group:
        leaf = " > ".join(piece.path[common:])
        blocks.append(f"{leaf}\n{piece.text}" if leaf else piece.text)
    return "\n\n".join(blocks)


def _rendered_length(group: list[_Piece]) -> int:
    return len(_render(group))


def _to_chunk(index: int, group: list[_Piece]) -> Chunk:
    content = _render(group)
    path = _common_path(group) if len(group) > 1 else group[0].path
    return Chunk(
        chunk_index=index,
        heading=" > ".join(path) or None,
        content=content,
        page_start=min(p.page_start for p in group),
        page_end=max(p.page_end for p in group),
        token_count=math.ceil(len(content) / 4),
        content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )
