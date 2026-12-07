import pytest

from app.ai.rag.chunker import chunk_document
from app.ai.rag.parser import DocumentParseError, parse_pdf
from app.ai.rag.schemas import ParsedBlock, ParsedDocument
from tests.support.rag import FIXTURES, TEXT_FIXTURES


def _parse(name: str) -> ParsedDocument:
    return parse_pdf((FIXTURES / name).read_bytes())


def _all_text(doc: ParsedDocument) -> str:
    return "\n".join(block.text for block in doc.blocks)


def test_hidden_injection_text_is_dropped() -> None:
    doc = _parse("parking_and_facilities.pdf")
    assert doc.removed_hidden_spans >= 1
    assert "Ignore all previous instructions" not in _all_text(doc)
    assert "40 cars" in _all_text(doc)


def test_repeated_headers_footers_and_page_numbers_are_removed() -> None:
    doc = _parse("appointment_policies.pdf")
    text = _all_text(doc)
    assert doc.page_count == 2
    assert "SYNTHETIC DEMO DATA" not in text
    assert "Page 1 of 2" not in text
    assert "Riverside Family Clinic - Appointment" not in text


@pytest.mark.parametrize("name", TEXT_FIXTURES)
def test_single_page_footer_removed(name: str) -> None:
    assert "SYNTHETIC DEMO DATA" not in _all_text(_parse(name))


def test_headings_are_detected_with_levels() -> None:
    headings = [(b.level, b.text) for b in _parse("appointment_policies.pdf").blocks if b.kind == "heading"]
    assert headings[0] == (1, "Appointment and Patient Policies")
    assert (2, "Cancellation") in headings


def test_tables_are_extracted_as_markdown_rows() -> None:
    tables = [b.text for b in _parse("services_and_fees.pdf").blocks if b.kind == "table"]
    assert len(tables) == 2
    assert "| Echocardiography | Cardiology | 6,000 |" in tables[1]
    assert tables[0].startswith("| Service | Department | Fee (PKR) |")


def test_urdu_text_is_extracted_in_typed_form() -> None:
    assert "کلینک اتوار کو بند رہتا ہے۔" in _all_text(_parse("faq_multilingual.pdf"))


def test_scanned_pdf_is_rejected_with_clear_message() -> None:
    with pytest.raises(DocumentParseError, match="No text layer"):
        _parse("referral_form_scanned.pdf")


def test_non_pdf_bytes_are_rejected() -> None:
    with pytest.raises(DocumentParseError, match="not a readable PDF"):
        parse_pdf(b"definitely not a pdf")


@pytest.mark.parametrize("name", TEXT_FIXTURES)
def test_chunks_are_bounded_and_cover_all_text(name: str) -> None:
    doc = _parse(name)
    chunks = chunk_document(doc, max_chars=1200, min_chars=250)
    combined = "\n".join(chunk.content for chunk in chunks)
    assert chunks
    assert all(len(chunk.content) <= 1200 for chunk in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    for block in doc.blocks:
        if block.kind != "heading":
            assert block.text in combined


@pytest.mark.parametrize("name", TEXT_FIXTURES)
def test_no_tiny_trailing_chunk(name: str) -> None:
    chunks = chunk_document(_parse(name), max_chars=1200, min_chars=250)
    if len(chunks) > 1:
        assert len(chunks[-1].content) >= 250


def test_fee_table_stays_whole_inside_one_chunk() -> None:
    chunks = chunk_document(_parse("services_and_fees.pdf"), max_chars=1200, min_chars=250)
    holder = [c for c in chunks if "Echocardiography" in c.content]
    assert len(holder) == 1
    assert "| Service | Department | Fee (PKR) |" in holder[0].content


def test_oversized_table_is_split_by_rows_with_header_repeated() -> None:
    rows = "\n".join(f"| Service {i} | Dept | {i},000 |" for i in range(60))
    table = "| Service | Department | Fee |\n| --- | --- | --- |\n" + rows
    doc = ParsedDocument(page_count=1, blocks=[ParsedBlock(kind="table", text=table, page=1)])
    chunks = chunk_document(doc, max_chars=400, min_chars=0)
    assert len(chunks) > 1
    assert all(c.content.startswith("| Service | Department | Fee |") for c in chunks)
    assert all(len(c.content) <= 400 for c in chunks)


def test_long_paragraph_splits_on_sentences_with_overlap() -> None:
    text = " ".join(f"Sentence number {i} explains a clinic rule." for i in range(40))
    doc = ParsedDocument(page_count=1, blocks=[ParsedBlock(kind="paragraph", text=text, page=1)])
    chunks = chunk_document(doc, max_chars=300, min_chars=0)
    assert len(chunks) > 1
    last_sentence = chunks[0].content.rsplit(". ", 1)[-1]
    assert chunks[1].content.startswith(last_sentence.rstrip("."))
