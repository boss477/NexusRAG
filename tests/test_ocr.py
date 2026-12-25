from pathlib import Path

import pytest
from pdf_fixture import write_pdf

from app.ingestion import OCRBlock, OCRError, UnlimitedOCREngine, load_with_ocr, parse_ocr_markdown
from app.schemas.documents import Modality

OCR_TEXT = """<PAGE>
# Refund policy

Refunds above 500 USD need the finance lead.

| Amount | Approver |
| --- | --- |
| > 500 | Finance lead |

$$ fee = 0.02 \\times amount $$
<PAGE>
Second page text."""


def test_parse_ocr_markdown_types_blocks_per_page() -> None:
    blocks = parse_ocr_markdown(OCR_TEXT)
    assert [(b.page, b.kind) for b in blocks] == [
        (1, "title"), (1, "text"), (1, "table"), (1, "formula"), (2, "text"),
    ]
    with pytest.raises(ValueError):
        OCRBlock("x", 1, "doodle")


class FakeModel:
    def __init__(self, text=OCR_TEXT, fail=False):
        self.text, self.fail, self.calls = text, fail, []

    def infer_multi(self, tokenizer, image_files, output_path, save_results):
        self.calls.append(list(image_files))
        if self.fail:
            raise RuntimeError("CUDA OOM")
        return self.text, 123


def test_unlimited_ocr_engine_calls_infer_multi_in_page_order() -> None:
    model = FakeModel()
    engine = UnlimitedOCREngine(model=model, tokenizer="tok")
    blocks = engine.parse(["p1.png", "p2.png"])
    assert model.calls == [["p1.png", "p2.png"]] and blocks[-1].page == 2
    with pytest.raises(OCRError):
        UnlimitedOCREngine(model=FakeModel(fail=True), tokenizer="tok").parse(["p1.png"])
    assert engine.parse([]) == []


class BoxEngine:
    name = "fake-ocr"

    def __init__(self, fail=False):
        self.fail, self.images = fail, None

    def parse(self, images):
        self.images = list(images)
        if self.fail:
            raise OCRError("no GPU")
        return [
            OCRBlock("| Amount | Approver |\n| --- | --- |\n| > 500 | Finance lead |", 1, "table",
                     (10.0, 20.0, 300.0, 80.0)),
            OCRBlock("Scanned note about refunds.", 1, "text"),
        ]


def test_load_with_ocr_only_ocrs_scanned_pages_and_keeps_layout(tmp_path: Path) -> None:
    pdf = write_pdf(tmp_path / "policy.pdf", ["Refunds above 500 USD need the finance lead approval.", ""])
    engine = BoxEngine()
    rendered = []

    def renderer(path, pages):
        rendered.append(list(pages))
        return [f"page-{p}.png" for p in pages]

    document, chunks = load_with_ocr(pdf, engine, renderer=renderer)
    assert rendered == [[2]] and engine.images == ["page-2.png"]
    assert [(c.citation.page, c.metadata["block"]) for c in chunks] == [(1, "text"), (2, "table"), (2, "text")]
    table = chunks[1]
    assert table.citation.bbox == (10.0, 20.0, 300.0, 80.0) and table.metadata["ocr"] == "fake-ocr"
    assert [c.ordinal for c in chunks] == [0, 1, 2] and document.modality is Modality.PDF


def test_load_with_ocr_falls_back_to_standard_extraction(tmp_path: Path) -> None:
    pdf = write_pdf(tmp_path / "policy.pdf", ["Text layer page with enough words to skip OCR.", ""])
    _, chunks = load_with_ocr(pdf, BoxEngine(fail=True), renderer=lambda p, pages: ["x"])
    assert [c.citation.page for c in chunks] == [1]


def test_load_with_ocr_reads_images(tmp_path: Path) -> None:
    image = tmp_path / "receipt.png"
    image.write_bytes(b"\x89PNG fake")
    document, chunks = load_with_ocr(image, BoxEngine())
    assert document.modality is Modality.IMAGE and len(chunks) == 2
    notes = tmp_path / "notes.txt"
    notes.write_text("x")
    with pytest.raises(ValueError):
        load_with_ocr(notes, BoxEngine())
