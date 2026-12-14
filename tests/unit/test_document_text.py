"""PDF extraction quality and OCR fallback coverage."""

import pymupdf

from app.utils import document_text


def _pdf_with_text(value: str) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), value)
    payload = document.tobytes()
    document.close()
    return payload


def test_pdf_pages_keep_good_native_text_without_ocr(monkeypatch) -> None:
    native_text = "Named insured Sarah Johnson policy declaration coverage details"
    called = False

    def unexpected_ocr(page) -> str:
        nonlocal called
        called = True
        return "unreliable OCR output"

    monkeypatch.setattr(document_text, "_ocr_page", unexpected_ocr)

    pages = document_text.pdf_pages(_pdf_with_text(native_text), include_images=False)

    assert pages[0][0] == 1
    assert native_text.strip() in pages[0][1]
    assert called is False


def test_pdf_pages_use_ocr_when_native_text_is_too_short(monkeypatch) -> None:
    expected = "Total Property Premium $7,970.00 Policy ID P-10-2026-4"
    calls = 0

    def fake_ocr(page) -> str:
        nonlocal calls
        calls += 1
        return expected

    monkeypatch.setattr(document_text, "_ocr_page", fake_ocr)

    pages = document_text.pdf_pages(_pdf_with_text("x"), include_images=False)

    assert pages[0][1] == expected
    assert calls == 1


def test_pdf_pages_keep_native_text_when_ocr_fails(monkeypatch) -> None:
    native_text = "Sarah Johnson policy declarations and premium information"

    def failing_ocr(page) -> str:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(document_text, "_ocr_page", failing_ocr)

    pages = document_text.pdf_pages(_pdf_with_text(native_text), include_images=False)

    assert native_text.strip() in pages[0][1]


def test_pdf_extraction_hash_tracks_pipeline_version(monkeypatch) -> None:
    payload = b"%PDF-1.7 sample"
    first = document_text.pdf_extraction_hash(payload)
    monkeypatch.setattr(document_text, "PDF_EXTRACTION_VERSION", "rapidocr-v2")

    assert document_text.pdf_extraction_hash(payload) != first
