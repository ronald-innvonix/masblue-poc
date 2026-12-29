"""Extract and chunk text from manual and policy PDF documents."""

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache
from io import BytesIO
from typing import Any, Protocol, cast

import numpy as np
import pymupdf
import tiktoken
from PIL import Image

_TOKENIZER = tiktoken.get_encoding("cl100k_base")
_PDF_LIBRARY: Any = cast(Any, pymupdf)
PDF_EXTRACTION_VERSION = "rapidocr-v1"


def pdf_extraction_hash(pdf_bytes: bytes) -> str:
    """Fingerprint source bytes together with extraction logic for safe reindexing."""
    return hashlib.sha256(f"{PDF_EXTRACTION_VERSION}:".encode("ascii") + pdf_bytes).hexdigest()


class _OcrOutput(Protocol):
    txts: list[str] | None
    boxes: Any


class _OcrEngine(Protocol):
    def __call__(self, image: Any) -> _OcrOutput: ...


@lru_cache(maxsize=1)
def _get_ocr_engine() -> _OcrEngine:
    """Create one local CPU OCR engine lazily, only when a page needs OCR."""
    from rapidocr import RapidOCR

    return cast(_OcrEngine, RapidOCR())


def pdf_pages(
    pdf_bytes: bytes,
    *,
    include_images: bool = True,
) -> list[tuple[int, str, list[bytes]]]:
    """Extract page text, OCR weak pages, and optionally retain embedded image bytes.

    Native PDF text remains authoritative when it is substantial and readable. OCR is
    a local fallback for image-only pages and pages whose text layer is clearly poor.
    """
    pages: list[tuple[int, str, list[bytes]]] = []
    try:
        with _PDF_LIBRARY.open(stream=pdf_bytes, filetype="pdf") as document:
            for page_index, page in enumerate(document, start=1):
                text = page.get_text("text", sort=True).strip()
                if _needs_ocr(text):
                    try:
                        ocr_text = _ocr_page(page)
                    except Exception:
                        # OCR is an enhancement; a broken model must not make a PDF
                        # with a usable native text layer unavailable.
                        ocr_text = ""
                    if _prefer_ocr_text(text, ocr_text):
                        text = ocr_text
                images = []
                if include_images:
                    for item in page.get_images():
                        image = _PDF_LIBRARY.Pixmap(document, item[0])
                        if image.n > 4:
                            image = _PDF_LIBRARY.Pixmap(_PDF_LIBRARY.csRGB, image)
                        images.append(image.tobytes("png"))
                pages.append((page_index, text, images))
    except (RuntimeError, ValueError) as exc:
        raise ValueError("PDF could not be read") from exc
    return pages


def _text_quality(value: str) -> tuple[int, float]:
    """Rank extracted text by readable characters, then useful character ratio."""
    compact = re.sub(r"\s+", "", value)
    if not compact:
        return (0, 0.0)
    readable = sum(character.isalnum() for character in compact)
    return readable, readable / len(compact)


def _needs_ocr(value: str) -> bool:
    """Detect missing, very short, or visibly corrupted PDF text layers."""
    readable, ratio = _text_quality(value)
    return (
        readable < 45
        or ratio < 0.45
        or "\ufffd" in value
        or bool(re.search(r"[\ue000-\uf8ff]", value))
    )


def _prefer_ocr_text(native_text: str, ocr_text: str) -> bool:
    """Use OCR only when it returns enough text with a clear quality improvement."""
    native_readable, native_ratio = _text_quality(native_text)
    ocr_readable, ocr_ratio = _text_quality(ocr_text)
    if ocr_readable < 20:
        return False
    return (
        native_readable == 0
        or (native_readable < 45 and ocr_readable > native_readable)
        or (ocr_readable >= native_readable and ocr_ratio >= native_ratio)
        or (ocr_ratio >= native_ratio + 0.12 and ocr_readable >= native_readable * 0.5)
    )


def _ocr_page(page: Any) -> str:
    """Render one weak page and return RapidOCR text in visual reading order."""
    pixmap = page.get_pixmap(matrix=_PDF_LIBRARY.Matrix(2, 2), alpha=False)
    with Image.open(BytesIO(pixmap.tobytes("png"))) as image:
        result = _get_ocr_engine()(np.asarray(image.convert("RGB")))
    texts = result.txts or []
    boxes = result.boxes
    if boxes is None:
        return "\n".join(text.strip() for text in texts if text.strip())
    rows = []
    for box, text in zip(boxes, texts, strict=False):
        if not text.strip():
            continue
        coordinates = np.asarray(box)
        rows.append((float(coordinates[:, 1].min()), float(coordinates[:, 0].min()), text.strip()))
    rows.sort(key=lambda row: (row[0], row[1]))
    return "\n".join(text for _, _, text in rows)


def chunks_from_pages(
    pages: Iterable[tuple[int, str]],
    *,
    max_tokens: int = 700,
    overlap_tokens: int = 80,
) -> list[tuple[str, int, str]]:
    """Split page text at paragraph boundaries while retaining page citations."""
    chunks: list[tuple[str, int, str]] = []
    for page_number, page_text in pages:
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", page_text) if part.strip()]
        bounded_paragraphs: list[str] = []
        for paragraph in paragraphs:
            tokens = _TOKENIZER.encode(paragraph)
            if len(tokens) <= max_tokens:
                bounded_paragraphs.append(paragraph)
                continue
            bounded_paragraphs.extend(
                _TOKENIZER.decode(tokens[offset : offset + max_tokens])
                for offset in range(0, len(tokens), max_tokens)
            )
        active: list[str] = []
        active_tokens = 0
        for paragraph in bounded_paragraphs:
            paragraph_tokens = len(_TOKENIZER.encode(paragraph))
            if active and active_tokens + paragraph_tokens > max_tokens:
                combined = "\n\n".join(active)
                chunks.append((combined, page_number, _section_reference(combined)))
                available_overlap = min(overlap_tokens, max_tokens - paragraph_tokens)
                overlap = (
                    _TOKENIZER.decode(_TOKENIZER.encode(combined)[-available_overlap:])
                    if available_overlap > 0
                    else ""
                )
                active = [overlap, paragraph] if overlap else [paragraph]
                active_tokens = len(_TOKENIZER.encode(overlap)) + paragraph_tokens
            else:
                active.append(paragraph)
                active_tokens += paragraph_tokens
        if active:
            combined = "\n\n".join(active)
            chunks.append((combined, page_number, _section_reference(combined)))
    return chunks


def count_tokens(value: str) -> int:
    """Return a stable approximate token count for stored document text."""
    return len(_TOKENIZER.encode(value))


def redact_pii(value: str, names: tuple[str, ...]) -> str:
    """Remove common direct identifiers before text is embedded or sent to a model."""
    for name in sorted(set(names), key=len, reverse=True):
        if len(name) > 2:
            value = re.sub(re.escape(name), "[REDACTED NAME]", value, flags=re.IGNORECASE)
    value = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[REDACTED EMAIL]", value)
    value = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED ID]", value)
    value = re.sub(
        r"\b\d{1,6}\s+[A-Za-z0-9.'# -]{2,60}\s"
        r"(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|Drive|Dr\.?|"
        r"Lane|Ln\.?|Court|Ct\.?|Way)\b",
        "[REDACTED ADDRESS]",
        value,
        flags=re.IGNORECASE,
    )
    return re.sub(
        r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)",
        "[REDACTED PHONE]",
        value,
    )


def _section_reference(value: str) -> str:
    """Find a concise heading-like line to use as a citation reference."""
    for line in value.splitlines():
        candidate = line.strip()
        if 2 <= len(candidate) <= 150 and (candidate.isupper() or candidate[:1].isdigit()):
            return candidate
    return "Document text"


def structured_manual_chunks(
    content: dict[str, Any],
    *,
    max_tokens: int = 700,
    overlap_tokens: int = 80,
) -> list[tuple[str, None, str, dict[str, Any]]]:
    """Chunk authored manual JSON within its section and retain a stable location."""
    sections: list[tuple[str, str, str]] = []
    ignored_keys = {"id", "key", "slug", "section_id", "step_id"}
    title_keys = ("title", "heading", "name", "label", "step_title", "section_title")
    id_keys = ("section_id", "step_id", "id", "key", "slug")

    def walk(value: Any, path: tuple[str, ...], stable_id: str | None = None) -> None:
        if isinstance(value, dict):
            heading = next(
                (str(value[key]).strip() for key in title_keys if isinstance(value.get(key), str)
                 and value[key].strip()),
                None,
            )
            explicit_id = next(
                (str(value[key]).strip() for key in id_keys if isinstance(value.get(key), str)
                 and value[key].strip()),
                None,
            )
            current_path = path + ((heading,) if heading and heading.casefold() not in {
                part.casefold() for part in path
            } else ())
            for key, child in value.items():
                if key in ignored_keys or (key in title_keys and isinstance(child, str)):
                    continue
                label = _humanize_key(key)
                if isinstance(child, str) and child.strip():
                    section_path = current_path + ((label,) if label.casefold() not in {
                        part.casefold() for part in current_path
                    } else ())
                    section_id = explicit_id or _stable_location_id(section_path)
                    sections.append((" / ".join(section_path) or label, section_id, child.strip()))
                elif isinstance(child, (dict, list)):
                    next_path = current_path
                    if label.casefold() not in {part.casefold() for part in current_path}:
                        next_path += (label,)
                    walk(child, next_path, explicit_id or stable_id)
                elif isinstance(child, int | float | bool):
                    section_path = current_path + (label,)
                    sections.append((" / ".join(section_path), explicit_id or _stable_location_id(section_path), str(child)))
        elif isinstance(value, list):
            for index, child in enumerate(value, start=1):
                indexed_path = path + (f"Step {index}",) if len(value) > 1 else path
                walk(child, indexed_path, stable_id)
        elif isinstance(value, str) and value.strip():
            section_path = path or ("Manual content",)
            sections.append((" / ".join(section_path), stable_id or _stable_location_id(section_path), value.strip()))

    walk(content, ())
    result: list[tuple[str, None, str, dict[str, Any]]] = []
    for heading_path, section_id, text_value in sections:
        for text_chunk, _, _ in chunks_from_pages(
            [(1, redact_pii(text_value, ()))],
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        ):
            result.append(
                (
                    text_chunk,
                    None,
                    heading_path[:150],
                    {"section_id": section_id, "heading_path": heading_path.split(" / ")},
                )
            )
    return result


def _humanize_key(value: str) -> str:
    """Turn JSON field names into short readable source-location labels."""
    return re.sub(r"\s+", " ", re.sub(r"[_-]+", " ", value)).strip().title() or "Section"


def _stable_location_id(path: tuple[str, ...]) -> str:
    """Create a URL-safe deterministic fallback anchor for legacy manual JSON."""
    value = unicodedata.normalize("NFKD", ".".join(path)).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return slug[:120] or "manual-content"
