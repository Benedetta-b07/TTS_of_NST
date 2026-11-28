"""PDF extraction, Vietnamese text normalization, and smart chunking service."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import fitz  # PyMuPDF

PauseType = Literal["short", "long"]

# Regex patterns for cleaning PDF artifacts
_PAGE_NUM_ONLY_RE = re.compile(
    r"^\s*(?:[-–—•|]*\s*(?:trang|page|tr\.?|p\.?)?\s*\d+(?:\s*/\s*\d+)?\s*[-–—•|]*)\s*$",
    re.IGNORECASE,
)
_CHAPTER_HEADING_RE = re.compile(
    r"^\s*(?:chương|phần|hồi|quyển|tập|mục|lời nói đầu|lời mở đầu|mở đầu|kết luận|phụ lục)\b",
    re.IGNORECASE,
)
_DIALOGUE_DASH_RE = re.compile(r"^\s*[-–—―•▪◦]\s+")
_INLINE_SENTENCE_END_RE = re.compile(r'[.?!…:;»"”\')\]]\s*$')
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!…])\s+")
_WHITESPACE_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_DOT_RE = re.compile(r"\.{3,}")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\ufeff\u00ad]")

# Vietnamese number reading tables
_DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
_SCALES = ["", "nghìn", "triệu", "tỷ", "nghìn tỷ", "triệu tỷ"]


@dataclass(slots=True)
class TextChunk:
    """A single TTS-ready text segment with pause metadata."""

    index: int
    text: str
    pause_type: PauseType
    page: int


def get_pdf_page_count(pdf_path: str | Path) -> int:
    """Return total page count of a PDF file quickly."""
    with fitz.open(str(pdf_path)) as doc:
        return len(doc)


def _read_three_digits(num: int, full_hundreds: bool = False) -> str:
    """Convert an integer 0..999 to Vietnamese words."""
    hundreds = num // 100
    tens = (num % 100) // 10
    ones = num % 10
    parts: list[str] = []

    if hundreds > 0 or full_hundreds:
        parts.append(f"{_DIGITS[hundreds]} trăm")
        if tens == 0 and ones > 0:
            parts.append("lẻ")

    if tens > 1:
        parts.append(f"{_DIGITS[tens]} mươi")
        if ones == 1:
            parts.append("mốt")
        elif ones == 4:
            parts.append("tư")
        elif ones == 5:
            parts.append("lăm")
        elif ones > 0:
            parts.append(_DIGITS[ones])
    elif tens == 1:
        parts.append("mười")
        if ones == 5:
            parts.append("lăm")
        elif ones > 0:
            parts.append(_DIGITS[ones])
    elif ones > 0:
        parts.append(_DIGITS[ones])

    return " ".join(parts)


def number_to_vietnamese(n: int) -> str:
    """Convert an integer to Vietnamese words."""
    if n == 0:
        return "không"
    if n < 0:
        return f"âm {number_to_vietnamese(-n)}"

    groups: list[int] = []
    temp = n
    while temp > 0:
        groups.append(temp % 1000)
        temp //= 1000

    if len(groups) > len(_SCALES):
        # Fallback: read digit by digit for extremely large numbers
        return " ".join(_DIGITS[int(ch)] for ch in str(n))

    parts: list[str] = []
    highest = len(groups) - 1
    for i in range(highest, -1, -1):
        val = groups[i]
        if val == 0:
            continue
        full_hundreds = i < highest
        group_text = _read_three_digits(val, full_hundreds=full_hundreds)
        scale = _SCALES[i]
        if scale:
            parts.append(f"{group_text} {scale}")
        else:
            parts.append(group_text)

    return " ".join(parts)


def _replace_numbers_vietnamese(text: str) -> str:
    """Convert common numeric expressions into natural Vietnamese words."""

    # 1. Percentages: e.g., 25,5% or 100%
    def _pct_repl(match: re.Match[str]) -> str:
        raw = match.group(1).replace(".", "")
        if "," in raw:
            int_part, dec_part = raw.split(",", 1)
            dec_words = " ".join(_DIGITS[int(d)] for d in dec_part)
            return f"{number_to_vietnamese(int(int_part))} phẩy {dec_words} phần trăm"
        return f"{number_to_vietnamese(int(raw))} phần trăm"

    text = re.sub(r"\b(\d{1,3}(?:\.\d{3})*(?:,\d+)?|\d+(?:,\d+)?)%", _pct_repl, text)

    # 2. Dates dd/mm/yyyy or dd-mm-yyyy
    def _date_repl(match: re.Match[str]) -> str:
        day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            return (
                f"ngày {number_to_vietnamese(day)} "
                f"tháng {number_to_vietnamese(month)} "
                f"năm {number_to_vietnamese(year)}"
            )
        return match.group(0)

    text = re.sub(
        r"(?:\bngày\s+)?\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b",
        _date_repl,
        text,
        flags=re.IGNORECASE,
    )

    # 3. Vietnamese thousand-separated integers: e.g., 1.000.000 or 25.000
    def _thousand_repl(match: re.Match[str]) -> str:
        digits = match.group(0).replace(".", "")
        return number_to_vietnamese(int(digits))

    text = re.sub(r"\b\d{1,3}(?:\.\d{3})+\b", _thousand_repl, text)

    # 4. Decimal numbers with comma: e.g., 3,14
    def _decimal_repl(match: re.Match[str]) -> str:
        int_part = int(match.group(1))
        dec_part = match.group(2)
        if len(dec_part) <= 2:
            dec_words = number_to_vietnamese(int(dec_part))
            if dec_part.startswith("0"):
                dec_words = " ".join(_DIGITS[int(d)] for d in dec_part)
        else:
            dec_words = " ".join(_DIGITS[int(d)] for d in dec_part)
        return f"{number_to_vietnamese(int_part)} phẩy {dec_words}"

    text = re.sub(r"\b(\d+),(\d+)\b", _decimal_repl, text)

    # 5. Standalone integers up to 12 digits
    def _int_repl(match: re.Match[str]) -> str:
        raw = match.group(0)
        if len(raw) > 1 and raw.startswith("0"):
            # Phone numbers / codes starting with 0 -> read digit by digit
            return " ".join(_DIGITS[int(d)] for d in raw)
        return number_to_vietnamese(int(raw))

    text = re.sub(r"\b\d{1,12}\b", _int_repl, text)

    return text


def normalize_vietnamese_text(text: str) -> str:
    """Normalize Unicode, punctuation, dialogue dashes, and numbers for Vietnamese TTS."""
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL_CHARS_RE.sub("", text)

    # Normalize ellipsis and quotes
    text = _MULTI_DOT_RE.sub("…", text)
    text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    text = text.replace("«", '"').replace("»", '"')

    # Replace decorative symbols that confuse TTS
    text = re.sub(r"[•▪◦●■◆★☆※†‡§_~`^|\\<>]+", " ", text)
    text = re.sub(r"\*{2,}", " ", text)
    text = text.replace("*", " ")

    # Convert inline dashes used as pauses into commas
    text = re.sub(r"\s+[–—-]\s+", ", ", text)

    # Convert common symbols
    text = text.replace("&", " và ")
    text = text.replace("+", " cộng ")
    text = text.replace("=", " bằng ")

    # Normalize numbers into Vietnamese words
    text = _replace_numbers_vietnamese(text)

    # Clean repeated punctuation and whitespace
    text = re.sub(r"\s+([,.?!;:])", r"\1", text)
    text = re.sub(r"([,.?!;:])(?=[^\s\"'”)\]])", r"\1 ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _detect_repeated_headers_footers(pages_lines: list[list[str]]) -> tuple[set[str], set[str]]:
    """Detect repeated header/footer lines appearing across many pages."""
    total_pages = len(pages_lines)
    if total_pages < 3:
        return set(), set()

    first_line_counts: Counter[str] = Counter()
    last_line_counts: Counter[str] = Counter()

    for lines in pages_lines:
        if not lines:
            continue
        # Normalize digits when detecting headers/footers like "Chapter 1 | 12"
        first_norm = re.sub(r"\d+", "#", lines[0].strip().lower())
        last_norm = re.sub(r"\d+", "#", lines[-1].strip().lower())
        if len(first_norm) <= 80:
            first_line_counts[first_norm] += 1
        if len(last_norm) <= 80:
            last_line_counts[last_norm] += 1

    threshold = max(3, int(total_pages * 0.4))
    headers = {k for k, v in first_line_counts.items() if v >= threshold}
    footers = {k for k, v in last_line_counts.items() if v >= threshold}
    return headers, footers


def _extract_page_lines(page: fitz.Page) -> list[str]:
    """Extract ordered text lines from a PDF page while skipping tiny margin noise."""
    page_height = page.rect.height
    blocks = page.get_text("blocks")
    # Sort blocks top-to-bottom, left-to-right
    text_blocks = [b for b in blocks if b[6] == 0 and b[4].strip()]
    text_blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))

    lines: list[str] = []
    for x0, y0, x1, y1, text, *_ in text_blocks:
        # Check if block is in extreme header/footer margin (top 6% or bottom 6%)
        in_margin = (y1 < page_height * 0.06) or (y0 > page_height * 0.94)
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            if _PAGE_NUM_ONLY_RE.match(stripped):
                continue
            if in_margin and len(stripped) <= 6 and stripped.isdigit():
                continue
            lines.append(stripped)
    return lines


def _reconstruct_paragraphs(page_lines: list[str]) -> list[str]:
    """Merge wrapped mid-sentence lines into clean paragraphs."""
    if not page_lines:
        return []

    paragraphs: list[str] = []
    buffer = ""

    for line in page_lines:
        is_dialogue = bool(_DIALOGUE_DASH_RE.match(line))
        is_heading = bool(_CHAPTER_HEADING_RE.match(line)) and len(line) <= 100

        # Strip leading dialogue dash so TTS doesn't stumble on "-"
        clean_line = _DIALOGUE_DASH_RE.sub("", line).strip() if is_dialogue else line

        if not buffer:
            buffer = clean_line
            continue

        # Start a new paragraph on dialogue, chapter heading, or after sentence-ending punctuation
        if is_dialogue or is_heading:
            paragraphs.append(buffer)
            buffer = clean_line
        elif buffer.endswith("-") and not buffer.endswith(" -"):
            # Hyphenated word split across lines
            buffer = buffer[:-1] + clean_line
        elif _INLINE_SENTENCE_END_RE.search(buffer):
            # If previous line ended a sentence and current line starts uppercase/quote, likely new paragraph
            if clean_line and (clean_line[0].isupper() or clean_line[0] in '"\'“«'):
                paragraphs.append(buffer)
                buffer = clean_line
            else:
                buffer = f"{buffer} {clean_line}"
        else:
            # Mid-sentence line break -> merge seamlessly
            buffer = f"{buffer} {clean_line}"

    if buffer:
        paragraphs.append(buffer)

    return paragraphs


def _split_long_sentence(sentence: str, max_chars: int = 250) -> list[str]:
    """Split a long sentence into sub-chunks <= max_chars at natural punctuation/word boundaries."""
    sentence = sentence.strip()
    if len(sentence) <= max_chars:
        return [sentence] if sentence else []

    # Try splitting on strong clause delimiters first: ; : ,
    parts: list[str] = []
    remaining = sentence

    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        split_idx = -1

        # Prefer splitting after ; or : or ,
        for delim in ("; ", ": ", ", ", " - "):
            pos = window.rfind(delim)
            if pos >= int(max_chars * 0.35):
                split_idx = pos + len(delim) - 1
                break

        # Fallback: split at last whitespace
        if split_idx == -1:
            pos = window.rfind(" ")
            split_idx = pos if pos > 0 else max_chars

        chunk = remaining[:split_idx].strip()
        if chunk:
            parts.append(chunk)
        remaining = remaining[split_idx:].strip()

    if remaining:
        parts.append(remaining)

    return parts


def _chunk_paragraph(paragraph: str, page_num: int, max_chars: int = 250) -> list[tuple[str, PauseType, int]]:
    """Split a normalized paragraph into chunks with short/long pause markers."""
    normalized = normalize_vietnamese_text(paragraph)
    if not normalized:
        return []

    # Must contain at least one alphanumeric character to be speakable
    if not any(ch.isalnum() for ch in normalized):
        return []

    raw_sentences = _SENTENCE_SPLIT_RE.split(normalized)
    pieces: list[str] = []
    for sent in raw_sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) <= max_chars:
            pieces.append(sent)
        else:
            pieces.extend(_split_long_sentence(sent, max_chars=max_chars))

    # Merge very short adjacent fragments (< 35 chars) within the same paragraph if combined <= max_chars
    merged: list[str] = []
    for piece in pieces:
        if not any(ch.isalnum() for ch in piece):
            continue
        if merged and len(merged[-1]) < 35 and len(merged[-1]) + 1 + len(piece) <= max_chars:
            sep = " " if _INLINE_SENTENCE_END_RE.search(merged[-1]) else ", "
            merged[-1] = f"{merged[-1]}{sep}{piece}"
        else:
            merged.append(piece)

    result: list[tuple[str, PauseType, int]] = []
    for i, text in enumerate(merged):
        pause: PauseType = "long" if i == len(merged) - 1 else "short"
        result.append((text, pause, page_num))
    return result


def extract_chunks_from_pdf(pdf_path: str | Path, max_chars: int = 250) -> tuple[list[TextChunk], int]:
    """Extract cleaned, normalized, smart-chunked text from a Vietnamese PDF.

    Returns:
        Tuple of (chunks, total_pages).
    """
    raw_pages_lines: list[list[str]] = []
    with fitz.open(str(pdf_path)) as doc:
        total_pages = len(doc)
        for page in doc:
            raw_pages_lines.append(_extract_page_lines(page))

    headers, footers = _detect_repeated_headers_footers(raw_pages_lines)

    all_raw_chunks: list[tuple[str, PauseType, int]] = []
    for page_idx, lines in enumerate(raw_pages_lines, start=1):
        cleaned_lines = list(lines)
        if cleaned_lines:
            first_norm = re.sub(r"\d+", "#", cleaned_lines[0].strip().lower())
            if first_norm in headers:
                cleaned_lines.pop(0)
        if cleaned_lines:
            last_norm = re.sub(r"\d+", "#", cleaned_lines[-1].strip().lower())
            if last_norm in footers:
                cleaned_lines.pop()

        paragraphs = _reconstruct_paragraphs(cleaned_lines)
        for para in paragraphs:
            all_raw_chunks.extend(_chunk_paragraph(para, page_num=page_idx, max_chars=max_chars))

    chunks = [
        TextChunk(index=idx, text=text, pause_type=pause, page=page_num)
        for idx, (text, pause, page_num) in enumerate(all_raw_chunks)
    ]
    return chunks, total_pages
