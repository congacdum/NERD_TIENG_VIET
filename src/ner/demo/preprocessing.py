"""Vietnamese text preprocessing with exact NFC-to-original character offset mapping."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata

from pyvi import ViTokenizer

from .constants import MAX_INPUT_CHARS, MAX_INPUT_TOKENS


class PreprocessingError(ValueError):
    """Raised when user text cannot be safely preprocessed or exceeds guardrails."""


@dataclass(frozen=True)
class TokenSpan:
    """Single model token aligned to its exact slice in ``original_text``."""

    text: str
    char_start: int  # inclusive index in original_text
    char_end: int    # exclusive index in original_text


@dataclass(frozen=True)
class PreprocessedInput:
    """Result of preprocessing user input for either word-level or syllable-level models."""

    original_text: str
    normalized_text: str
    input_mode: str         # "natural" | "presegmented"
    tokenization_level: str # "word" | "syllable"
    tokenizer_name: str
    tokens: list[TokenSpan]
    warnings: list[str] = field(default_factory=list)
    offset_mapping_ok: bool = True

    @property
    def token_texts(self) -> list[str]:
        return [tok.text for tok in self.tokens]


_SYLLABLE_PATTERN = re.compile(
    r"\d+(?:/\d+){1,2}|\d+(?:[.,]\d+)+|[^\W_]+|[^\w\s]|_",
    flags=re.UNICODE,
)


def _normalize_nfc_with_raw_map(raw_text: str) -> tuple[str, list[int], list[int]]:
    """Normalize text to NFC while recording exact [raw_start, raw_end) for every NFC char."""
    clusters: list[tuple[str, int, int]] = []
    idx = 0
    length = len(raw_text)
    while idx < length:
        start = idx
        idx += 1
        while idx < length and unicodedata.category(raw_text[idx]) in {"Mn", "Mc"}:
            idx += 1
        clusters.append((raw_text[start:idx], start, idx))

    nfc_chars: list[str] = []
    raw_starts: list[int] = []
    raw_ends: list[int] = []
    for cluster_text, raw_start, raw_end in clusters:
        norm = unicodedata.normalize("NFC", cluster_text)
        for ch in norm:
            nfc_chars.append(ch)
            raw_starts.append(raw_start)
            raw_ends.append(raw_end)

    return "".join(nfc_chars), raw_starts, raw_ends


def _to_raw_span(
    nfc_start: int,
    nfc_end: int,
    raw_starts: list[int],
    raw_ends: list[int],
    raw_text_len: int,
) -> tuple[int, int]:
    if not raw_starts:
        return 0, 0
    if nfc_start < 0 or nfc_end <= nfc_start or nfc_end > len(raw_starts):
        raise PreprocessingError(
            "Không thể ánh xạ vị trí ký tự từ chuỗi chuẩn hóa về văn bản gốc."
        )
    char_start = raw_starts[nfc_start]
    char_end = raw_ends[nfc_end - 1]
    if not (0 <= char_start < char_end <= raw_text_len):
        raise PreprocessingError("Khoảng offset ký tự gốc không hợp lệ.")
    return char_start, char_end


def _match_token_at_cursor(nfc_text: str, cursor: int, token: str) -> tuple[int, int] | None:
    """Match one token strictly at or immediately after leading whitespace from ``cursor``."""
    n = len(nfc_text)
    while cursor < n and nfc_text[cursor].isspace():
        cursor += 1
    if cursor >= n:
        return None

    # Fast exact match at cursor (covers ordinary tokens, punctuation, and literal `_`).
    if nfc_text.startswith(token, cursor):
        return cursor, cursor + len(token)

    # Compound word-level token produced by pyvi (e.g. "Bệnh_viện" matching "Bệnh   viện").
    if "_" in token:
        parts = token.split("_")
        # Preserve leading/trailing underscores if a literal "_" token slipped in.
        if all(parts):
            pos = cursor
            matched_all = True
            for part_idx, part in enumerate(parts):
                if part_idx > 0:
                    if pos < n and nfc_text[pos] == "_":
                        pos += 1
                    elif pos < n and nfc_text[pos].isspace():
                        while pos < n and nfc_text[pos].isspace():
                            pos += 1
                    else:
                        matched_all = False
                        break
                if not nfc_text.startswith(part, pos):
                    matched_all = False
                    break
                pos += len(part)
            if matched_all:
                return cursor, pos

    return None


@dataclass(frozen=True)
class _NfcTokenSpan:
    text: str
    nfc_start: int
    nfc_end: int


def _align_pyvi_tokens_to_nfc(nfc_text: str, pyvi_tokens: list[str]) -> list[_NfcTokenSpan] | None:
    """Align tokens sequentially left-to-right; return None instead of guessing on mismatch."""
    aligned: list[_NfcTokenSpan] = []
    cursor = 0
    n = len(nfc_text)
    for token in pyvi_tokens:
        match = _match_token_at_cursor(nfc_text, cursor, token)
        if match is None:
            return None
        start, end = match
        aligned.append(_NfcTokenSpan(text=token, nfc_start=start, nfc_end=end))
        cursor = end

    # Ensure no non-whitespace tail remained unmatched.
    while cursor < n and nfc_text[cursor].isspace():
        cursor += 1
    if cursor != n:
        return None
    return aligned


def _merge_contiguous_slash_dates(spans: list[_NfcTokenSpan]) -> list[_NfcTokenSpan]:
    """Rejoin slash dates (e.g. 15/03/2020, 2/3) ONLY when strictly contiguous in source text."""
    merged: list[_NfcTokenSpan] = []
    i = 0
    total = len(spans)
    while i < total:
        if (
            i + 4 < total
            and spans[i].text.isdigit()
            and spans[i + 1].text == "/"
            and spans[i + 2].text.isdigit()
            and spans[i + 3].text == "/"
            and spans[i + 4].text.isdigit()
            and spans[i].nfc_end == spans[i + 1].nfc_start
            and spans[i + 1].nfc_end == spans[i + 2].nfc_start
            and spans[i + 2].nfc_end == spans[i + 3].nfc_start
            and spans[i + 3].nfc_end == spans[i + 4].nfc_start
        ):
            merged.append(
                _NfcTokenSpan(
                    text="".join(spans[k].text for k in range(i, i + 5)),
                    nfc_start=spans[i].nfc_start,
                    nfc_end=spans[i + 4].nfc_end,
                )
            )
            i += 5
            continue

        if (
            i + 2 < total
            and spans[i].text.isdigit()
            and spans[i + 1].text == "/"
            and spans[i + 2].text.isdigit()
            and spans[i].nfc_end == spans[i + 1].nfc_start
            and spans[i + 1].nfc_end == spans[i + 2].nfc_start
        ):
            merged.append(
                _NfcTokenSpan(
                    text="".join(spans[k].text for k in range(i, i + 3)),
                    nfc_start=spans[i].nfc_start,
                    nfc_end=spans[i + 2].nfc_end,
                )
            )
            i += 3
            continue

        merged.append(spans[i])
        i += 1
    return merged


def _validate_token_spans(tokens: list[TokenSpan], original_len: int) -> None:
    if len(tokens) > MAX_INPUT_TOKENS:
        raise PreprocessingError(
            f"Câu có {len(tokens)} token, vượt giới hạn tối đa {MAX_INPUT_TOKENS} token của giao diện demo."
        )
    prev_end = 0
    for tok in tokens:
        if not (0 <= tok.char_start < tok.char_end <= original_len):
            raise PreprocessingError("Không thể ánh xạ token hợp lệ về câu gốc.")
        if tok.char_start < prev_end:
            raise PreprocessingError("Phát hiện chồng lấn vị trí ký tự khi ánh xạ câu gốc.")
        prev_end = tok.char_end


def preprocess_text(
    raw_text: str,
    *,
    input_mode: str = "natural",
    tokenization_level: str = "word",
) -> PreprocessedInput:
    """Preprocess Vietnamese input text into aligned word-level or syllable-level tokens."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise PreprocessingError("Vui lòng nhập câu tiếng Việt trước khi chạy nhận dạng.")
    if len(raw_text) > MAX_INPUT_CHARS:
        raise PreprocessingError(
            f"Độ dài câu ({len(raw_text)} ký tự) vượt giới hạn {MAX_INPUT_CHARS} ký tự cho phép."
        )
    if input_mode not in {"natural", "presegmented"}:
        raise ValueError(f"Unsupported input_mode={input_mode!r}")
    if tokenization_level not in {"word", "syllable"}:
        raise ValueError(f"Unsupported tokenization_level={tokenization_level!r}")

    nfc_text, raw_starts, raw_ends = _normalize_nfc_with_raw_map(raw_text)
    warnings: list[str] = []

    if input_mode == "presegmented":
        raw_matches = list(re.finditer(r"\S+", nfc_text))
        if not raw_matches:
            raise PreprocessingError("Không tìm thấy token hợp lệ trong câu đầu vào.")

        spans: list[TokenSpan] = []
        split_compounds = False
        for m in raw_matches:
            tok = m.group(0)
            nfc_s, nfc_e = m.start(), m.end()
            if tokenization_level == "syllable" and "_" in tok and len(tok) > 1:
                parts = [p for p in tok.split("_") if p]
                if len(parts) > 1:
                    split_compounds = True
                    sub_pos = nfc_s
                    for part in parts:
                        found = nfc_text.find(part, sub_pos, nfc_e)
                        if found == -1:
                            raise PreprocessingError(
                                "Không thể tách âm tiết mà vẫn giữ nguyên ánh xạ ký tự cho token có dấu '_'."
                            )
                        rs, re_ = _to_raw_span(
                            found, found + len(part), raw_starts, raw_ends, len(raw_text)
                        )
                        spans.append(TokenSpan(text=part, char_start=rs, char_end=re_))
                        sub_pos = found + len(part)
                    continue

            rs, re_ = _to_raw_span(nfc_s, nfc_e, raw_starts, raw_ends, len(raw_text))
            spans.append(TokenSpan(text=tok, char_start=rs, char_end=re_))

        if split_compounds:
            warnings.append(
                "Mô hình mức âm tiết đã tự động tách các từ ghép nối dấu '_' thành từng âm tiết riêng."
            )
        _validate_token_spans(spans, len(raw_text))
        return PreprocessedInput(
            original_text=raw_text,
            normalized_text=nfc_text,
            input_mode=input_mode,
            tokenization_level=tokenization_level,
            tokenizer_name=(
                "Tách theo khoảng trắng (giữ nguyên dấu '_')"
                if not split_compounds
                else "Tách âm tiết từ câu đã tách từ"
            ),
            tokens=spans,
            warnings=warnings,
            offset_mapping_ok=True,
        )

    # Mode 1: Natural Vietnamese text
    if tokenization_level == "word":
        segmented_str = ViTokenizer.tokenize(nfc_text)
        pyvi_tokens = segmented_str.split()
        if not pyvi_tokens:
            raise PreprocessingError("Bộ tách từ không tạo được token nào từ văn bản đã nhập.")

        aligned_nfc = _align_pyvi_tokens_to_nfc(nfc_text, pyvi_tokens)
        if aligned_nfc is None:
            if len(pyvi_tokens) > MAX_INPUT_TOKENS:
                raise PreprocessingError(
                    f"Câu có {len(pyvi_tokens)} token, vượt giới hạn tối đa {MAX_INPUT_TOKENS} token."
                )
            warnings.append(
                "Không thể ánh xạ chính xác toàn bộ token từ pyvi về vị trí ký tự trong câu gốc (ví dụ do ký tự đặc biệt); phần tô màu trực tiếp trên câu gốc sẽ được tắt để tránh tô sai vị trí."
            )
            fallback_spans = [TokenSpan(text=tok, char_start=0, char_end=0) for tok in pyvi_tokens]
            return PreprocessedInput(
                original_text=raw_text,
                normalized_text=nfc_text,
                input_mode=input_mode,
                tokenization_level=tokenization_level,
                tokenizer_name="pyvi (ViTokenizer, offline)",
                tokens=fallback_spans,
                warnings=warnings,
                offset_mapping_ok=False,
            )

        merged_nfc = _merge_contiguous_slash_dates(aligned_nfc)
        spans = [
            TokenSpan(
                text=item.text,
                char_start=_to_raw_span(
                    item.nfc_start, item.nfc_end, raw_starts, raw_ends, len(raw_text)
                )[0],
                char_end=_to_raw_span(
                    item.nfc_start, item.nfc_end, raw_starts, raw_ends, len(raw_text)
                )[1],
            )
            for item in merged_nfc
        ]
        _validate_token_spans(spans, len(raw_text))
        return PreprocessedInput(
            original_text=raw_text,
            normalized_text=nfc_text,
            input_mode=input_mode,
            tokenization_level=tokenization_level,
            tokenizer_name="pyvi (ViTokenizer, offline) + giữ nguyên ngày DD/MM(/YYYY)",
            tokens=spans,
            warnings=warnings,
            offset_mapping_ok=True,
        )

    # Natural mode + syllable level
    syllable_matches = list(_SYLLABLE_PATTERN.finditer(nfc_text))
    if not syllable_matches:
        raise PreprocessingError("Không tìm thấy âm tiết hoặc dấu câu hợp lệ.")
    spans = []
    for m in syllable_matches:
        rs, re_ = _to_raw_span(m.start(), m.end(), raw_starts, raw_ends, len(raw_text))
        spans.append(TokenSpan(text=m.group(0), char_start=rs, char_end=re_))
    _validate_token_spans(spans, len(raw_text))
    return PreprocessedInput(
        original_text=raw_text,
        normalized_text=nfc_text,
        input_mode=input_mode,
        tokenization_level="syllable",
        tokenizer_name="Tách âm tiết & dấu câu tiếng Việt",
        tokens=spans,
        warnings=warnings,
        offset_mapping_ok=True,
    )
