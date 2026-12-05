"""Explicit PhoBERT subword alignment, word-aware sliding windows, and cross-batch merge.

Implements locked decisions D-009 and D-010:
- Single validated window budget (``validate_window_budget``) shared across all stages.
- Explicit word-to-subword mapping on ``PhobertTokenizer`` (slow BPE, no ``.word_ids()``).
- First-subword labeling with ``IGNORE_INDEX = -100`` independent of ``attention_mask = 1``.
- Word-aware sliding windows with guaranteed strict forward progress (including ``[1, 254, 1]``).
- Single-Window Supervision: each word is supervised and decoded in exactly one owner window
  chosen by maximum ``margin(w, c) = min(s_left, L_c - s_right)`` (tie-break: smaller ``start_w``).
- Cross-batch merging keyed by ``(sentence_id, word_idx)`` rejecting negative/duplicate/missing IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100
DEFAULT_MODEL_MAX_LENGTH = 256
DEFAULT_NUM_SPECIAL_TOKENS = 2


@dataclass(frozen=True)
class OversizedWordEvent:
    """Audit record emitted when an oversized word is explicitly truncated."""

    sentence_id: int | None
    word_idx: int
    original_subwords: int
    kept_subwords: int
    dropped_subwords: int


@dataclass(frozen=True)
class EncodedSentence:
    """Result of encoding one word-level sentence into per-word subword IDs."""

    words: list[str]
    word_subwords: list[list[int]]
    truncated_events: list[OversizedWordEvent]


@dataclass(frozen=True)
class RawWindow:
    """Unowned word-aligned content slice before owner-window assignment."""

    window_index: int
    start_w: int
    end_w: int
    content_length: int
    word_spans: dict[int, tuple[int, int]]


@dataclass(frozen=True)
class WindowSpec:
    """Finalized PhoBERT input window ready for batching (train or inference)."""

    sentence_id: int
    window_index: int
    start_w: int
    end_w: int
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int] | None
    owner_word_indices: list[int]
    owner_subword_positions: list[int]
    word_first_subword_positions: dict[int, int]


def _has_whitespace(value: str) -> bool:
    return any(ch.isspace() for ch in value)


def _require_non_bool_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}: {value!r}")
    return value


def validate_window_budget(
    max_length: int,
    doc_stride: int,
    *,
    model_max_length: int = DEFAULT_MODEL_MAX_LENGTH,
    num_special_tokens: int = DEFAULT_NUM_SPECIAL_TOKENS,
) -> int:
    """Validate window parameters and return the single content budget ``max_content``.

    Constraints (T005-F01):
    - ``num_special_tokens + 1 <= max_length <= model_max_length``
    - ``max_content = max_length - num_special_tokens``
    - ``0 <= doc_stride < max_content``
    """
    _require_non_bool_int("max_length", max_length)
    _require_non_bool_int("doc_stride", doc_stride)
    _require_non_bool_int("model_max_length", model_max_length)
    _require_non_bool_int("num_special_tokens", num_special_tokens)

    if num_special_tokens < 0:
        raise ValueError(f"num_special_tokens must be >= 0, got {num_special_tokens}")
    min_length = num_special_tokens + 1
    if max_length < min_length or max_length > model_max_length:
        raise ValueError(
            f"max_length={max_length} out of valid range [{min_length}, {model_max_length}]"
        )
    max_content = max_length - num_special_tokens
    if doc_stride < 0 or doc_stride >= max_content:
        raise ValueError(
            f"doc_stride={doc_stride} out of valid range [0, {max_content - 1}] "
            f"for max_content={max_content}"
        )
    return max_content


def encode_words(
    words: Sequence[str],
    tokenizer: Any,
    *,
    max_content: int | None = None,
    allow_oversized_word_truncation: bool = False,
    sentence_id: int | None = None,
) -> EncodedSentence:
    """Tokenize each word explicitly via ``tokenizer.encode(w, add_special_tokens=False)``.

    - Rejects empty sentence, non-string/empty tokens, and tokens containing whitespace.
    - Preserves underscores (``_``) verbatim.
    - Falls back to ``[tokenizer.unk_token_id]`` if a valid word produces zero subwords.
    - Enforces ``len(subwords(w)) <= max_content`` when ``max_content`` is provided
      (fail-fast by default; explicit logged truncation only if approved).
    """
    _require_bool("allow_oversized_word_truncation", allow_oversized_word_truncation)
    if isinstance(words, (str, bytes)) or not isinstance(words, Sequence) or not words:
        raise ValueError(f"sentence_id={sentence_id}: words must be a non-empty sequence of tokens")
    if max_content is not None:
        _require_non_bool_int("max_content", max_content)
        if max_content < 1:
            raise ValueError(f"max_content must be >= 1, got {max_content}")

    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    word_list: list[str] = []
    word_subwords: list[list[int]] = []
    truncated_events: list[OversizedWordEvent] = []

    for word_idx, word in enumerate(words):
        if not isinstance(word, str) or not word or _has_whitespace(word):
            raise ValueError(
                f"sentence_id={sentence_id}, word_idx={word_idx}: "
                "token must be a non-empty str without whitespace"
            )
        piece_ids = list(tokenizer.encode(word, add_special_tokens=False))
        if not piece_ids:
            if isinstance(unk_token_id, bool) or not isinstance(unk_token_id, int):
                raise ValueError(
                    f"sentence_id={sentence_id}, word_idx={word_idx}: "
                    "tokenizer returned empty subwords and unk_token_id is not an int"
                )
            piece_ids = [unk_token_id]

        if max_content is not None and len(piece_ids) > max_content:
            orig_len = len(piece_ids)
            if not allow_oversized_word_truncation:
                raise ValueError(
                    f"Oversized word exceeds window budget: sentence_id={sentence_id}, "
                    f"word_idx={word_idx}, subword_count={orig_len}, max_content={max_content}"
                )
            dropped = orig_len - max_content
            piece_ids = piece_ids[:max_content]
            event = OversizedWordEvent(
                sentence_id=sentence_id,
                word_idx=word_idx,
                original_subwords=orig_len,
                kept_subwords=max_content,
                dropped_subwords=dropped,
            )
            truncated_events.append(event)
            logger.warning(
                "Truncated oversized word (sentence_id=%s, word_idx=%d, "
                "original_subwords=%d, dropped_subwords=%d, max_content=%d)",
                sentence_id,
                word_idx,
                orig_len,
                dropped,
                max_content,
            )

        word_list.append(word)
        word_subwords.append(piece_ids)

    return EncodedSentence(
        words=word_list,
        word_subwords=word_subwords,
        truncated_events=truncated_events,
    )


def build_raw_windows(
    word_subwords: Sequence[Sequence[int]],
    *,
    max_length: int = DEFAULT_MODEL_MAX_LENGTH,
    doc_stride: int = 64,
    model_max_length: int = DEFAULT_MODEL_MAX_LENGTH,
    num_special_tokens: int = DEFAULT_NUM_SPECIAL_TOKENS,
    allow_oversized_word_truncation: bool = False,
    sentence_id: int | None = None,
) -> tuple[list[RawWindow], list[list[int]]]:
    """Partition word-level subword lists into progressive word-aligned windows.

    Guarantees strict forward progress (``next_start_w > start_w``) even when overlap
    must dynamically decay to ``0`` (e.g., ``[1, 254, 1]`` at ``max_length=256``).
    """
    _require_bool("allow_oversized_word_truncation", allow_oversized_word_truncation)
    if not word_subwords:
        raise ValueError(f"sentence_id={sentence_id}: word_subwords must be non-empty")

    max_content = validate_window_budget(
        max_length,
        doc_stride,
        model_max_length=model_max_length,
        num_special_tokens=num_special_tokens,
    )

    normalized_subwords: list[list[int]] = []
    for word_idx, pieces in enumerate(word_subwords):
        piece_list = list(pieces)
        if not piece_list:
            raise ValueError(
                f"sentence_id={sentence_id}, word_idx={word_idx}: empty subword sequence"
            )
        if len(piece_list) > max_content:
            if not allow_oversized_word_truncation:
                raise ValueError(
                    f"Oversized word exceeds window budget: sentence_id={sentence_id}, "
                    f"word_idx={word_idx}, subword_count={len(piece_list)}, max_content={max_content}"
                )
            dropped = len(piece_list) - max_content
            logger.warning(
                "Truncated oversized word in build_raw_windows (sentence_id=%s, word_idx=%d, "
                "original_subwords=%d, dropped_subwords=%d, max_content=%d)",
                sentence_id,
                word_idx,
                len(piece_list),
                dropped,
                max_content,
            )
            piece_list = piece_list[:max_content]
        normalized_subwords.append(piece_list)

    lengths = [len(p) for p in normalized_subwords]
    num_words = len(lengths)
    windows: list[RawWindow] = []
    start_w = 0

    while start_w < num_words:
        end_w = start_w
        content_len = 0
        word_spans: dict[int, tuple[int, int]] = {}

        while end_w < num_words and content_len + lengths[end_w] <= max_content:
            s_left = content_len
            s_right = content_len + lengths[end_w]
            word_spans[end_w] = (s_left, s_right)
            content_len = s_right
            end_w += 1

        if end_w == start_w:  # pragma: no cover - guarded above by <= max_content
            raise RuntimeError("Window builder failed to advance past start_w")

        windows.append(
            RawWindow(
                window_index=len(windows),
                start_w=start_w,
                end_w=end_w,
                content_length=content_len,
                word_spans=word_spans,
            )
        )

        if end_w >= num_words:
            break

        # Find smallest next_start_w in [start_w + 1, end_w] satisfying both:
        # (1) sum(lengths[next_start_w:end_w]) <= doc_stride
        # (2) sum(lengths[next_start_w:end_w]) + lengths[end_w] <= max_content
        # Note: next_start_w == end_w has overlap 0 and always satisfies both.
        next_word_len = lengths[end_w]
        next_start_w = end_w
        overlap_sum = 0
        for candidate in range(end_w - 1, start_w, -1):
            new_overlap = overlap_sum + lengths[candidate]
            if new_overlap <= doc_stride and new_overlap + next_word_len <= max_content:
                overlap_sum = new_overlap
                next_start_w = candidate
            else:
                break

        start_w = next_start_w

    return windows, normalized_subwords


def assign_owner_windows(
    raw_windows: Sequence[RawWindow],
    num_words: int,
) -> dict[int, int]:
    """Assign each word ``w`` to a unique owner window maximizing boundary margin.

    ``margin(w, c) = min(s_left, L_c - s_right)``; ties break toward smaller ``c.start_w``.
    Returns ``{word_idx: owner_window_index}``.
    """
    _require_non_bool_int("num_words", num_words)
    if num_words < 1:
        raise ValueError(f"num_words must be >= 1, got {num_words}")
    if not raw_windows:
        raise ValueError("raw_windows must be non-empty")

    best_choice: dict[int, tuple[int, int, int]] = {}
    for window in raw_windows:
        for word_idx, (s_left, s_right) in window.word_spans.items():
            margin = min(s_left, window.content_length - s_right)
            score = (margin, -window.start_w)
            prev = best_choice.get(word_idx)
            if prev is None or score > (prev[0], prev[1]):
                best_choice[word_idx] = (score[0], score[1], window.window_index)

    missing = [w for w in range(num_words) if w not in best_choice]
    if missing:
        raise ValueError(f"Words not covered by any window: {missing}")

    return {word_idx: best_choice[word_idx][2] for word_idx in range(num_words)}


def build_windows(
    words: Sequence[str],
    tokenizer: Any,
    *,
    sentence_id: int = 0,
    tags: Sequence[str] | None = None,
    label_to_id: Mapping[str, int] | None = None,
    max_length: int = DEFAULT_MODEL_MAX_LENGTH,
    doc_stride: int = 64,
    model_max_length: int = DEFAULT_MODEL_MAX_LENGTH,
    allow_oversized_word_truncation: bool = False,
    drop_unsupervised_windows: bool = True,
) -> list[WindowSpec]:
    """Build finalized PhoBERT windows for one sentence (training or inference mode).

    - Training mode (``tags is not None``): requires ``label_to_id``; assigns label IDs
      only at ``owner_subword_positions`` and ``IGNORE_INDEX = -100`` everywhere else
      while keeping ``attention_mask = 1`` on all non-pad tokens.
    - Inference / Eval / CLI mode (``tags is None``): ``labels = None``; does not
      require ``gold_labels`` and still populates exact ``owner_word_indices`` and
      ``owner_subword_positions`` (already offset by ``+1`` for leading ``<s>``).
    """
    _require_non_bool_int("sentence_id", sentence_id)
    if sentence_id < 0:
        raise ValueError(f"sentence_id must be >= 0, got {sentence_id}")
    _require_bool("allow_oversized_word_truncation", allow_oversized_word_truncation)
    _require_bool("drop_unsupervised_windows", drop_unsupervised_windows)

    bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(bos_id, bool) or not isinstance(bos_id, int):
        raise ValueError("tokenizer.bos_token_id must be an int")
    if isinstance(eos_id, bool) or not isinstance(eos_id, int):
        raise ValueError("tokenizer.eos_token_id must be an int")

    with_labels = tags is not None
    if with_labels:
        if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
            raise ValueError(
                f"sentence_id={sentence_id}: tags must be a sequence of label strings"
            )
        if label_to_id is None:
            raise ValueError("label_to_id is required when tags are provided")
        if len(tags) != len(words):
            raise ValueError(
                f"sentence_id={sentence_id}: len(tags)={len(tags)} != len(words)={len(words)}"
            )
        for idx, tag in enumerate(tags):
            if tag not in label_to_id:
                raise ValueError(
                    f"sentence_id={sentence_id}, word_idx={idx}: unknown tag {tag!r}"
                )

    max_content = validate_window_budget(
        max_length,
        doc_stride,
        model_max_length=model_max_length,
        num_special_tokens=DEFAULT_NUM_SPECIAL_TOKENS,
    )
    encoded = encode_words(
        words,
        tokenizer,
        max_content=max_content,
        allow_oversized_word_truncation=allow_oversized_word_truncation,
        sentence_id=sentence_id,
    )
    raw_windows, norm_subwords = build_raw_windows(
        encoded.word_subwords,
        max_length=max_length,
        doc_stride=doc_stride,
        model_max_length=model_max_length,
        num_special_tokens=DEFAULT_NUM_SPECIAL_TOKENS,
        allow_oversized_word_truncation=allow_oversized_word_truncation,
        sentence_id=sentence_id,
    )
    owner_map = assign_owner_windows(raw_windows, len(encoded.words))

    specs: list[WindowSpec] = []
    for raw in raw_windows:
        content_ids: list[int] = []
        first_positions: dict[int, int] = {}
        owner_words: list[int] = []
        owner_positions: list[int] = []

        for word_idx in range(raw.start_w, raw.end_w):
            s_left, _ = raw.word_spans[word_idx]
            pos = 1 + s_left  # +1 for leading <s> at index 0
            first_positions[word_idx] = pos
            content_ids.extend(norm_subwords[word_idx])
            if owner_map[word_idx] == raw.window_index:
                owner_words.append(word_idx)
                owner_positions.append(pos)

        if drop_unsupervised_windows and not owner_words:
            continue

        input_ids = [bos_id, *content_ids, eos_id]
        seq_len = len(input_ids)
        attention_mask = [1] * seq_len

        window_labels: list[int] | None = None
        if with_labels and tags is not None and label_to_id is not None:
            window_labels = [IGNORE_INDEX] * seq_len
            for word_idx, pos in zip(owner_words, owner_positions):
                window_labels[pos] = label_to_id[tags[word_idx]]

        specs.append(
            WindowSpec(
                sentence_id=sentence_id,
                window_index=raw.window_index,
                start_w=raw.start_w,
                end_w=raw.end_w,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=window_labels,
                owner_word_indices=owner_words,
                owner_subword_positions=owner_positions,
                word_first_subword_positions=first_positions,
            )
        )

    return specs


class PhoBERTNERDataset(Dataset):
    """Windowed PyTorch Dataset supporting both supervised training and gold-free inference."""

    def __init__(
        self,
        rows: Sequence[Any],
        tokenizer: Any,
        *,
        with_labels: bool = True,
        label_to_id: Mapping[str, int] | None = None,
        sentence_ids: Sequence[int] | None = None,
        max_length: int = DEFAULT_MODEL_MAX_LENGTH,
        doc_stride: int = 64,
        model_max_length: int = DEFAULT_MODEL_MAX_LENGTH,
        allow_oversized_word_truncation: bool = False,
    ) -> None:
        _require_bool("with_labels", with_labels)
        _require_bool("allow_oversized_word_truncation", allow_oversized_word_truncation)
        if not rows:
            raise ValueError("rows must be non-empty")
        if with_labels and label_to_id is None:
            raise ValueError("label_to_id must be provided when with_labels=True")

        if sentence_ids is None:
            resolved_ids = list(range(len(rows)))
        else:
            if len(sentence_ids) != len(rows):
                raise ValueError(
                    f"len(sentence_ids)={len(sentence_ids)} != len(rows)={len(rows)}"
                )
            resolved_ids = []
            seen: set[int] = set()
            for sid in sentence_ids:
                _require_non_bool_int("sentence_id", sid)
                if sid < 0 or sid in seen:
                    raise ValueError(f"Invalid or duplicate sentence_id: {sid}")
                seen.add(sid)
                resolved_ids.append(sid)

        self.with_labels = with_labels
        self.max_length = max_length
        self.doc_stride = doc_stride
        self.max_content = validate_window_budget(
            max_length,
            doc_stride,
            model_max_length=model_max_length,
            num_special_tokens=DEFAULT_NUM_SPECIAL_TOKENS,
        )
        self.windows: list[WindowSpec] = []
        self.sentence_lengths: dict[int, int] = {}

        for sid, row in zip(resolved_ids, rows):
            if with_labels:
                if not isinstance(row, tuple) or len(row) != 2:
                    raise ValueError(
                        f"sentence_id={sid}: expected (words, tags) tuple when with_labels=True"
                    )
                words, tags = row
                if tags is None:
                    raise ValueError(
                        f"sentence_id={sid}: missing gold tags (got None) when with_labels=True"
                    )
                if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
                    raise ValueError(
                        f"sentence_id={sid}: gold tags must be a sequence of label strings "
                        "when with_labels=True"
                    )
                if isinstance(words, (str, bytes)) or not isinstance(words, Sequence):
                    raise ValueError(
                        f"sentence_id={sid}: words must be a sequence of token strings"
                    )
            else:
                if isinstance(row, tuple) and len(row) == 2 and isinstance(row[0], (list, tuple)):
                    words = row[0]
                else:
                    words = row
                if isinstance(words, (str, bytes)) or not isinstance(words, Sequence):
                    raise ValueError(
                        f"sentence_id={sid}: words must be a sequence of token strings"
                    )
                tags = None

            self.sentence_lengths[sid] = len(words)
            sent_windows = build_windows(
                words,
                tokenizer,
                sentence_id=sid,
                tags=tags,
                label_to_id=label_to_id if with_labels else None,
                max_length=max_length,
                doc_stride=doc_stride,
                model_max_length=model_max_length,
                allow_oversized_word_truncation=allow_oversized_word_truncation,
                drop_unsupervised_windows=True,
            )
            self.windows.extend(sent_windows)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        spec = self.windows[index]
        return {
            "sentence_id": spec.sentence_id,
            "window_index": spec.window_index,
            "input_ids": spec.input_ids,
            "attention_mask": spec.attention_mask,
            "labels": spec.labels,
            "owner_word_indices": spec.owner_word_indices,
            "owner_subword_positions": spec.owner_subword_positions,
        }


def collate_windows(batch: Sequence[Mapping[str, Any]], pad_token_id: int) -> dict[str, Any]:
    """Right-pad window tensors so recorded BOS+offset positions remain invariant."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    _require_non_bool_int("pad_token_id", pad_token_id)

    has_labels_flags = [item["labels"] is not None for item in batch]
    if any(has_labels_flags) and not all(has_labels_flags):
        raise ValueError("Mixed labeled and unlabeled items in the same batch")
    has_labels = has_labels_flags[0]

    batch_size = len(batch)
    max_seq = max(len(item["input_ids"]) for item in batch)

    input_ids = torch.full((batch_size, max_seq), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_seq), dtype=torch.long)
    labels_tensor = (
        torch.full((batch_size, max_seq), IGNORE_INDEX, dtype=torch.long)
        if has_labels
        else None
    )

    sentence_ids: list[int] = []
    owner_word_indices: list[list[int]] = []
    owner_subword_positions: list[list[int]] = []

    for row_idx, item in enumerate(batch):
        ids = item["input_ids"]
        mask = item["attention_mask"]
        seq_len = len(ids)
        if len(mask) != seq_len:
            raise ValueError("input_ids and attention_mask length mismatch")

        # Right-padding preserves index 0 (<s>) and every owner_subword_position verbatim.
        input_ids[row_idx, :seq_len] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row_idx, :seq_len] = torch.tensor(mask, dtype=torch.long)

        if has_labels and labels_tensor is not None:
            row_labels = item["labels"]
            if len(row_labels) != seq_len:
                raise ValueError("input_ids and labels length mismatch")
            labels_tensor[row_idx, :seq_len] = torch.tensor(row_labels, dtype=torch.long)

        sentence_ids.append(item["sentence_id"])
        owner_word_indices.append(list(item["owner_word_indices"]))
        owner_subword_positions.append(list(item["owner_subword_positions"]))

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels_tensor,
        "sentence_ids": sentence_ids,
        "owner_word_indices": owner_word_indices,
        "owner_subword_positions": owner_subword_positions,
    }


def merge_window_predictions(
    sentence_length: int,
    predictions: Iterable[tuple[int, str]],
) -> list[str]:
    """Reconstruct exact word-level predictions for one sentence from owner-window pairs.

    Strictly rejects:
    - Non-int or ``bool`` ``word_idx``
    - Negative indices (e.g., ``-1``) or indices ``>= sentence_length``
    - Duplicate predictions for the same ``word_idx``
    - Missing positions after processing all pairs
    """
    _require_non_bool_int("sentence_length", sentence_length)
    if sentence_length < 1:
        raise ValueError(f"sentence_length must be >= 1, got {sentence_length}")

    merged: list[str | None] = [None] * sentence_length
    for word_idx, label in predictions:
        if isinstance(word_idx, bool) or not isinstance(word_idx, int):
            raise ValueError(f"word_idx must be an int (not bool), got {word_idx!r}")
        if word_idx < 0 or word_idx >= sentence_length:
            raise ValueError(
                f"word_idx={word_idx} out of valid bounds [0, {sentence_length - 1}]"
            )
        if not isinstance(label, str) or not label:
            raise ValueError(f"label at word_idx={word_idx} must be a non-empty str")
        if merged[word_idx] is not None:
            raise ValueError(f"Duplicate prediction received for word_idx={word_idx}")
        merged[word_idx] = label

    missing = [idx for idx, val in enumerate(merged) if val is None]
    if missing:
        raise ValueError(f"Missing predictions for word indices: {missing}")

    return [val for val in merged if val is not None]


def extract_batch_window_predictions(
    logits: torch.Tensor,
    batch: Mapping[str, Any],
    id_to_label: Sequence[str] | Mapping[int, str],
    grouped_predictions: dict[int, list[tuple[int, str]]],
    *,
    expected_sentence_ids: set[int] | None = None,
) -> None:
    """Decode owner-window positions from one batch's logits into ``grouped_predictions``.

    Only reads ``logits[b, pos]`` at ``pos in owner_subword_positions``, ignoring
    ``<s>``, ``</s>``, ``<pad>``, continuation subwords, and non-owner overlap tokens.
    """
    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits (B, T, C), got shape {tuple(logits.shape)}")

    batch_size, seq_len, num_classes = logits.shape
    if num_classes < 1:
        raise ValueError(f"Expected logits class dimension C >= 1, got {num_classes}")

    if "input_ids" not in batch or "attention_mask" not in batch:
        raise ValueError("Batch must contain both 'input_ids' and 'attention_mask' tensors")
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise ValueError("batch['input_ids'] must be a 2D torch.Tensor")
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
        raise ValueError("batch['attention_mask'] must be a 2D torch.Tensor")
    if tuple(input_ids.shape) != (batch_size, seq_len):
        raise ValueError(
            f"logits (B, T)=({batch_size}, {seq_len}) does not match "
            f"batch['input_ids'].shape={tuple(input_ids.shape)}"
        )
    if tuple(attention_mask.shape) != (batch_size, seq_len):
        raise ValueError(
            f"logits (B, T)=({batch_size}, {seq_len}) does not match "
            f"batch['attention_mask'].shape={tuple(attention_mask.shape)}"
        )

    sentence_ids = batch["sentence_ids"]
    owner_word_indices = batch["owner_word_indices"]
    owner_subword_positions = batch["owner_subword_positions"]

    if not (len(sentence_ids) == len(owner_word_indices) == len(owner_subword_positions) == batch_size):
        raise ValueError("Batch metadata lengths do not match logits batch dimension")

    mask_rows = attention_mask.detach().cpu().tolist()
    pred_ids = logits.argmax(dim=-1).detach().cpu().tolist()
    staged_updates: list[tuple[int, list[tuple[int, str]]]] = []

    for b_idx in range(batch_size):
        sent_id = sentence_ids[b_idx]
        if isinstance(sent_id, bool) or not isinstance(sent_id, int) or sent_id < 0:
            raise ValueError(f"Invalid sentence_id in batch: {sent_id!r}")
        if expected_sentence_ids is not None and sent_id not in expected_sentence_ids:
            raise ValueError(f"Unexpected sentence_id={sent_id} not belonging to split")

        mask_row = mask_rows[b_idx]
        if any(val not in (0, 1) for val in mask_row):
            raise ValueError(
                f"sentence_id={sent_id}: attention_mask must contain only 0 or 1 values"
            )
        actual_len = sum(mask_row)
        if mask_row[:actual_len] != [1] * actual_len or mask_row[actual_len:] != [0] * (
            seq_len - actual_len
        ):
            raise ValueError(
                f"sentence_id={sent_id}: attention_mask must be contiguous right-padded 1s then 0s"
            )
        if actual_len < 3:
            raise ValueError(
                f"sentence_id={sent_id}: active sequence length L_actual={actual_len} < 3 "
                "(requires BOS, at least one content token, and EOS)"
            )

        words = owner_word_indices[b_idx]
        positions = owner_subword_positions[b_idx]
        if len(words) != len(positions):
            raise ValueError(
                f"sentence_id={sent_id}: owner_word_indices and owner_subword_positions mismatch"
            )

        row_preds = pred_ids[b_idx]
        row_pairs: list[tuple[int, str]] = []
        max_content_pos = actual_len - 2
        for word_idx, pos in zip(words, positions):
            if isinstance(word_idx, bool) or not isinstance(word_idx, int) or word_idx < 0:
                raise ValueError(
                    f"sentence_id={sent_id}: invalid owner word_idx={word_idx!r}"
                )
            if isinstance(pos, bool) or not isinstance(pos, int):
                raise ValueError(
                    f"sentence_id={sent_id}: owner_subword_position must be an int (not bool), "
                    f"got {pos!r}"
                )
            if pos < 1 or pos > max_content_pos:
                raise ValueError(
                    f"sentence_id={sent_id}: owner_subword_position={pos} out of valid content "
                    f"bounds [1, {max_content_pos}] (L_actual={actual_len}, seq_len={seq_len}; "
                    "BOS, EOS, and padding positions are forbidden)"
                )
            label_id = row_preds[pos]
            if isinstance(id_to_label, Mapping):
                if label_id not in id_to_label:
                    raise ValueError(
                        f"sentence_id={sent_id}: predicted label_id={label_id} not in id_to_label"
                    )
                label = id_to_label[label_id]
            else:
                if label_id < 0 or label_id >= len(id_to_label):
                    raise ValueError(
                        f"sentence_id={sent_id}: predicted label_id={label_id} "
                        f"out of range [0, {len(id_to_label) - 1}]"
                    )
                label = id_to_label[label_id]
            row_pairs.append((word_idx, label))

        staged_updates.append((sent_id, row_pairs))

    for sent_id, row_pairs in staged_updates:
        grouped_predictions.setdefault(sent_id, []).extend(row_pairs)


def finalize_split_predictions(
    sentence_lengths: Mapping[int, int],
    grouped_predictions: Mapping[int, Sequence[tuple[int, str]]],
) -> dict[int, list[str]]:
    """Merge cross-batch window predictions for every sentence in a split."""
    expected_ids = set(sentence_lengths.keys())
    observed_ids = set(grouped_predictions.keys())

    unexpected = sorted(observed_ids - expected_ids)
    if unexpected:
        raise ValueError(f"Predictions contain sentence IDs not in split: {unexpected}")

    missing_sentences = sorted(expected_ids - observed_ids)
    if missing_sentences:
        raise ValueError(
            f"Missing all windows/predictions for sentence IDs: {missing_sentences}"
        )

    merged_by_sentence: dict[int, list[str]] = {}
    for sent_id in sorted(expected_ids):
        merged_by_sentence[sent_id] = merge_window_predictions(
            sentence_lengths[sent_id],
            grouped_predictions[sent_id],
        )
    return merged_by_sentence
