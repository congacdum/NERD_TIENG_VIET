"""Unit tests for PhoBERT alignment, windowing, Single-Window Supervision, and cross-batch merge."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from ner.models.phobert.alignment import (
    IGNORE_INDEX,
    PhoBERTNERDataset,
    assign_owner_windows,
    build_raw_windows,
    build_windows,
    collate_windows,
    encode_words,
    extract_batch_window_predictions,
    finalize_split_predictions,
    merge_window_predictions,
    validate_window_budget,
)
from ner.models.phobert.dataset import read_jsonl
from ner.models.phobert.paths import data_directory, project_root

PHOBERT_MODEL_ID = "vinai/phobert-base"
PHOBERT_REVISION = "01daacda68afe13d83023d16ec647239e344a1e6"


class _MockBPETokenizer:
    """Offline slow-BPE mock tokenizer where 'xN' produces N subwords and '-' splits subwords."""

    bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    unk_token_id = 3

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        ids: list[int] = []
        for word in text.split(" "):
            if not word:
                continue
            if word == "<EMPTY_ENC>":
                continue
            if word == "<UNK>":
                ids.append(self.unk_token_id)
                continue
            if word.startswith("repeat_"):
                count = int(word.split("_", 1)[1])
                ids.extend([50 + (i % 17) for i in range(count)])
                continue
            pieces = word.split("-")
            for piece in pieces:
                ids.append(10 + (sum(ord(ch) for ch in piece) % 40))
        return ids


def _try_load_cached_phobert_tokenizer():
    hf_cache = project_root() / "checkpoints" / "phobert" / "_hf_cache"
    if not hf_cache.is_dir():
        return None
    os.environ["HF_HOME"] = str(hf_cache)
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(
            PHOBERT_MODEL_ID,
            revision=PHOBERT_REVISION,
            cache_dir=str(hf_cache / "hub"),
            local_files_only=True,
        )
    except OSError:
        return None


def test_validate_window_budget_all_boundaries() -> None:
    assert validate_window_budget(256, 64) == 254
    assert validate_window_budget(128, 32) == 126
    assert validate_window_budget(8, 0) == 6
    assert validate_window_budget(8, 5) == 6
    assert validate_window_budget(3, 0) == 1

    # Invalid max_length bounds.
    with pytest.raises(ValueError, match="max_length"):
        validate_window_budget(2, 0)
    with pytest.raises(ValueError, match="max_length"):
        validate_window_budget(257, 64)

    # Invalid doc_stride bounds.
    with pytest.raises(ValueError, match="doc_stride"):
        validate_window_budget(8, -1)
    with pytest.raises(ValueError, match="doc_stride"):
        validate_window_budget(8, 6)  # equal to max_content=6
    with pytest.raises(ValueError, match="doc_stride"):
        validate_window_budget(256, 254)

    # Reject bools masquerading as ints.
    with pytest.raises(ValueError, match="int"):
        validate_window_budget(True, 0)  # type: ignore[arg-type]


def test_small_and_medium_cap_oversized_word_policy(caplog: pytest.LogCaptureFixture) -> None:
    tok = _MockBPETokenizer()

    # Cap max_length=8 -> max_content=6: 6-subword word passes; 7-subword fails fast.
    ok_windows = build_windows(
        ["repeat_6", "a"],
        tok,
        max_length=8,
        doc_stride=2,
    )
    assert len(ok_windows) == 2
    assert all(len(w.input_ids) <= 8 for w in ok_windows)

    with pytest.raises(ValueError, match=r"subword_count=7.*max_content=6"):
        build_windows(["repeat_7"], tok, max_length=8, doc_stride=2)

    # Medium cap max_length=128 -> max_content=126: 127-subword fails fast (not hardcoded 254).
    with pytest.raises(ValueError, match=r"subword_count=127.*max_content=126"):
        build_windows(["repeat_127"], tok, max_length=128, doc_stride=16)

    # Explicit fallback truncation preserves first subword & logs warning.
    with caplog.at_level(logging.WARNING):
        encoded = encode_words(
            ["repeat_7"],
            tok,
            max_content=6,
            allow_oversized_word_truncation=True,
            sentence_id=9,
        )
    assert encoded.words == ["repeat_7"]
    assert len(encoded.word_subwords[0]) == 6
    assert len(encoded.truncated_events) == 1
    assert encoded.truncated_events[0].dropped_subwords == 1
    assert "Truncated oversized word" in caplog.text
    assert "dropped_subwords=1" in caplog.text


def test_t011_f02_rejects_non_bool_truncation_flag_across_entry_points(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tok = _MockBPETokenizer()

    # Cap 6, 7-subword word: False fails fast with budget error.
    with pytest.raises(ValueError, match=r"subword_count=7.*max_content=6"):
        build_windows(
            ["repeat_7"],
            tok,
            max_length=8,
            doc_stride=2,
            allow_oversized_word_truncation=False,
        )

    # String "false" (e.g. from malformed YAML) or ints must fail fast with type error, NOT truncate.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        for bad_flag in ("false", "true", 1, 0, None):
            with pytest.raises(ValueError, match="allow_oversized_word_truncation must be a bool"):
                encode_words(
                    ["repeat_7"],
                    tok,
                    max_content=6,
                    allow_oversized_word_truncation=bad_flag,  # type: ignore[arg-type]
                )
            with pytest.raises(ValueError, match="allow_oversized_word_truncation must be a bool"):
                build_raw_windows(
                    [[10, 11, 12, 13, 14, 15, 16]],
                    max_length=8,
                    doc_stride=2,
                    allow_oversized_word_truncation=bad_flag,  # type: ignore[arg-type]
                )
            with pytest.raises(ValueError, match="allow_oversized_word_truncation must be a bool"):
                build_windows(
                    ["repeat_7"],
                    tok,
                    max_length=8,
                    doc_stride=2,
                    allow_oversized_word_truncation=bad_flag,  # type: ignore[arg-type]
                )
            with pytest.raises(ValueError, match="allow_oversized_word_truncation must be a bool"):
                PhoBERTNERDataset(
                    [["repeat_7"]],
                    tok,
                    with_labels=False,
                    max_length=8,
                    doc_stride=2,
                    allow_oversized_word_truncation=bad_flag,  # type: ignore[arg-type]
                )
            # Even without an oversized word, wrong-type flag must fail fast immediately.
            with pytest.raises(ValueError, match="allow_oversized_word_truncation must be a bool"):
                build_windows(
                    ["a"],
                    tok,
                    max_length=8,
                    doc_stride=2,
                    allow_oversized_word_truncation=bad_flag,  # type: ignore[arg-type]
                )
    assert "Truncated oversized word" not in caplog.text

    # Only true Python bool True truncates 7 -> 6, preserves original word, and logs dropped_subwords=1.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        windows = build_windows(
            ["repeat_7"],
            tok,
            max_length=8,
            doc_stride=2,
            allow_oversized_word_truncation=True,
        )
    assert len(windows) == 1
    assert len(windows[0].input_ids) == 8  # BOS + 6 kept subwords + EOS
    assert windows[0].owner_word_indices == [0]
    assert windows[0].owner_subword_positions == [1]
    assert "dropped_subwords=1" in caplog.text


def test_encode_words_special_cases_and_whitespace_rejection() -> None:
    tok = _MockBPETokenizer()
    enc = encode_words(["Bệnh_nhân", "Hà_Nội", ",", "<UNK>", "<EMPTY_ENC>"], tok)
    assert enc.words[0] == "Bệnh_nhân"
    assert enc.word_subwords[3] == [tok.unk_token_id]
    assert enc.word_subwords[4] == [tok.unk_token_id]

    for bad_words in ([], [""], ["  "], ["Hà Nội"], ["A\tB"]):
        with pytest.raises(ValueError):
            encode_words(bad_words, tok)


def test_counterexample_1_254_1_advances_into_three_windows() -> None:
    tok = _MockBPETokenizer()
    words = ["a", "repeat_254", "b"]
    tags = ["B-LOCATION", "I-LOCATION", "O"]
    label_to_id = {"B-LOCATION": 0, "I-LOCATION": 1, "O": 2}

    windows = build_windows(
        words,
        tok,
        sentence_id=0,
        tags=tags,
        label_to_id=label_to_id,
        max_length=256,
        doc_stride=64,
    )
    assert [(w.start_w, w.end_w) for w in windows] == [(0, 1), (1, 2), (2, 3)]
    assert [w.owner_word_indices for w in windows] == [[0], [1], [2]]
    assert all(len(w.input_ids) <= 256 for w in windows)
    # Total supervised positions across all windows equals len(words) == 3.
    supervised_total = sum(
        1 for w in windows for lbl in (w.labels or []) if lbl != IGNORE_INDEX
    )
    assert supervised_total == len(words)


def test_single_window_supervision_exact_count_and_margin_tiebreak() -> None:
    tok = _MockBPETokenizer()
    # 10 words, 1 subword each; max_length=8 -> max_content=6, doc_stride=2.
    # Window 0: [0, 6), Window 1: [4, 10). Overlap words are 4 and 5.
    # Word 4 in W0: span [4,5), L=6 -> margin=min(4, 1)=1; in W1: span [0,1), L=6 -> margin=0 => owner W0.
    # Word 5 in W0: span [5,6), L=6 -> margin=0; in W1: span [1,2), L=6 -> margin=1 => owner W1.
    words = [f"w{i}" for i in range(10)]
    tags = ["O"] * 10
    tags[4] = "B-LOCATION"
    tags[5] = "I-LOCATION"
    label_to_id = {"B-LOCATION": 0, "I-LOCATION": 1, "O": 2}

    windows = build_windows(
        words,
        tok,
        tags=tags,
        label_to_id=label_to_id,
        max_length=8,
        doc_stride=2,
    )
    assert [(w.start_w, w.end_w) for w in windows] == [(0, 6), (4, 10)]
    assert windows[0].owner_word_indices == [0, 1, 2, 3, 4]
    assert windows[1].owner_word_indices == [5, 6, 7, 8, 9]

    # Exact Single-Window Supervision: total supervised positions == len(words), no double-counting.
    supervised_count = sum(
        1 for w in windows for lbl in (w.labels or []) if lbl != IGNORE_INDEX
    )
    assert supervised_count == len(words)

    # Attention mask stays 1 on <s>, </s>, continuation subwords, and non-owner overlap words,
    # even where labels == -100!
    for w in windows:
        assert w.labels is not None
        assert w.labels[0] == IGNORE_INDEX and w.attention_mask[0] == 1  # <s>
        assert w.labels[-1] == IGNORE_INDEX and w.attention_mask[-1] == 1  # </s>
        assert all(m == 1 for m in w.attention_mask)

    # Explicit tie-break test: identical margins on word 1 in W0=[0,3) and W1=[1,4) with L=3 ->
    # W0 margin for w1: min(1, 3-2)=1; W1 margin for w1: min(0, 3-1)=0; construct true tie:
    # W0=[0,2) L=2, W1=[0,2) wouldn't happen; true tie: W0=[0,4) L=4 (w2 span [2,3), margin=1),
    # W1=[1,5) L=4 (w2 span [1,2), margin=1) -> tie breaks to smaller start_w (W0)!
    raw_tie_windows, _ = build_raw_windows(
        [[10], [11], [12], [13], [14]],
        max_length=6,  # max_content=4
        doc_stride=3,
    )
    assert [(w.start_w, w.end_w) for w in raw_tie_windows] == [(0, 4), (1, 5)]
    owner_map = assign_owner_windows(raw_tie_windows, num_words=5)
    # Word 2 has margin 1 in both W0 (start_w=0) and W1 (start_w=1) -> must pick W0!
    assert owner_map[2] == 0
    # Word 3 has margin 0 in W0 and margin 1 in W1 -> must pick W1!
    assert owner_map[3] == 1


def test_continuation_subwords_masked_minus_100_but_attention_1() -> None:
    tok = _MockBPETokenizer()
    words = ["a-b-c", "d-e"]
    tags = ["B-NAME", "I-NAME"]
    label_to_id = {"B-NAME": 0, "I-NAME": 1, "O": 2}
    windows = build_windows(words, tok, tags=tags, label_to_id=label_to_id, max_length=16, doc_stride=4)
    assert len(windows) == 1
    w = windows[0]
    # input_ids: [<s>, a, b, c, d, e, </s>] -> length 7
    assert len(w.input_ids) == 7
    assert w.owner_subword_positions == [1, 4]
    assert w.labels == [IGNORE_INDEX, 0, IGNORE_INDEX, IGNORE_INDEX, 1, IGNORE_INDEX, IGNORE_INDEX]
    assert w.attention_mask == [1] * 7


def test_merge_window_predictions_rejects_negative_duplicate_missing_and_out_of_range() -> None:
    assert merge_window_predictions(3, [(2, "O"), (0, "B-AGE"), (1, "I-AGE")]) == [
        "B-AGE",
        "I-AGE",
        "O",
    ]

    # Reject negative index like -1!
    with pytest.raises(ValueError, match="out of valid bounds"):
        merge_window_predictions(2, [(0, "O"), (-1, "O")])

    # Reject out-of-range index >= sentence_length.
    with pytest.raises(ValueError, match="out of valid bounds"):
        merge_window_predictions(2, [(0, "O"), (2, "O")])

    # Reject bool index.
    with pytest.raises(ValueError, match="not bool"):
        merge_window_predictions(2, [(False, "O"), (True, "O")])  # type: ignore[list-item]

    # Reject duplicate word_idx.
    with pytest.raises(ValueError, match="Duplicate"):
        merge_window_predictions(2, [(0, "O"), (0, "B-AGE")])

    # Reject missing word_idx.
    with pytest.raises(ValueError, match="Missing"):
        merge_window_predictions(3, [(0, "O"), (2, "O")])


def test_cross_batch_merge_interleaved_poisoned_logits_right_padding_and_edge_errors() -> None:
    tok = _MockBPETokenizer()
    id_to_label = ["B-LOCATION", "I-LOCATION", "B-AGE", "O"]

    # Sentence 0 (10 words, 2 windows at max_length=8, doc_stride=2) with entity crossing window boundary (w4->w5).
    # Sentence 1 (9 words, 2 windows) with multi-subword token and shorter final window to verify right-padding.
    sent0 = [f"s0w{i}" for i in range(10)]
    sent1 = ["s1w0-p2", "s1w1", "s1w2", "s1w3", "s1w4", "s1w5", "s1w6"]

    # Inference mode (with_labels=False, no gold_labels required!).
    dataset = PhoBERTNERDataset(
        [sent0, sent1],
        tok,
        with_labels=False,
        max_length=8,
        doc_stride=2,
    )
    assert len(dataset) == 4  # 2 windows for sent0 + 2 windows for sent1
    assert all(dataset[i]["labels"] is None for i in range(len(dataset)))

    # Interleave windows across batches of size 3 + final partial batch of size 1:
    # Batch 0: [sent0_w0, sent1_w0, sent0_w1], Batch 1: [sent1_w1]
    interleaved = [dataset[0], dataset[2], dataset[1], dataset[3]]
    batches = [
        collate_windows(interleaved[:3], pad_token_id=tok.pad_token_id),
        collate_windows(interleaved[3:], pad_token_id=tok.pad_token_id),
    ]
    assert batches[0]["labels"] is None
    assert batches[0]["input_ids"].shape[0] == 3
    assert batches[1]["input_ids"].shape[0] == 1

    # Verify right-padding kept <s> at col 0 and owner_subword_positions unshifted!
    for b in batches:
        for r in range(b["input_ids"].shape[0]):
            assert int(b["input_ids"][r, 0]) == tok.bos_token_id
            seq_active = int(b["attention_mask"][r].sum().item())
            assert int(b["input_ids"][r, seq_active - 1]) == tok.eos_token_id
            for pos in b["owner_subword_positions"][r]:
                assert 1 <= pos <= seq_active - 2
            for pad_col in range(seq_active, b["input_ids"].shape[1]):
                assert int(b["input_ids"][r, pad_col]) == tok.pad_token_id
                assert int(b["attention_mask"][r, pad_col]) == 0

    expected_sent0 = ["O", "O", "O", "O", "B-LOCATION", "I-LOCATION", "O", "O", "B-AGE", "O"]
    expected_sent1 = ["B-LOCATION", "I-LOCATION", "O", "O", "O", "B-AGE", "O"]
    expected_by_sent = {0: expected_sent0, 1: expected_sent1}
    label_to_id = {lbl: idx for idx, lbl in enumerate(id_to_label)}

    # Build deliberately poisoned logits: EVERY non-owner position (<s>, </s>, <pad>,
    # continuation subwords, non-owner overlap words) gets wrong class 2 ("B-AGE") with score +999,
    # while ONLY owner_subword_positions receive the true expected class score +100!
    grouped: dict[int, list[tuple[int, str]]] = {}
    for b in batches:
        bsz, seq_len = b["input_ids"].shape
        logits = torch.full((bsz, seq_len, len(id_to_label)), -10.0)
        logits[:, :, 2] = 999.0  # Poison everything by default!
        for r in range(bsz):
            sid = b["sentence_ids"][r]
            for word_idx, pos in zip(b["owner_word_indices"][r], b["owner_subword_positions"][r]):
                logits[r, pos, :] = -10.0
                logits[r, pos, label_to_id[expected_by_sent[sid][word_idx]]] = 100.0
        extract_batch_window_predictions(
            logits,
            b,
            id_to_label,
            grouped,
            expected_sentence_ids=set(dataset.sentence_lengths.keys()),
        )

    merged = finalize_split_predictions(dataset.sentence_lengths, grouped)
    assert merged[0] == expected_sent0  # Span w4->w5 across window boundary preserved intact!
    assert merged[1] == expected_sent1

    # Edge case 1 (T005-F02): sentence ID not belonging to split rejected immediately.
    bad_batch = dict(batches[1])
    bad_batch["sentence_ids"] = [999]
    dummy_logits = torch.zeros((1, bad_batch["input_ids"].shape[1], len(id_to_label)))
    with pytest.raises(ValueError, match="999"):
        extract_batch_window_predictions(
            dummy_logits,
            bad_batch,
            id_to_label,
            {},
            expected_sentence_ids={0, 1},
        )
    with pytest.raises(ValueError, match="999"):
        finalize_split_predictions({0: 1}, {0: [(0, "O")], 999: [(0, "O")]})

    # Edge case 2 (T005-F02): sentence missing all its windows rejected cleanly.
    with pytest.raises(ValueError, match="Missing all windows"):
        finalize_split_predictions({0: 2, 1: 2}, {0: [(0, "O"), (1, "O")]})


def test_t011_f03_rejects_eos_pad_bool_positions_and_truncated_logits() -> None:
    tok = _MockBPETokenizer()
    id_to_label = ["O", "B-AGE"]

    # Row 0: [BOS, x, EOS, PAD, PAD] (L_actual=3, valid content pos=[1])
    # Row 1: [BOS, a, b, c, EOS]     (L_actual=5, valid content pos=[1, 2, 3])
    ds = PhoBERTNERDataset(
        [["x"], ["a", "b", "c"]],
        tok,
        with_labels=False,
        max_length=8,
        doc_stride=2,
    )
    batch = collate_windows([ds[0], ds[1]], pad_token_id=tok.pad_token_id)
    assert tuple(batch["input_ids"].shape) == (2, 5)
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 0, 0]
    assert batch["attention_mask"][1].tolist() == [1, 1, 1, 1, 1]

    # Poison BOS, EOS, and PAD with class 1 ("B-AGE"), while real content tokens predict class 0 ("O").
    logits = torch.full((2, 5, 2), -10.0)
    logits[:, :, 1] = 999.0  # Poison all slots with B-AGE
    logits[0, 1, :] = torch.tensor([100.0, -10.0])  # Row 0 word x -> O
    logits[1, 1:4, :] = torch.tensor([[100.0, -10.0]] * 3)  # Row 1 words a,b,c -> O

    # Baseline valid extraction ignores poisoned EOS/PAD and returns O for every word.
    valid_grouped: dict[int, list[tuple[int, str]]] = {}
    extract_batch_window_predictions(logits, batch, id_to_label, valid_grouped)
    assert finalize_split_predictions(ds.sentence_lengths, valid_grouped) == {
        0: ["O"],
        1: ["O", "O", "O"],
    }

    # Owner position pointing to EOS (pos=2), PAD (pos=3 or 4), BOS (pos=0), or bool True must fail
    # BEFORE merging and without mutating grouped_predictions.
    for bad_pos, pattern in (
        (2, r"out of valid content bounds \[1, 1\]"),
        (3, r"out of valid content bounds \[1, 1\]"),
        (4, r"out of valid content bounds \[1, 1\]"),
        (0, r"out of valid content bounds \[1, 1\]"),
        (True, r"not bool"),
    ):
        corrupt_batch = dict(batch)
        corrupt_batch["owner_subword_positions"] = [[bad_pos], list(batch["owner_subword_positions"][1])]
        grouped: dict[int, list[tuple[int, str]]] = {}
        with pytest.raises(ValueError, match=pattern):
            extract_batch_window_predictions(logits, corrupt_batch, id_to_label, grouped)
        assert grouped == {}

    # Truncated logits (T=4 vs input_ids T=5) must fail fast on shape mismatch.
    truncated_logits = logits[:, 1:, :]
    assert tuple(truncated_logits.shape) == (2, 4, 2)
    grouped_trunc: dict[int, list[tuple[int, str]]] = {}
    with pytest.raises(ValueError, match="input_ids"):
        extract_batch_window_predictions(truncated_logits, batch, id_to_label, grouped_trunc)
    assert grouped_trunc == {}

    # Non-contiguous attention mask (left-padded or hole) must be rejected.
    bad_mask_batch = dict(batch)
    bad_mask_batch["attention_mask"] = torch.tensor(
        [[1, 0, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.long
    )
    with pytest.raises(ValueError, match="contiguous right-padded"):
        extract_batch_window_predictions(logits, bad_mask_batch, id_to_label, {})


def test_t011_f04_dataset_rejects_missing_gold_when_with_labels_true_and_allows_unlabeled() -> None:
    tok = _MockBPETokenizer()

    # with_labels=True must reject (["x"], None) immediately with sentence_id in diagnostic.
    with pytest.raises(ValueError, match=r"sentence_id=0.*missing gold"):
        PhoBERTNERDataset(
            [(["x"], None)],
            tok,
            with_labels=True,
            label_to_id={"O": 0},
        )

    with pytest.raises(ValueError, match=r"sentence_id=7.*missing gold"):
        PhoBERTNERDataset(
            [(["x"], None)],
            tok,
            with_labels=True,
            label_to_id={"O": 0},
            sentence_ids=[7],
        )

    # Non-bool with_labels must also be rejected.
    with pytest.raises(ValueError, match="with_labels must be a bool"):
        PhoBERTNERDataset(
            [(["x"], ["O"])],
            tok,
            with_labels="true",  # type: ignore[arg-type]
            label_to_id={"O": 0},
        )

    # Identical (["x"], None) input with with_labels=False cleanly produces unlabeled windows.
    unlabeled_ds = PhoBERTNERDataset(
        [(["x"], None)],
        tok,
        with_labels=False,
    )
    assert len(unlabeled_ds) == 1
    assert unlabeled_ds[0]["labels"] is None
    assert unlabeled_ds[0]["owner_word_indices"] == [0]
    batch = collate_windows([unlabeled_ds[0]], pad_token_id=tok.pad_token_id)
    assert batch["labels"] is None


def test_dataloader_batching_with_labels_and_unlabeled() -> None:
    tok = _MockBPETokenizer()
    label_to_id = {"B-LOCATION": 0, "O": 1}
    rows = [
        (["Bệnh_nhân", "ở", "Hà_Nội"], ["O", "O", "B-LOCATION"]),
        (["a-b", "c"], ["O", "O"]),
    ]
    ds = PhoBERTNERDataset(rows, tok, with_labels=True, label_to_id=label_to_id, max_length=16, doc_stride=4)
    loader = DataLoader(
        ds,
        batch_size=2,
        shuffle=False,
        collate_fn=lambda b: collate_windows(b, pad_token_id=tok.pad_token_id),
    )
    batch = next(iter(loader))
    assert batch["labels"] is not None
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    # Total supervised labels in batch == 3 + 2 == 5.
    assert int((batch["labels"] != IGNORE_INDEX).sum().item()) == 5


def test_real_phobert_tokenizer_id_equivalence_and_train_dev_100pct_coverage() -> None:
    tokenizer = _try_load_cached_phobert_tokenizer()
    if tokenizer is None:
        pytest.skip("Local cached vinai/phobert-base tokenizer not available")

    assert type(tokenizer).__name__ == "PhobertTokenizer"
    assert tokenizer.is_fast is False

    # Synthetic Vietnamese sentence with underscores, punctuation, numbers, and multi-subword words.
    sample = ["Bệnh_nhân", "BN123", "ở", "Thành_phố", "Hà_Nội", ",", "30", "tuổi", "."]
    enc = encode_words(sample, tokenizer, max_content=254)
    joined = [sub_id for sub_list in enc.word_subwords for sub_id in sub_list]
    whole = tokenizer.encode(" ".join(sample), add_special_tokens=False)
    assert joined == whole

    windows = build_windows(sample, tokenizer, max_length=256, doc_stride=64)
    assert len(windows) == 1
    assert windows[0].owner_word_indices == list(range(len(sample)))

    # If local PhoNER_COVID19 train & dev exist, verify 100% word coverage across all 7,027 sentences!
    data_dir = data_directory()
    train_path = data_dir / "train_word.json"
    dev_path = data_dir / "dev_word.json"
    if not (train_path.is_file() and dev_path.is_file()):
        return

    train_rows = read_jsonl(train_path)
    dev_rows = read_jsonl(dev_path)
    labels = sorted({t for _, tags in train_rows for t in tags})
    label_to_id = {t: i for i, t in enumerate(labels)}

    for split_rows in (train_rows, dev_rows):
        ds = PhoBERTNERDataset(
            split_rows,
            tokenizer,
            with_labels=True,
            label_to_id=label_to_id,
            max_length=256,
            doc_stride=64,
        )
        total_words = sum(len(words) for words, _ in split_rows)
        total_supervised = sum(
            1
            for w in ds.windows
            for lbl in (w.labels or [])
            if lbl != IGNORE_INDEX
        )
        total_owned = sum(len(w.owner_word_indices) for w in ds.windows)
        assert total_owned == total_words
        assert total_supervised == total_words
