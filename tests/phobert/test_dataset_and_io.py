"""Unit tests for PhoBERT paths, IO/checksum utilities, config, and dataset loading."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from ner.models.phobert import alignment as phobert_alignment
from ner.models.phobert.dataset import (
    OFFICIAL_SPLIT_RAW_SHA256_LF,
    VINAI_PHONER_COMMIT_SHA,
    build_label_schema,
    extract_entity_types,
    preflight_dataset_check,
    read_jsonl,
    validate_split_labels,
)
from ner.models.phobert.io_utils import (
    atomic_torch_save,
    compute_code_snapshot_id,
    save_json,
    save_jsonl,
    set_seed,
    sha256_bytes,
    sha256_canonical_lf,
    sha256_file,
)
from ner.models.phobert.paths import (
    artifact_root,
    data_directory,
    load_yaml_config,
    project_root,
    read_json,
    read_prediction_rows,
    require_file,
)


class _MockSubwordTokenizer:
    """Deterministic offline tokenizer splitting tokens on '-' or repeating for length tests."""

    unk_token_id = 3

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        ids: list[int] = []
        for word in text.split(" "):
            if not word:
                continue
            if word == "<UNK_EMPTY>":
                continue
            if word == "<UNK_WORD>":
                ids.append(self.unk_token_id)
                continue
            pieces = word.split("-")
            for piece in pieces:
                ids.append(10 + (sum(ord(ch) for ch in piece) % 90))
        return ids


def test_project_root_from_repo_subdir_and_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("NER_PROJECT_ROOT", raising=False)
    root = project_root()
    assert (root / "pyproject.toml").is_file()
    assert (root / "configs" / "phobert" / "default.yaml").is_file()

    # Calling from a deeply nested directory resolves to the same root.
    monkeypatch.chdir(root / "src" / "ner" / "models" / "phobert")
    assert project_root() == root

    # Explicit NER_PROJECT_ROOT pointing to a synthetic root works.
    fake_root = tmp_path / "custom_repo"
    (fake_root / "configs" / "phobert").mkdir(parents=True)
    (fake_root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (fake_root / "configs" / "phobert" / "default.yaml").write_text("seed: 42\n", encoding="utf-8")
    monkeypatch.setenv("NER_PROJECT_ROOT", str(fake_root))
    assert project_root() == fake_root.resolve()

    # Explicit NER_PROJECT_ROOT pointing to an existing subdirectory under repo resolves to root.
    fake_subdir = fake_root / "nested" / "sub"
    fake_subdir.mkdir(parents=True)
    monkeypatch.setenv("NER_PROJECT_ROOT", str(fake_subdir))
    assert project_root() == fake_root.resolve()

    # T010-F01: NER_PROJECT_ROOT pointing to a nonexistent subdirectory under repo must fail fast.
    nonexistent_subdir = fake_root / "does_not_exist"
    monkeypatch.setenv("NER_PROJECT_ROOT", str(nonexistent_subdir))
    with pytest.raises(FileNotFoundError, match="NER_PROJECT_ROOT"):
        project_root()

    # NER_PROJECT_ROOT pointing to an existing file (not a directory) must also fail fast.
    monkeypatch.setenv("NER_PROJECT_ROOT", str(fake_root / "pyproject.toml"))
    with pytest.raises(FileNotFoundError, match="NER_PROJECT_ROOT"):
        project_root()

    # Invalid NER_PROJECT_ROOT fails fast rather than falling back silently.
    bad_dir = tmp_path / "not_a_repo"
    bad_dir.mkdir()
    monkeypatch.setenv("NER_PROJECT_ROOT", str(bad_dir))
    with pytest.raises(FileNotFoundError, match="NER_PROJECT_ROOT"):
        project_root()

    # Empty NER_PROJECT_ROOT also fails fast.
    monkeypatch.setenv("NER_PROJECT_ROOT", "   ")
    with pytest.raises(FileNotFoundError, match="empty"):
        project_root()


def test_data_and_artifact_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_data = tmp_path / "my_data"
    custom_artifacts = tmp_path / "my_artifacts"
    monkeypatch.setenv("NER_DATA_DIR", str(custom_data))
    monkeypatch.setenv("NER_ARTIFACT_ROOT", str(custom_artifacts))
    assert data_directory() == custom_data.resolve()
    assert artifact_root() == custom_artifacts.resolve()

    monkeypatch.delenv("NER_DATA_DIR", raising=False)
    monkeypatch.delenv("NER_ARTIFACT_ROOT", raising=False)
    monkeypatch.delenv("NER_PROJECT_ROOT", raising=False)
    root = project_root()
    assert data_directory() == root / "data" / "PhoNER_COVID19" / "data" / "word"
    assert artifact_root() == root


def test_require_file_read_json_and_prediction_rows(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError, match="Run evaluation first"):
        require_file(missing, "Run evaluation first.")

    good_json = tmp_path / "ok.json"
    save_json(good_json, {"a": 1, "vi": "Bệnh_nhân"})
    assert read_json(good_json) == {"a": 1, "vi": "Bệnh_nhân"}

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        read_json(bad_json)

    preds = tmp_path / "predictions.jsonl"
    save_jsonl(
        preds,
        [
            {"sentence_id": 0, "tokens": ["Bệnh_nhân"], "gold_labels": ["O"], "pred_labels": ["O"]},
            {"sentence_id": 1, "tokens": ["Hà_Nội"], "gold_labels": ["B-LOCATION"], "pred_labels": ["B-LOCATION"]},
        ],
    )
    loaded = read_prediction_rows(preds)
    assert len(loaded) == 2
    assert loaded[1]["tokens"] == ["Hà_Nội"]

    bad_preds = tmp_path / "bad_preds.jsonl"
    bad_preds.write_text('{"sentence_id": 0}\n\n{"sentence_id": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":2:"):
        read_prediction_rows(bad_preds)

    non_dict_preds = tmp_path / "non_dict.jsonl"
    non_dict_preds.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":1:"):
        read_prediction_rows(non_dict_preds)

    empty_preds = tmp_path / "empty.jsonl"
    empty_preds.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no rows"):
        read_prediction_rows(empty_preds)


def test_load_yaml_config_and_default_yaml(tmp_path: Path) -> None:
    default_yaml = project_root() / "configs" / "phobert" / "default.yaml"
    cfg, cfg_sha = load_yaml_config(default_yaml)
    assert cfg["pretrained_model_name"] == "vinai/phobert-base"
    assert cfg["pretrained_revision"] == "01daacda68afe13d83023d16ec647239e344a1e6"
    assert cfg["license"] == "MIT"
    assert cfg["max_length"] == 256
    assert cfg["doc_stride"] == 64
    assert cfg["allow_oversized_word_truncation"] is False
    assert cfg["max_consecutive_amp_skips"] == 5
    assert cfg["dataset"]["source_revision"] == VINAI_PHONER_COMMIT_SHA
    assert cfg["dataset"]["raw_sha256_lf"] == OFFICIAL_SPLIT_RAW_SHA256_LF
    assert cfg_sha == sha256_canonical_lf(default_yaml)

    # Identical YAML written with LF vs CRLF produces the exact same canonical hash.
    lf_yaml = tmp_path / "lf.yaml"
    crlf_yaml = tmp_path / "crlf.yaml"
    lf_yaml.write_bytes(b"seed: 42\nmax_length: 256\n")
    crlf_yaml.write_bytes(b"seed: 42\r\nmax_length: 256\r\n")
    cfg_lf, sha_lf = load_yaml_config(lf_yaml)
    cfg_crlf, sha_crlf = load_yaml_config(crlf_yaml)
    assert cfg_lf == cfg_crlf == {"seed": 42, "max_length": 256}
    assert sha_lf == sha_crlf


def test_set_seed_determinism() -> None:
    set_seed(42)
    sample_a = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    set_seed(42)
    sample_b = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    assert sample_a == sample_b

    with pytest.raises(ValueError, match="seed"):
        set_seed(True)  # type: ignore[arg-type]


def test_utf8_lf_writers_and_sha256_two_classes(tmp_path: Path) -> None:
    json_path = tmp_path / "metrics.json"
    jsonl_path = tmp_path / "predictions.jsonl"
    save_json(json_path, {"note": "Tiếng_Việt", "f1": 0.95})
    save_jsonl(jsonl_path, [{"id": 0, "text": "Hà_Nội"}, {"id": 1, "text": "Đà_Nẵng"}])

    # Writers always emit strict UTF-8 LF without CR bytes, even on Windows.
    assert b"\r" not in json_path.read_bytes()
    assert b"\r" not in jsonl_path.read_bytes()
    assert sha256_file(json_path) == sha256_canonical_lf(json_path)
    assert sha256_file(jsonl_path) == sha256_canonical_lf(jsonl_path)
    assert not list(tmp_path.glob("*.tmp"))

    # Simulate Windows CRLF checkout of the same text file:
    # canonical LF SHA matches, whereas raw-byte SHA differs.
    crlf_copy = tmp_path / "metrics_crlf.json"
    crlf_copy.write_bytes(json_path.read_bytes().replace(b"\n", b"\r\n"))
    assert sha256_canonical_lf(crlf_copy) == sha256_canonical_lf(json_path)
    assert sha256_file(crlf_copy) != sha256_file(json_path)

    # Binary files containing CRLF byte sequences must be hashed on exact raw bytes.
    raw_binary = b"\x80\x02\x00PK\r\nBINARY\nPAYLOAD\xff"
    bin_path = tmp_path / "weights.bin"
    bin_path.write_bytes(raw_binary)
    assert sha256_file(bin_path) == sha256_bytes(raw_binary)


def test_atomic_torch_save_success_and_failure_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ckpt_path = tmp_path / "best.pt"
    initial_payload = {"epoch": 1, "tensor": torch.tensor([1.0, 2.0])}
    atomic_torch_save(initial_payload, ckpt_path)
    initial_sha = sha256_file(ckpt_path)

    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert loaded["epoch"] == 1
    assert torch.equal(loaded["tensor"], torch.tensor([1.0, 2.0]))
    assert not list(tmp_path.glob("*.tmp"))

    # Simulate a write crash mid-save: target file must stay intact and zero .tmp left behind.
    def _failing_torch_save(obj, f, *args, **kwargs):
        f.write(b"partial-corrupt-bytes")
        raise OSError("Simulated disk failure mid-save")

    monkeypatch.setattr(torch, "save", _failing_torch_save)
    with pytest.raises(OSError, match="Simulated disk failure"):
        atomic_torch_save({"epoch": 2}, ckpt_path)

    assert sha256_file(ckpt_path) == initial_sha
    assert not list(tmp_path.glob("*.tmp"))


def test_compute_code_snapshot_id_deterministic_and_sensitive(tmp_path: Path) -> None:
    pkg_lf = tmp_path / "pkg_lf"
    pkg_crlf = tmp_path / "pkg_crlf"
    (pkg_lf / "__pycache__").mkdir(parents=True)
    (pkg_crlf / "__pycache__").mkdir(parents=True)

    (pkg_lf / "__init__.py").write_bytes(b"__all__ = ['a']\n")
    (pkg_lf / "mod.py").write_bytes(b"def f():\n    return 1\n")
    (pkg_lf / "__pycache__" / "mod.cpython-311.pyc").write_bytes(b"junk-pyc")

    (pkg_crlf / "__init__.py").write_bytes(b"__all__ = ['a']\r\n")
    (pkg_crlf / "mod.py").write_bytes(b"def f():\r\n    return 1\r\n")
    (pkg_crlf / "__pycache__" / "ignored.py").write_bytes(b"should_be_ignored = True\n")

    snap_lf = compute_code_snapshot_id(pkg_lf)
    snap_crlf = compute_code_snapshot_id(pkg_crlf)
    assert snap_lf == snap_crlf

    # Changing 1 byte in any real .py file changes the snapshot ID.
    (pkg_crlf / "mod.py").write_bytes(b"def f():\r\n    return 2\r\n")
    assert compute_code_snapshot_id(pkg_crlf) != snap_lf

    empty_dir = tmp_path / "empty_pkg"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No Python source files"):
        compute_code_snapshot_id(empty_dir)


def test_read_jsonl_valid_preserves_underscores_and_rejects_malformed(tmp_path: Path) -> None:
    valid_path = tmp_path / "valid.json"
    save_jsonl(
        valid_path,
        [
            {"words": ["Bệnh_nhân", "ở", "Thành_phố", "Hà_Nội", "."], "tags": ["O", "O", "B-LOCATION", "I-LOCATION", "O"]},
            {"words": ["Nam", ",", "30", "tuổi"], "tags": ["B-GENDER", "O", "B-AGE", "O"]},
        ],
    )
    rows = read_jsonl(valid_path)
    assert len(rows) == 2
    assert rows[0][0] == ["Bệnh_nhân", "ở", "Thành_phố", "Hà_Nội", "."]
    assert rows[1][1] == ["B-GENDER", "O", "B-AGE", "O"]

    bad_cases = [
        ("invalid_json", '{"words": ["a"], "tags": ["O"]}\n{broken\n', ":2:"),
        ("blank_line", '{"words": ["a"], "tags": ["O"]}\n\n{"words": ["b"], "tags": ["O"]}\n', ":2:"),
        ("extra_key", '{"words": ["a"], "tags": ["O"], "extra": 1}\n', ":1:"),
        ("missing_key", '{"words": ["a"]}\n', ":1:"),
        ("non_list", '{"words": "abc", "tags": ["O"]}\n', ":1:"),
        ("empty_sentence", '{"words": [], "tags": []}\n', ":1:"),
        ("misaligned", '{"words": ["a", "b"], "tags": ["O"]}\n', ":1:"),
        ("empty_token", '{"words": [""], "tags": ["O"]}\n', ":1:"),
        ("whitespace_only_token", '{"words": ["   "], "tags": ["O"]}\n', ":1:"),
        ("internal_space_token", '{"words": ["Hà Nội"], "tags": ["B-LOCATION"]}\n', ":1:"),
        ("tab_in_token", '{"words": ["A\\tB"], "tags": ["O"]}\n', ":1:"),
        ("non_string_token", '{"words": [123], "tags": ["O"]}\n', ":1:"),
        ("space_in_tag", '{"words": ["Hà_Nội"], "tags": ["B-LOC ATION"]}\n', ":1:"),
        ("empty_file", "", "no sentences"),
    ]
    for name, content, expected_pattern in bad_cases:
        bad_file = tmp_path / f"{name}.json"
        bad_file.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=expected_pattern):
            read_jsonl(bad_file)


def test_t010_f02_rejects_duplicate_json_keys_and_invalid_utf8_with_file_and_line(
    tmp_path: Path,
) -> None:
    # Duplicate JSON key on line 1 must be rejected with <file>:1 diagnostic.
    dup_split = tmp_path / "dup_keys.json"
    dup_split.write_bytes(b'{"words":["bad word"],"words":["a"],"tags":["O"]}\n')
    with pytest.raises(ValueError, match=rf"{re.escape(str(dup_split))}:1.*duplicate JSON key"):
        read_jsonl(dup_split)

    # Invalid UTF-8 bytes on line 2 must report <file>:2 diagnostic.
    bad_utf8_split = tmp_path / "bad_utf8_split.json"
    bad_utf8_split.write_bytes(
        b'{"words":["a"],"tags":["O"]}\n'
        b'{"words":["\xff\xfe"],"tags":["O"]}\n'
    )
    with pytest.raises(ValueError, match=rf"{re.escape(str(bad_utf8_split))}:2.*UTF-8"):
        read_jsonl(bad_utf8_split)

    # read_json and read_prediction_rows enforce the same strict duplicate-key & UTF-8 contract.
    dup_json = tmp_path / "dup.json"
    dup_json.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_json(dup_json)

    dup_preds = tmp_path / "dup_preds.jsonl"
    dup_preds.write_text(
        '{"sentence_id": 0, "sentence_id": 1, "tokens": ["a"], "gold_labels": ["O"], "pred_labels": ["O"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=rf"{re.escape(str(dup_preds))}:1.*duplicate JSON key"):
        read_prediction_rows(dup_preds)

    bad_utf8_preds = tmp_path / "bad_utf8_preds.jsonl"
    bad_utf8_preds.write_bytes(
        b'{"sentence_id":0,"tokens":["a"],"gold_labels":["O"],"pred_labels":["O"]}\n'
        b'{"sentence_id":1,"tokens":["\xff"],"gold_labels":["O"],"pred_labels":["O"]}\n'
    )
    with pytest.raises(ValueError, match=rf"{re.escape(str(bad_utf8_preds))}:2.*UTF-8"):
        read_prediction_rows(bad_utf8_preds)


def test_t010_f03_strict_finite_json_and_jsonl_roundtrip_and_atomic_preservation(
    tmp_path: Path,
) -> None:
    # Seed valid finite JSON and JSONL files first.
    json_path = tmp_path / "metrics.json"
    jsonl_path = tmp_path / "preds.jsonl"
    save_json(json_path, {"f1": 0.9125, "note": "Hà_Nội"})
    save_jsonl(jsonl_path, [{"sentence_id": 0, "score": 0.5}])

    orig_json_bytes = json_path.read_bytes()
    orig_jsonl_bytes = jsonl_path.read_bytes()
    assert b"\r" not in orig_json_bytes
    assert b"\r" not in orig_jsonl_bytes

    # Reject NaN, +Infinity, and -Infinity in save_json while preserving existing bytes & 0 .tmp.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="cannot serialize JSON"):
            save_json(json_path, {"nested": {"bad": bad_val}})
        assert json_path.read_bytes() == orig_json_bytes
        assert not list(tmp_path.glob("*.tmp"))

    # Reject NaN, +Infinity, and -Infinity in save_jsonl (reporting file:line), preserving old bytes.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match=rf"{re.escape(str(jsonl_path))}:2"):
            save_jsonl(
                jsonl_path,
                [
                    {"sentence_id": 0, "score": 1.0},
                    {"sentence_id": 1, "score": bad_val},
                ],
            )
        assert jsonl_path.read_bytes() == orig_jsonl_bytes
        assert not list(tmp_path.glob("*.tmp"))

    # Readers must also reject NaN, Infinity, and -Infinity with file/line diagnostics.
    for token in ("NaN", "Infinity", "-Infinity"):
        bad_json = tmp_path / f"bad_{token}.json"
        bad_json.write_text(f'{{"val": {token}}}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="non-finite JSON constant"):
            read_json(bad_json)

        bad_jsonl = tmp_path / f"bad_{token}.jsonl"
        bad_jsonl.write_text(
            '{"sentence_id": 0, "score": 1.0}\n'
            f'{{"sentence_id": 1, "score": {token}}}\n',
            encoding="utf-8",
        )
        with pytest.raises(
            ValueError,
            match=rf"{re.escape(str(bad_jsonl))}:2.*non-finite JSON constant",
        ):
            read_prediction_rows(bad_jsonl)

        bad_split = tmp_path / f"bad_split_{token}.json"
        bad_split.write_text(
            '{"words": ["a"], "tags": ["O"]}\n'
            f'{{"words": [{token}], "tags": ["O"]}}\n',
            encoding="utf-8",
        )
        with pytest.raises(
            ValueError,
            match=rf"{re.escape(str(bad_split))}:2.*non-finite JSON constant",
        ):
            read_jsonl(bad_split)

    # Finite write after failed attempts still produces clean UTF-8 LF output.
    save_json(json_path, {"f1": 0.95, "city": "Đà_Nẵng"})
    assert b"\r" not in json_path.read_bytes()
    assert read_json(json_path) == {"f1": 0.95, "city": "Đà_Nẵng"}
    assert not list(tmp_path.glob("*.tmp"))


def test_t010_f03_rejects_float_overflow_1e400_and_allows_finite_1e308(tmp_path: Path) -> None:
    # Overflowing float literals (±1e400) must be rejected on both JSON and JSONL with file/line context.
    for literal in ("1e400", "-1e400"):
        ovf_json = tmp_path / f"ovf_{literal}.json"
        ovf_json.write_text(f'{{"score": {literal}}}\n', encoding="utf-8")
        with pytest.raises(
            ValueError,
            match=rf"{re.escape(str(ovf_json))}:.*non-finite JSON float",
        ):
            read_json(ovf_json)

        ovf_jsonl = tmp_path / f"ovf_{literal}.jsonl"
        ovf_jsonl.write_text(
            '{"sentence_id": 0, "score": 1.0}\n'
            f'{{"sentence_id": 1, "score": {literal}}}\n',
            encoding="utf-8",
        )
        with pytest.raises(
            ValueError,
            match=rf"{re.escape(str(ovf_jsonl))}:2:.*non-finite JSON float",
        ):
            read_prediction_rows(ovf_jsonl)

        ovf_split = tmp_path / f"ovf_split_{literal}.json"
        ovf_split.write_text(
            '{"words": ["a"], "tags": ["O"]}\n'
            f'{{"words": [{literal}], "tags": ["O"]}}\n',
            encoding="utf-8",
        )
        with pytest.raises(
            ValueError,
            match=rf"{re.escape(str(ovf_split))}:2:.*non-finite JSON float",
        ):
            read_jsonl(ovf_split)

    # Positive control: finite large float 1e308 (and -1e308) reads and writes cleanly on JSON and JSONL.
    finite_json = tmp_path / "finite_1e308.json"
    finite_json.write_text('{"max_pos": 1e308, "max_neg": -1e308}\n', encoding="utf-8")
    loaded_json = read_json(finite_json)
    assert loaded_json == {"max_pos": 1e308, "max_neg": -1e308}
    out_json = tmp_path / "finite_1e308_roundtrip.json"
    save_json(out_json, loaded_json)
    assert b"\r" not in out_json.read_bytes()
    assert read_json(out_json) == loaded_json

    finite_jsonl = tmp_path / "finite_1e308.jsonl"
    finite_jsonl.write_text(
        '{"sentence_id": 0, "score": 1e308}\n'
        '{"sentence_id": 1, "score": -1e308}\n',
        encoding="utf-8",
    )
    loaded_rows = read_prediction_rows(finite_jsonl)
    assert loaded_rows == [
        {"sentence_id": 0, "score": 1e308},
        {"sentence_id": 1, "score": -1e308},
    ]
    out_jsonl = tmp_path / "finite_1e308_roundtrip.jsonl"
    save_jsonl(out_jsonl, loaded_rows)
    assert b"\r" not in out_jsonl.read_bytes()
    assert read_prediction_rows(out_jsonl) == loaded_rows
    assert not list(tmp_path.glob("*.tmp"))


def test_train_only_label_schema_and_split_validation() -> None:
    train_rows = [
        (["Bệnh_nhân", "Hà_Nội", "Nam"], ["O", "B-LOCATION", "B-GENDER"]),
        (["Thành_phố", "Hà_Nội", "30"], ["B-LOCATION", "I-LOCATION", "B-AGE"]),
    ]
    labels, label_to_id = build_label_schema(train_rows)
    assert labels == ["B-AGE", "B-GENDER", "B-LOCATION", "I-LOCATION", "O"]
    assert label_to_id["O"] == 4
    assert extract_entity_types(labels) == ["AGE", "GENDER", "LOCATION"]

    # Valid dev subset (missing B-AGE is fine).
    dev_ok = [(["Bệnh_nhân", "Hà_Nội"], ["O", "B-LOCATION"])]
    validate_split_labels(dev_ok, label_to_id, "dev")

    # Unseen label (e.g., I-GENDER) on dev/test must fail fast with split & position.
    dev_unseen = [(["Nam", "giới"], ["B-GENDER", "I-GENDER"])]
    with pytest.raises(ValueError, match=r"dev.*I-GENDER.*sentence 0, token 1"):
        validate_split_labels(dev_unseen, label_to_id, "dev")

    # Schema without "O" or with malformed BIO prefix must fail.
    with pytest.raises(ValueError, match="include 'O'"):
        build_label_schema([(["Hà_Nội"], ["B-LOCATION"])])
    with pytest.raises(ValueError, match="Invalid BIO label"):
        build_label_schema([(["a", "b"], ["O", "X-LOCATION"])])


def test_preflight_dataset_check_small_cap_and_no_raw_leak(tmp_path: Path) -> None:
    train_p = tmp_path / "train.json"
    dev_p = tmp_path / "dev.json"
    save_jsonl(
        train_p,
        [
            {"words": ["Bệnh_nhân", "ở", "Hà_Nội"], "tags": ["O", "O", "B-LOCATION"]},
            {"words": ["a-b-c-d-e-f-g", "h"], "tags": ["O", "O"]},
        ],
    )
    save_jsonl(
        dev_p,
        [
            {"words": ["<UNK_WORD>", "a-b", "c"], "tags": ["O", "O", "O"]},
        ],
    )

    tokenizer = _MockSubwordTokenizer()
    # Small budget: max_length=8 -> max_content=6; word "a-b-c-d-e-f-g" has 7 subwords (> 6).
    report = preflight_dataset_check(
        {"train": train_p, "dev": dev_p},
        tokenizer,
        max_length=8,
        doc_stride=2,
    )
    assert report["max_content"] == 6
    assert report["splits"]["train"]["sentences"] == 2
    assert report["splits"]["train"]["max_single_word_subwords"] == 7
    assert report["splits"]["train"]["words_over_max_content"] == 1
    assert report["splits"]["train"]["sentences_over_max_content"] == 1
    assert report["splits"]["dev"]["unk_words_count"] == 1
    assert report["splits"]["dev"]["split_words_count"] == 1

    # Aggregate statistics only — zero raw tokens in output.
    serialized = json.dumps(report, ensure_ascii=False)
    for forbidden in ("Bệnh_nhân", "Hà_Nội", "a-b-c-d-e-f-g"):
        assert forbidden not in serialized

    # Invalid window budget rejected.
    with pytest.raises(ValueError, match="max_length"):
        preflight_dataset_check({"train": train_p}, tokenizer, max_length=2, doc_stride=0)
    with pytest.raises(ValueError, match="doc_stride"):
        preflight_dataset_check({"train": train_p}, tokenizer, max_length=8, doc_stride=6)


def test_t011_f01_preflight_and_alignment_share_single_validate_window_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    train_p = tmp_path / "train.json"
    save_jsonl(train_p, [{"words": ["a", "b"], "tags": ["O", "O"]}])
    tokenizer = _MockSubwordTokenizer()

    # Small cap and invalid stride behave identically through the shared budget checker.
    assert phobert_alignment.validate_window_budget(8, 1) == 6
    report = preflight_dataset_check({"train": train_p}, tokenizer, max_length=8, doc_stride=1)
    assert report["max_content"] == 6
    with pytest.raises(ValueError, match="doc_stride"):
        preflight_dataset_check({"train": train_p}, tokenizer, max_length=8, doc_stride=6)

    # Monkeypatching alignment.validate_window_budget proves preflight delegates directly to it.
    calls: list[tuple[int, int]] = []

    def _sentinel_budget(max_length: int, doc_stride: int, **kwargs) -> int:
        calls.append((max_length, doc_stride))
        raise RuntimeError("shared_budget_sentinel_triggered")

    monkeypatch.setattr(phobert_alignment, "validate_window_budget", _sentinel_budget)
    with pytest.raises(RuntimeError, match="shared_budget_sentinel_triggered"):
        preflight_dataset_check({"train": train_p}, tokenizer, max_length=8, doc_stride=1)
    assert calls == [(8, 1)]


@pytest.mark.skipif(
    not (data_directory() / "train_word.json").is_file(),
    reason="Local PhoNER_COVID19 splits not present on this machine",
)
def test_local_official_splits_strict_parse_and_raw_sha256() -> None:
    import os
    from ner.models.phobert import HISTORICAL_BASELINE_CRLF_SHA256_REF
    data_dir = data_directory()
    # If NER_DATA_DIR is unset and default word/ uses historical CRLF bytes, verify the sibling word_lf/ mirror
    # when present while still asserting exact raw LF SHA-256 without relaxing provenance guards.
    if (
        not os.environ.get("NER_DATA_DIR")
        and sha256_file(data_dir / "train_word.json") == HISTORICAL_BASELINE_CRLF_SHA256_REF["train"]
        and (data_dir.parent / "word_lf" / "train_word.json").is_file()
    ):
        data_dir = data_dir.parent / "word_lf"
    expected_counts = {"train": 5027, "dev": 2000, "test": 3000}
    loaded = {}
    for split, expected_count in expected_counts.items():
        path = data_dir / f"{split}_word.json"
        assert sha256_file(path) == OFFICIAL_SPLIT_RAW_SHA256_LF[split]
        rows = read_jsonl(path)
        assert len(rows) == expected_count
        loaded[split] = rows

    labels, label_to_id = build_label_schema(loaded["train"])
    assert len(labels) == 20
    assert len(extract_entity_types(labels)) == 10
    validate_split_labels(loaded["dev"], label_to_id, "dev")
    validate_split_labels(loaded["test"], label_to_id, "test")
