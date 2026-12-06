"""Unit & regression tests for LLM prompt construction, parser, localhost guard, and runner."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest
import torch

import ner.models.llm.runner as llm_runner
from ner.models.llm.parser import parse_llm_entities, validate_ollama_localhost_url
from ner.models.llm.prompt import (
    ENTITY_JSON_SCHEMA,
    PROMPT_VERSION,
    build_few_shot_messages,
    select_few_shot_examples,
)
from ner.models.llm.runner import infer_sentence, infer_sentence_ollama, run_few_shot_ner


def test_select_few_shot_examples_train_only_concise_and_deterministic():
    train_rows = [
        (["Bệnh_nhân", "ở", "Hà_Nội"], ["O", "O", "B-LOCATION"]),
        (["BN1", "nam", "25", "tuổi"], ["B-PATIENT_ID", "B-GENDER", "B-AGE", "O"]),
        (["Anh", "Nam", "làm", "bác_sĩ"], ["O", "B-NAME", "O", "B-JOB"]),
        (["Bệnh_viện", "Bạch_Mai", "ngày", "10/05"], ["B-ORGANIZATION", "I-ORGANIZATION", "O", "B-DATE"]),
        (["Bệnh_nhân", "ho", "đi", "VN123"], ["O", "B-SYMPTOM_AND_DISEASE", "O", "B-TRANSPORTATION"]),
        (["Long"] * 50, ["O"] * 50),
    ]
    b1 = select_few_shot_examples(train_rows, num_examples=5, seed=42, max_example_tokens=35)
    b2 = select_few_shot_examples(train_rows, num_examples=5, seed=42, max_example_tokens=35)
    assert b1 == b2
    assert b1["prompt_version"] == PROMPT_VERSION
    assert 5 not in b1["train_sentence_ids"]
    assert len(b1["covered_entity_types"]) == 10

    msgs = build_few_shot_messages(["Khám", "tại", "Huế"], b1["examples"])
    assert msgs[0]["role"] == "system"
    assert msgs[-1]["role"] == "user"
    assert msgs[-1]["content"] == "Câu: Khám tại Huế"
    demo_payload = json.loads(msgs[2]["content"])
    assert "entities" in demo_payload
    if demo_payload["entities"]:
        assert set(demo_payload["entities"][0].keys()) == {"text", "type"}
    assert set(ENTITY_JSON_SCHEMA["properties"]["entities"]["items"]["properties"]) == {"text", "type"}


def test_parse_llm_entities_v3_text_spans_and_edge_cases():
    tokens = ["BN1", "ở", "Hà_Nội", "và", "BN1", "đến", "Bệnh_viện", "Bạch_Mai", "."]
    reply = json.dumps(
        {
            "entities": [
                {"text": "BN1", "type": "PATIENT_ID"},
                {"text": "Hà Nội", "type": "LOCATION"},  # underscore-insensitive match on token [2, 3)
                {"text": "BN1", "type": "PATIENT_ID"},  # second left-to-right occurrence at [4, 5)
                {"text": "Bệnh_viện Bạch_Mai", "type": "ORGANIZATION"},
                {"text": "Không_Tồn_Tại", "type": "NAME"},  # unmatched
                {"text": "BN1", "type": "PATIENT_ID"},  # duplicate of already occupied spans
            ]
        },
        ensure_ascii=False,
    )
    labels, audit = parse_llm_entities(reply, tokens)
    assert labels == [
        "B-PATIENT_ID",
        "O",
        "B-LOCATION",
        "O",
        "B-PATIENT_ID",
        "O",
        "B-ORGANIZATION",
        "I-ORGANIZATION",
        "O",
    ]
    assert audit["accepted_entities"] == 4
    assert audit["underscore_normalized_matches"] == 1
    assert audit["unmatched_text_dropped"] == 1
    assert audit["duplicates_dropped"] == 1
    assert audit["fallback_all_o"] is False


def test_parse_llm_entities_multiline_compact_fenced_and_legacy_indices():
    tokens = ["Bệnh_nhân", "Nguyễn_Văn_A", "ở", "Hà_Nội", "."]
    cases = [
        '{"entities":[{"text":"Nguyễn_Văn_A","type":"NAME"},{"text":"Hà_Nội","type":"LOCATION"}]}',
        '{\n  "entities": [\n    {\n      "text": "Nguyễn_Văn_A",\n      "type": "NAME"\n    },\n    {\n      "text": "Hà_Nội",\n      "type": "LOCATION"\n    }\n  ]\n}',
        '```json\n{\n  "entities": [\n    {"start": 1, "end": 2, "type": "NAME"},\n    {"start": 3, "end": 4, "type": "LOCATION"}\n  ]\n}\n```',
        'Kết quả trích xuất:\n{"entities": [{"start": 1, "end": 2, "type": "NAME"}, {"start": 3, "end": 4, "type": "LOCATION"}]}\nCảm ơn.',
    ]
    for reply in cases:
        labels, audit = parse_llm_entities(reply, tokens)
        assert labels == ["O", "B-NAME", "O", "B-LOCATION", "O"]
        assert audit["accepted_entities"] == 2
        assert audit["fallback_all_o"] is False
        assert audit["truncated_response"] is False


def test_parse_llm_entities_empty_entities_is_valid_not_fallback():
    tokens = ["Hôm_nay", "trời", "mát", "."]
    labels, audit = parse_llm_entities('{"entities": []}', tokens)
    assert labels == ["O"] * 4
    assert audit["accepted_entities"] == 0
    assert audit["fallback_all_o"] is False
    assert audit["invalid_json"] is False


def test_parse_llm_entities_handles_failure_modes_and_truncation():
    tokens = ["BN1", "ở", "Hà_Nội", "hôm_nay"]

    for bad in ("", "   ", "not json at all", '{"wrong_key": []}', '{"entities": "not-a-list"}'):
        labels, audit = parse_llm_entities(bad, tokens)
        assert labels == ["O"] * 4
        assert audit["fallback_all_o"] is True

    truncated_reply = '{\n  "entities": [\n    {"text": "BN1", "type": "PATIENT_ID"'
    labels, audit = parse_llm_entities(truncated_reply, tokens)
    assert labels == ["O"] * 4
    assert audit["invalid_json"] is True
    assert audit["truncated_response"] is True
    assert audit["fallback_all_o"] is True

    tricky = json.dumps(
        {
            "entities": [
                {"start": 0, "end": 1, "type": "FAKE_TYPE"},
                {"start": True, "end": 2, "type": "LOCATION"},
                {"start": -1, "end": 2, "type": "LOCATION"},
                {"start": 2, "end": 2, "type": "LOCATION"},
                {"start": 1, "end": 3, "type": "LOCATION"},
                {"start": 1, "end": 3, "type": "LOCATION"},
                {"start": 2, "end": 4, "type": "DATE"},
            ]
        }
    )
    labels, audit = parse_llm_entities(tricky, tokens)
    assert labels == ["O", "B-LOCATION", "I-LOCATION", "O"]
    assert audit["unknown_types_dropped"] == 1
    assert audit["invalid_indices_dropped"] == 1
    assert audit["invalid_spans_dropped"] == 2
    assert audit["duplicates_dropped"] == 1
    assert audit["overlaps_dropped"] == 1
    assert audit["accepted_entities"] == 1


def test_validate_ollama_localhost_url():
    assert validate_ollama_localhost_url("http://localhost:11434/") == "http://localhost:11434"
    assert validate_ollama_localhost_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    for bad in ("https://api.openai.com/v1", "http://10.0.0.5:11434", "ftp://localhost:11434", ""):
        with pytest.raises(ValueError):
            validate_ollama_localhost_url(bad)


def test_hf_infer_sentence_does_not_pass_stop_strings_and_parses_text_span():
    source = inspect.getsource(llm_runner.infer_sentence)
    assert "stop_strings" not in source

    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 0

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return json.dumps(messages, ensure_ascii=False)

        def __call__(self, text, return_tensors="pt"):
            class Batch(dict):
                def to(self, device):
                    return self

            return Batch({"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])})

        def decode(self, token_ids, skip_special_tokens=True):
            return '{\n  "entities": [\n    {"text": "BN1", "type": "PATIENT_ID"}\n  ]\n}'

    class FakeModel:
        def __init__(self):
            self.last_kwargs = None

        def generate(self, **kwargs):
            self.last_kwargs = kwargs
            return torch.tensor([[1, 2, 3, 10, 11]])

    model = FakeModel()
    tok = FakeTokenizer()
    _, pred_labels, audit = infer_sentence(model, tok, ["BN1", "khỏe"], [], device="cpu", max_new_tokens=320)
    assert "stop_strings" not in model.last_kwargs
    assert model.last_kwargs["max_new_tokens"] == 320
    assert pred_labels == ["B-PATIENT_ID", "O"]
    assert audit["accepted_entities"] == 1


def test_infer_sentence_ollama_mock_transport_and_runner_resume(tmp_path: Path, monkeypatch):
    calls: list[dict] = []

    def fake_post(url: str, payload: dict, timeout_s: float) -> dict:
        calls.append({"url": url, "payload": payload, "timeout_s": timeout_s})
        if len(calls) == 1:
            raise TimeoutError("transient")
        return {
            "message": {"content": '{"entities": [{"text": "Hà_Nội", "type": "LOCATION"}]}'},
            "prompt_eval_count": 120,
            "eval_count": 20,
        }

    _, pred_labels, audit = infer_sentence_ollama(
        ["Ở", "Hà_Nội"],
        [],
        ollama_url="http://localhost:11434",
        ollama_model="qwen2.5:7b",
        max_retries=1,
        http_post_fn=fake_post,
    )
    assert len(calls) == 2
    assert calls[1]["payload"]["format"] == ENTITY_JSON_SCHEMA
    assert pred_labels == ["O", "B-LOCATION"]
    assert audit["retries"] == 1
    assert audit["prompt_tokens"] == 120
    assert audit["completion_tokens"] == 20

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train_rows = [
        {"words": ["BN1", "nam", "25", "ở", "Hà_Nội"], "tags": ["B-PATIENT_ID", "B-GENDER", "B-AGE", "O", "B-LOCATION"]},
        {"words": ["Anh", "A", "ho", "ngày", "01/02", "đi", "VN1", "tại", "Bạch_Mai", "bác_sĩ"], "tags": ["O", "B-NAME", "B-SYMPTOM_AND_DISEASE", "O", "B-DATE", "O", "B-TRANSPORTATION", "O", "B-ORGANIZATION", "B-JOB"]},
    ]
    test_rows = [
        {"words": ["BN2", "ở", "Huế"], "tags": ["B-PATIENT_ID", "O", "B-LOCATION"]},
        {"words": ["BN3", "tại", "Đà_Nẵng"], "tags": ["B-PATIENT_ID", "O", "B-LOCATION"]},
    ]
    (data_dir / "train_word.json").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (data_dir / "test_word.json").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows) + "\n", encoding="utf-8")
    subset_file = tmp_path / "subset.json"
    subset_file.write_text(json.dumps({"sentence_ids": [0, 1], "seed": 42, "strategy": "fixed"}), encoding="utf-8")
    cfg_file = tmp_path / "ollama.yaml"
    cfg_file.write_text(
        "\n".join(
            [
                "model_id: test_ollama",
                "config_id: test_cfg",
                "backend: ollama",
                "ollama_url: http://localhost:11434",
                "ollama_model: qwen2.5:7b",
                "num_few_shot: 2",
                "max_example_tokens: 35",
                "seed: 42",
                "max_new_tokens: 320",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "_progress.jsonl").write_text(
        json.dumps(
            {
                "model_id": "test_ollama",
                "prompt_version": PROMPT_VERSION,
                "sentence_id": 0,
                "tokens": ["BN2", "ở", "Huế"],
                "pred_labels": ["B-PATIENT_ID", "O", "B-LOCATION"],
                "audit": {"fallback_all_o": False, "invalid_json": False, "empty_response": False, "truncated_response": False, "accepted_entities": 2},
                "latency_s": 0.1,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    inferred_sids: list[str] = []

    def fake_infer_ollama(tokens, *args, **kwargs):
        inferred_sids.append(" ".join(tokens))
        return '{"entities":[]}', ["B-PATIENT_ID", "O", "B-LOCATION"], {
            "empty_response": False,
            "invalid_json": False,
            "truncated_response": False,
            "fallback_all_o": False,
            "accepted_entities": 2,
            "prompt_tokens": 50,
            "completion_tokens": 10,
        }

    monkeypatch.setattr("ner.models.llm.runner.infer_sentence_ollama", fake_infer_ollama)
    monkeypatch.setattr("ner.models.llm.runner._query_ollama_vram_mb", lambda *a, **k: 4500.0)
    artifact = run_few_shot_ner(
        cfg_file,
        data_dir=data_dir,
        subset_file=subset_file,
        output_dir=out_dir,
        handover_dir=tmp_path / "handover",
        handover_prefix="smoke_",
    )
    assert inferred_sids == ["BN3 tại Đà_Nẵng"]
    assert artifact["micro"]["f1"] == 1.0
    assert (tmp_path / "handover/smoke_metrics.json").exists()
