"""Unit & integration tests for Run Once orchestration, BIO extraction, comparison, Ollama readiness, and research verification."""

from __future__ import annotations

import io
import json
import urllib.error
import pytest

from ner.demo.constants import MODEL_SPECS, MODEL_SPEC_BY_KEY
from ner.demo.inference import (
    BatchInferenceRun,
    InferenceError,
    ModelManager,
    NERResult,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_RUNNING,
    STATUS_UNAVAILABLE,
    _ollama_candidate_urls,
    build_entities_from_bio,
    build_entity_comparison_rows,
    check_model_availability,
    compare_models,
    evaluate_against_manual_gold,
    format_latency,
    parse_manual_gold_annotations,
    resolve_ollama_url,
    retry_single_model,
    run_all_models,
)
from ner.demo.preprocessing import preprocess_text
from ner.demo.rendering import render_highlighted_text
from ner.demo.research import (
    load_char_cnn_and_oov,
    load_llm_benchmarks,
    load_official_test_benchmark,
    load_training_histories,
    load_word_vs_syllable,
    recompute_metrics_from_saved_predictions,
    verify_checkpoints_integrity,
)


def _make_stub_result(model_key: str, raw_text: str, labels: list[str] | None = None, inference_ms: float = 12.5) -> NERResult:
    spec = MODEL_SPEC_BY_KEY[model_key]
    pre = preprocess_text(raw_text, input_mode="natural", tokenization_level=spec.tokenization_level)
    bio = list(labels) if labels is not None else ["O"] * len(pre.tokens)
    entities = build_entities_from_bio(pre, bio)
    return NERResult(
        model_key=spec.key,
        model_name=spec.display_name,
        original_text=pre.original_text,
        input_mode="natural",
        tokenization_level=pre.tokenization_level,
        tokenizer_name=pre.tokenizer_name,
        tokens=pre.token_texts,
        token_spans=pre.tokens,
        bio_labels=bio,
        entities=entities,
        preprocess_ms=1.2,
        load_ms=0.0,
        inference_ms=inference_ms,
        total_ms=inference_ms + 1.2,
        device="cpu",
        backend="stub",
        offset_mapping_ok=pre.offset_mapping_ok,
    )


def test_strict_iob2_extraction_and_length_guard():
    text = "An và Bình ở Hà Nội , hôm nay Hà Nội mát ."
    pre = preprocess_text(text, input_mode="presegmented", tokenization_level="word")
    labels = ["B-NAME", "O", "B-NAME", "O", "B-LOCATION", "I-LOCATION", "O", "O", "O", "I-LOCATION", "I-LOCATION", "O", "O"]
    ents = build_entities_from_bio(pre, labels)

    assert [(e.text, e.entity_type, e.token_start, e.token_end) for e in ents] == [
        ("An", "NAME", 0, 1),
        ("Bình", "NAME", 2, 3),
        ("Hà Nội", "LOCATION", 4, 6),
    ]

    with pytest.raises(ValueError):
        NERResult(
            model_key="bilstm_crf_full",
            model_name="test",
            original_text=text,
            input_mode="natural",
            tokenization_level="word",
            tokenizer_name="test",
            tokens=pre.token_texts,
            token_spans=pre.tokens,
            bio_labels=labels[:-1],
            entities=ents,
            preprocess_ms=1.0,
            load_ms=0.0,
            inference_ms=1.0,
            total_ms=2.0,
            device="cpu",
            backend="cpu",
        )


def test_comparison_alignment_categories_and_manual_gold():
    text = "Nguyễn Văn An đến Hà Nội ."
    pre = preprocess_text(text, input_mode="presegmented", tokenization_level="word")
    spans = pre.tokens

    r1 = NERResult(
        model_key="bilstm_crf_full",
        model_name="Full",
        original_text=text,
        input_mode="natural",
        tokenization_level="word",
        tokenizer_name="pyvi",
        tokens=pre.token_texts,
        token_spans=spans,
        bio_labels=["B-NAME", "I-NAME", "I-NAME", "O", "B-LOCATION", "I-LOCATION", "O"],
        entities=build_entities_from_bio(pre, ["B-NAME", "I-NAME", "I-NAME", "O", "B-LOCATION", "I-LOCATION", "O"]),
        preprocess_ms=1.0,
        load_ms=0.0,
        inference_ms=2.0,
        total_ms=3.0,
        device="cpu",
        backend="cpu",
    )
    r2 = NERResult(
        model_key="phobert_base_v1",
        model_name="PhoBERT",
        original_text=text,
        input_mode="natural",
        tokenization_level="word",
        tokenizer_name="pyvi",
        tokens=pre.token_texts,
        token_spans=spans,
        bio_labels=["B-NAME", "I-NAME", "I-NAME", "O", "B-ORGANIZATION", "I-ORGANIZATION", "O"],
        entities=build_entities_from_bio(pre, ["B-NAME", "I-NAME", "I-NAME", "O", "B-ORGANIZATION", "I-ORGANIZATION", "O"]),
        preprocess_ms=1.0,
        load_ms=0.0,
        inference_ms=4.0,
        total_ms=5.0,
        device="cpu",
        backend="cpu",
    )
    rows = build_entity_comparison_rows(
        {"bilstm_crf_full": r1, "phobert_base_v1": r2},
        ["bilstm_crf_full", "phobert_base_v1"],
    )
    assert [row["Trạng thái"] for row in rows] == ["Đồng thuận", "Khác loại thực thể"]

    gold = parse_manual_gold_annotations(text, "Nguyễn Văn An | NAME\nHà Nội | LOCATION")
    gold_eval = evaluate_against_manual_gold({"bilstm_crf_full": r1, "phobert_base_v1": r2}, ["bilstm_crf_full", "phobert_base_v1"], gold)
    assert gold_eval[0]["F1 (%)"] == 100.0
    assert gold_eval[1]["F1 (%)"] == 50.0


def test_run_all_models_executes_six_models_once_and_validates_empty(monkeypatch):
    mgr = ModelManager()
    calls: list[tuple[str, str, bool]] = []
    progress_events: list[tuple[int, int, str, str]] = []

    def fake_run_inference(
        model_key: str,
        raw_text: str,
        *,
        input_mode: str = "natural",
        device_preference: str = "auto",
        unload_after_ollama: bool = False,
        ollama_http_post_fn=None,
    ) -> NERResult:
        calls.append((model_key, input_mode, unload_after_ollama))
        return _make_stub_result(model_key, raw_text, inference_ms=1500.0 if model_key == "qwen25_7b_ollama" else 24.5)

    monkeypatch.setattr(mgr, "run_inference", fake_run_inference)

    # Empty / whitespace input must fail fast with 0 model calls.
    for empty_val in ("", "   \n\t  "):
        with pytest.raises(InferenceError) as exc_info:
            run_all_models(mgr, empty_val)
        assert exc_info.value.code == "invalid_input"
    assert calls == []

    # Valid natural text runs all 6 models exactly once each.
    batch = run_all_models(
        mgr,
        "Bệnh nhân ở Hà Nội.",
        device_preference="cpu",
        status_callback=lambda idx, total, k, st_val, _map: progress_events.append((idx, total, k, st_val)),
    )
    assert isinstance(batch, BatchInferenceRun)
    assert batch.status == "completed"
    assert len(calls) == 6
    assert [c[0] for c in calls] == [spec.key for spec in MODEL_SPECS]
    assert all(c[1] == "natural" for c in calls)
    # Qwen 7B unloads Ollama VRAM after batch step so Qwen 1.5B fits on 8 GB GPUs.
    assert dict((c[0], c[2]) for c in calls)["qwen25_7b_ollama"] is True
    assert batch.default_view_model_key() == "phobert_base_v1"
    assert batch.default_compare_keys() == ["bilstm_crf_no_char", "bilstm_crf_full", "phobert_base_v1"]
    assert batch.failed_or_unavailable_keys() == []
    assert len(progress_events) == 12
    assert progress_events[0][3] == STATUS_RUNNING
    assert progress_events[-1][3] == STATUS_DONE
    assert format_latency(24.5) == "24.5 ms"
    assert format_latency(1500.0) == "1.50 s"


def test_run_all_models_isolates_ollama_failure_and_supports_single_retry(monkeypatch):
    mgr = ModelManager()
    calls: list[str] = []
    fail_ollama = {"flag": True}

    def fake_run_inference(model_key: str, raw_text: str, **kwargs) -> NERResult:
        calls.append(model_key)
        if model_key == "qwen25_7b_ollama" and fail_ollama["flag"]:
            raise InferenceError("ollama_unavailable", "Không kết nối được máy chủ Ollama cục bộ.")
        return _make_stub_result(model_key, raw_text)

    monkeypatch.setattr(mgr, "run_inference", fake_run_inference)

    batch = run_all_models(mgr, "Bệnh nhân điều trị tại Hà Nội.", device_preference="cpu")
    assert len(calls) == 6
    assert batch.status == "partial"
    assert batch.entries["qwen25_7b_ollama"].status == STATUS_UNAVAILABLE
    assert batch.entries["qwen25_7b_ollama"].result is None
    assert batch.failed_or_unavailable_keys() == ["qwen25_7b_ollama"]
    for ok_key in (
        "bilstm_crf_full",
        "bilstm_crf_no_char",
        "bilstm_crf_syllable",
        "phobert_base_v1",
        "qwen25_1p5b_fp16",
    ):
        assert batch.entries[ok_key].status == STATUS_DONE
        assert batch.entries[ok_key].result is not None

    # Retry ONLY qwen25_7b_ollama once Ollama recovers; must not re-run the other 5 models.
    fail_ollama["flag"] = False
    retried = retry_single_model(mgr, batch, "qwen25_7b_ollama")
    assert len(calls) == 7
    assert calls[-1] == "qwen25_7b_ollama"
    assert retried.run_id == batch.run_id
    assert retried.status == "completed"
    assert retried.entries["qwen25_7b_ollama"].status == STATUS_DONE
    assert retried.entries["phobert_base_v1"].result is batch.entries["phobert_base_v1"].result


def test_ollama_readiness_probe_ipv4_preference_and_no_sticky_cache(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert resolve_ollama_url("http://localhost:11434") == "http://localhost:11434"
    assert _ollama_candidate_urls("http://localhost:11434") == [
        "http://127.0.0.1:11434",
        "http://localhost:11434",
    ]

    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    assert resolve_ollama_url("http://localhost:11434") == "http://127.0.0.1:11434"
    monkeypatch.setenv("OLLAMA_HOST", "http://example.com:11434")
    with pytest.raises(ValueError):
        resolve_ollama_url("http://localhost:11434")
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    class _FakeResp:
        def __init__(self, body: dict):
            self.status = 200
            self._buf = io.BytesIO(json.dumps(body).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    phase = {"step": 0}
    probed_urls: list[str] = []

    def fake_urlopen(url: str, timeout: float = 2.0):
        probed_urls.append(url)
        if phase["step"] == 0:
            raise urllib.error.URLError("connection refused")
        if phase["step"] == 1:
            return _FakeResp({"models": [{"name": "qwen2.5:1.5b", "model": "qwen2.5:1.5b"}]})
        return _FakeResp({"models": [{"name": "qwen2.5:7b", "model": "qwen2.5:7b"}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    # Step 0: Ollama server down -> unreachable.
    avail0 = check_model_availability("qwen25_7b_ollama", ollama_timeout_s=0.2)
    assert avail0.ready is False
    assert avail0.state == "server_unreachable"
    assert probed_urls[0] == "http://127.0.0.1:11434/api/tags"

    # Step 1: Server running but model missing -> model_missing (immediately updated).
    phase["step"] = 1
    avail1 = check_model_availability("qwen25_7b_ollama", ollama_timeout_s=0.2)
    assert avail1.ready is False
    assert avail1.state == "model_missing"

    # Step 2: Server running and qwen2.5:7b present -> ready immediately, zero sticky False cache.
    phase["step"] = 2
    avail2 = check_model_availability("qwen25_7b_ollama", ollama_timeout_s=0.2)
    assert avail2.ready is True
    assert avail2.state == "ready"
    assert avail2.status_label == "Sẵn sàng"


def test_repeated_entities_at_distinct_offsets_never_merged_and_dash_for_absent():
    text = "Hà Nội ghi nhận thêm một ca tại Hà Nội sau khi đến Hà Nội ngày 05/04/2021."
    pre = preprocess_text(text, input_mode="natural", tokenization_level="word")

    # Mark all 3 Hà_Nội occurrences for PhoBERT, only first 2 for BiLSTM Full.
    hn_indices = [i for i, tok in enumerate(pre.token_texts) if tok == "Hà_Nội"]
    assert len(hn_indices) == 3

    labels_ph = ["O"] * len(pre.tokens)
    for idx in hn_indices:
        labels_ph[idx] = "B-LOCATION"
    labels_bi = ["O"] * len(pre.tokens)
    for idx in hn_indices[:2]:
        labels_bi[idx] = "B-LOCATION"

    r_ph = _make_stub_result("phobert_base_v1", text, labels_ph)
    r_bi = _make_stub_result("bilstm_crf_full", text, labels_bi)

    assert len(r_ph.entities) == 3
    spans = [(e.char_start, e.char_end) for e in r_ph.entities]
    assert len(set(spans)) == 3
    for s, e in spans:
        assert text[s:e] == "Hà Nội"

    highlighted = render_highlighted_text(text, r_ph.entities, offset_mapping_ok=True)
    assert highlighted.count('<mark class="ner-ent"') == 3

    rows = build_entity_comparison_rows(
        {"bilstm_crf_full": r_bi, "phobert_base_v1": r_ph},
        ["bilstm_crf_full", "phobert_base_v1"],
    )
    assert len(rows) == 3
    assert rows[0]["Trạng thái"] == "Đồng thuận"
    assert rows[1]["Trạng thái"] == "Đồng thuận"
    assert rows[2]["Trạng thái"] == "Chỉ một số mô hình"
    assert rows[2]["BiLSTM-CRF Full"] == "—"
    assert rows[2]["PhoBERT-base v1"] == "LOCATION"


def test_zero_entity_sentence_handled_cleanly():
    text = "Hôm nay thời tiết mát mẻ và mọi người đều đi làm đúng giờ."
    r1 = _make_stub_result("bilstm_crf_full", text)
    r2 = _make_stub_result("phobert_base_v1", text)
    assert r1.entities == []
    assert build_entity_comparison_rows({"bilstm_crf_full": r1, "phobert_base_v1": r2}, ["bilstm_crf_full", "phobert_base_v1"]) == []
    html_out = render_highlighted_text(text, r1.entities, offset_mapping_ok=True)
    assert "<mark" not in html_out
    assert text in html_out


def test_ollama_parse_failure_distinct_from_empty_entities_and_keep_alive_zero():
    seen_payloads: list[dict] = []

    def fake_ollama_invalid(url, payload, timeout):
        seen_payloads.append(payload)
        return {"message": {"content": "{invalid json"}, "prompt_eval_count": 10, "eval_count": 3}

    mgr = ModelManager()
    with pytest.raises(InferenceError) as exc_info:
        mgr.run_inference(
            "qwen25_7b_ollama",
            "Nguyễn_Văn_An ở Hà_Nội .",
            input_mode="presegmented",
            unload_after_ollama=True,
            ollama_http_post_fn=fake_ollama_invalid,
        )
    assert exc_info.value.code == "llm_parse_failure"
    assert seen_payloads[0]["keep_alive"] == "0s"

    def fake_ollama_empty(url, payload, timeout):
        seen_payloads.append(payload)
        return {"message": {"content": json.dumps({"entities": []})}, "prompt_eval_count": 10, "eval_count": 4}

    res_empty = mgr.run_inference(
        "qwen25_7b_ollama",
        "Hôm_nay trời mát .",
        input_mode="presegmented",
        unload_after_ollama=False,
        ollama_http_post_fn=fake_ollama_empty,
    )
    assert res_empty.entities == []
    assert seen_payloads[-1]["keep_alive"] != "0s"


def test_actual_local_bilstm_and_phobert_inference_and_comparison():
    mgr = ModelManager()
    text = "Bệnh nhân BN999 (nữ, 32 tuổi, giáo viên) bay chuyến VN123 ngày 15/03/2020 tại Bệnh viện Bạch Mai ở Hà Nội."
    outcome = compare_models(
        mgr,
        ["bilstm_crf_full", "bilstm_crf_no_char", "bilstm_crf_syllable", "phobert_base_v1"],
        text,
        input_mode="natural",
        device_preference="cpu",
    )
    assert not outcome.errors
    assert len(outcome.results) == 4
    assert outcome.results["bilstm_crf_syllable"].tokenization_level == "syllable"
    assert outcome.results["bilstm_crf_full"].tokenization_level == "word"
    assert len(outcome.results["phobert_base_v1"].entities) >= 3
    assert outcome.comparison_rows


def test_real_ollama_qwen25_7b_inference():
    avail = check_model_availability("qwen25_7b_ollama", ollama_timeout_s=1.0)
    if not avail.ready:
        pytest.skip(f"Local Ollama qwen2.5:7b unavailable: {avail.reason}")

    mgr = ModelManager()
    res = mgr.run_inference(
        "qwen25_7b_ollama",
        "Nguyễn Văn An 25 tuổi điều trị tại Bệnh viện Bạch Mai ở Hà Nội ngày 15/03/2020.",
        input_mode="natural",
        unload_after_ollama=True,
    )
    assert res.model_key == "qwen25_7b_ollama"
    assert len(res.tokens) == len(res.bio_labels)
    assert res.inference_ms > 0
    assert len(res.entities) >= 1


def test_research_loaders_and_actual_recompute():
    official = load_official_test_benchmark()
    assert not official["missing"]
    assert len(official["models"]) == 3

    oov = load_char_cnn_and_oov()
    assert not oov["missing"]

    wvs = load_word_vs_syllable()
    assert not wvs["missing"]

    llm = load_llm_benchmarks()
    assert not llm["missing"]

    tr = load_training_histories()
    assert not tr["missing"]
    assert len(tr["summaries"]) == 4

    recomp_full = recompute_metrics_from_saved_predictions("bilstm_full_test")
    assert recomp_full["ok"] is True
    assert recomp_full["delta_f1"] == 0.0
    assert recomp_full["seqeval_verification"]["verified"] is True

    recomp_ph = recompute_metrics_from_saved_predictions("phobert_test")
    assert recomp_ph["ok"] is True
    assert recomp_ph["delta_f1"] < 1e-12
    assert recomp_ph["computed"]["micro"]["correct"] == recomp_ph["historical_micro"]["correct"]
    assert recomp_ph["computed"]["micro"]["predicted"] == recomp_ph["historical_micro"]["predicted"]
    assert recomp_ph["computed"]["micro"]["gold"] == recomp_ph["historical_micro"]["gold"]

    integrity = verify_checkpoints_integrity()
    assert all(row["Tồn tại"] == "Có" for row in integrity)
    by_name = {row["Thành phần"]: row for row in integrity}
    for tracked in (
        "BiLSTM-CRF Full",
        "BiLSTM-CRF No Char",
        "PhoBERT-base v1 (best.pt)",
        "PhoBERT Code Snapshot ID",
        "PhoBERT Tokenizer Bundle",
    ):
        assert by_name[tracked]["Trạng thái"].startswith("Khớp")
