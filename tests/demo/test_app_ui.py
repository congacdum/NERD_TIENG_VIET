"""Streamlit AppTest UI tests verifying Minimal UI and Run Once – Compare Many across all 3 pages."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from ner.demo.constants import MODEL_SPECS, MODEL_SPEC_BY_KEY
from ner.demo.inference import (
    InferenceError,
    ModelManager,
    NERResult,
    STATUS_DONE,
    STATUS_UNAVAILABLE,
    build_entities_from_bio,
)
from ner.demo.preprocessing import preprocess_text


def _build_spy_result(model_key: str, raw_text: str) -> NERResult:
    spec = MODEL_SPEC_BY_KEY[model_key]
    pre = preprocess_text(raw_text, input_mode="natural", tokenization_level=spec.tokenization_level)
    bio = ["O"] * len(pre.tokens)

    # Assign realistic distinct predictions per model when known entities appear in text.
    if "Hà Nội" in raw_text:
        for i, tok in enumerate(pre.token_texts):
            if tok == "Hà_Nội":
                # Make BiLSTM No Char skip the last occurrence to test '—' in comparison table.
                if model_key == "bilstm_crf_no_char" and i == len(pre.token_texts) - 2:
                    continue
                bio[i] = "B-LOCATION"
            elif tok == "Hà" and i + 1 < len(pre.token_texts) and pre.token_texts[i + 1] == "Nội":
                bio[i] = "B-LOCATION"
                bio[i + 1] = "I-LOCATION"
    if "25" in raw_text and model_key in {"phobert_base_v1", "qwen25_7b_ollama", "bilstm_crf_full"}:
        for i, tok in enumerate(pre.token_texts):
            if tok == "25":
                bio[i] = "B-AGE"
    if "15/03/2020" in raw_text:
        for i, tok in enumerate(pre.token_texts):
            if tok == "15/03/2020":
                bio[i] = "B-DATE"

    entities = build_entities_from_bio(pre, bio)
    lat_map = {
        "bilstm_crf_full": 18.2,
        "bilstm_crf_no_char": 14.0,
        "bilstm_crf_syllable": 21.4,
        "phobert_base_v1": 86.5,
        "qwen25_7b_ollama": 3250.0,
        "qwen25_1p5b_fp16": 2140.0,
    }
    lat = lat_map.get(model_key, 20.0)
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
        preprocess_ms=1.5,
        load_ms=0.0,
        inference_ms=lat,
        total_ms=lat + 1.5,
        device="cpu",
        backend=f"spy ({spec.short_name})",
        offset_mapping_ok=pre.offset_mapping_ok,
    )


def _multipage_driver():
    """Run all three real app pages in a single AppTest session, simulating Streamlit's widget cleanup on page switches."""
    import streamlit as st
    import app as demo_app
    from ner.demo.rendering import get_custom_css

    demo_app._init_session_state()
    st.markdown(get_custom_css(), unsafe_allow_html=True)

    active_page = st.session_state.get("_test_page", "single")
    prev_page = st.session_state.get("_test_prev_page")
    if prev_page is not None and prev_page != active_page:
        # Simulate Streamlit st.navigation cleaning up widget keys from inactive pages.
        if prev_page == "single":
            for k in ("p1_text_input", "p1_view_model"):
                st.session_state.pop(k, None)
        elif prev_page == "compare":
            st.session_state.pop("p2_compare_models", None)
    st.session_state["_test_prev_page"] = active_page

    if active_page == "single":
        demo_app.page_single_ner()
    elif active_page == "compare":
        demo_app.page_compare()
    else:
        demo_app.page_research()


def test_01_initial_minimal_state_no_samples_no_input_mode_no_prerun_dropdown(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        ModelManager,
        "run_inference",
        lambda self, key, text, **kw: calls.append(key) or _build_spy_result(key, text),
    )

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception
    assert calls == []

    # Input text area starts completely empty with empty placeholder.
    assert len(at.text_area) == 1
    assert at.text_area[0].value == ""
    assert (at.text_area[0].placeholder or "") == ""

    # Zero sample buttons, zero input-mode selector, zero pre-run model dropdown.
    button_labels = [b.label for b in at.button]
    assert "Nhận dạng thực thể" in button_labels
    assert "Đặt lại" in button_labels
    for forbidden_btn in (
        "Bệnh nhân & bệnh viện",
        "Mã BN, nghề nghiệp & triệu chứng",
        "Thực thể lặp lại nhiều vị trí",
        "Tổ chức & địa điểm",
        "Câu không có thực thể",
    ):
        assert forbidden_btn not in button_labels

    assert len(at.selectbox) == 0
    assert len(at.multiselect) == 0
    assert len(at.metric) == 0
    assert not any("Chế độ đầu vào" in str(el.value) for el in at.markdown)
    assert not any("Văn bản đã tách từ" in str(el.value) for el in at.markdown)
    assert not any("pyvi" in str(cap.value).lower() for cap in at.caption)


def test_02_empty_and_whitespace_input_triggers_zero_inference(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        ModelManager,
        "run_inference",
        lambda self, key, text, **kw: calls.append(key) or _build_spy_result(key, text),
    )

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()

    # Submit empty input
    next(b for b in at.button if b.label == "Nhận dạng thực thể").click().run()
    assert not at.exception
    assert any("Vui lòng nhập văn bản tiếng Việt" in e.value for e in at.error)
    assert calls == []
    assert at.session_state["ner_run"] is None

    # Submit whitespace-only input
    at.text_area[0].set_value("   \n\t  ").run()
    next(b for b in at.button if b.label == "Nhận dạng thực thể").click().run()
    assert not at.exception
    assert any("Vui lòng nhập văn bản tiếng Việt" in e.value for e in at.error)
    assert calls == []
    assert at.session_state["ner_run"] is None


def test_03_to_08_and_12_13_14_full_run_once_compare_many_lifecycle_and_spy(monkeypatch):
    calls: list[tuple[str, str]] = []

    def spy_run_inference(self, model_key: str, raw_text: str, **kwargs) -> NERResult:
        calls.append((model_key, raw_text))
        return _build_spy_result(model_key, raw_text)

    monkeypatch.setattr(ModelManager, "run_inference", spy_run_inference)

    at = AppTest.from_function(_multipage_driver, default_timeout=60)

    # Page 2 before any run: empty state with no text_area / no run button.
    at.session_state["_test_page"] = "compare"
    at.run()
    assert not at.exception
    assert any("Chưa có kết quả nhận dạng" in info.value for info in at.info)
    assert len(at.text_area) == 0
    assert len(calls) == 0

    # Switch to Page 1 and run once on Sentence A (repeated entity + age + date).
    sent_a = "Bệnh nhân 25 tuổi ở Hà Nội đi công tác ngày 15/03/2020 rồi quay về Hà Nội."
    at.session_state["_test_page"] = "single"
    at.run()
    assert not at.exception
    assert at.text_area[0].value == ""

    at.text_area[0].set_value(sent_a).run()
    assert len(calls) == 0  # Typing never runs inference.

    next(b for b in at.button if b.label == "Nhận dạng thực thể").click().run()
    assert not at.exception
    assert len(calls) == 6
    assert [c[0] for c in calls] == [spec.key for spec in MODEL_SPECS]

    run_a = at.session_state["ner_run"]
    assert run_a is not None
    assert run_a.input_text == sent_a
    assert run_a.status == "completed"

    # Exactly 3 metric cards (Số token, Số thực thể, Thời gian suy luận — no 4th model card).
    assert [m.label for m in at.metric] == ["Số token", "Số thực thể", "Thời gian suy luận"]
    assert len(at.selectbox) == 1
    assert at.selectbox[0].value == "phobert_base_v1"
    # No repeated "(Sẵn sàng)" labels in dropdown options.
    assert not any("Sẵn sàng" in str(opt) for opt in at.selectbox[0].options)

    # All 4 steps rendered cleanly (chips, BIO cards, highlighted text, entities table).
    assert any("ner-token-chip" in mk.value for mk in at.markdown)
    assert any("ner-bio-card" in mk.value for mk in at.markdown)
    assert any("ner-highlight-box" in mk.value for mk in at.markdown)
    assert len(at.dataframe) >= 1

    # Test 4 & 14: Switching dropdown across 4 models triggers ZERO new inference calls.
    for target_key in ("bilstm_crf_full", "bilstm_crf_syllable", "qwen25_7b_ollama", "phobert_base_v1"):
        at.selectbox[0].set_value(target_key).run()
        assert not at.exception
        assert len(calls) == 6
        if target_key == "qwen25_7b_ollama":
            assert at.metric[2].value == "3.25 s"

    # Keep bilstm_crf_full selected on Page 1 to verify persistence across page switches.
    at.selectbox[0].set_value("bilstm_crf_full").run()
    assert len(calls) == 6

    # Test 5 & 14: Switch to Page 2 -> reads session state, ZERO new inference calls!
    at.session_state["_test_page"] = "compare"
    at.run()
    assert not at.exception
    assert len(calls) == 6
    assert len(at.text_area) == 0  # Read-only input, no second text box
    assert not any(b.label == "So sánh các mô hình" for b in at.button)
    assert any("ner-input-display" in mk.value and sent_a in mk.value for mk in at.markdown)
    # Default 3 models selected
    assert at.multiselect[0].value == ["bilstm_crf_no_char", "bilstm_crf_full", "phobert_base_v1"]
    assert len(at.dataframe) == 2  # Summary table + entity comparison table
    # Zero Accuracy / Precision / Recall / F1 columns on Page 2 user text
    for df_el in at.dataframe:
        cols = set(df_el.value.columns)
        assert not (cols & {"Accuracy", "Precision (%)", "Recall (%)", "F1 (%)"})

    # Change multiselect to 2 models, then all 6 models -> ZERO new inference calls!
    at.multiselect[0].set_value(["bilstm_crf_full", "phobert_base_v1"]).run()
    assert not at.exception
    assert len(calls) == 6

    all_keys = [spec.key for spec in MODEL_SPECS]
    at.multiselect[0].set_value(all_keys).run()
    assert not at.exception
    assert len(calls) == 6
    assert len(at.dataframe[0].value) == 6  # All 6 models in summary table

    # Test 6 & 14: Page 2 -> Page 3 -> Page 2 -> Page 1 -> Rerun preserves state, ZERO inference!
    at.session_state["_test_page"] = "research"
    at.run()
    assert not at.exception
    assert len(calls) == 6

    at.session_state["_test_page"] = "compare"
    at.run()
    assert not at.exception
    assert at.multiselect[0].value == all_keys
    assert len(calls) == 6

    at.session_state["_test_page"] = "single"
    at.run()
    assert not at.exception
    assert at.text_area[0].value == sent_a
    assert at.selectbox[0].value == "bilstm_crf_full"
    assert len(calls) == 6

    # Plain rerun triggers zero inference
    at.run()
    assert not at.exception
    assert len(calls) == 6

    # Test 7: Editing text to sentence B without clicking Run does NOT infer or show A's results as B's.
    sent_b = "Hôm nay trời mát mẻ và mọi người đều đi làm đúng giờ."
    at.text_area[0].set_value(sent_b).run()
    assert not at.exception
    assert len(calls) == 6
    assert any("Văn bản đã thay đổi" in info.value for info in at.info)
    assert len(at.metric) == 0  # Stale result metrics hidden

    # Clicking Run on sentence B executes all 6 models once (total 12) and creates a new run_id (Test 7 + Test 13).
    next(b for b in at.button if b.label == "Nhận dạng thực thể").click().run()
    assert not at.exception
    assert len(calls) == 12
    run_b = at.session_state["ner_run"]
    assert run_b.run_id != run_a.run_id
    assert run_b.input_text == sent_b
    assert at.metric[1].value == "0"
    assert any("Không phát hiện thực thể nào" in info.value for info in at.info)

    # Page 2 on zero-entity sentence B renders cleanly with 0 extra calls.
    at.session_state["_test_page"] = "compare"
    at.run()
    assert not at.exception
    assert len(calls) == 12
    assert any("Không phát hiện thực thể nào" in info.value for info in at.info)

    # Test 8: Clicking "Đặt lại" clears text, run, and compare state with 0 inference calls.
    at.session_state["_test_page"] = "single"
    at.run()
    next(b for b in at.button if b.label == "Đặt lại").click().run()
    assert not at.exception
    assert len(calls) == 12
    assert at.text_area[0].value == ""
    assert at.session_state["ner_run"] is None
    assert len(at.metric) == 0
    assert len(at.selectbox) == 0

    at.session_state["_test_page"] = "compare"
    at.run()
    assert not at.exception
    assert any("Chưa có kết quả nhận dạng" in info.value for info in at.info)
    assert len(calls) == 12


def test_09_partial_failure_ollama_unavailable_and_single_retry_in_ui(monkeypatch):
    calls: list[str] = []
    ollama_down = {"flag": True}

    def spy_run_inference(self, model_key: str, raw_text: str, **kwargs) -> NERResult:
        calls.append(model_key)
        if model_key == "qwen25_7b_ollama" and ollama_down["flag"]:
            raise InferenceError("ollama_unavailable", "Không kết nối được máy chủ Ollama cục bộ.")
        return _build_spy_result(model_key, raw_text)

    monkeypatch.setattr(ModelManager, "run_inference", spy_run_inference)

    at = AppTest.from_function(_multipage_driver, default_timeout=60)
    at.session_state["_test_page"] = "single"
    at.run()

    at.text_area[0].set_value("Bệnh nhân 25 tuổi ở Hà Nội.").run()
    next(b for b in at.button if b.label == "Nhận dạng thực thể").click().run()
    assert not at.exception
    assert len(calls) == 6

    run = at.session_state["ner_run"]
    assert run.status == "partial"
    assert run.entries["qwen25_7b_ollama"].status == STATUS_UNAVAILABLE
    assert any("1/6 mô hình chưa hoàn thành" in w.value for w in at.warning)
    # Default view still selects PhoBERT cleanly.
    assert at.selectbox[0].value == "phobert_base_v1"
    assert len(at.metric) == 3

    # Selecting Qwen2.5-7B displays error & retry button without crashing.
    at.selectbox[0].set_value("qwen25_7b_ollama").run()
    assert not at.exception
    assert len(calls) == 6
    assert any("Ollama" in e.value for e in at.error)

    # Recover Ollama and retry ONLY Qwen2.5-7B -> total calls = 7.
    ollama_down["flag"] = False
    next(b for b in at.button if b.label == "Thử lại mô hình này").click().run()
    assert not at.exception
    assert len(calls) == 7
    assert calls[-1] == "qwen25_7b_ollama"
    assert at.session_state["ner_run"].entries["qwen25_7b_ollama"].status == STATUS_DONE
    assert len(at.metric) == 3


def test_15_page3_research_empty_live_check_and_real_benchmarks():
    at = AppTest.from_function(_multipage_driver, default_timeout=60)
    at.session_state["_test_page"] = "research"
    at.run()
    assert not at.exception
    # Official benchmark tab reads real artifacts (overall + per-type dataframes)
    assert len(at.dataframe) >= 2
    # No sample text pre-populated anywhere
    for ti in at.text_input:
        assert ti.value == ""
