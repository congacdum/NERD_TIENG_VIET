"""Interactive Streamlit demo for Topic 7 — Vietnamese NER (PhoNER_COVID19)."""

from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import altair as alt
import pandas as pd
import streamlit as st

from ner.demo.constants import (
    ENTITY_ORDER,
    ENTITY_STYLES,
    MODEL_SPECS,
    MODEL_SPEC_BY_KEY,
)
from ner.demo.inference import (
    BatchInferenceRun,
    InferenceError,
    ModelAvailability,
    ModelManager,
    ModelRunEntry,
    NERResult,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_UNAVAILABLE,
    build_entity_comparison_rows,
    check_all_models_availability,
    format_latency,
    retry_single_model,
    run_all_models,
)
from ner.demo.rendering import (
    get_custom_css,
    render_bio_cards,
    render_entity_legend,
    render_highlighted_text,
    render_readonly_input,
    render_token_chips,
)
from ner.demo.research import (
    get_recompute_target_status,
    load_char_cnn_and_oov,
    load_llm_benchmarks,
    load_local_test_sentence_for_verification,
    load_official_test_benchmark,
    load_training_histories,
    load_word_vs_syllable,
    recompute_metrics_from_saved_predictions,
    verify_checkpoints_integrity,
)


st.set_page_config(
    page_title="Vietnamese NER — Nhận dạng thực thể tiếng Việt",
    page_icon=":material/neurology:",
    layout="wide",
)


@st.cache_resource
def get_model_manager() -> ModelManager:
    """Singleton lazy model loader preserved cleanly across Streamlit reruns."""
    return ModelManager()


@st.cache_data(ttl=120)
def get_cached_research_data() -> dict[str, Any]:
    """Load real benchmark, OOV, word/syllable, LLM, and training artifacts."""
    return {
        "official": load_official_test_benchmark(),
        "oov": load_char_cnn_and_oov(),
        "wvs": load_word_vs_syllable(),
        "llm": load_llm_benchmarks(),
        "training": load_training_histories(),
    }


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "device_preference": "auto",
        "ner_run": None,
        "ner_is_running": False,
        "ner_input_error": None,
        "saved_input_text": "",
        "saved_view_model": None,
        "saved_compare_models": None,
        "p3_recompute_result": None,
        "p3_integrity_rows": None,
        "p3_live_check_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_demo_session() -> None:
    """Clear user input, batch results, and view/compare selections without unloading cached weights."""
    st.session_state["saved_input_text"] = ""
    st.session_state["p1_text_input"] = ""
    st.session_state["ner_run"] = None
    st.session_state["ner_input_error"] = None
    st.session_state["saved_view_model"] = None
    st.session_state["saved_compare_models"] = None
    st.session_state.pop("p1_view_model", None)
    st.session_state.pop("p2_compare_models", None)


def _format_run_model_option(run: BatchInferenceRun, key: str) -> str:
    entry = run.entries[key]
    if entry.status == STATUS_DONE:
        return entry.model_name
    return f"{entry.model_name} ({entry.status})"


def _render_sidebar(manager: ModelManager, availabilities: list[ModelAvailability]) -> None:
    with st.sidebar:
        st.subheader("Thiết bị")
        device_label_map = {
            "auto": "Tự động (CUDA nếu có)",
            "cpu": "Chỉ dùng CPU",
        }
        st.radio(
            "Thiết bị suy luận",
            options=["auto", "cpu"],
            format_func=lambda k: device_label_map[k],
            key="device_preference",
            label_visibility="collapsed",
        )

        ollama_ready = any(a.spec.key == "qwen25_7b_ollama" and a.ready for a in availabilities)
        gpu_info = manager.get_gpu_memory_info(query_ollama_ps=ollama_ready)
        if gpu_info["cuda_available"]:
            free_mb = gpu_info["free_mb"]
            total_mb = gpu_info["total_mb"]
            alloc_mb = gpu_info["torch_allocated_mb"]
            st.caption(
                f"{gpu_info['device_name']} | Trống {free_mb:.0f}/{total_mb:.0f} MB "
                f"(PyTorch: {alloc_mb:.0f} MB)"
            )
            if gpu_info["ollama_active_vram_mb"] is not None:
                st.caption(f"Ollama VRAM: {gpu_info['ollama_active_vram_mb']:.0f} MB")
        else:
            st.caption("Thiết bị: CPU")

        if st.button("Giải phóng bộ nhớ GPU", icon=":material/memory:", width="stretch"):
            manager.release_gpu()
            st.toast("Đã giải phóng bộ nhớ GPU của ứng dụng.", icon=":material/check:")

        with st.expander("Trạng thái mô hình", expanded=False):
            for item in availabilities:
                badge = (
                    ":green-badge[Sẵn sàng]"
                    if item.ready
                    else f":orange-badge[{item.status_label}]"
                )
                st.markdown(f"**{item.spec.display_name}** {badge}")
                if not item.ready:
                    st.caption(item.reason)
            if st.button("Làm mới", icon=":material/refresh:", width="stretch"):
                st.rerun()


def _render_entities_table(res: NERResult) -> None:
    if not res.entities:
        st.info("Không phát hiện thực thể nào.", icon=":material/info:")
        return

    rows = [
        {
            "STT": idx,
            "Thực thể": ent.text,
            "Nhãn": ent.entity_type,
            "Loại thực thể": ENTITY_STYLES.get(ent.entity_type, {}).get("vi_name", ent.entity_type),
            "Vị trí token": f"[{ent.token_start}, {ent.token_end})",
        }
        for idx, ent in enumerate(res.entities, 1)
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    if res.offset_mapping_ok:
        with st.expander("Chi tiết vị trí ký tự", expanded=False):
            detail_rows = [
                {
                    "STT": idx,
                    "Thực thể": ent.text,
                    "Token": ent.raw_token_text,
                    "Nhãn": ent.entity_type,
                    "Ký tự": f"[{ent.char_start}, {ent.char_end})",
                }
                for idx, ent in enumerate(res.entities, 1)
            ]
            st.dataframe(pd.DataFrame(detail_rows), hide_index=True, width="stretch")


def _render_single_result_steps(res: NERResult) -> None:
    # 3 metric cards: Số token, Số thực thể, Thời gian suy luận
    c1, c2, c3 = st.columns(3)
    c1.metric("Số token", f"{len(res.tokens)}", border=True)
    c2.metric("Số thực thể", f"{len(res.entities)}", border=True)
    c3.metric("Thời gian suy luận", format_latency(res.inference_ms), border=True)

    # Bước 1 — Tách từ / tách âm tiết
    st.subheader("Bước 1 — Tách từ / tách âm tiết")
    st.markdown(render_token_chips(res.tokens), unsafe_allow_html=True)

    with st.expander("Chi tiết kỹ thuật", expanded=False):
        st.write(
            {
                "Mức tách": res.tokenization_level,
                "Bộ tách": res.tokenizer_name,
                "Backend / Thiết bị": res.backend,
                "Nạp mô hình (ms)": res.load_ms,
                "Tiền xử lý (ms)": res.preprocess_ms,
                "Suy luận (ms)": res.inference_ms,
                "Tổng thời gian (ms)": res.total_ms,
            }
        )
        if "subword_alignment" in res.details:
            sub_info = res.details["subword_alignment"]
            st.caption(
                f"Số cửa sổ: {sub_info['num_windows']} "
                f"(max_length={sub_info['max_length']}, doc_stride={sub_info['doc_stride']})"
            )
            st.dataframe(pd.DataFrame(sub_info["rows"]), hide_index=True, width="stretch")
        elif "char_inspection" in res.details:
            st.dataframe(pd.DataFrame(res.details["char_inspection"]), hide_index=True, width="stretch")
        if "llm_audit" in res.details:
            st.json(res.details["llm_audit"])

    # Bước 2 — Gán nhãn BIO
    st.subheader("Bước 2 — Gán nhãn BIO")
    invalid_indices = [item["token_index"] for item in res.invalid_bio_violations]
    if invalid_indices:
        st.warning(
            f"Phát hiện {len(invalid_indices)} vị trí vi phạm chuyển tiếp IOB2.",
            icon=":material/warning:",
        )
    st.markdown(
        render_bio_cards(res.tokens, res.bio_labels, invalid_token_indices=invalid_indices),
        unsafe_allow_html=True,
    )

    # Bước 3 — Trực quan hóa thực thể
    st.subheader("Bước 3 — Trực quan hóa thực thể")
    st.markdown(render_entity_legend(), unsafe_allow_html=True)
    if not res.offset_mapping_ok:
        st.warning(
            "Không thể ánh xạ chính xác toàn bộ token về vị trí ký tự gốc nên phần tô màu đã tạm tắt.",
            icon=":material/warning:",
        )
    st.markdown(
        render_highlighted_text(
            res.original_text,
            res.entities,
            offset_mapping_ok=res.offset_mapping_ok,
        ),
        unsafe_allow_html=True,
    )

    # Bước 4 — Danh sách thực thể
    st.subheader("Bước 4 — Danh sách thực thể")
    _render_entities_table(res)


def _retry_model_and_update(manager: ModelManager, run: BatchInferenceRun, model_key: str) -> None:
    updated_run = retry_single_model(manager, run, model_key)
    st.session_state["ner_run"] = updated_run


def page_single_ner() -> None:
    manager = get_model_manager()
    st.header("Nhận dạng thực thể")

    if "p1_text_input" not in st.session_state:
        st.session_state["p1_text_input"] = st.session_state["saved_input_text"]

    raw_text = st.text_area(
        "Văn bản tiếng Việt",
        key="p1_text_input",
        height=110,
        placeholder="",
    )
    st.session_state["saved_input_text"] = raw_text

    with st.container(horizontal=True):
        run_clicked = st.button(
            "Nhận dạng thực thể",
            type="primary",
            icon=":material/play_arrow:",
            disabled=bool(st.session_state["ner_is_running"]),
        )
        st.button(
            "Đặt lại",
            icon=":material/restart_alt:",
            on_click=_reset_demo_session,
            disabled=bool(st.session_state["ner_is_running"]),
        )

    if run_clicked:
        if not raw_text.strip():
            st.session_state["ner_input_error"] = "Vui lòng nhập văn bản tiếng Việt."
        else:
            st.session_state["ner_input_error"] = None
            st.session_state["ner_is_running"] = True
            progress_slot = st.empty()

            def _on_status(
                _idx: int,
                total: int,
                _model_key: str,
                _status: str,
                status_map: dict[str, str],
            ) -> None:
                done_count = sum(
                    1
                    for st_val in status_map.values()
                    if st_val in {STATUS_DONE, STATUS_UNAVAILABLE, STATUS_FAILED}
                )
                with progress_slot.container():
                    st.progress(
                        done_count / total if total else 0.0,
                        text=f"Đang nhận dạng thực thể — {done_count}/{total}",
                    )
                    status_rows = [
                        {
                            "Mô hình": MODEL_SPEC_BY_KEY[k].display_name,
                            "Trạng thái": st_val,
                        }
                        for k, st_val in status_map.items()
                    ]
                    st.dataframe(pd.DataFrame(status_rows), hide_index=True, width="stretch")

            try:
                batch_run = run_all_models(
                    manager,
                    raw_text,
                    device_preference=st.session_state["device_preference"],
                    status_callback=_on_status,
                )
                st.session_state["ner_run"] = batch_run
                default_view = batch_run.default_view_model_key()
                default_compare = batch_run.default_compare_keys()
                st.session_state["saved_view_model"] = default_view
                st.session_state["p1_view_model"] = default_view
                st.session_state["saved_compare_models"] = default_compare
                st.session_state.pop("p2_compare_models", None)
            except InferenceError as exc:
                st.session_state["ner_input_error"] = exc.message
            finally:
                progress_slot.empty()
                st.session_state["ner_is_running"] = False

    if not run_clicked and raw_text.strip():
        st.session_state["ner_input_error"] = None

    if st.session_state["ner_input_error"]:
        st.error(st.session_state["ner_input_error"], icon=":material/error:")
        if not raw_text.strip():
            return

    run: BatchInferenceRun | None = st.session_state["ner_run"]
    if run is None:
        return

    if raw_text != run.input_text:
        st.info(
            'Văn bản đã thay đổi. Nhấn "Nhận dạng thực thể" để chạy lại.',
            icon=":material/info:",
        )
        return

    failed_keys = run.failed_or_unavailable_keys()
    if failed_keys:
        st.warning(
            f"{len(failed_keys)}/{len(run.ordered_keys)} mô hình chưa hoàn thành.",
            icon=":material/warning:",
        )
        with st.expander("Chi tiết mô hình chưa hoàn thành", expanded=False):
            for fkey in failed_keys:
                f_entry = run.entries[fkey]
                c_msg, c_btn = st.columns([4, 1])
                with c_msg:
                    st.markdown(f"**{f_entry.model_name}** — {f_entry.status}")
                    if f_entry.error_message:
                        st.caption(f_entry.error_message)
                with c_btn:
                    if st.button("Thử lại", key=f"retry_failed_{fkey}", width="stretch"):
                        with st.spinner(f"Đang chạy lại {f_entry.model_name}..."):
                            _retry_model_and_update(manager, run, fkey)
                        st.rerun()

    st.subheader("Kết quả nhận dạng")

    saved_view = st.session_state.get("saved_view_model")
    if saved_view not in run.ordered_keys:
        saved_view = run.default_view_model_key()
        st.session_state["saved_view_model"] = saved_view
    if "p1_view_model" not in st.session_state or st.session_state["p1_view_model"] not in run.ordered_keys:
        st.session_state["p1_view_model"] = saved_view

    selected_key = st.selectbox(
        "Chọn mô hình",
        options=run.ordered_keys,
        key="p1_view_model",
        format_func=lambda k: _format_run_model_option(run, k),
    )
    st.session_state["saved_view_model"] = selected_key

    entry: ModelRunEntry = run.entries[selected_key]
    if entry.status != STATUS_DONE or entry.result is None:
        st.error(
            f"{entry.model_name}: {entry.error_message or entry.status}",
            icon=":material/error:",
        )
        if st.button("Thử lại mô hình này", key=f"retry_selected_{selected_key}", icon=":material/refresh:"):
            with st.spinner(f"Đang chạy lại {entry.model_name}..."):
                _retry_model_and_update(manager, run, selected_key)
            st.rerun()
        if entry.error_detail:
            with st.expander("Chi tiết kỹ thuật", expanded=False):
                st.code(entry.error_detail, language="text")
        return

    _render_single_result_steps(entry.result)


def page_compare() -> None:
    st.header("So sánh mô hình")

    run: BatchInferenceRun | None = st.session_state["ner_run"]
    if run is None:
        st.info("Chưa có kết quả nhận dạng.", icon=":material/info:")
        if st.session_state.get("_page_single") is not None:
            st.page_link(
                st.session_state["_page_single"],
                label="Mở trang Nhận dạng thực thể",
                icon=":material/arrow_back:",
            )
        return

    st.markdown(render_readonly_input(run.input_text), unsafe_allow_html=True)

    saved_compare = st.session_state.get("saved_compare_models")
    valid_saved = [k for k in (saved_compare or []) if k in run.ordered_keys]
    if not valid_saved:
        valid_saved = run.default_compare_keys()
        st.session_state["saved_compare_models"] = valid_saved

    if "p2_compare_models" in st.session_state:
        filtered = [k for k in st.session_state["p2_compare_models"] if k in run.ordered_keys]
        if len(filtered) != len(st.session_state["p2_compare_models"]):
            st.session_state["p2_compare_models"] = filtered or valid_saved
        selected_keys = st.multiselect(
            "Chọn mô hình so sánh",
            options=run.ordered_keys,
            key="p2_compare_models",
            format_func=lambda k: _format_run_model_option(run, k),
        )
    else:
        selected_keys = st.multiselect(
            "Chọn mô hình so sánh",
            options=run.ordered_keys,
            default=valid_saved,
            key="p2_compare_models",
            format_func=lambda k: _format_run_model_option(run, k),
        )
    st.session_state["saved_compare_models"] = list(selected_keys)

    if len(selected_keys) < 2:
        st.warning("Chọn từ 2 mô hình trở lên để so sánh.", icon=":material/warning:")
        return

    # 1. Bảng tổng hợp mô hình
    st.subheader("Tổng hợp theo mô hình")
    summary_rows = []
    for key in selected_keys:
        entry = run.entries[key]
        res = entry.result
        summary_rows.append(
            {
                "Mô hình": entry.model_name,
                "Số token": len(res.tokens) if res is not None else "—",
                "Số thực thể": len(res.entities) if res is not None else "—",
                "Thời gian suy luận": format_latency(res.inference_ms) if res is not None else "—",
                "Trạng thái": entry.status,
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

    # 2. So sánh thực thể tô màu trên câu gốc
    st.subheader("So sánh trực quan trên câu gốc")
    st.markdown(render_entity_legend(), unsafe_allow_html=True)

    for start_idx in range(0, len(selected_keys), 2):
        pair_keys = selected_keys[start_idx : start_idx + 2]
        cols = st.columns(len(pair_keys))
        for col, key in zip(cols, pair_keys):
            entry = run.entries[key]
            with col:
                with st.container(border=True):
                    st.markdown(f"#### {entry.model_name}")
                    if entry.status != STATUS_DONE or entry.result is None:
                        st.error(entry.error_message or entry.status, icon=":material/error:")
                        continue
                    res = entry.result
                    st.markdown(
                        render_highlighted_text(
                            res.original_text,
                            res.entities,
                            offset_mapping_ok=res.offset_mapping_ok,
                        ),
                        unsafe_allow_html=True,
                    )
                    with st.expander("Nhãn BIO", expanded=False):
                        invalid_idx = [v["token_index"] for v in res.invalid_bio_violations]
                        st.markdown(
                            render_bio_cards(
                                res.tokens,
                                res.bio_labels,
                                invalid_token_indices=invalid_idx,
                            ),
                            unsafe_allow_html=True,
                        )

    # 3. Bảng đối chiếu thực thể theo vị trí (không tính Accuracy/P/R/F1 trên câu người dùng nhập)
    st.subheader("Đối chiếu thực thể theo vị trí")
    comparison_rows = build_entity_comparison_rows(
        run.successful_results(selected_keys),
        selected_keys,
    )
    if comparison_rows:
        st.dataframe(pd.DataFrame(comparison_rows), hide_index=True, width="stretch")
    else:
        st.info("Không phát hiện thực thể nào trong các mô hình đã chọn.", icon=":material/info:")


def page_research() -> None:
    st.header("Kết quả thực nghiệm và kiểm chứng")
    data = get_cached_research_data()

    tab_test, tab_oov, tab_wvs, tab_llm, tab_train, tab_verify = st.tabs(
        [
            "Benchmark chính thức",
            "Character CNN & OOV",
            "Mức từ vs Mức âm tiết",
            "LLM Few-shot",
            "Lịch sử huấn luyện & Giới hạn",
            "Kiểm chứng kết quả",
        ],
        on_change="rerun",
    )

    if tab_test.open:
        with tab_test:
            official = data["official"]
            if official["missing"]:
                st.warning(f"Thiếu dữ liệu benchmark: {', '.join(official['missing'])}")
            if official["models"]:
                st.subheader("Tập test chính thức PhoNER_COVID19 (3.000 câu, 11.735 thực thể gold)")
                overall_rows = []
                for m in official["models"]:
                    micro = m["micro"]
                    overall_rows.append(
                        {
                            "Mô hình": m["display_name"],
                            "Precision (%)": round(micro["precision"] * 100.0, 2),
                            "Recall (%)": round(micro["recall"] * 100.0, 2),
                            "Micro F1 (%)": round(micro["f1"] * 100.0, 4),
                            "Correct / Pred / Gold": f"{micro['correct']} / {micro['predicted']} / {micro['gold']}",
                            "Tham số huấn luyện": f"{m['trainable_parameters']:,}" if m["trainable_parameters"] else "—",
                        }
                    )
                st.dataframe(pd.DataFrame(overall_rows), hide_index=True, width="stretch")

                st.subheader("F1 theo từng loại thực thể (10 loại)")
                all_names = [m["display_name"] for m in official["models"]]
                chosen_names = st.multiselect(
                    "Mô hình hiển thị",
                    options=all_names,
                    default=all_names,
                    key="p3_test_chart_models",
                )
                per_type_rows = []
                for m in official["models"]:
                    if m["display_name"] not in chosen_names:
                        continue
                    for etype in ENTITY_ORDER:
                        stats = m["per_type"].get(etype, {})
                        per_type_rows.append(
                            {
                                "Loại thực thể": etype,
                                "Mô hình": m["display_name"],
                                "F1 (%)": round(float(stats.get("f1", 0.0)) * 100.0, 2),
                                "Precision (%)": round(float(stats.get("precision", 0.0)) * 100.0, 2),
                                "Recall (%)": round(float(stats.get("recall", 0.0)) * 100.0, 2),
                                "Support (gold)": int(stats.get("gold", 0)),
                            }
                        )
                if per_type_rows:
                    df_pt = pd.DataFrame(per_type_rows)
                    chart = (
                        alt.Chart(df_pt)
                        .mark_bar()
                        .encode(
                            x=alt.X(
                                "Loại thực thể:N",
                                sort=list(ENTITY_ORDER),
                                title="Loại thực thể",
                                axis=alt.Axis(labelAngle=-25, labelLimit=220),
                            ),
                            y=alt.Y("F1 (%):Q", scale=alt.Scale(domain=[0, 100]), title="F1 (%)"),
                            xOffset="Mô hình:N",
                            color=alt.Color("Mô hình:N", title="Mô hình"),
                            tooltip=["Loại thực thể", "Mô hình", "F1 (%)", "Precision (%)", "Recall (%)", "Support (gold)"],
                        )
                        .properties(height=380)
                    )
                    st.altair_chart(chart, width="stretch")
                    st.dataframe(df_pt, hide_index=True, width="stretch")

    if tab_oov.open:
        with tab_oov:
            oov_bundle = data["oov"]
            if oov_bundle["missing"]:
                st.warning(f"Thiếu dữ liệu OOV: {', '.join(oov_bundle['missing'])}")
            val_cmp = oov_bundle["validation_comparison"]
            ph_oov = oov_bundle["phobert_dev_oov"]
            if val_cmp and ph_oov:
                st.subheader("Ablation Character CNN và đánh giá OOV trên tập dev (2.000 câu, 820 thực thể OOV gold)")
                no_char = val_cmp["models"]["no_char"]
                full = val_cmp["models"]["full"]
                oov_rows = [
                    {
                        "Mô hình": "BiLSTM-CRF No Char",
                        "Dev Overall F1 (%)": round(no_char["validation"]["micro"]["f1"] * 100.0, 2),
                        "Dev OOV F1 (%)": round(no_char["oov_entity"]["micro"]["f1"] * 100.0, 2),
                        "Correct / Pred / Gold (OOV)": f"{no_char['oov_entity']['micro']['correct']} / {no_char['oov_entity']['micro']['predicted']} / {no_char['oov_entity']['micro']['gold']}",
                        "Tham số": f"{no_char['trainable_parameters']:,}",
                    },
                    {
                        "Mô hình": "BiLSTM-CRF Full (+ Char CNN)",
                        "Dev Overall F1 (%)": round(full["validation"]["micro"]["f1"] * 100.0, 2),
                        "Dev OOV F1 (%)": round(full["oov_entity"]["micro"]["f1"] * 100.0, 2),
                        "Correct / Pred / Gold (OOV)": f"{full['oov_entity']['micro']['correct']} / {full['oov_entity']['micro']['predicted']} / {full['oov_entity']['micro']['gold']}",
                        "Tham số": f"{full['trainable_parameters']:,}",
                    },
                    {
                        "Mô hình": "PhoBERT-base v1 (CPU FP32 re-eval)",
                        "Dev Overall F1 (%)": round(ph_oov["overall_dev_strict_micro"]["f1"] * 100.0, 2),
                        "Dev OOV F1 (%)": round(ph_oov["oov_strict_metrics"]["micro"]["f1"] * 100.0, 2),
                        "Correct / Pred / Gold (OOV)": f"{ph_oov['oov_strict_metrics']['micro']['correct']} / {ph_oov['oov_strict_metrics']['micro']['predicted']} / {ph_oov['oov_strict_metrics']['micro']['gold']}",
                        "Tham số": "135,013,652",
                    },
                ]
                df_oov = pd.DataFrame(oov_rows)
                st.dataframe(df_oov, hide_index=True, width="stretch")
                oov_chart = (
                    alt.Chart(df_oov)
                    .mark_bar()
                    .encode(
                        x=alt.X("Mô hình:N", sort=list(df_oov["Mô hình"]), title="Mô hình"),
                        y=alt.Y("Dev OOV F1 (%):Q", scale=alt.Scale(domain=[0, 100]), title="Dev OOV F1 (%)"),
                        color=alt.Color("Mô hình:N", legend=None),
                        tooltip=["Mô hình", "Dev Overall F1 (%)", "Dev OOV F1 (%)", "Correct / Pred / Gold (OOV)"],
                    )
                    .properties(height=310)
                )
                st.altair_chart(oov_chart, width="stretch")
                st.caption(
                    "OOV được định nghĩa theo từ điển 5.241 từ của tập train PhoNER_COVID19. "
                    "Biến thể Full có nhiều tham số hơn No Char (842.840 vs 765.400) nên không quy toàn bộ chênh lệch chỉ do Character CNN."
                )

    if tab_wvs.open:
        with tab_wvs:
            wvs_bundle = data["wvs"]
            wvs = wvs_bundle["comparison"]
            if not wvs:
                st.warning("Thiếu dữ liệu so sánh mức từ và mức âm tiết.")
            else:
                st.subheader("So sánh BiLSTM-CRF Full mức từ vs mức âm tiết")
                nat = wvs["native_test_comparison"]
                com = wvs["common_syllable_test_all_3000"]
                exa = wvs["common_syllable_test_exact_gold"]
                rows_wvs = [
                    {
                        "Thiết lập đánh giá": "1. Native split (test_word vs test_syllable, 3.000 câu)",
                        "Word Full F1 (%)": round(nat["word_full"]["micro"]["f1"] * 100.0, 2),
                        "Syllable Full F1 (%)": round(nat["syllable_full"]["micro"]["f1"] * 100.0, 2),
                        "Số câu": 3000,
                    },
                    {
                        "Thiết lập đánh giá": "2. Common-coordinate trên tọa độ âm tiết (3.000 câu)",
                        "Word Full F1 (%)": round(com["word_full_projected_to_syllable"]["micro"]["f1"] * 100.0, 2),
                        "Syllable Full F1 (%)": round(com["syllable_full"]["micro"]["f1"] * 100.0, 2),
                        "Số câu": 3000,
                    },
                    {
                        "Thiết lập đánh giá": "3. Exact gold-aligned subset (loại 14 câu lệch ranh giới gold)",
                        "Word Full F1 (%)": round(exa["word_full_projected_to_syllable"]["micro"]["f1"] * 100.0, 2),
                        "Syllable Full F1 (%)": round(exa["syllable_full"]["micro"]["f1"] * 100.0, 2),
                        "Số câu": exa["sentences"],
                    },
                ]
                st.dataframe(pd.DataFrame(rows_wvs), hide_index=True, width="stretch")

                if "dev_oov_comparison" in wvs:
                    dev_oov = wvs["dev_oov_comparison"]
                    st.subheader("Đối chiếu OOV trên tập Dev (Word vs Syllable)")
                    dev_oov_rows = [
                        {
                            "Thiết lập": "Native Dev OOV (vocab train riêng)",
                            "Word Full F1 (%)": round(dev_oov["native_dev_word_oov"]["micro"]["f1"] * 100.0, 2),
                            "Syllable Full F1 (%)": round(dev_oov["native_dev_syllable_oov"]["micro"]["f1"] * 100.0, 2),
                            "Ghi chú": f"Gold OOV: {dev_oov['native_dev_word_oov']['micro']['gold']} (Word) vs {dev_oov['native_dev_syllable_oov']['micro']['gold']} (Syllable)",
                        },
                        {
                            "Thiết lập": "Common Dev OOV (vocab train_syllable, 1.999 câu)",
                            "Word Full F1 (%)": round(dev_oov["common_dev_syllable_oov"]["word_full_projected"]["micro"]["f1"] * 100.0, 2),
                            "Syllable Full F1 (%)": round(dev_oov["common_dev_syllable_oov"]["syllable_full"]["micro"]["f1"] * 100.0, 2),
                            "Ghi chú": f"Gold OOV: {dev_oov['common_dev_syllable_oov']['syllable_full']['micro']['gold']} (cùng tọa độ)",
                        },
                    ]
                    st.dataframe(pd.DataFrame(dev_oov_rows), hide_index=True, width="stretch")

                st.caption(
                    f"Tập test gốc có {exa['annotation_boundary_diff_sentences']}/3.000 câu khác ranh giới gold giữa hai cấp biểu diễn (và 1 câu dev lệch tách token). "
                    "Thực nghiệm sử dụng một seed duy nhất (seed=42); chênh lệch dưới 0.1 điểm %."
                )

    if tab_llm.open:
        with tab_llm:
            llm = data["llm"]
            if llm["missing"]:
                st.warning(f"Thiếu dữ liệu LLM: {', '.join(llm['missing'])}")
            if llm["fresh"]:
                st.subheader("Tập đánh giá mới (fresh_subset_100, seed=43, 100 câu, 423 thực thể gold)")
                fresh_rows = [
                    {
                        "Mô hình": row["model"],
                        "Precision (%)": round(row["precision"] * 100.0, 2),
                        "Recall (%)": round(row["recall"] * 100.0, 2),
                        "Micro F1 (%)": round(row["f1"] * 100.0, 2),
                        "Correct / Pred / Gold": f"{row['correct']} / {row['predicted']} / {row['gold']}",
                    }
                    for row in llm["fresh"]["overall"]
                ]
                df_fresh = pd.DataFrame(fresh_rows)
                st.dataframe(df_fresh, hide_index=True, width="stretch")
                fresh_chart = (
                    alt.Chart(df_fresh)
                    .mark_bar()
                    .encode(
                        x=alt.X("Mô hình:N", sort=list(df_fresh["Mô hình"]), title="Mô hình"),
                        y=alt.Y("Micro F1 (%):Q", scale=alt.Scale(domain=[0, 100]), title="Micro F1 (%)"),
                        color=alt.Color("Mô hình:N", legend=None),
                        tooltip=["Mô hình", "Precision (%)", "Recall (%)", "Micro F1 (%)", "Correct / Pred / Gold"],
                    )
                    .properties(height=300)
                )
                st.altair_chart(fresh_chart, width="stretch")

            if llm["diagnostic"]:
                st.subheader("Tập chẩn đoán (diagnostic_subset_100, seed=42, 100 câu, 358 thực thể gold)")
                diag_rows = [
                    {
                        "Mô hình": row["model"],
                        "Precision (%)": round(row["precision"] * 100.0, 2),
                        "Recall (%)": round(row["recall"] * 100.0, 2),
                        "Micro F1 (%)": round(row["f1"] * 100.0, 2),
                        "Correct / Pred / Gold": f"{row['correct']} / {row['predicted']} / {row['gold']}",
                    }
                    for row in llm["diagnostic"]["overall"]
                ]
                st.dataframe(pd.DataFrame(diag_rows), hide_index=True, width="stretch")

            if llm["runtime"]:
                st.subheader("Độ tin cậy parser và độ trễ LLM")
                rt_rows = []
                for run_item in llm["runtime"]["runs"]:
                    rs = run_item.get("runtime_summary") or {}
                    rt_rows.append(
                        {
                            "Lần chạy": run_item["run_label"],
                            "Mô hình": run_item["model_id"],
                            "Tập": run_item["split"],
                            "Micro F1 (%)": round(run_item["micro"]["f1"] * 100.0, 2),
                            "Fallback O rate": rs.get("fallback_all_o_rate", "N/A"),
                            "Mean latency (s)": rs.get("mean_latency_s", "N/A"),
                            "Peak VRAM (MB)": rs.get("peak_vram_mb", "N/A"),
                        }
                    )
                st.dataframe(pd.DataFrame(rt_rows), hide_index=True, width="stretch")

            st.caption(
                "Không so sánh trực tiếp F1 trên tập con 100 câu LLM với F1 trên toàn bộ 3.000 câu test chính thức. "
                "Hai mô hình Qwen2.5 sử dụng backend và độ chính xác khác nhau (FP16 vs Q4_K_M)."
            )

    if tab_train.open:
        with tab_train:
            tr = data["training"]
            if tr["missing"]:
                st.warning(f"Thiếu lịch sử huấn luyện: {', '.join(tr['missing'])}")
            if tr["summaries"]:
                st.subheader("Tổng hợp huấn luyện")
                sum_rows = []
                curve_rows = []
                for s in tr["summaries"]:
                    sum_rows.append(
                        {
                            "Mô hình": s["display_name"],
                            "Best Epoch": s["best_epoch"],
                            "Best Val F1 (%)": round(float(s["best_val_f1"]) * 100.0, 4) if s["best_val_f1"] else None,
                            "Tham số": f"{s['trainable_parameters']:,}" if s["trainable_parameters"] else "—",
                            "Thời gian train (s)": s["elapsed_seconds"] if s["elapsed_seconds"] is not None else "Chưa ghi",
                        }
                    )
                    for row in s["history"]:
                        f1_val = row.get("val_f1", row.get("dev_f1"))
                        curve_rows.append(
                            {
                                "Mô hình": s["display_name"],
                                "Epoch": int(row["epoch"]),
                                "Train Loss": float(row["train_loss"]),
                                "Val F1 (%)": round(float(f1_val) * 100.0, 3) if f1_val is not None else None,
                            }
                        )
                st.dataframe(pd.DataFrame(sum_rows), hide_index=True, width="stretch")

                df_curve = pd.DataFrame(curve_rows)
                c1, c2 = st.columns(2)
                with c1:
                    loss_chart = (
                        alt.Chart(df_curve)
                        .mark_line(point=True)
                        .encode(
                            x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=1)),
                            y=alt.Y("Train Loss:Q"),
                            color="Mô hình:N",
                            tooltip=["Mô hình", "Epoch", "Train Loss"],
                        )
                        .properties(title="Đường cong Train Loss", height=290)
                    )
                    st.altair_chart(loss_chart, width="stretch")
                with c2:
                    f1_chart = (
                        alt.Chart(df_curve)
                        .mark_line(point=True)
                        .encode(
                            x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=1)),
                            y=alt.Y("Val F1 (%):Q", scale=alt.Scale(zero=False)),
                            color="Mô hình:N",
                            tooltip=["Mô hình", "Epoch", "Val F1 (%)"],
                        )
                        .properties(title="Đường cong Validation F1 (%)", height=290)
                    )
                    st.altair_chart(f1_chart, width="stretch")

            st.subheader("TensorBoard")
            st.code("python -m tensorboard.main --logdir runs", language="powershell")

            st.subheader("Giới hạn nghiên cứu")
            st.markdown(
                """
- **Single seed:** Các mô hình chính huấn luyện với một random seed (`seed=42`).
- **Ablation Character CNN:** Biến thể Full (`842.840` tham số) và No Char (`765.400` tham số) khác nhau đồng thời về số tham số.
- **Đánh giá LLM trên tập con:** Qwen2.5-1.5B và Qwen2.5-7B được đánh giá trên tập con 100 câu với backend và độ chính xác khác nhau (`FP16` vs `Q4_K_M`).
- **Word vs Syllable:** Hai bộ dữ liệu gốc có `14/3.000` câu test khác ranh giới thực thể gold.
- **PhoBERT BIO transitions:** Linear classifier không CRF sinh `85` chuyển tiếp BIO không hợp lệ trên 74 câu test (`47` trên 35 câu dev); dự đoán thô được giữ nguyên khi chấm strict IOB2.
                """.strip()
            )

    if tab_verify.open:
        with tab_verify:
            st.subheader("1. Tính lại chỉ số từ predictions đã lưu")
            statuses = get_recompute_target_status()
            status_by_key = {s["key"]: s for s in statuses}
            chosen_target = st.selectbox(
                "Bộ kết quả",
                options=[s["key"] for s in statuses],
                format_func=lambda k: (
                    status_by_key[k]["label"]
                    if status_by_key[k]["ready"]
                    else f"{status_by_key[k]['label']} (Thiếu dữ liệu)"
                ),
                key="p3_recompute_target",
            )
            if st.button("Tính lại kết quả", type="primary", icon=":material/fact_check:"):
                with st.spinner("Đang đối chiếu và tính lại bằng seqeval..."):
                    st.session_state["p3_recompute_result"] = recompute_metrics_from_saved_predictions(chosen_target)

            rec_res = st.session_state["p3_recompute_result"]
            if rec_res is not None:
                if not rec_res["ok"]:
                    st.warning(rec_res["message"], icon=":material/warning:")
                else:
                    st.success(rec_res["banner"], icon=":material/check_circle:")
                    micro = rec_res["computed"]["micro"]
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Precision", f"{micro['precision']*100:.4f}%", border=True)
                    c2.metric("Recall", f"{micro['recall']*100:.4f}%", border=True)
                    c3.metric("Micro F1", f"{micro['f1']*100:.4f}%", border=True)
                    c4.metric(
                        "Chênh lệch vs lịch sử",
                        f"{rec_res['delta_f1']:.12f}" if rec_res["delta_f1"] is not None else "N/A",
                        border=True,
                    )
                    st.caption(
                        f"Số câu: {rec_res['sentences']} | Correct / Predicted / Gold: "
                        f"**{micro['correct']} / {micro['predicted']} / {micro['gold']}** | "
                        f"seqeval verified: `{rec_res['seqeval_verification']['verified']}`"
                    )

            st.subheader("2. Kiểm chứng suy luận trực tiếp")
            use_local_test = st.toggle(
                "Đối chiếu trên câu test cục bộ",
                value=False,
                key="p3_enable_local_test",
            )
            manager = get_model_manager()
            if not use_local_test:
                live_text = st.text_input("Văn bản kiểm chứng", value="", placeholder="")
                live_model = st.selectbox(
                    "Mô hình",
                    options=[spec.key for spec in MODEL_SPECS],
                    format_func=lambda k: MODEL_SPEC_BY_KEY[k].display_name,
                    key="p3_live_synth_model",
                )
                if st.button("Chạy kiểm chứng", icon=":material/play_arrow:"):
                    if not live_text.strip():
                        st.error("Vui lòng nhập văn bản tiếng Việt.", icon=":material/error:")
                    else:
                        try:
                            res = manager.run_inference(
                                live_model,
                                live_text,
                                input_mode="natural",
                                device_preference=st.session_state["device_preference"],
                            )
                            st.session_state["p3_live_check_result"] = {"mode": "synthetic", "result": res}
                        except InferenceError as exc:
                            st.error(exc.message, icon=":material/error:")
            else:
                local_model = st.selectbox(
                    "Mô hình",
                    options=["bilstm_crf_full", "bilstm_crf_no_char", "bilstm_crf_syllable", "phobert_base_v1"],
                    format_func=lambda k: MODEL_SPEC_BY_KEY[k].display_name,
                    key="p3_live_local_model",
                )
                sent_id = int(st.number_input("sentence_id (0–2999)", min_value=0, max_value=2999, value=0))
                if st.button("Đối chiếu Gold / Saved / Live", icon=":material/compare_arrows:"):
                    try:
                        row = load_local_test_sentence_for_verification(local_model, sent_id)
                        joined_tokens = " ".join(row["tokens"])
                        live_res = manager.run_inference(
                            local_model,
                            joined_tokens,
                            input_mode="presegmented",
                            device_preference=st.session_state["device_preference"],
                        )
                        st.session_state["p3_live_check_result"] = {
                            "mode": "local_test",
                            "row": row,
                            "live": live_res,
                        }
                    except (FileNotFoundError, ValueError, InferenceError) as exc:
                        st.error(str(exc), icon=":material/error:")

            live_out = st.session_state["p3_live_check_result"]
            if live_out is not None:
                if live_out["mode"] == "synthetic":
                    r: NERResult = live_out["result"]
                    st.caption(f"{r.model_name} | {format_latency(r.inference_ms)}")
                    st.markdown(
                        render_highlighted_text(r.original_text, r.entities, offset_mapping_ok=r.offset_mapping_ok),
                        unsafe_allow_html=True,
                    )
                else:
                    row = live_out["row"]
                    live_r: NERResult = live_out["live"]
                    saved_labels = row["saved_pred_labels"]
                    cmp_rows = []
                    diff_count = 0
                    for idx, tok in enumerate(row["tokens"]):
                        g = row["gold_labels"][idx]
                        s_lbl = saved_labels[idx] if saved_labels else "N/A"
                        l_lbl = live_r.bio_labels[idx]
                        same = s_lbl == l_lbl if saved_labels else None
                        if same is False:
                            diff_count += 1
                        cmp_rows.append(
                            {
                                "#": idx,
                                "Token": tok,
                                "Gold BIO": g,
                                "Saved Pred BIO": s_lbl,
                                "Live Pred BIO": l_lbl,
                                "Saved == Live": "Khớp" if same else ("Khác" if same is False else "N/A"),
                            }
                        )
                    st.caption(
                        f"sentence_id={row['sentence_id']} | Khớp Saved vs Live: "
                        f"**{'Có (0 khác biệt)' if diff_count == 0 else f'Khác {diff_count} vị trí'}**"
                    )
                    st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, width="stretch")

            st.subheader("3. Kiểm tra toàn vẹn checkpoint (SHA-256)")
            if st.button("Kiểm tra SHA-256", icon=":material/verified_user:"):
                with st.spinner("Đang kiểm tra SHA-256..."):
                    st.session_state["p3_integrity_rows"] = verify_checkpoints_integrity()
            if st.session_state["p3_integrity_rows"] is not None:
                st.dataframe(
                    pd.DataFrame(st.session_state["p3_integrity_rows"]),
                    hide_index=True,
                    width="stretch",
                )


def main() -> None:
    _init_session_state()
    st.markdown(get_custom_css(), unsafe_allow_html=True)

    st.title("Vietnamese NER — Nhận dạng thực thể tiếng Việt")
    st.markdown(
        '<p class="ner-subtitle">Đồ án môn Học sâu — Đề tài 7</p>',
        unsafe_allow_html=True,
    )

    manager = get_model_manager()
    availabilities = check_all_models_availability(ollama_timeout_s=0.5)
    _render_sidebar(manager, availabilities)

    p_single = st.Page(page_single_ner, title="Nhận dạng thực thể", icon=":material/text_fields:")
    p_compare = st.Page(page_compare, title="So sánh mô hình", icon=":material/compare:")
    p_research = st.Page(page_research, title="Kết quả thực nghiệm và kiểm chứng", icon=":material/analytics:")
    st.session_state["_page_single"] = p_single

    nav = st.navigation([p_single, p_compare, p_research], position="top")
    nav.run()


if __name__ == "__main__":
    main()
