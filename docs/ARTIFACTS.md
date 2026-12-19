# Artifacts, Checksums & Provenance Registry

Tài liệu này đăng ký nguồn gốc (provenance), phân loại lưu trữ, mã băm SHA-256, phiên bản ghim (pinned revisions), thông tin GitHub Releases và giao thức thực nghiệm đóng băng của toàn bộ artifacts trong đồ án **Nhận dạng thực thể có tên tiếng Việt trên `PhoNER_COVID19`**.

---

## 1. Phân loại Artifacts và Chính sách Phân phối

| Nhóm lưu trữ | Đường dẫn / Thành phần | Trạng thái Git & Phân phối |
|---|---|---|
| **Tracked trên GitHub** | Mã nguồn `src/ner/`, `app.py`, `.streamlit/config.toml`, `configs/`, `tests/`, `notebooks/` (14 notebooks có sẵn outputs), `handover/*.json` (13 tệp), `results/*/*.json` (24 tệp metrics/summary) | Theo dõi trực tiếp trên nhánh `main` của repository. |
| **Phát hành qua GitHub Releases** | `checkpoints/phobert/base_v1_seed42_r01/{best.pt,tokenizer/,...}`, `checkpoints/phobert/official_test_selection.json`, `checkpoints/bilstm_crf/*/{training_summary.json,validation_metrics.json}`, `runs/{live,retrospective}/` | Không đưa vào cây Git (`/checkpoints/`, `/runs/` bị gitignore); tải qua 2 GitHub Releases ở Mục 2. |
| **Gitignored / chỉ có local** | `checkpoints/bilstm_crf/{full,no_char,syllable_full_seed42}/best.pt`, `results/**/predictions.jsonl`, `results/**/error_summary.json`, `results/**/_progress.jsonl` | Không đưa lên GitHub hay Releases; tái tạo cục bộ theo [docs/REPRODUCIBILITY.md](REPRODUCIBILITY.md). |
| **Bị hạn chế phân phối (nguồn ngoài)** | `data/PhoNER_COVID19/` (VinAI) và trọng số tiền huấn luyện gốc (`vinai/phobert-base`, `Qwen/Qwen2.5-1.5B-Instruct`, `qwen2.5:7b` Ollama) | Tải trực tiếp từ nguồn gốc theo đúng pinned revision ở Mục 3. |

> **Chính sách tuân thủ điều khoản dữ liệu `PhoNER_COVID19`:** Theo điều khoản nghiên cứu/giáo dục của VinAI Research, repository và GitHub Releases **không** tái phân phối dữ liệu gốc, raw `predictions.jsonl`, `error_summary.json` chứa câu gốc hay các tệp `checkpoints/bilstm_crf/*/best.pt` (do `best.pt` của BiLSTM–CRF nhúng trực tiếp bảng từ vựng trích từ tập `train`).

---

## 2. GitHub Releases

| Release Tag | Commit gắn Tag | Tệp phát hành | Dung lượng (bytes) | Archive SHA-256 | Nội dung sau khi giải nén tại root repo |
|---|---|---|---:|---|---|
| [`phobert-v1-seed42-r01`](https://github.com/congacdum/NERD_TIENG_VIET/releases/tag/phobert-v1-seed42-r01) | `619239e135f91db71ad4b392c0eb494c2be4dab1` | `phobert_base_v1_seed42_r01_checkpoint_release.zip` | `453.492.425` | `dc1e27283e027892e1bf0ed32df1e289d15bca31ce878643f84ed6157a6f80ed` | `checkpoints/phobert/base_v1_seed42_r01/{best.pt,tokenizer/,official_lock.json,training_summary.json,validation_metrics.json,...}`, `checkpoints/phobert/official_test_selection.json` |
| [`v1.0-research`](https://github.com/congacdum/NERD_TIENG_VIET/releases/tag/v1.0-research) | `f14cadd4f3ca6f1c609b2872641eef0348566465` | `training_and_tensorboard_artifacts.zip` | `10.914` | `dee6afeced49372a58716042b48c79beaa764385e095909cf0b93ceffeb6b12a` | `checkpoints/bilstm_crf/*/{training_summary.json,validation_metrics.json}`, `runs/{live,retrospective}/` |
| [`v1.0-research`](https://github.com/congacdum/NERD_TIENG_VIET/releases/tag/v1.0-research) | `f14cadd4f3ca6f1c609b2872641eef0348566465` | `SHA256SUMS.txt` | — | *(tệp danh sách mã băm đính kèm trực tiếp)* | Đối chiếu SHA-256 của toàn bộ tệp phát hành |

*Lưu ý mức độ xác minh:* Hai remote tags (`phobert-v1-seed42-r01` và `v1.0-research`) đã được xác minh trực tiếp trên `origin` qua `git ls-remote --tags origin`. Tên tệp archive, dung lượng bytes và archive SHA-256 được ghi nhận từ `RELEASE_NOTICE_AND_SHA256.txt` cục bộ, manifests và bản ghi phát hành trước đó (chưa truy vấn lại qua `gh` CLI vì môi trường kiểm toán không cài `gh`).

---

## 3. Nguồn Dữ liệu, Mô hình Tiền huấn luyện và Giấy phép

| Thành phần | Nguồn | Pinned Revision / Phiên bản | Giấy phép & Ghi chú |
|---|---|---|---|
| **PhoNER\_COVID19** | [`VinAIResearch/PhoNER_COVID19`](https://github.com/VinAIResearch/PhoNER_COVID19) | `9af190aa76adcfad0a2d14fab9bcab2b252c9c2e` | Nghiên cứu / giáo dục (VinAI Research; không tái phân phối) |
| **PhoBERT-base** | `vinai/phobert-base` (Hugging Face) | `01daacda68afe13d83023d16ec647239e344a1e6` | MIT License (VinAIResearch; `PhobertTokenizer` slow BPE) |
| **Qwen2.5-1.5B** | `Qwen/Qwen2.5-1.5B-Instruct` (Hugging Face) | `fb163acb387a011a0cd205b259aa1b253299a05d` | Suy luận cục bộ `hf_transformers` FP16 *(license thượng nguồn không lưu trong repo; kiểm tra trực tiếp model card trên Hugging Face)* |
| **Qwen2.5-7B** | `qwen2.5:7b` (Ollama Local) | Quantization `Q4_K_M`, digest cục bộ ghi nhận `845dbda0ea48` (`4.7 GB`) | Suy luận cục bộ `http://127.0.0.1:11434`, ép JSON Schema *(digest ghi từ `ollama list` trước đó; chưa chạy lại `ollama show` trong bước cập nhật tài liệu)* |
| **Repository `NERD_TIENG_VIET`** | `congacdum/NERD_TIENG_VIET` | Nhánh `main` | Chưa có tệp `LICENSE` trong repository |

---

<a id="dataset-checksums"></a>
## 4. Dataset Checksums (`PhoNER_COVID19` Word-Level) và Quy ước LF / CRLF

Hai định dạng xuống dòng (LF nguyên bản từ VinAI lưu tại `word_lf/` dùng cho PhoBERT, và bản CRLF sinh ra khi `git clone` mặc định trên Windows lưu tại `word/` dùng trong baseline BiLSTM–CRF) cho ra hai mã SHA-256 nguyên byte khác nhau nhưng đã được xác minh tương đương 100% về thứ tự câu, danh sách token và nhãn gold:

| Split | Số câu | Gold Entities | Dataset SHA-256 — Canonical LF (`word_lf/`) | Dataset SHA-256 — Windows CRLF Baseline (`word/`) |
|---|---:|---:|---|---|
| `train_word.json` | 5.027 | 15.767 | `0686f29542592435b536c350706e280b58440dd23634fc161bc1a0544702a44c` | `c514a3cf507b1d26a3ba56a45b1a76060e16336e41a8bdb7a367d1ce9823c5ab` |
| `dev_word.json` | 2.000 | 7.478 | `64ce7daafe9576fb7a849126e1829c0fb714a29a2e4d6f2a572957996add8377` | `b757d422db5799dc41f9a878b6608620d74241b7211b004b21c361796e834408` |
| `test_word.json` | 3.000 | 11.735 | `5a10741ca499c2232db702f326eae03224f62b72aeadc9437a9fa1683708a2df` | `1bef77aa30b5582aba4a43fb0e4d62d470d14b1804cb2ee94404b42c58a7b643` |

**Quy ước băm của repository (`src/ner/models/phobert/io_utils.py`):**
- **Raw byte SHA-256 (`sha256_file`):** Dùng cho tệp nhị phân (`.pt`, `.zip`), 4 tệp tokenizer và các tệp dữ liệu nguồn `PhoNER_COVID19` (không chuẩn hóa ký tự xuống dòng).
- **Canonical LF SHA-256 (`sha256_canonical_lf`):** Dùng cho các tệp văn bản sinh bởi pipeline PhoBERT (`*.json`, `*.jsonl`, `*.yaml`, `*.py`) để mã băm khớp với Git blob ngay cả khi Windows checkout thành CRLF.

---

## 5. Checkpoints, Tokenizer Bundle, Code Snapshot ID và Predictions Checksums

### 5.1. BiLSTM–CRF (Word Full, No Char, Syllable Full)

Nguồn manifest tracked: [`handover/bilstm_crf/manifest.json`](../handover/bilstm_crf/manifest.json), [`handover/bilstm_crf/full_metrics.json`](../handover/bilstm_crf/full_metrics.json), [`handover/bilstm_crf/no_char_metrics.json`](../handover/bilstm_crf/no_char_metrics.json), [`handover/bilstm_crf/syllable_full_metrics.json`](../handover/bilstm_crf/syllable_full_metrics.json).

| Loại checksum | Thành phần | Đường dẫn | Trạng thái lưu trữ | SHA-256 |
|---|---|---|---|---|
| Checkpoint (raw) | BiLSTM–CRF Full (`best.pt`) | `checkpoints/bilstm_crf/full/best.pt` | Gitignored (local) | `8ece4e44c2eaf13bc735feb61d869b53c68976a19554433ff88a1993393ad377` |
| Summary (raw) | BiLSTM–CRF Full (`training_summary.json`) | `checkpoints/bilstm_crf/full/training_summary.json` | Release `v1.0-research` | `5f4bd36b1fc37c75864e4e0325af1b988207440e34b635a2cc21c1bcb21ce3ce` |
| Predictions (raw) | BiLSTM–CRF Full (`test/predictions.jsonl`) | `results/bilstm_crf/full/test/predictions.jsonl` | Gitignored (local) | `a9854472760609b8ed6a2032cae1f47409939217075bbcea7853b6b5a766d427` |
| Metrics (raw) | BiLSTM–CRF Full (`handover/full_metrics.json`) | `handover/bilstm_crf/full_metrics.json` | Tracked (GitHub) | `5f2ccc12cfdd26127922858be578600f68c8150a55ecdfc2f8dadf954ff3b288` |
| Checkpoint (raw) | BiLSTM–CRF No Char (`best.pt`) | `checkpoints/bilstm_crf/no_char/best.pt` | Gitignored (local) | `6bb476a157f229a80b6a5df02a00996a4d375e000b28e6eea549c9a196cdc1bd` |
| Summary (raw) | BiLSTM–CRF No Char (`training_summary.json`) | `checkpoints/bilstm_crf/no_char/training_summary.json` | Release `v1.0-research` | `da8294f7103010e7110ddaa698a268bda6a871b10078aaec301b5cce42081c6f` |
| Predictions (raw) | BiLSTM–CRF No Char (`test/predictions.jsonl`) | `results/bilstm_crf/no_char/test/predictions.jsonl` | Gitignored (local) | `ca0eb81d9116c2d2e021eb1cd34ce2e4cf45c141d64ec58585ca21808a87be75` |
| Metrics (raw) | BiLSTM–CRF No Char (`handover/no_char_metrics.json`) | `handover/bilstm_crf/no_char_metrics.json` | Tracked (GitHub) | `f3349cda4cf6f372e6be8da2fe8baa952ed68a1fa1609fecb4faf4314667a285` |
| Checkpoint (raw) | BiLSTM–CRF Syllable Full (`best.pt`) | `checkpoints/bilstm_crf/syllable_full_seed42/best.pt` | Gitignored (local) | `b809d4f1b5862d41a0ef19dde56e3c4855802ef716c3b91f6dd4232306d2221f` |
| Summary (LF) | BiLSTM–CRF Syllable Full (`training_summary.json`) | `checkpoints/bilstm_crf/syllable_full_seed42/training_summary.json` | Release `v1.0-research` | `cb653ddb23001ac6c2a5d450972bd549117567087f869a42cf2568983dd4fa0f` |
| Predictions (LF) | BiLSTM–CRF Syllable Full (`test/predictions.jsonl`) | `results/bilstm_crf/syllable_full_seed42/test/predictions.jsonl` | Gitignored (local) | `623088dd01e88207d061631a60636936e1da9664ee1067b80a139b21f7f2a9e4` |
| Metrics (LF) | BiLSTM–CRF Syllable Full (`handover/syllable_full_metrics.json`) | `handover/bilstm_crf/syllable_full_metrics.json` | Tracked (GitHub) | `af61883c6a2d4651592ab7952274081418374da2be0033a7dc6a4dfcdd1d4376` |

### 5.2. PhoBERT-base v1 (`base_v1_seed42_r01`)

Nguồn manifest tracked: [`handover/phobert/manifest.json`](../handover/phobert/manifest.json), [`handover/phobert/metrics.json`](../handover/phobert/metrics.json).

| Loại checksum | Thành phần | Đường dẫn / Định danh | Trạng thái lưu trữ | SHA-256 |
|---|---|---|---|---|
| Checkpoint (raw) | Trọng số mô hình (`best.pt`) | `checkpoints/phobert/base_v1_seed42_r01/best.pt` | Release `phobert-v1-seed42-r01` | `a1411c2aea87bcd62a111f480109cd3e29a963e1498d0645fd10395d9c165999` |
| Tokenizer Bundle | 4 tệp slow-BPE (`bundle_sha256`) | `checkpoints/phobert/base_v1_seed42_r01/tokenizer/` | Release `phobert-v1-seed42-r01` | `23fea9796e1b6c8f7a32ac260ccd9c8ac2aa32878c35ee122d45dd6e19fc6583` |
| Code Snapshot ID | Toàn bộ `*.py` trong `src/ner/models/phobert` (LF) | `code_snapshot_id` | Tracked (GitHub) | `796221c67f4d5d94d2c92f29d051a07d001bb77f820ef7cf66584fe8a54ac80d` |
| Config (LF) | Cấu hình PhoBERT | `configs/phobert/default.yaml` | Tracked (GitHub) | `2a34471284e9f3681103e72dc4f544bafed4f1c71eead717f23a36874df473ea` |
| Lock / Selection (LF) | Khóa chọn run test chính thức | `checkpoints/phobert/official_test_selection.json` | Release `phobert-v1-seed42-r01` | `ab7108e0c338c09497cb762ef149803a2c52e9384cb793ce8743ef1ef8ba2dd0` |
| Lock (LF) | Khóa run `base_v1_seed42_r01` | `checkpoints/phobert/base_v1_seed42_r01/official_lock.json` | Release `phobert-v1-seed42-r01` | `e1f77bcc67be1399b18a4089e160398388afa6418f1123f469def00192c48ffd` |
| Summary (LF) | Lịch sử huấn luyện trên Tesla T4 | `checkpoints/phobert/base_v1_seed42_r01/training_summary.json` | Release `phobert-v1-seed42-r01` | `bee0ad0554735474a8defe9f4249241633667c8d424b9fd18e60c12656095801` |
| Predictions (LF) | Dự đoán Dev (`dev/predictions.jsonl`) | `results/phobert/base_v1_seed42_r01/dev/predictions.jsonl` | Gitignored (local) | `fe864ccd9dbcdb01fda9c8ba0db13327e4bbf0ebb8f8972f89f01e6a2e0b2552` |
| Metrics (LF) | Chỉ số Dev CPU FP32 (`dev/metrics.json`) | `results/phobert/base_v1_seed42_r01/dev/metrics.json` | Tracked (GitHub) | `b9d714f3ca681ba0008221ea98f8461ca6be39858f2a3a86f1042fda40351f99` |
| Predictions (LF) | Dự đoán Official Test (`test/predictions.jsonl`) | `results/phobert/base_v1_seed42_r01/test/predictions.jsonl` | Gitignored (local) | `445f70426ccb4fdfb6fd685f2d009369b5a85935dd8ef0a6abc95b8a854d7104` |
| Metrics (LF) | Chỉ số Official Test (`handover/phobert/metrics.json`) | `handover/phobert/metrics.json` | Tracked (GitHub) | `cc3f6df4d1b52540415d5616558ab937d1b230bbef067850580f7b17b6fd062f` |

### 5.3. Bảng Chỉ số Tham chiếu, Tham số và Quy ước Đếm (tách riêng khỏi bảng SHA-256)

| Mô hình | Tham số trainable | Quy ước từ điển `train` (không PAD/UNK / có PAD/UNK) | Dev Micro F1 | Official Test Micro F1 | Ghi chú kỹ thuật |
|---|---:|---|---:|---:|---|
| BiLSTM–CRF (No Char) | `765.400` | `5.241` / `5.243` | `90,48%` (`0.904762`) | `89,48%` (`0.894798`) | Ngoài `765.400` tham số trainable còn `420` phần tử buffer `torch.bool` của CRF (`allowed_start`, `allowed_transitions`). |
| BiLSTM–CNN–CRF (Full) | `842.840` | `5.241` / `5.243` | `92,90%` (`0.929026`) | `92,50%` (`0.924954`) | Nhiều hơn No Char `+77.440` tham số (`+10,12%`). |
| BiLSTM–CNN–CRF (Syllable Full) | `715.508` | `3.965` / `3.967` | `93,07%` (`0.930741`) | `92,44%` (`0.924444`) | 21 nhãn BIO/O (xuất hiện `I-GENDER`), `462` phần tử buffer `torch.bool` của CRF. |
| PhoBERT-base v1 (`base_v1_seed42_r01`) | `135.013.652` | BPE tokenizer gốc của PhoBERT | `95,86%` (FP16 train) / `95,87%` (CPU FP32 eval) | `95,03%` (`0.950308`) | Fine-tune toàn bộ encoder + linear head 20 nhãn (không CRF). |

**Giải thích sự khác biệt giữa hai giá trị Dev F1 của PhoBERT:**
- **Dev F1 trong huấn luyện (FP16 AMP, epoch 5 trên Tesla T4):** `0.9586027598160123` (`95,86%`; `7.190` TP / `7.523` Pred / `7.478` Gold) — lưu trong `training_summary.json` và `handover/phobert/manifest.json`.
- **Dev F1 khi tái đánh giá chính thức (FP32 trên CPU):** `0.9586721770430610` (`95,87%`; `7.191` TP / `7.524` Pred / `7.478` Gold) — lưu trong `results/phobert/base_v1_seed42_r01/dev/metrics.json` và `dev_oov_subword_summary.json`.
- Chênh lệch `0,0069` điểm phần trăm (1 thực thể TP) phát sinh từ khác biệt số học dấu phẩy động giữa suy luận FP16 AMP trên GPU và FP32 trên CPU trên cùng một checkpoint `best.pt`. Hai giá trị được lưu tách biệt và giữ nguyên theo nguồn.

---

<a id="llm-diagnostic"></a>
## 6. Giao thức LLM Đóng băng, Tập Chẩn đoán và Tập Đánh giá Độc lập

Nguồn tracked: [`handover/llm/frozen_protocol.json`](../handover/llm/frozen_protocol.json), [`handover/llm/diagnostic_subset_100_comparison.json`](../handover/llm/diagnostic_subset_100_comparison.json), [`handover/llm/fresh_subset_100_comparison.json`](../handover/llm/fresh_subset_100_comparison.json), [`handover/llm/runtime_and_reliability_summary.json`](../handover/llm/runtime_and_reliability_summary.json).

### 6.1. Giao thức đóng băng (`frozen_protocol.json`)

- **Prompt & decoding:** `prompt_version = "v3_text_span_schema"`, `num_few_shot = 5`, `train_example_ids = [40, 1037, 749, 2503, 3276]` (chọn tất định từ `train_word.json`, phủ đủ 10 lớp thực thể, mỗi câu ≤ 35 token), `seed = 42`, `temperature = 0.0`, `do_sample = false`, `max_new_tokens = 320`, `stop_strings = null`.
- **Cấu hình riêng Ollama (`qwen2.5:7b`):** `quantization = "Q4_K_M"`, `ollama_num_ctx = 4096`, `ollama_use_json_schema = true` (ép JSON Schema hợp lệ qua `ENTITY_JSON_SCHEMA`).
- **Evaluation fingerprints (`sentence_ids_fingerprint`):**
  - `dev_pilot_40` (40 câu dev, `seed=42`, [`handover/llm/dev_pilot_40_spec.json`](../handover/llm/dev_pilot_40_spec.json)): `e3cb85697ae7a05731ca73934952595650056fced2ab69e73f0ac51c6df5ad7b`
  - `diagnostic_subset_100` (100 câu test, `seed=42`, [`handover/llm/subset_100_spec.json`](../handover/llm/subset_100_spec.json)): `ff867a5038967891d2f0919b36c844d8daa893fe9a47d6b57b88842beaa3c213`
  - `fresh_subset_100` (100 câu test, `seed=43`, tách biệt hoàn toàn với `diagnostic_subset_100`, [`handover/llm/fresh_subset_100_spec.json`](../handover/llm/fresh_subset_100_spec.json)): `9989ad916d9c695f2f4fdfc2f34243858932724a4401463cc4671fd6e28109a7`

### 6.2. Kết quả trên tập chẩn đoán (`diagnostic_subset_100`, `seed=42`, 100 câu, 358 gold)

Tập này chỉ dùng để chẩn đoán và khắc phục lỗi lịch sử `stop_strings=["\n"]` (tách biệt với tập đánh giá chính `fresh_subset_100`):

| Mô hình (cùng `sentence_ids`) | Precision | Recall | Micro F1 | Correct / Pred / Gold | Ghi chú |
|---|---:|---:|---:|---:|---|
| Qwen2.5-1.5B *(cấu hình lỗi lịch sử `stop_strings=["\n"]`)* | 10,13% | 2,23% | 3,66% | 8 / 79 / 358 | 72/100 câu hỏng JSON fallback toàn `O` |
| Qwen2.5-1.5B FP16 (`v3_text_span_schema`) | 57,94% | 58,10% | 58,02% | 208 / 359 / 358 | 2 câu cắt cụt, độ trễ TB `6,95 s/câu` |
| Qwen2.5-7B Ollama (`Q4_K_M`, JSON Schema) | 51,97% | 73,74% | 60,97% | 264 / 508 / 358 | 0 câu cắt cụt, độ trễ TB `4,36 s/câu` |
| BiLSTM–CRF (No Char) | 88,95% | 87,71% | 88,33% | 314 / 353 / 358 | Tham chiếu cùng tập câu |
| BiLSTM–CNN–CRF (Full) | 95,34% | 91,34% | 93,30% | 327 / 343 / 358 | Tham chiếu cùng tập câu |
| PhoBERT-base v1 | 95,01% | 95,81% | 95,41% | 343 / 361 / 358 | Tham chiếu cùng tập câu |

### 6.3. Kết quả trên tập đánh giá độc lập (`fresh_subset_100`, `seed=43`, 100 câu, 423 gold)

| Mô hình (cùng `sentence_ids`) | Precision | Recall | Micro F1 | Macro F1 | Correct / Pred / Gold | Độ trễ TB / câu |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B FP16 (`v3_text_span_schema`) | 57,08% | 60,05% | 58,53% | 54,02% | 254 / 445 / 423 | `7,96 s` (1 cắt cụt) |
| Qwen2.5-7B Ollama (`Q4_K_M`, JSON Schema) | 57,31% | 71,39% | 63,58% | 60,34% | 302 / 527 / 423 | `4,50 s` (1 cắt cụt) |
| BiLSTM–CRF (No Char) | 90,95% | 87,94% | 89,42% | 82,69% | 372 / 409 / 423 | — |
| BiLSTM–CNN–CRF (Full) | 93,72% | 91,73% | 92,71% | 89,73% | 388 / 414 / 423 | — |
| PhoBERT-base v1 | 95,77% | 96,45% | 96,11% | 94,93% | 408 / 426 / 423 | — |

### 6.4. Giới hạn khi so sánh hai cấu hình Qwen2.5

- Hai cấu hình khác nhau đồng thời về **số lượng tham số** (1,5B vs 7B), **backend suy luận** (`hf_transformers` in-process vs Ollama/llama.cpp HTTP), **lượng tử hóa** (`FP16` vs `Q4_K_M`), và **ràng buộc cấu trúc đầu ra** (không JSON Schema vs ép JSON Schema). Do đó **không** quy toàn bộ khác biệt về F1, độ trễ hay lỗi parser cho riêng quy mô tham số hoặc riêng JSON Schema.
- Trong `runtime_and_reliability_summary.json`, trường `peak_vram_mb` chia byte cho `1024 × 1024` nên đơn vị thực tế là **MiB** (`3100.43 MiB` cho 1.5B và `4535.1 MiB` cho 7B trên `fresh_subset_100`). Ngoài ra, hai backend đo bộ nhớ bằng hai cơ chế khác nhau (`torch.cuda.max_memory_allocated()` là đỉnh cấp phát tensor PyTorch của 1.5B, còn Ollama là một lần đọc snapshot `size_vram` từ `/api/ps` sau khi kết thúc), nên hai số đo bộ nhớ không tương đương để so sánh trực tiếp.
- `llm_metadata` chỉ ghi `device = "cuda"` / `"cuda (ollama)"` (chuỗi `"cuda (ollama)"` được gán cố định trong `runner.py`), không ghi tên GPU cụ thể và không ghi tỷ lệ phân bổ GPU/CPU của Ollama.
- Các tệp `predictions.jsonl` không lưu chuỗi sinh thô (`raw_responses`), nên không tách tuyệt đối mọi lỗi giữa mô hình sinh và parser.

---

## 7. Hướng dẫn Tự Kiểm chứng Checksum

### 7.1. Kiểm tra file nhị phân (`.pt`, `.zip`) và dataset nguyên byte bằng PowerShell

```powershell
Get-FileHash -Algorithm SHA256 .\checkpoints\phobert\base_v1_seed42_r01\best.pt
Get-FileHash -Algorithm SHA256 .\data\PhoNER_COVID19\data\word_lf\test_word.json
```

### 7.2. Kiểm tra Canonical LF SHA-256, Tokenizer Bundle và Code Snapshot ID bằng đúng hàm của repository

Không thay thế bằng cách băm thư mục tùy ý; sử dụng trực tiếp các hàm chuẩn trong `ner.models.phobert`:

```powershell
python -c "
from ner.models.phobert import (
    compute_code_snapshot_id,
    compute_tokenizer_fingerprint,
    sha256_canonical_lf,
    sha256_file,
)

print('code_snapshot_id  :', compute_code_snapshot_id('src/ner/models/phobert'))
print('config_sha256 (LF):', sha256_canonical_lf('configs/phobert/default.yaml'))
print('metrics (LF)      :', sha256_canonical_lf('handover/phobert/metrics.json'))
print('tokenizer bundle  :', compute_tokenizer_fingerprint('checkpoints/phobert/base_v1_seed42_r01/tokenizer')['bundle_sha256'])
print('phobert best.pt   :', sha256_file('checkpoints/phobert/base_v1_seed42_r01/best.pt'))
"
```

---

## 8. Chỉ mục Handover, TensorBoard và Nội dung chưa xác minh trực tiếp

### 8.1. Tệp Handover Manifests (tracked trên GitHub)

- [`handover/bilstm_crf/manifest.json`](../handover/bilstm_crf/manifest.json)
- [`handover/bilstm_crf/full_metrics.json`](../handover/bilstm_crf/full_metrics.json)
- [`handover/bilstm_crf/no_char_metrics.json`](../handover/bilstm_crf/no_char_metrics.json)
- [`handover/bilstm_crf/syllable_full_metrics.json`](../handover/bilstm_crf/syllable_full_metrics.json)
- [`handover/phobert/manifest.json`](../handover/phobert/manifest.json)
- [`handover/phobert/metrics.json`](../handover/phobert/metrics.json)
- [`handover/llm/frozen_protocol.json`](../handover/llm/frozen_protocol.json)
- [`handover/llm/dev_pilot_40_spec.json`](../handover/llm/dev_pilot_40_spec.json)
- [`handover/llm/subset_100_spec.json`](../handover/llm/subset_100_spec.json)
- [`handover/llm/fresh_subset_100_spec.json`](../handover/llm/fresh_subset_100_spec.json)
- [`handover/llm/diagnostic_subset_100_comparison.json`](../handover/llm/diagnostic_subset_100_comparison.json)
- [`handover/llm/fresh_subset_100_comparison.json`](../handover/llm/fresh_subset_100_comparison.json)
- [`handover/llm/runtime_and_reliability_summary.json`](../handover/llm/runtime_and_reliability_summary.json)

### 8.2. TensorBoard Logs (gitignored, phát hành trong `v1.0-research`)

- `runs/live/bilstm_crf_syllable_full_seed42/`: nhật ký huấn luyện trực tiếp.
- `runs/retrospective/{bilstm_crf_full,bilstm_crf_no_char,phobert_base_v1}/`: nhật ký xuất hồi cứu từ `training_summary.json` kèm `RETROSPECTIVE_NOTICE.txt`.

### 8.3. Các thông tin chưa thể xác minh trực tiếp từ repository cục bộ

1. **Nội dung trực tuyến qua GitHub Releases API:** Môi trường kiểm toán không cài `gh` CLI nên mới xác minh trực tiếp 2 remote tags qua `git ls-remote --tags origin`; chi tiết assets và archive SHA-256 được kế thừa từ `RELEASE_NOTICE_AND_SHA256.txt` và manifest phát hành.
2. **Tổng thời gian đồng hồ huấn luyện PhoBERT trên Tesla T4:** `src/ner/models/phobert/trainer.py` không ghi nhận trường thời gian thực thi nên không thể phục hồi từ artifacts.
3. **Tên GPU cụ thể và tỷ lệ GPU/CPU offload của phiên chạy LLM:** Không được lưu trong `llm_metadata` hoặc `runtime_summary`.
4. **License chi tiết thượng nguồn của `Qwen/Qwen2.5-1.5B-Instruct` và `qwen2.5:7b`:** Không lưu bản sao license trong repository.
