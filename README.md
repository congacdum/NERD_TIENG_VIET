# Nhận dạng thực thể có tên tiếng Việt (PhoNER_COVID19)

Đồ án môn Học sâu cho **Đề tài 7 — Nhận dạng thực thể có tên (NER) tiếng Việt** trên bộ dữ liệu **PhoNER_COVID19**: gán nhãn chuỗi BIO cho từng token và trích xuất danh sách thực thể theo chuẩn **IOB2 strict** (`seqeval`).

## 1. Bộ dữ liệu, trích dẫn và điều khoản sử dụng

- **Nguồn dữ liệu:** [`VinAIResearch/PhoNER_COVID19`](https://github.com/VinAIResearch/PhoNER_COVID19) (commit `9af190aa76adcfad0a2d14fab9bcab2b252c9c2e`), gồm 10 loại thực thể (`PATIENT_ID`, `NAME`, `AGE`, `GENDER`, `JOB`, `LOCATION`, `ORGANIZATION`, `SYMPTOM_AND_DISEASE`, `DATE`, `TRANSPORTATION`).
- **Tập word-level (`data/PhoNER_COVID19/data/word/`):** Train `5.027` câu (`5.241` từ duy nhất, 20 nhãn BIO/O, không có `I-GENDER`), Dev `2.000` câu, Test `3.000` câu (`11.735` thực thể gold).
- **Tập syllable-level (`data/PhoNER_COVID19/data/syllable/`):** cùng kích thước câu (`5.027 / 2.000 / 3.000`), 21 nhãn BIO/O (gồm `I-GENDER`).
- **Điều khoản:** Dữ liệu VinAI chỉ dùng cho nghiên cứu/giáo dục, không phân phối lại split gốc hoặc raw predictions dưới dạng gốc hay chỉnh sửa. Xem [README gốc của VinAI](https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e/README.md).
- **Trích dẫn:**
  - *PhoNER_COVID19:* Thinh Hung Truong, Mai Hoang Dao, Dat Quoc Nguyen (2021). COVID-19 Named Entity Recognition for Vietnamese. *NAACL-HLT*, pp. 2146–2153. DOI: `10.18653/v1/2021.naacl-main.173`.
  - *PhoBERT:* Dat Quoc Nguyen, Anh Tuan Nguyen (2020). PhoBERT: Pre-trained language models for Vietnamese. *Findings of EMNLP*, pp. 1037–1042.

## 2. Các mô hình và phạm vi tự cài đặt

| Nhóm mô hình | Cách tiếp cận | Thành phần tự viết | Thư viện / Pretrained |
|---|---|---|---|
| **BiLSTM–CRF (Word & Syllable)** | Huấn luyện từ đầu (`842.840` tham số Word Full; `765.400` No Char; `715.508` Syllable Full) | Linear-chain CRF (forward, log-partition, NLL loss, Viterbi, ràng buộc BIO), dataset, ablation, chiếu tọa độ âm tiết | `PyTorch` (`Embedding`, `Conv1d`, `LSTM`, `AdamW`) |
| **PhoBERT-base v1** (`base_v1_seed42_r01`) | Tinh chỉnh mô hình tiền huấn luyện (`135.013.652` tham số) | Căn chỉnh first-subword, cửa sổ trượt một chủ sở hữu (`max_length=256`, `doc_stride=64`), khôi phục nhãn cấp từ | `vinai/phobert-base` (revision `01daacda68afe13d83023d16ec647239e344a1e6`, MIT), `transformers==4.57.6` |
| **Shared Evaluator** | Bộ chấm và đối chiếu dùng chung | Strict IOB2 parser, kiểm tra hợp lệ BIO, phân tích 5 nhóm lỗi, OOV chuẩn hóa, đối chiếu `sentence_ids_fingerprint`, xuất TensorBoard | `seqeval==1.2.2`, `matplotlib`, `tensorboard` |
| **LLM Few-Shot** (mở rộng) | Suy luận 5-shot cục bộ (`v3_text_span_schema`, chỉ lấy ví dụ từ train) | Bộ chọn 5 ví dụ phủ đủ 10 nhãn (`<=35` token), parser JSON khớp span theo biên từ, URL guard chỉ cho phép `localhost` | `Qwen/Qwen2.5-1.5B-Instruct` (`hf_transformers` FP16) & `qwen2.5:7b` (`Ollama` Q4_K_M) |

## 3. Cấu trúc project

```text
project/
├── .gitignore
├── README.md
├── pyproject.toml                 # Metadata package & cấu hình pytest
├── requirements.txt               # Danh sách dependencies trực tiếp và `-e .`
├── configs/
│   ├── bilstm_crf/                # default.yaml, syllable_full.yaml
│   ├── phobert/                   # default.yaml
│   └── llm/                       # qwen25_1p5b_fp16.yaml, qwen25_7b_ollama.yaml
├── src/ner/
│   ├── models/
│   │   ├── bilstm_crf/            # BiLSTM-CRF, Char CNN, syllable_eval.py
│   │   ├── phobert/               # PhoBERT alignment, trainer, evaluator, io_utils
│   │   └── llm/                   # Few-shot prompt, parser và runner (HF / Ollama)
│   └── evaluation/                # Evaluator chung, OOV, biểu đồ và xuất TensorBoard
├── notebooks/
│   ├── bilstm_crf/                # 01..07 (gồm Word vs Syllable ở notebook 07)
│   ├── phobert/                   # 01..05
│   ├── llm/                       # 01_few_shot_ner.ipynb
│   └── comparison/                # 01_model_comparison.ipynb
├── tests/                         # Unit và integration tests theo từng module
├── handover/                      # Manifest provenance và file đối chiếu chỉ số
├── results/                       # Kết quả đánh giá JSON tổng hợp (raw JSONL giữ local)
├── runs/                          # TensorBoard logs (live/ và retrospective/)
├── data/                          # Dataset PhoNER_COVID19 cục bộ (gitignored)
└── checkpoints/                   # Weights và tokenizer cục bộ (gitignored)
```

## 4. Cài đặt môi trường

Yêu cầu Python `>= 3.10`. File [`requirements.txt`](requirements.txt) khai báo trực tiếp toàn bộ thư viện cho mô hình, notebook và kiểm thử cùng dòng `-e .`:

- **Nếu máy đã có PyTorch CUDA (`>= 2.6.0`):**
  ```powershell
  python -m pip install -r requirements.txt
  python -m pip check
  ```
- **Nếu cài trên máy chỉ có CPU** (tránh tải wheel CUDA dung lượng lớn): cài PyTorch CPU trước rồi cài phần còn lại:
  ```powershell
  python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6.0"
  python -m pip install -r requirements.txt
  python -m pip check
  ```
- Lưu ý: Cần `torch>=2.6.0` để nạp `pytorch_model.bin` của `vinai/phobert-base` an toàn trước lỗ hổng CVE-2025-32434.
- Nếu chạy nhánh LLM `Qwen2.5-7B`: cài [Ollama](https://ollama.com/) cục bộ và tải model `ollama pull qwen2.5:7b` trước khi chạy server tại `http://localhost:11434`.

## 5. Chuẩn bị dữ liệu và checkpoints

1. **Dataset:** Tải bộ `PhoNER_COVID19` từ [repository chính thức của VinAI](https://github.com/VinAIResearch/PhoNER_COVID19/tree/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e) (không phân phối bản sao qua GitHub Release theo điều khoản VinAI). Đặt vào `data/PhoNER_COVID19/data/word/` (`{train,dev,test}_word.json`) và `data/PhoNER_COVID19/data/syllable/` (`{train,dev,test}_syllable.json`).
   - Trên Windows, nếu dữ liệu word-level dùng xuống dòng CRLF, giữ nguyên bản gốc và tạo bản sao LF tại `data/PhoNER_COVID19/data/word_lf/` (trình tự các notebook PhoBERT tự động chọn `word_lf/` nếu có và vẫn giữ nguyên kiểm tra SHA-256: `train=0686f295...`, `dev=64ce7daa...`, `test=5a10741c...`).
2. **PhoBERT Release checkpoint (`phobert-v1-seed42-r01`):** Tải từ GitHub Release [`phobert-v1-seed42-r01`](https://github.com/congacdum/NERD_TIENG_VIET/releases/tag/phobert-v1-seed42-r01) bằng trình duyệt hoặc GitHub CLI (`gh release download phobert-v1-seed42-r01 --repo congacdum/NERD_TIENG_VIET --pattern "phobert_base_v1_seed42_r01_checkpoint_release.zip"`):
   - File: `phobert_base_v1_seed42_r01_checkpoint_release.zip` (`453.492.425` bytes)
   - Archive SHA-256: `dc1e27283e027892e1bf0ed32df1e289d15bca31ce878643f84ed6157a6f80ed`
   - Giải nén tại project root để có `checkpoints/phobert/official_test_selection.json`, `checkpoints/phobert/base_v1_seed42_r01/best.pt` (SHA-256: `a1411c2aea87bcd62a111f480109cd3e29a963e1498d0645fd10395d9c165999`) và `tokenizer/` (bundle SHA-256: `23fea9796e1b6c8f7a32ac260ccd9c8ac2aa32878c35ee122d45dd6e19fc6583`).
3. **Research Release (`v1.0-research`):** Tải `training_and_tensorboard_artifacts.zip` (`10.914` bytes, SHA-256: `dee6afeced49372a58716042b48c79beaa764385e095909cf0b93ceffeb6b12a`) và `SHA256SUMS.txt` từ [`v1.0-research`](https://github.com/congacdum/NERD_TIENG_VIET/releases/tag/v1.0-research) (hoặc chạy `gh release download v1.0-research --repo congacdum/NERD_TIENG_VIET`), kiểm tra checksum và giải nén vào project root để khôi phục `checkpoints/bilstm_crf/*/{training_summary.json,validation_metrics.json}` và `runs/{live,retrospective}/`.
4. **BiLSTM–CRF checkpoints (`best.pt`):** Các file `best.pt` không đưa lên GitHub Release do nhúng trực tiếp vocabulary `train` trích từ `PhoNER_COVID19`. Sau khi tải dataset VinAI, có thể huấn luyện lại nhanh trong mục 6 dưới đây (~10–15 phút trên GPU) để tái tạo `checkpoints/bilstm_crf/{full,no_char,syllable_full_seed42}/best.pt`.
5. **LLM cục bộ (tùy chọn cho nhánh few-shot):** Tải `Qwen/Qwen2.5-1.5B-Instruct` (revision `fb163acb387a011a0cd205b259aa1b253299a05d`) từ Hugging Face và chạy `ollama pull qwen2.5:7b` nếu chạy với Ollama local.

## 6. Kiểm thử, suy luận và huấn luyện

**Chạy toàn bộ test suite (chế độ offline):**

```powershell
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
python -m pytest -q
```

**Chạy suy luận trên câu mẫu:**

```powershell
# BiLSTM-CRF (đầu vào đã tách từ bằng dấu `_`)
python -B -m ner.models.bilstm_crf.predict --checkpoint checkpoints/bilstm_crf/full/best.pt --text "Bệnh_nhân ở Hà_Nội ." --device cpu --json

# PhoBERT (offline)
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
python -B -m ner.models.phobert.predict --checkpoint checkpoints/phobert/base_v1_seed42_r01/best.pt --text "Bệnh_nhân ở Hà_Nội ." --device cpu --json
```

**Huấn luyện và tái tạo `predictions.jsonl` / `best.pt` sau khi clone mới:**

```powershell
# 1. Huấn luyện 3 biến thể BiLSTM-CRF khi chưa có best.pt
python -m ner.models.bilstm_crf.trainer --config configs/bilstm_crf/default.yaml --output-dir checkpoints/bilstm_crf/full
python -m ner.models.bilstm_crf.trainer --config configs/bilstm_crf/default.yaml --set use_char_cnn=false --output-dir checkpoints/bilstm_crf/no_char
python -m ner.models.bilstm_crf.trainer --config configs/bilstm_crf/syllable_full.yaml --data-dir data/PhoNER_COVID19/data/syllable --output-dir checkpoints/bilstm_crf/syllable_full_seed42 --tb-logdir runs/live/bilstm_crf_syllable_full_seed42

# 2. Tái tạo predictions cục bộ (cần nếu nhấn Run All trên fresh clone)
python -m ner.models.bilstm_crf.evaluate --checkpoint checkpoints/bilstm_crf/full/best.pt --data-file data/PhoNER_COVID19/data/word/test_word.json --output-dir results/bilstm_crf/full/test
python -m ner.models.bilstm_crf.evaluate --checkpoint checkpoints/bilstm_crf/no_char/best.pt --data-file data/PhoNER_COVID19/data/word/test_word.json --output-dir results/bilstm_crf/no_char/test
python -m ner.models.bilstm_crf.evaluate --checkpoint checkpoints/bilstm_crf/syllable_full_seed42/best.pt --data-file data/PhoNER_COVID19/data/syllable/test_syllable.json --output-dir results/bilstm_crf/syllable_full_seed42/test
python -m ner.models.bilstm_crf.syllable_eval
python -m ner.models.phobert.evaluate --checkpoint checkpoints/phobert/base_v1_seed42_r01/best.pt --split dev --output-dir results/phobert/base_v1_seed42_r01/dev

# 3. Chấm với Shared Evaluator hoặc chạy lại LLM few-shot
python -B -m ner.evaluation.cli evaluate --official-split data/PhoNER_COVID19/data/word/test_word.json --predictions results/bilstm_crf/full/test/predictions.jsonl --model-id bilstm_crf_char_cnn_seed42 --config-id full --split-name "official test" --output-metrics results/bilstm_crf/full/test/eval_check.json
python -B -m ner.models.llm.runner --config configs/llm/qwen25_7b_ollama.yaml --subset-file handover/llm/fresh_subset_100_spec.json --output-dir results/llm/qwen25_7b_ollama/fresh_subset_100_rerun
```

## 7. Kết quả thực nghiệm chính

Các bảng dưới đây đọc từ các tệp artifact thực tế và giữ tách biệt từng tập đánh giá.

### A. Tập test chính thức (word-level, 3.000 câu, 11.735 thực thể gold, `seqeval` strict IOB2)

| Mô hình | Precision | Recall | Test Micro F1 | Correct / Pred / Gold | Tham số |
|---|---:|---:|---:|---:|---:|
| BiLSTM–CRF (No Char CNN) | 0.9083 | 0.8817 | **0.8948** | 10.347 / 11.392 / 11.735 | 765.400 |
| BiLSTM–CRF (Full + Char CNN) | 0.9392 | 0.9111 | **0.9250** | 10.692 / 11.384 / 11.735 | 842.840 |
| PhoBERT-base v1 (`base_v1_seed42_r01`) | 0.9481 | 0.9525 | **0.9503** | 11.178 / 11.790 / 11.735 | 135.013.652 |

### B. Tập dev và OOV (word-level, 2.000 câu, 820 thực thể OOV gold theo 5.241 từ tập train)

| Mô hình | Dev Micro F1 | Dev OOV Correct / Pred / Gold | Dev OOV F1 |
|---|---:|---:|---:|
| BiLSTM–CRF (No Char CNN) | 0.9048 | 582 / 805 / 820 | **71.63%** |
| BiLSTM–CRF (Full + Char CNN) | 0.9290 | 637 / 755 / 820 | **80.89%** |
| PhoBERT-base v1 (CPU FP32) | 0.9587 | 743 / 801 / 820 | **91.67%** |

### C. So sánh mức từ và mức âm tiết (BiLSTM–CRF Full, `seed=42`)

Do hai bộ dữ liệu gốc VinAI có 14/3.000 câu test khác nhẹ ranh giới thực thể gold giữa cấp từ và cấp âm tiết (và 1/2.000 câu dev lệch cách tách token), kết quả được đối chiếu theo cả 3 góc nhìn:

| Thiết lập đánh giá | Word-level Full | Syllable-level Full | Chênh lệch (Syl − Word) |
|---|---:|---:|---:|
| Native split (`test_word` vs `test_syllable`, 11.735 gold) | **0.9250** (`10.692/11.384`) | **0.9244** (`10.712/11.440`) | `-0.05` điểm % |
| Tọa độ âm tiết chung (cả `3.000` câu test) | **0.9243** (`10.685/11.384`) | **0.9244** (`10.712/11.440`) | `+0.01` điểm % |
| Tập con khớp hoàn toàn gold (`2.986` câu, 11.640 gold) | **0.9250** (`10.607/11.295`) | **0.9242** (`10.622/11.346`) | `-0.07` điểm % |
| Dev OOV (vocab train riêng) | **0.8089** (`637/755/820`) | **0.8301** (`447/513/564`) | Số thực thể OOV giảm `31,2%` |
| Common Dev OOV (`1.999` câu, 563 OOV theo `train_syllable`) | **0.8207** (`444/519/563`) | **0.8298** (`446/512/563`) | `+0.91` điểm % |

Trên tập `dev`, `Syllable Full` (`715.508` tham số, vocab `3.967`, `21` nhãn) đạt F1 `93.07%` ở epoch 12 so với `92.90%` của `Word Full` (`842.840` tham số, vocab `5.243`, `20` nhãn).

### D. Thử nghiệm mở rộng LLM Few-Shot (5-shot trên tập con 100 câu phân tầng)

**Tập chẩn đoán (`diagnostic_subset_100`, `seed=42`, 358 thực thể gold):**

| Mô hình (cùng `sentence_ids`) | Precision | Recall | Micro F1 | Correct / Pred / Gold |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B (bản lỗi `stop_strings=["\n"]`) | 0.1013 | 0.0223 | **0.0366** | 8 / 79 / 358 |
| Qwen2.5-1.5B FP16 (`v3_text_span_schema`) | 0.5794 | 0.5810 | **0.5802** | 208 / 359 / 358 |
| Qwen2.5-7B Ollama (`Q4_K_M`, JSON Schema) | 0.5197 | 0.7374 | **0.6097** | 264 / 508 / 358 |
| BiLSTM–CRF (No Char CNN) | 0.8895 | 0.8771 | **0.8833** | 314 / 353 / 358 |
| BiLSTM–CRF (Full + Char CNN) | 0.9534 | 0.9134 | **0.9330** | 327 / 343 / 358 |
| PhoBERT-base v1 | 0.9501 | 0.9581 | **0.9541** | 343 / 361 / 358 |

**Tập đánh giá mới (`fresh_subset_100`, `seed=43`, không trùng tập chẩn đoán, 423 thực thể gold):**

| Mô hình (cùng `sentence_ids`) | Precision | Recall | Micro F1 | Độ trễ TB / câu |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B FP16 (`v3_text_span_schema`) | 0.5708 | 0.6005 | **0.5853** | `7.9590s` (`1` câu bị cắt cụt) |
| Qwen2.5-7B Ollama (`Q4_K_M`, JSON Schema) | 0.5731 | 0.7139 | **0.6358** | `4.5046s` (`1` câu bị cắt cụt) |
| BiLSTM–CRF (No Char CNN) | 0.9095 | 0.8794 | **0.8942** | — |
| BiLSTM–CRF (Full + Char CNN) | 0.9372 | 0.9173 | **0.9271** | — |
| PhoBERT-base v1 | 0.9577 | 0.9645 | **0.9611** | — |

Hai biến thể Qwen sử dụng backend và độ chính xác khác nhau (`hf_transformers` FP16 vs Ollama `Q4_K_M`), nên khác biệt về tốc độ và F1 không chỉ xuất phát từ số lượng tham số.

## 8. Notebooks và TensorBoard

Mở trực tiếp các notebook trong VS Code hoặc JupyterLab từ project root (`python -m jupyterlab`). Tất cả **14 notebook** đã được lưu sẵn outputs (bảng và biểu đồ) để xem ngay mà không cần chạy lại. Khi muốn tự thực thi lại (`Restart Kernel and Run All`), chọn kernel Python tương thích đã chạy `pip install -r requirements.txt` (trên máy phát triển dùng `Python 3.13 - Vietnamese NER (CUDA)`) và bảo đảm đã chuẩn bị đủ dataset/predictions cục bộ ở mục 5–6; toàn bộ notebook mặc định đặt `RUN_TRAINING = False` và `RUN_INFERENCE = False` nên chỉ đọc artifacts đã lưu và không retrain hay chạy lại Qwen:

- `notebooks/bilstm_crf/01`..`07`: Khảo sát dữ liệu, kiến trúc BiLSTM–CRF, huấn luyện, đánh giá test, ablation Character CNN, phân tích lỗi/OOV và so sánh word vs syllable (`07`).
- `notebooks/phobert/01`..`05`: Khảo sát subword BPE, căn chỉnh `-100` & cửa sổ trượt, lịch sử huấn luyện AMP, đánh giá test và phân tích 4 nhóm lỗi/OOV.
- `notebooks/llm/01_few_shot_ner.ipynb`: Prompt, parser `v3_text_span_schema`, đối chiếu lỗi `stop_strings` cũ, tập chẩn đoán 100 và tập mới 100.
- `notebooks/comparison/01_model_comparison.ipynb`: Tổng hợp các bảng đối chiếu tách riêng giữa các mô hình.

Xem log TensorBoard từ root project (mặc định tại `http://localhost:6006`):

```powershell
python -m tensorboard.main --logdir runs
```

Lưu ý: `runs/live/bilstm_crf_syllable_full_seed42/` là log ghi trực tiếp trong lúc huấn luyện mô hình syllable, còn 3 thư mục trong `runs/retrospective/` (`bilstm_crf_full`, `bilstm_crf_no_char`, `phobert_base_v1`) được chuyển đổi hồi cứu từ `training_summary.json` lịch sử (kèm `RETROSPECTIVE_NOTICE.txt`).

## 9. Hạn chế và khai báo sử dụng AI

- **Hạn chế:** Các mô hình chính mới chạy với một random seed (`seed=42`, chưa kiểm định ý nghĩa thống kê qua nhiều seed). Thí nghiệm ablation Character CNN thay đổi đồng thời số tham số (`842.840` vs `765.400`). Hai biến thể Qwen chỉ đánh giá trên 2 tập con 100 câu thay vì toàn bộ 3.000 câu test. Bộ dữ liệu gốc có một số câu lặp giữa các split (`train` lặp nội bộ 3 lần, `train∩test=1`, `dev∩test=1`) và PhoBERT dùng Linear head nên vẫn tồn tại `85` chuyển tiếp BIO không hợp lệ trên tập test.
- **Khai báo AI:** Code và tài liệu trong đồ án có sử dụng công cụ lập trình hỗ trợ bằng AI để viết unit test, chuẩn hóa evaluator, xử lý lỗi parser LLM và biên tập tài liệu; toàn bộ mô hình, mã nguồn, checksum và số liệu đều được chạy kiểm chứng trực tiếp trên máy cục bộ.
