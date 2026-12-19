<div align="center">

<p>
  <img src="docs/assets/hero_banner.png" alt="Vietnamese Named Entity Recognition — BiLSTM-CNN-CRF, PhoBERT-base v1, Local Qwen2.5 Few-Shot" width="100%">
</p>

<h1>Vietnamese NER trên PhoNER_COVID19</h1>

<p>
  Đồ án môn Học sâu (Deep Learning) — Đề tài 7: So sánh BiLSTM–CNN–CRF tự cài đặt, PhoBERT-base v1 Fine-Tuning và Local LLM Few-Shot
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.6+">
  <img src="https://img.shields.io/badge/Transformers-4.57.6-0F172A?style=flat-square" alt="Transformers 4.57.6">
  <img src="https://img.shields.io/badge/Streamlit-Local%20Demo-2563EB?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit Local Demo">
  <img src="https://img.shields.io/badge/Protocol-IOB2%20Strict%20(%E2%89%A1%20seqeval)-0D9488?style=flat-square" alt="IOB2 Strict">
</p>

<p>
  <a href="#overview">Tổng quan</a> ·
  <a href="#architecture">Kiến trúc</a> ·
  <a href="#results">Kết quả</a> ·
  <a href="#demo">Demo</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="docs/REPRODUCIBILITY.md">Tái lập</a> ·
  <a href="docs/ARTIFACTS.md">Artifacts</a> ·
  <a href="https://github.com/congacdum/NERD_TIENG_VIET/releases/tag/v1.0-research">Release v1.0</a>
</p>

</div>

<table width="100%">
  <tr>
    <td align="center" width="25%">
      <h3>95,03%</h3>
      <strong>PhoBERT-base v1</strong><br>
      <sub>Test Micro F1 · Macro 92,94% · Test OOV 90,11%</sub>
    </td>
    <td align="center" width="25%">
      <h3>92,50%</h3>
      <strong>BiLSTM–CNN–CRF (Full)</strong><br>
      <sub>Tự cài đặt CRF · 0 vi phạm BIO · 842.840 tham số</sub>
    </td>
    <td align="center" width="25%">
      <h3>+3,02 đpt</h3>
      <strong>Character CNN Ablation</strong><br>
      <sub>Test Micro F1 tăng từ 89,48% → 92,50%</sub>
    </td>
    <td align="center" width="25%">
      <h3>+10,52 đpt</h3>
      <strong>Cải thiện Test OOV F1</strong><br>
      <sub>71,76% → 82,28% (NAME OOV: 31,17% → 82,14%)</sub>
    </td>
  </tr>
</table>

---

<a id="overview"></a>
## 1. Tổng quan nghiên cứu

Nhận dạng thực thể có tên (Named Entity Recognition — NER) tiếng Việt là bài toán gán nhãn chuỗi IOB2 cho từng token và trích xuất các thực thể thuộc 10 lớp chuyên miền y tế trên bộ dữ liệu chuẩn [PhoNER_COVID19](https://github.com/VinAIResearch/PhoNER_COVID19).

Ba thách thức nổi bật của bài toán gồm ranh giới từ ghép tiếng Việt (nối bằng `_`), tỷ lệ từ ngoài từ điển (OOV) cao ở tên riêng và mã định danh, cùng sự mất cân bằng lớn giữa các lớp (`LOCATION` chiếm 37,8% tập test, trong khi `JOB` chỉ chiếm 1,5%).

Dự án triển khai, kiểm chứng và đối chiếu ba hướng tiếp cận trên cùng một bộ đánh giá dùng chung (Shared Evaluator, chuẩn IOB2 strict khớp `seqeval==1.2.2` với sai số ≤ 10⁻¹²) xoay quanh bốn câu hỏi nghiên cứu:

- **RQ1 — Hiệu năng kiến trúc:** Khoảng cách thực nghiệm giữa mô hình chuỗi tự cài đặt (BiLSTM–CNN–CRF), mô hình tiền huấn luyện (PhoBERT-base v1) và mô hình ngôn ngữ lớn cục bộ (Qwen2.5 5-shot) là bao nhiêu?
- **RQ2 — Tác động nhánh ký tự và OOV:** Bổ sung nhánh Character CNN cải thiện hiệu năng tổng thể và năng lực nhận diện thực thể OOV như thế nào?
- **RQ3 — Mức từ vs. Mức âm tiết:** Khi loại bỏ khác biệt ranh giới dữ liệu giữa hai cấp biểu diễn, mức âm tiết có vượt trội mức từ không và đánh đổi tài nguyên ra sao?
- **RQ4 — Bản chất lỗi và suy luận Few-Shot:** Các mô hình mắc những nhóm lỗi nào (ranh giới, loại thực thể, vi phạm BIO, dự đoán dư) và vì sao LLM 5-shot còn khoảng cách lớn so với mô hình có giám sát?

<a id="architecture"></a>
## 2. Kiến trúc, Siêu tham số & Môi trường huấn luyện

<p align="center">
  <img src="docs/assets/architecture_overview.png" alt="Sơ đồ kiến trúc khái niệm 3 hướng tiếp cận và Shared Evaluator" width="100%">
</p>

### Phạm vi tự cài đặt và thư viện nền tảng

| Thành phần | Phần nhóm tự cài đặt | Thư viện / Mô hình nền tảng |
| :--- | :--- | :--- |
| BiLSTM–CNN–CRF *(Word & Syllable)* | Linear-chain CRF (Forward, log-partition, NLL, Viterbi, mặt nạ ràng buộc BIO −∞, kiểm chứng vét cạn và sai phân hữu hạn), Character CNN có che padding, thí nghiệm ablation và phép chiếu tọa độ âm tiết | PyTorch (`Embedding`, `Conv1d`, `LSTM`, `Linear`, `AdamW`) |
| PhoBERT-base v1 *(Full Fine-Tuning)* | Căn chỉnh First-Subword Labeling (`-100` độc lập `attention_mask=1`), Single-Window Supervision (`max_length=256`, `doc_stride=64`, xác nhận 0 câu vượt 254 subword), gộp dự đoán cấp từ, vòng lặp huấn luyện AMP FP16 | `vinai/phobert-base` (MIT), `transformers==4.57.6` |
| Shared Evaluator | Trích xuất span IOB2 strict, phát hiện vi phạm chuyển tiếp BIO (không âm thầm sửa nhãn), phân loại 5 nhóm lỗi loại trừ lẫn nhau, ma trận nhầm lẫn, OOV F1 chuẩn hóa, khóa `sentence_ids_fingerprint` | `seqeval==1.2.2`, `matplotlib`, `tensorboard` |
| Local LLM Few-Shot *(Mở rộng)* | Bộ chọn 5 ví dụ train phủ đủ 10 lớp (≤ 35 token), prompt đóng băng `v3_text_span_schema`, parser JSON-sang-BIO khớp theo biên từ, hàng rào URL chỉ cho phép `localhost` | `Qwen/Qwen2.5-1.5B-Instruct` (HF FP16), `qwen2.5:7b` (Ollama Q4_K_M) |

### Kiến trúc chi tiết BiLSTM–CNN–CRF và Quy mô tham số

Nhánh BiLSTM–CNN–CRF sử dụng word embedding 100 chiều, ghép nối với đặc trưng ký tự từ character embedding 32 chiều qua tầng `Conv1d` (64 bộ lọc, `kernel_size=3`, `padding=1`, ReLU và max-pooling có che padding), sau đó đi qua 1 tầng BiLSTM hai chiều (`hidden_dim=128` mỗi chiều, 256 chiều đầu ra), tầng chiếu tuyến tính và tầng CRF có mặt nạ ràng buộc BIO.

| Mô hình | Cấp biểu diễn | Tham số huấn luyện | Thời gian huấn luyện (đã xác minh) | Ghi chú cấu hình |
| :--- | :--- | ---: | :--- | :--- |
| BiLSTM–CRF (No Char) | Word-level | 765.400 | 566,83 s (~9,45 phút) | Không nhánh ký tự (+420 buffer mặt nạ CRF boolean) |
| BiLSTM–CNN–CRF (Full) | Word-level | 842.840 | 576,83 s (~9,61 phút) | Tăng 77.440 tham số (+10,12%) so với No Char |
| BiLSTM–CNN–CRF (Syllable) | Syllable-level | 715.508 | 799,73 s (~13,33 phút) | Giảm 15,1% tham số so với Word Full (+462 buffer CRF) |
| PhoBERT-base v1 | Word-level (BPE) | 135.013.652 | Không ghi nhận trong log | Fine-tune toàn bộ trọng số + linear head (không CRF) |

### Thiết lập siêu tham số huấn luyện

Các giá trị dưới đây được đối chiếu trực tiếp từ `configs/bilstm_crf/default.yaml`, `configs/bilstm_crf/syllable_full.yaml`, `configs/phobert/default.yaml` và các tệp `training_summary.json` đã xác minh.

| Siêu tham số | BiLSTM–CRF (3 biến thể) | PhoBERT-base v1 |
| :--- | :--- | :--- |
| Optimizer | AdamW (`weight_decay=0.01`) | AdamW (`weight_decay=0.01`, no-decay cho bias & LayerNorm) + linear warmup 0,1 |
| Learning rate | 1e-3 | 3e-5 |
| Batch size | 32 | 16 (train) / 32 (eval) |
| Dropout | 0,3 | 0,1 |
| Gradient clipping | 5,0 | 1,0 |
| Maximum epochs | 12 (chọn tốt nhất tại epoch 12) | 10 (dừng sớm ở epoch 8, chọn tốt nhất tại epoch 5) |
| Early stopping patience | 3 | 3 |
| Random seed | 42 | 42 |
| Precision | FP32 (CUDA) | FP16 AMP (train) / FP32 CPU (đánh giá chính thức) |

**Phân biệt hai môi trường thực thi:**
- Môi trường cục bộ (Windows, NVIDIA GeForce RTX 4060 Laptop 8 GB VRAM, Python 3.13.7, PyTorch 2.14.1+cu130, CUDA 13.0): dùng để huấn luyện 3 biến thể BiLSTM–CRF, suy luận LLM cục bộ và vận hành giao diện Streamlit.
- Môi trường Kaggle (NVIDIA Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, FP16 AMP): dùng để huấn luyện PhoBERT-base v1; log huấn luyện không lưu tổng thời gian đồng hồ nên không ước lượng.

<a id="results"></a>
## 3. Kết quả thực nghiệm

> [!IMPORTANT]
> Mọi số liệu được trích trực tiếp từ các artifact đã xác minh trong `results/` và `handover/`. Không so sánh gộp giữa tập test chính thức (3.000 câu), tập chẩn đoán LLM (`diagnostic_subset_100`, seed 42) và tập đánh giá LLM độc lập (`fresh_subset_100`, seed 43).

### 3.1. Official Test Benchmark (3.000 câu, 11.735 thực thể gold)

| Mô hình | Precision | Recall | Micro F1 | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| BiLSTM–CRF (No Char) | 90,83% | 88,17% | 89,48% | 83,70% |
| BiLSTM–CNN–CRF (Full) | 93,92% | 91,11% | 92,50% | 88,53% |
| **PhoBERT-base v1** | **94,81%** | **95,25%** | **95,03%** | **92,94%** |

<sub>Macro F1 được tính trực tiếp từ F1 gốc đầy đủ độ chính xác trên cả 10 lớp thực thể.</sub>

<p align="center">
  <img src="docs/assets/official_test_results.png" alt="Kết quả official test tổng thể và F1 trên 10 loại thực thể" width="100%">
</p>

Trên từng lớp thực thể, PhoBERT-base v1 vượt trội rõ nhất so với BiLSTM–CNN–CRF (Full) ở lớp hiếm giàu ngữ cảnh `JOB` (74,59% vs. 56,63%, chênh +17,96 đpt) và `SYMPTOM_AND_DISEASE` (89,31% vs. 82,49%, chênh +6,82 đpt). So với BiLSTM–CRF (No Char), cấu hình BiLSTM–CNN–CRF (Full) tăng mạnh nhất ở `NAME` (67,06% → 89,71%, tăng +22,65 đpt) và `TRANSPORTATION` (86,77% → 94,93%, tăng +8,16 đpt).

<details>
<summary><strong>Xem bảng F1 chi tiết theo 10 loại thực thể (Official Test — 3.000 câu)</strong></summary>

<br>

| Loại thực thể | Support | BiLSTM–CRF (No Char) | BiLSTM–CNN–CRF (Full) | PhoBERT-base v1 |
| :--- | :---: | :---: | :---: | :---: |
| `AGE` | 582 | 94,31% | 95,45% | **96,39%** |
| `DATE` | 1.654 | 96,63% | 97,99% | **98,65%** |
| `GENDER` | 462 | 91,46% | 93,29% | **97,29%** |
| `JOB` | 173 | 55,26% | 56,63% | **74,59%** |
| `LOCATION` | 4.441 | 89,65% | 92,42% | **95,19%** |
| `NAME` | 318 | 67,06% | 89,71% | **93,88%** |
| `ORGANIZATION` | 771 | 81,14% | 84,59% | **89,29%** |
| `PATIENT_ID` | 2.005 | 94,79% | 97,83% | **98,11%** |
| `SYMPTOM_AND_DISEASE` | 1.136 | 79,92% | 82,49% | **89,31%** |
| `TRANSPORTATION` | 193 | 86,77% | 94,93% | **96,68%** |

</details>

### 3.2. Character CNN Ablation, Dev F1 & Đánh giá OOV

| Mô hình | Dev F1 | Dev OOV F1 (820 gold) | Test OOV F1 (1.482 gold) | Vi phạm BIO (Test) |
| :--- | :---: | :---: | :---: | :---: |
| BiLSTM–CRF (No Char) | 90,48% | 71,63% | 71,76% | 0 |
| BiLSTM–CNN–CRF (Full) | 92,90% | 80,89% | 82,28% | 0 |
| **PhoBERT-base v1** | **95,87%*** | **91,67%** | **90,11%** | 85 *(74 câu)* |

<sub>*PhoBERT-base v1 đạt 95,86% Dev F1 khi huấn luyện FP16 ở epoch 5 và 95,87% khi đánh giá lại ở FP32 trên CPU. Tập OOV được xác định theo từ điển 5.241 từ của <code>train_word</code> (không tính <code>&lt;PAD&gt;/&lt;UNK&gt;</code>).</sub>

<p align="center">
  <img src="docs/assets/oov_comparison.png" alt="So sánh Dev OOV F1 và Test OOV F1 trên các lớp OOV cao" width="100%">
</p>

So với BiLSTM–CRF (No Char), cấu hình BiLSTM–CNN–CRF (Full) tăng +3,02 đpt Test Micro F1 (+3,37% tương đối), +9,26 đpt Dev OOV F1 và +10,52 đpt Test OOV F1. Trên tập Test OOV, mức cải thiện rõ nhất xuất hiện ở `NAME` (31,17% → 82,14%, +50,97 đpt) và `TRANSPORTATION` (82,12% → 91,89%, +9,77 đpt).

Cải thiện ở `NAME` và `TRANSPORTATION` có thể liên quan đến đặc trưng hình thái ở mức ký tự (chữ hoa, số hiệu mã hoặc chuyến bay). Tuy nhiên, do nhánh Character CNN đồng thời làm tăng thêm 77.440 tham số (+10,12%) và thí nghiệm mới chạy với một seed (42), chưa thể khẳng định tách biệt hoàn toàn tác động của đặc trưng ký tự khỏi dung lượng mô hình.

### 3.3. So sánh Mức từ vs. Mức âm tiết (BiLSTM–CNN–CRF, seed 42)

Do hai phiên bản dữ liệu gốc của VinAI có 14/3.000 câu test khác nhau về ranh giới thực thể gold giữa cấp từ và cấp âm tiết, kết quả được trình bày theo ba thiết lập đánh giá độc lập cùng tập Common Dev OOV:

| Thiết lập đánh giá | Word Full (842.840 params) | Syllable Full (715.508 params) | Chênh lệch (Syl − Word)* |
| :--- | :---: | :---: | :---: |
| Native split (`test_word` vs. `test_syllable`, 3.000 câu) | 92,50% | 92,44% | −0,05 đpt |
| Tọa độ âm tiết chung (3.000 câu test) | 92,43% | 92,44% | +0,01 đpt |
| Tập con khớp hoàn toàn gold (2.986 câu, 11.640 gold) | 92,50% | 92,42% | −0,07 đpt |
| Common Dev OOV (1.999 câu, 563 OOV theo `train_syllable`) | 82,07% | 82,98% | +0,91 đpt |

<sub>*Các giá trị chênh lệch được tính trực tiếp từ điểm F1 chưa làm tròn trước khi làm tròn 2 chữ số thập phân (ví dụ Native: 92,4444% − 92,4954% = −0,0510 đpt; Tập con khớp hoàn toàn gold: 92,4241% − 92,4980% = −0,0739 đpt).</sub>

Trên hệ tọa độ âm tiết chung, hai mô hình đạt hiệu năng gần tương đương (92,43% vs. 92,44% với một seed), nên không khẳng định mức âm tiết vượt trội. Lợi thế thực tế của biểu diễn mức âm tiết là giảm 15,1% tham số, thu gọn từ điển train (3.965 vs. 5.241 token, không tính `<PAD>/<UNK>`) và không phụ thuộc bộ tách từ ngoài, đánh đổi bằng độ dài chuỗi trung bình lớn hơn (36,12 vs. 28,56 token trên test).

### 3.4. Local LLM Few-Shot (`fresh_subset_100`, seed 43, 100 câu, 423 gold)

Cả 5 mô hình được đánh giá trên đúng cùng một tập con phân tầng 100 câu (`sentence_ids_fingerprint = 9989ad916d9c695f...`), tách biệt hoàn toàn với tập chẩn đoán `diagnostic_subset_100` (nơi lỗi lịch sử `stop_strings=["\n"]` khiến lần chạy đầu đạt 3,66% trước khi khắc phục lên 58,02% và 60,97%; xem [`docs/ARTIFACTS.md#llm-diagnostic`](docs/ARTIFACTS.md#llm-diagnostic)).

| Mô hình (`fresh_subset_100`) | Precision | Recall | Micro F1 | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| Qwen2.5-1.5B FP16 *(5-shot, HF local)* | 57,08% | 60,05% | 58,53% | 54,02% |
| Qwen2.5-7B *(5-shot, Ollama Q4_K_M, JSON Schema)* | 57,31% | 71,39% | 63,58% | 60,34% |
| BiLSTM–CRF (No Char) | 90,95% | 87,94% | 89,42% | 82,69% |
| BiLSTM–CNN–CRF (Full) | 93,72% | 91,73% | 92,71% | 89,73% |
| **PhoBERT-base v1** | **95,77%** | **96,45%** | **96,11%** | **94,93%** |

<p align="center">
  <img src="docs/assets/llm_fresh_subset_comparison.png" alt="So sánh Qwen2.5 5-shot với các mô hình có giám sát trên fresh_subset_100" width="100%">
</p>

<details>
<summary><strong>Xem chi tiết 5 nhóm lỗi, độ trễ và độ tin cậy parser trên fresh_subset_100</strong></summary>

<br>

| Mô hình (`fresh_subset_100`) | 5 nhóm lỗi (T / B / BT / FN / FP) | Tổng lỗi | Độ trễ TB / câu | Cắt cụt / Nhãn ngoài danh mục |
| :--- | :---: | :---: | :---: | :---: |
| Qwen2.5-1.5B FP16 | 19 / 30 / 10 / 110 / 132 | 301 | 7,96 s | 1 câu cắt cụt · 59 nhãn bị loại |
| Qwen2.5-7B Ollama (Q4_K_M) | 25 / 48 / 7 / 41 / 145 | 266 | 4,50 s | 1 câu cắt cụt · 0 nhãn bị loại |
| BiLSTM–CRF (No Char) | 12 / 12 / 3 / 24 / 10 | 61 | — | — |
| BiLSTM–CNN–CRF (Full) | 6 / 12 / 2 / 15 / 6 | 41 | — | — |
| PhoBERT-base v1 | 3 / 8 / 0 / 4 / 7 | 22 | — | — |

</details>

Lỗi dự đoán dư (FP) chiếm tỷ trọng lớn nhất ở cả hai mô hình Qwen2.5 (43,9% tổng lỗi ở 1.5B; 54,5% ở 7B), đi kèm nhầm lẫn chủ đạo `LOCATION → ORGANIZATION` (19/19 lỗi Type ở 1.5B; 21/25 ở 7B). Hiện tượng dự đoán dư có thể liên quan đến sự khác biệt giữa phạm vi nhận diện thực thể tổng quát của LLM và quy ước gán nhãn chuyên miền COVID-19 của PhoNER_COVID19, bên cạnh giới hạn của thiết lập 5-shot và hậu xử lý parser; chưa đủ căn cứ khẳng định đây là nguyên nhân duy nhất.

Do hai cấu hình Qwen2.5 khác nhau đồng thời về quy mô tham số, backend (`hf_transformers` vs. Ollama), lượng tử hóa (FP16 vs. Q4_K_M) và cơ chế ép JSON Schema, không quy toàn bộ chênh lệch về F1, độ trễ hay số nhãn ngoài danh mục cho riêng quy mô mô hình hoặc riêng JSON Schema.

### 3.5. Phân tích 5 nhóm lỗi & Vi phạm BIO (Official Test — 3.000 câu)

| Mô hình | Type | Boundary | Bound.+Type | FN | FP | Tổng lỗi | Câu đúng tuyệt đối* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BiLSTM–CRF (No Char) | 234 | 320 | 74 | 760 | 417 | 1.805 | 62,13% |
| BiLSTM–CNN–CRF (Full) | 151 | 278 | 44 | 570 | 219 | 1.262 | 70,87% |
| **PhoBERT-base v1** | **82** | **250** | **16** | **209** | **264** | **821** | **80,17%** |

Tầng CRF tự cài đặt với mặt nạ −∞ giúp BiLSTM–CRF đạt 0 vi phạm BIO trên toàn bộ 3.000 câu test. Ngược lại, PhoBERT-base v1 giải mã `argmax` độc lập theo token nên phát sinh 85 chuyển tiếp BIO bất hợp lệ, ảnh hưởng 176 token trên 74/3.000 câu (2,47%).

<sub>*Bảng trên sử dụng hệ 5 nhóm lỗi loại trừ lẫn nhau của Shared Evaluator; tỷ lệ câu đúng tuyệt đối tính theo tập span thực thể (nếu tính theo khớp chuỗi nhãn từng token ở PhoBERT là 79,93%). Riêng notebook <code>notebooks/phobert/05_error_and_oov_analysis.ipynb</code> dùng phân loại 4 nhóm tách theo từng chiều FN và FP.</sub>

<a id="demo"></a>
## 4. Giao diện Demo tương tác (Streamlit)

Ứng dụng [`app.py`](app.py) vận hành hoàn toàn cục bộ trên checkpoint thật (không hardcode kết quả, không gửi văn bản ra API ngoài) theo cơ chế Run Once – Compare Many gồm 3 trang:

1. **Nhận dạng thực thể:** Nhập câu tiếng Việt tự nhiên (tự tách từ offline bằng `pyvi` cho nhánh mức từ hoặc tách âm tiết cho BiLSTM Syllable). Chạy một lần để suy luận tuần tự các mô hình sẵn sàng (tự giải phóng VRAM PyTorch giữa các mô hình và đặt `keep_alive=0s` cho Ollama), sau đó chuyển đổi mô hình tức thì qua dropdown để xem đầy đủ 4 bước: tách token, gán nhãn BIO (đầy đủ cả `O`), tô màu thực thể trên câu gốc và bảng danh sách thực thể trích xuất.
2. **So sánh mô hình:** Đọc trực tiếp kết quả lưu trong `st.session_state` để đối chiếu song song 2–6 mô hình trên cùng câu gốc kèm bảng tổng hợp số token, số thực thể và thời gian suy luận.
3. **Kết quả thực nghiệm và kiểm chứng:** Hiển thị trực tiếp số liệu và biểu đồ từ `results/` và `handover/`, hỗ trợ tính lại chỉ số bằng `seqeval` và kiểm tra mã băm SHA-256 của checkpoint cục bộ.

<p align="center">
  <img src="docs/assets/demo_ner.png" alt="Trang Nhận dạng thực thể hiển thị đầy đủ 4 bước: tách từ, nhãn BIO, tô màu thực thể và bảng thực thể trích xuất" width="100%">
  <br>
  <sub><b>Trang 1 — Nhận dạng thực thể:</b> Hiển thị đầy đủ 4 bước từ tách từ tự động, thẻ nhãn BIO cho từng token, tô màu thực thể trên câu gốc đến bảng thực thể trích xuất.</sub>
</p>

<p align="center">
  <img src="docs/assets/demo_compare.png" alt="Trang So sánh mô hình với bảng tổng hợp và khung tô màu thực thể song song trên cùng câu gốc" width="100%">
  <br>
  <sub><b>Trang 2 — So sánh mô hình:</b> Bảng tổng hợp thời gian suy luận và đối chiếu tô màu thực thể song song trên cùng câu đầu vào không cần chạy lại suy luận.</sub>
</p>

<p align="center">
  <img src="docs/assets/demo_research.png" alt="Trang Kết quả thực nghiệm và kiểm chứng với bảng benchmark chính thức và biểu đồ F1 10 lớp" width="100%">
  <br>
  <sub><b>Trang 3 — Kết quả thực nghiệm và kiểm chứng:</b> Đọc trực tiếp artifacts nghiên cứu đã lưu và hỗ trợ kiểm chứng tính toàn vẹn.</sub>
</p>

<a id="dataset"></a>
## 5. Bộ dữ liệu PhoNER_COVID19

- Nguồn chính thức: [VinAIResearch/PhoNER_COVID19](https://github.com/VinAIResearch/PhoNER_COVID19) (pinned commit `9af190aa76adcfad0a2d14fab9bcab2b252c9c2e`).
- 10 loại thực thể: `PATIENT_ID`, `NAME`, `AGE`, `GENDER`, `JOB`, `LOCATION`, `ORGANIZATION`, `SYMPTOM_AND_DISEASE`, `DATE`, `TRANSPORTATION`.

| Cấp biểu diễn | Train | Dev | Test | Từ điển Train *(không `<PAD>/<UNK>`)* | Số nhãn BIO/O | Ghi chú nhãn |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Word-level (`word/`) | 5.027 câu (15.767 gold) | 2.000 câu (7.478 gold) | 3.000 câu (11.735 gold) | 5.241 từ | 20 | Không có `I-GENDER` (0 lần trên cả 3 tập) |
| Syllable-level (`syllable/`) | 5.027 câu | 2.000 câu | 3.000 câu | 3.965 âm tiết | 21 | Có `I-GENDER` (14 lần ở train, vd. `phụ nữ`, `đàn ông`) |

> [!NOTE]
> Theo điều khoản nghiên cứu/giáo dục của VinAI Research, repository và GitHub Releases không tái phân phối dữ liệu gốc, raw `predictions.jsonl`, `error_summary.json` chứa câu gốc hay trọng số `best.pt` của BiLSTM–CRF (do nhúng từ vựng trích từ tập train).

<a id="quick-start"></a>
## 6. Cài đặt nhanh (Quick Start)

Yêu cầu Python ≥ 3.10 và PyTorch ≥ 2.6.0. Các lệnh bên dưới dùng cú pháp PowerShell tại thư mục gốc repository. Không cần chuẩn bị đủ cả 6 mô hình chỉ để mở ứng dụng Demo — người dùng có thể chỉ khôi phục PhoBERT hoặc chỉ xem trang kết quả nghiên cứu có sẵn.

### Bước 1–3: Clone repository, tạo môi trường ảo và cài dependencies

```powershell
git clone https://github.com/congacdum/NERD_TIENG_VIET.git
cd NERD_TIENG_VIET

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Nếu máy chỉ có CPU, cài PyTorch CPU trước khi cài requirements:
# python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6.0"

python -m pip install -r requirements.txt
python -m pip check
```

### Bước 4: Tải dữ liệu `PhoNER_COVID19` đúng pinned commit

```powershell
git clone https://github.com/VinAIResearch/PhoNER_COVID19.git data/PhoNER_COVID19
git -C data/PhoNER_COVID19 checkout 9af190aa76adcfad0a2d14fab9bcab2b252c9c2e
```

Trên Windows, nếu cần huấn luyện hoặc kiểm chứng lại PhoBERT với raw SHA-256 chuẩn LF, tạo bản sao `data/PhoNER_COVID19/data/word_lf/` theo hướng dẫn tại [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) (không chỉnh sửa thư mục `word/` gốc).

### Bước 5: Chuẩn bị checkpoint hoặc model cache theo nhu cầu

| Nhóm mô hình | Yêu cầu chuẩn bị cục bộ |
| :--- | :--- |
| Xem kết quả trên Demo / Notebooks | Có sẵn trong `results/`, `handover/` và 14 notebooks; không cần tải weights. |
| PhoBERT-base v1 | Tải `phobert_base_v1_seed42_r01_checkpoint_release.zip` từ Release [`phobert-v1-seed42-r01`](https://github.com/congacdum/NERD_TIENG_VIET/releases/tag/phobert-v1-seed42-r01), kiểm tra SHA-256 trước khi giải nén. |
| 3 biến thể BiLSTM–CRF | Tự huấn luyện lại từ dữ liệu ở Bước 4 vào thư mục độc lập theo [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). |
| Qwen2.5-1.5B & Qwen2.5-7B | **Cả hai mô hình đều cần `data/PhoNER_COVID19/data/word/train_word.json`** để dựng 5 ví dụ few-shot. Ngoài ra cần tải cache HF đúng revision cho 1.5B hoặc chạy `ollama pull qwen2.5:7b` và `ollama serve` cho 7B. |

Kiểm tra SHA-256 của gói checkpoint PhoBERT đối chiếu với [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md) trước khi giải nén trên bản clone mới (không dùng lệnh ghi đè lên các artifact đang tồn tại):

```powershell
Get-FileHash -Algorithm SHA256 .\phobert_base_v1_seed42_r01_checkpoint_release.zip
# Chỉ giải nén khi thư mục checkpoints/phobert/base_v1_seed42_r01 chưa tồn tại (tránh ghi đè):
Expand-Archive -Path .\phobert_base_v1_seed42_r01_checkpoint_release.zip -DestinationPath .
```

### Bước 6: Khởi chạy giao diện Demo Streamlit (`http://localhost:8501`)

```powershell
# (Tùy chọn) Nếu sử dụng Qwen2.5-7B, mở Ollama cục bộ ở terminal riêng trước:
ollama serve

# Chạy ứng dụng Streamlit cục bộ ở chế độ Hugging Face offline:
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
python -m streamlit run app.py
```

> [!WARNING]
> Khi tái lập huấn luyện hoặc đánh giá, luôn chỉ định thư mục đầu ra riêng (`*_repro`) theo [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) để bảo vệ tuyệt đối các kết quả lịch sử trong `results/` và `handover/`.

<a id="documentation"></a>
## 7. Tài liệu & GitHub Releases

| Tài nguyên | Nội dung chính |
| :--- | :--- |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Hướng dẫn đầy đủ CPU/CUDA, tạo `word_lf/`, lệnh huấn luyện cả 4 mô hình có giám sát (kèm 5 cờ provenance PhoBERT), tái đánh giá Shared Evaluator và LLM an toàn không ghi đè. |
| [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md) | Bảng SHA-256 dataset và checkpoint, pinned revisions, chính sách phân phối, Release manifests và bảng chẩn đoán LLM ([`#llm-diagnostic`](docs/ARTIFACTS.md#llm-diagnostic)). |
| [Release `v1.0-research`](https://github.com/congacdum/NERD_TIENG_VIET/releases/tag/v1.0-research) | Chứa `training_and_tensorboard_artifacts.zip` và `SHA256SUMS.txt`. |
| [Release `phobert-v1-seed42-r01`](https://github.com/congacdum/NERD_TIENG_VIET/releases/tag/phobert-v1-seed42-r01) | Chứa checkpoint PhoBERT (`best.pt`, `tokenizer/`, `official_test_selection.json`, 453,5 MB). |

<a id="structure"></a>
## 8. Cấu trúc kho mã nguồn

```text
NERD_TIENG_VIET/
├── app.py                      # Entrypoint giao diện Streamlit (3 trang, Run Once – Compare Many)
├── .streamlit/config.toml      # Cấu hình giao diện sáng và server localhost
├── pyproject.toml              # Metadata package `ner` và cấu hình pytest
├── requirements.txt            # Dependencies trực tiếp và `-e .`
├── configs/                    # 5 tệp YAML cấu hình (bilstm_crf/, phobert/, llm/)
├── docs/
│   ├── REPRODUCIBILITY.md      # Hướng dẫn tái lập đầy đủ
│   ├── ARTIFACTS.md            # Checksums SHA-256, revisions và giao thức LLM
│   └── assets/                 # Banner, sơ đồ kiến trúc, biểu đồ thực nghiệm và ảnh demo thật
├── src/ner/
│   ├── models/                 # bilstm_crf/, phobert/, llm/
│   ├── evaluation/             # Shared Evaluator (IOB2 strict, OOV, 5 nhóm lỗi, TensorBoard)
│   └── demo/                   # Preprocessing (pyvi), điều phối suy luận, hiển thị & research loader
├── notebooks/                  # 14 notebooks đã thực thi sẵn (bilstm_crf/, phobert/, llm/, comparison/)
├── tests/                      # 18 tệp kiểm thử đơn vị và tích hợp
├── handover/                   # 13 tệp JSON manifest provenance & tổng hợp so sánh
├── results/                    # 24 tệp JSON chỉ số tổng hợp (raw predictions.jsonl giữ cục bộ)
├── runs/                       # (gitignored) TensorBoard logs cục bộ (live/ và retrospective/)
├── data/                       # (gitignored) Bộ dữ liệu PhoNER_COVID19 cục bộ
└── checkpoints/                # (gitignored) Trọng số mô hình cục bộ
```

<a id="notebooks"></a>
## 9. Notebooks & TensorBoard

Toàn bộ 14 notebook đã được thực thi bằng fresh kernel và lưu sẵn đầy đủ bảng kết quả cùng 25 đầu ra hình ảnh để xem trực tiếp trên GitHub. Các cờ ngăn chạy lại tốn tài nguyên (`RUN_TRAINING = False` ở `notebooks/bilstm_crf/03_training.ipynb`, `07_word_vs_syllable.ipynb`, `notebooks/phobert/03_training.ipynb` và `RUN_INFERENCE = False` ở `notebooks/llm/01_few_shot_ner.ipynb`) áp dụng cho các notebook có bước huấn luyện hoặc suy luận; các notebook khảo sát và phân tích còn lại đọc trực tiếp artifacts hoặc dữ liệu cục bộ.

<details>
<summary><strong>Mở danh mục đầy đủ 14 notebooks nghiên cứu</strong></summary>

<br>

| Nhóm | Notebook | Nội dung chính |
| :--- | :--- | :--- |
| BiLSTM–CRF | [`01_data_exploration.ipynb`](notebooks/bilstm_crf/01_data_exploration.ipynb) | Khảo sát phân bố độ dài câu và 10 lớp thực thể |
| | [`02_model_architecture.ipynb`](notebooks/bilstm_crf/02_model_architecture.ipynb) | Kiến trúc BiLSTM–CNN–CRF và kiểm tra ràng buộc CRF |
| | [`03_training.ipynb`](notebooks/bilstm_crf/03_training.ipynb) | Đường cong huấn luyện 12 epoch và chọn checkpoint tốt nhất |
| | [`04_evaluation.ipynb`](notebooks/bilstm_crf/04_evaluation.ipynb) | Đánh giá test chính thức và đối chiếu `seqeval` |
| | [`05_character_ablation.ipynb`](notebooks/bilstm_crf/05_character_ablation.ipynb) | Thí nghiệm ablation Full vs. No Character CNN |
| | [`06_error_analysis.ipynb`](notebooks/bilstm_crf/06_error_analysis.ipynb) | Phân tích 5 nhóm lỗi và đánh giá OOV |
| | [`07_word_vs_syllable.ipynb`](notebooks/bilstm_crf/07_word_vs_syllable.ipynb) | Đối chiếu mức từ vs. mức âm tiết trên cả 3 thiết lập |
| PhoBERT | [`01_data_and_subword_exploration.ipynb`](notebooks/phobert/01_data_and_subword_exploration.ipynb) | Khảo sát tách subword BPE của `PhobertTokenizer` |
| | [`02_alignment_and_architecture.ipynb`](notebooks/phobert/02_alignment_and_architecture.ipynb) | Căn chỉnh `-100`, Single-Window Supervision và kiến trúc |
| | [`03_training.ipynb`](notebooks/phobert/03_training.ipynb) | Lịch sử huấn luyện FP16 AMP trên Tesla T4 và CUDA gate |
| | [`04_evaluation.ipynb`](notebooks/phobert/04_evaluation.ipynb) | Đánh giá official test FP32 và kiểm chứng SHA-256 |
| | [`05_error_and_oov_analysis.ipynb`](notebooks/phobert/05_error_and_oov_analysis.ipynb) | Phân tích lỗi 4 nhóm, vi phạm chuyển tiếp BIO và Dev OOV |
| LLM Few-Shot | [`01_few_shot_ner.ipynb`](notebooks/llm/01_few_shot_ner.ipynb) | Prompt `v3_text_span_schema`, sửa `stop_strings`, diagnostic & fresh subset |
| Comparison | [`01_model_comparison.ipynb`](notebooks/comparison/01_model_comparison.ipynb) | Tổng hợp so sánh đa mô hình tách biệt theo từng tập đánh giá |

</details>

**Theo dõi training logs qua TensorBoard (`http://localhost:6006`):** Tải và kiểm tra SHA-256 của `training_and_tensorboard_artifacts.zip` từ Release `v1.0-research`, giải nén tại **thư mục gốc repository** (thư mục chứa `pyproject.toml`, vì gói nén đã chứa sẵn hai thư mục gốc `checkpoints/` và `runs/` — không giải nén vào bên trong `runs/`), sau đó chạy:

```powershell
python -m tensorboard.main --logdir runs
```

Thư mục `runs/` tách rõ `runs/live/bilstm_crf_syllable_full_seed42/` (ghi trực tiếp khi huấn luyện) và ba thư mục `runs/retrospective/` (xuất hồi cứu từ `training_summary.json` lịch sử, kèm `RETROSPECTIVE_NOTICE.txt`).

<a id="testing"></a>
## 10. Kiểm thử & Khả năng tái lập

Bộ kiểm thử gồm 167 test cases được thu thập trên 18 tệp, bao phủ CRF (vét cạn và sai phân hữu hạn), BiLSTM–CNN–CRF, PhoBERT alignment/windowing, Shared Evaluator (`seqeval` parity, BIO violation, OOV, 5 nhóm lỗi), LLM parser và giao diện Streamlit Demo:

```powershell
# Chạy toàn bộ test suite (các integration test cần dữ liệu và artifacts cục bộ)
python -m pytest -q

# Chạy riêng bộ kiểm thử giao diện Demo Streamlit
python -m pytest tests/demo -v
```

Trạng thái kiểm thử được xác nhận trực tiếp gần nhất cho bộ Demo là 22 passed, 1 skipped (`test_real_ollama_qwen25_7b_inference` bỏ qua khi dịch vụ Ollama chưa bật). Toàn bộ 167 test cases phụ thuộc dữ liệu và checkpoint cục bộ chưa được chạy lại đồng loạt trong đợt biên tập tài liệu này.

<a id="limitations"></a>
## 11. Hạn chế nghiên cứu

1. **Một random seed và phạm vi miền:** Các mô hình có giám sát mới huấn luyện với một seed cố định (42), chưa thực hiện kiểm định thống kê đa seed; kết quả chỉ xác nhận trên miền tin tức COVID-19.
2. **Ngân sách epoch BiLSTM và dung lượng ablation:** Cả ba biến thể BiLSTM–CRF đạt checkpoint tốt nhất tại epoch cuối (epoch 12), chưa khẳng định đã hội tụ hoàn toàn; nhánh Character CNN đồng thời làm tăng 77.440 tham số (+10,12%).
3. **Giải mã PhoBERT và thời gian huấn luyện:** PhoBERT-base v1 không gắn tầng CRF hoặc Constrained Viterbi nên phát sinh 85 chuyển tiếp BIO bất hợp lệ trên 74 câu test; log huấn luyện trên Kaggle Tesla T4 không lưu tổng thời gian đồng hồ (`elapsed_seconds`).
4. **Đánh giá LLM Few-Shot:** Hai biến thể Qwen2.5 chỉ đánh giá trên hai tập con 100 câu phân tầng, khác nhau đồng thời về backend (`hf_transformers` vs. Ollama), lượng tử hóa (FP16 vs. Q4_K_M) và JSON Schema; hai cơ chế đo VRAM không tương đương để so sánh trực tiếp, tên GPU/tỷ lệ offload Ollama không được ghi log, và `predictions.jsonl` không lưu chuỗi sinh thô (`raw_responses`).
5. **Đặc thù dữ liệu gốc:** `PhoNER_COVID19` tồn tại một số câu trùng lặp nhỏ (`train` lặp nội bộ 3 lần, `train ∩ test = 1`, `dev ∩ test = 1`) và 14/3.000 câu test khác ranh giới thực thể gold giữa cấp từ và cấp âm tiết.

<a id="contributors"></a>
## 12. Thành viên & Đóng góp

| Thành viên | MSSV | Phạm vi đóng góp chính | Tỷ lệ |
| :--- | :---: | :--- | :---: |
| Trần Quang Thái (`congacdum`) | 24022451 | Repository chung, BiLSTM–CRF + Character CNN, thí nghiệm Word vs. Syllable, nhánh LLM Qwen2.5, hoàn thiện notebooks và releases | 33,4% |
| Đàm Quang Tiến | 24022463 | Thiết kế và cài đặt pipeline PhoBERT-base v1 (subword alignment, sliding window, AMP trainer, evaluator, kiểm thử và 5 notebooks) | 33,3% |
| Phạm Quang Minh (`BoyCongNghe`) | 24022409 | Xây dựng Shared Evaluator (kiểm thử đơn vị đối chiếu `seqeval`, phân tích 5 nhóm lỗi, biểu đồ), biên tập báo cáo ACL và thuyết trình | 33,3% |

<a id="citation"></a>
## 13. Trích dẫn, Điều khoản dữ liệu & Khai báo AI

### Tài liệu tham khảo chính

- **PhoNER_COVID19:** Thinh Hung Truong, Mai Hoang Dao, Dat Quoc Nguyen (2021). *COVID-19 Named Entity Recognition for Vietnamese.* Proceedings of NAACL-HLT 2021, pp. 2146–2153. DOI: [`10.18653/v1/2021.naacl-main.173`](https://aclanthology.org/2021.naacl-main.173/) · Dataset: [`VinAIResearch/PhoNER_COVID19`](https://github.com/VinAIResearch/PhoNER_COVID19).
- **PhoBERT:** Dat Quoc Nguyen, Anh Tuan Nguyen (2020). *PhoBERT: Pre-trained language models for Vietnamese.* Findings of EMNLP 2020, pp. 1037–1042. DOI: [`10.18653/v1/2020.findings-emnlp.92`](https://aclanthology.org/2020.findings-emnlp.92/).
- **BiLSTM–CNN–CRF:** Xuezhe Ma, Eduard Hovy (2016). *End-to-end Sequence Labeling via Bi-directional LSTM-CNNs-CRF.* Proceedings of ACL 2016, pp. 1064–1074. DOI: [`10.18653/v1/P16-1101`](https://aclanthology.org/P16-1101/).
- **BiLSTM–CRF:** Guillaume Lample, Miguel Ballesteros, Sandeep Subramanian, Kazuya Kawakami, Chris Dyer (2016). *Neural Architectures for Named Entity Recognition.* Proceedings of NAACL-HLT 2016, pp. 260–270. DOI: [`10.18653/v1/N16-1030`](https://aclanthology.org/N16-1030/).
- **Qwen2.5:** Qwen Team (2024). *Qwen2.5 Technical Report.* [`arXiv:2412.15115`](https://arxiv.org/abs/2412.15115).
- **seqeval:** Hiroki Nakayama (2018). *seqeval: A Python framework for sequence labeling evaluation.* [`chakki-works/seqeval`](https://github.com/chakki-works/seqeval).

### Điều khoản sử dụng dữ liệu & Giấy phép

Bộ dữ liệu `PhoNER_COVID19` tuân theo điều khoản nghiên cứu/giáo dục của VinAI Research; repository và GitHub Releases không tái phân phối dữ liệu gốc, raw `predictions.jsonl`, `error_summary.json` chứa câu gốc hay trọng số `best.pt` của BiLSTM–CRF (chứa từ điển tập train). Thành phần tiền huấn luyện `vinai/phobert-base` sử dụng giấy phép MIT; repository đồ án hiện chưa đính kèm tệp `LICENSE` riêng.

### Khai báo sử dụng công cụ AI

Trong quá trình thực hiện đồ án, nhóm có sử dụng công cụ lập trình hỗ trợ bằng AI để gợi ý cấu trúc unit test, chuẩn hóa bộ đánh giá dùng chung, gỡ lỗi parser JSON cho nhánh LLM và hỗ trợ biên tập tài liệu/trình bày báo cáo. Nhóm trực tiếp kiểm chứng mã nguồn, thiết kế thực nghiệm, đối chiếu toàn bộ số liệu với artifacts và chịu trách nhiệm hoàn toàn về nội dung công bố.
