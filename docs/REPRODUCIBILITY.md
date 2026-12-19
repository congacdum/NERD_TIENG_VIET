# Hướng dẫn Tái lập Thực nghiệm (Reproducibility Guide)

Tài liệu này cung cấp quy trình đầy đủ để cài đặt môi trường, chuẩn bị dữ liệu `PhoNER_COVID19`, khôi phục artifacts từ GitHub Releases, huấn luyện lại mô hình, tái tạo dự đoán (`predictions.jsonl`), chạy kiểm thử tự động và khởi chạy giao diện demo Streamlit cho đồ án **Nhận dạng thực thể có tên (NER) tiếng Việt**.

> **Lưu ý về môi trường dòng lệnh và phạm vi kiểm chứng:** Các lệnh dưới đây sử dụng cú pháp **Windows PowerShell** (dấu nối dòng `` ` ``) vì đây là môi trường phát triển chính của nhóm. Toàn bộ cờ CLI đã được đối chiếu trực tiếp với mã nguồn `argparse` trong `src/ner/`; các lệnh huấn luyện lại và tái đánh giá toàn bộ tập dữ liệu được trình bày theo dạng tham chiếu đã xác minh cú pháp, không chạy lại trong bước biên tập tài liệu này.

---

## 1. Cài đặt môi trường

### 1.1. Yêu cầu hệ thống và môi trường tham chiếu

- **Python tối thiểu:** `>= 3.10` (khai báo trong [`pyproject.toml`](../pyproject.toml)).
- **PyTorch tối thiểu:** `torch>=2.6.0` (bắt buộc để `transformers==4.57.6` nạp `pytorch_model.bin` của `vinai/phobert-base` an toàn trước CVE-2025-32434).
- **Môi trường phát triển tham chiếu (local):** Windows, Python `3.13.7`, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), CUDA `13.0`, `torch==2.14.1+cu130`, `transformers==4.57.6`, `huggingface-hub==0.36.2`, `seqeval==1.2.2`, `streamlit==1.57.0`, `pyvi==0.1.1`, `pandas==3.0.5`, `altair==6.1.0`, `tensorboard==2.22.0`, `pytest==9.1.1`.
- **Môi trường huấn luyện PhoBERT:** Kaggle Tesla T4, CUDA `13.0`, `torch==2.11.0+cu130`, FP16 AMP (đánh giá chính thức thực hiện ở FP32 trên CPU).

### 1.2. Clone repository và tạo môi trường ảo (cần Internet)

```powershell
git clone https://github.com/congacdum/NERD_TIENG_VIET.git
cd NERD_TIENG_VIET

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 1.3. Cài đặt dependencies (CPU và CUDA)

Tệp [`requirements.txt`](../requirements.txt) khai báo trực tiếp toàn bộ phụ thuộc (bao gồm gói demo `streamlit`, `pyvi`, `pandas`, `altair`) cùng `-e .` để cài package `ner` (`vietnamese-ner-local`) ở chế độ editable từ `src/ner/`.

**Trường hợp 1 — Máy chỉ dùng CPU (cài PyTorch CPU trước để tránh tải wheel CUDA dung lượng lớn):**

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6.0"
python -m pip install -r requirements.txt
python -m pip check
```

**Trường hợp 2 — Máy có GPU NVIDIA (CUDA):**

```powershell
# Cài wheel PyTorch CUDA phù hợp với driver trên máy (ví dụ cu124/cu126/cu128/cu130) nếu chưa có torch>=2.6.0:
# python -m pip install --index-url https://download.pytorch.org/whl/cu126 "torch>=2.6.0"

python -m pip install -r requirements.txt
python -m pip check
```

Kiểm tra nhanh môi trường sau khi cài:

```powershell
python -c "import torch, transformers, seqeval, streamlit, ner; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'ner:', ner.__file__)"
```

### 1.4. Chuẩn bị mô hình cho nhánh LLM Few-Shot (tùy chọn, cần Internet ở bước tải)

Phân biệt rõ **giai đoạn cần Internet** (tải dữ liệu, GitHub Releases, tải cache mô hình một lần) với **giai đoạn chạy offline** (đặt `HF_HUB_OFFLINE=1` và `TRANSFORMERS_OFFLINE=1` khi suy luận, kiểm thử hoặc chạy demo).

1. **Qwen2.5-1.5B-Instruct (Hugging Face FP16):** Tải trước đúng pinned revision `fb163acb387a011a0cd205b259aa1b253299a05d` vào cache cục bộ:
   ```powershell
   python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', revision='fb163acb387a011a0cd205b259aa1b253299a05d')"
   ```
2. **Qwen2.5-7B (Ollama Local):** Cài đặt [Ollama](https://ollama.com/), tải model và khởi chạy máy chủ cục bộ ở một cửa sổ terminal riêng:
   ```powershell
   ollama pull qwen2.5:7b
   ollama serve
   ```
   Mặc định Ollama lắng nghe tại `http://127.0.0.1:11434` (`http://localhost:11434`). Mã nguồn áp dụng `validate_ollama_localhost_url` nên chỉ chấp nhận địa chỉ loopback cục bộ, không gửi dữ liệu tới API bên ngoài.

---

## 2. Chuẩn bị dữ liệu và khôi phục Artifacts

### 2.1. Tải bộ dữ liệu `PhoNER_COVID19` (từ nguồn VinAI)

Theo điều khoản sử dụng nghiên cứu/giáo dục của VinAI Research, repository và GitHub Releases **không** phân phối lại dữ liệu gốc `PhoNER_COVID19`. Tải trực tiếp đúng commit đã ghim `9af190aa76adcfad0a2d14fab9bcab2b252c9c2e`:

```powershell
git clone https://github.com/VinAIResearch/PhoNER_COVID19.git data/PhoNER_COVID19
git -C data/PhoNER_COVID19 checkout 9af190aa76adcfad0a2d14fab9bcab2b252c9c2e
```

Cấu trúc thư mục sau khi tải:

```text
data/PhoNER_COVID19/data/
├── word/
│   ├── train_word.json
│   ├── dev_word.json
│   └── test_word.json
└── syllable/
    ├── train_syllable.json
    ├── dev_syllable.json
    └── test_syllable.json
```

**Tạo bản sao chuẩn hóa xuống dòng LF tại `word_lf/` (trên Windows, không sửa dữ liệu gốc):**

Trên Windows, `git clone` thường chuyển các tệp JSON trong `word/` sang CRLF, trong khi pipeline PhoBERT kiểm tra raw SHA-256 theo chuẩn LF gốc của VinAI. Giữ nguyên thư mục `word/` và tạo bản sao LF tại `data/PhoNER_COVID19/data/word_lf/`:

```powershell
python -c "import pathlib; src=pathlib.Path('data/PhoNER_COVID19/data/word'); dst=pathlib.Path('data/PhoNER_COVID19/data/word_lf'); dst.mkdir(exist_ok=True); [(dst/f.name).write_bytes(f.read_bytes().replace(b'\r\n', b'\n')) for f in src.glob('*.json')]"
```

Đối chiếu SHA-256 của cả `word_lf/` (LF) và `word/` (CRLF) với bảng tại [docs/ARTIFACTS.md](ARTIFACTS.md#dataset-checksums).

### 2.2. Tải, kiểm tra SHA-256 và giải nén GitHub Releases

Có hai GitHub Releases tương ứng hai tag đã xác minh trên repository:

1. **PhoBERT Checkpoint Release (`phobert-v1-seed42-r01`):**
   - URL: `https://github.com/congacdum/NERD_TIENG_VIET/releases/tag/phobert-v1-seed42-r01`
   - Tệp: `phobert_base_v1_seed42_r01_checkpoint_release.zip` (`453.492.425` bytes)
   - Archive SHA-256 tham chiếu: `dc1e27283e027892e1bf0ed32df1e289d15bca31ce878643f84ed6157a6f80ed`
2. **Research Artifacts Release (`v1.0-research`):**
   - URL: `https://github.com/congacdum/NERD_TIENG_VIET/releases/tag/v1.0-research`
   - Tệp: `training_and_tensorboard_artifacts.zip` (`10.914` bytes) và `SHA256SUMS.txt`
   - Archive SHA-256 tham chiếu: `dee6afeced49372a58716042b48c79beaa764385e095909cf0b93ceffeb6b12a`

Tải về thư mục gốc dự án (qua trình duyệt hoặc GitHub CLI `gh` nếu đã cài):

```powershell
gh release download phobert-v1-seed42-r01 --repo congacdum/NERD_TIENG_VIET --pattern "phobert_base_v1_seed42_r01_checkpoint_release.zip"
gh release download v1.0-research --repo congacdum/NERD_TIENG_VIET
```

Kiểm tra SHA-256 **trước khi giải nén**:

```powershell
Get-FileHash -Algorithm SHA256 .\phobert_base_v1_seed42_r01_checkpoint_release.zip
Get-FileHash -Algorithm SHA256 .\training_and_tensorboard_artifacts.zip
```

Giải nén cả hai tệp vào thư mục gốc dự án (thư mục chứa `pyproject.toml`):

```powershell
Expand-Archive -Path .\phobert_base_v1_seed42_r01_checkpoint_release.zip -DestinationPath . -Force
Expand-Archive -Path .\training_and_tensorboard_artifacts.zip -DestinationPath . -Force
```

Cấu trúc thu được sau khi giải nén (đều thuộc các thư mục gitignored):

```text
checkpoints/
├── bilstm_crf/
│   ├── full/{training_summary.json, validation_metrics.json}
│   ├── no_char/{training_summary.json, validation_metrics.json}
│   └── syllable_full_seed42/{training_summary.json, validation_metrics.json}
└── phobert/
    ├── official_test_selection.json
    └── base_v1_seed42_r01/
        ├── best.pt
        ├── official_lock.json
        ├── training_summary.json
        ├── validation_metrics.json
        └── tokenizer/{vocab.txt, bpe.codes, tokenizer_config.json, special_tokens_map.json}
runs/
├── live/bilstm_crf_syllable_full_seed42/
└── retrospective/{bilstm_crf_full, bilstm_crf_no_char, phobert_base_v1, RETROSPECTIVE_NOTICE.txt}
```

### 2.3. Phân biệt Checkpoint được phát hành và Checkpoint cần tự huấn luyện lại

- **PhoBERT-base v1 (`checkpoints/phobert/base_v1_seed42_r01/best.pt`):** Được phát hành trực tiếp qua Release `phobert-v1-seed42-r01` vì dùng tokenizer BPE gốc của `vinai/phobert-base` (MIT), không nhúng từ điển trích từ dữ liệu `PhoNER_COVID19`.
- **Ba checkpoint BiLSTM–CRF (`checkpoints/bilstm_crf/{full,no_char,syllable_full_seed42}/best.pt`):** **Không** phát hành qua GitHub hay Release vì `best.pt` lưu trực tiếp bảng từ vựng `train` trích từ `PhoNER_COVID19`. Trên bản clone mới, người dùng cần tự huấn luyện lại từ dữ liệu đã tải ở Mục 2.1.
- **Lưu ý về tính tái lập bit-exact:** Dù cố định `seed=42`, checkpoint huấn luyện lại trên phần cứng, phiên bản CUDA hoặc PyTorch khác nhau **không** bảo đảm có mã SHA-256 giống hệt hoặc điểm F1 trùng khớp tuyệt đối đến từng chữ số thập phân với checkpoint lịch sử.

---

## 3. Hai quy trình tái lập và nguyên tắc bảo vệ Artifacts lịch sử

Toàn bộ các tệp tổng hợp trong `results/*/*.json` và `handover/*/*.json` đang được Git theo dõi là **artifacts nghiên cứu lịch sử đã kiểm chứng**. Mọi thao tác tái lập cần tách biệt rõ hai quy trình sau để không ghi đè chúng:

- **Quy trình A — Kiểm chứng checkpoint và kết quả lịch sử:** Dùng trực tiếp checkpoint PhoBERT từ Release (và checkpoint BiLSTM cục bộ nếu có) để tái tạo `predictions.jsonl` và tính lại chỉ số vào các thư mục riêng (`*_repro`). Các tệp JSON lịch sử trong `results/` và `handover/` giữ nguyên hoàn toàn.
- **Quy trình B — Huấn luyện lại và đánh giá thực nghiệm mới độc lập:** Huấn luyện các biến thể mới vào các thư mục checkpoint mới (`*_repro` hoặc `--run-id` mới), sau đó truyền đúng các đường dẫn `*_repro` đó sang các bước đánh giá và đối chiếu tiếp theo.

> **Chuẩn bị đường dẫn cho Notebooks và Demo trên bản clone mới mà không ghi đè kết quả lịch sử:**
> - Giao diện Demo (`app.py`) và một số notebook tìm checkpoint BiLSTM tại đường dẫn chuẩn `checkpoints/bilstm_crf/{full,no_char,syllable_full_seed42}/best.pt` và tệp dự đoán gitignored `results/.../predictions.jsonl`.
> - Trên một bản **fresh clone** (chưa có `best.pt` hay `predictions.jsonl`), hãy chạy huấn luyện/đánh giá vào thư mục `*_repro` trước, sau đó chỉ sao chép duy nhất các tệp gitignored (`best.pt` vào `checkpoints/bilstm_crf/<variant>/` và `predictions.jsonl` vào `results/.../`) nếu cần chạy `Restart Kernel and Run All` hoặc Demo — **không** sao chép đè `metrics.json`, `training_summary.json` hay bất kỳ tệp nào trong `handover/`.

---

## 4. Huấn luyện mô hình (Quy trình B — Thư mục độc lập)

### 4.1. Huấn luyện 3 biến thể BiLSTM–CRF

Các lệnh dưới đây xuất checkpoint và TensorBoard logs vào thư mục `*_repro` để không chạm vào `checkpoints/bilstm_crf/{full,no_char,syllable_full_seed42}` hay `runs/live/bilstm_crf_syllable_full_seed42`:

```powershell
# 1. BiLSTM-CNN-CRF Word Full (~9,61 phút / 12 epoch trên RTX 4060 Laptop)
python -m ner.models.bilstm_crf.trainer `
  --config configs/bilstm_crf/default.yaml `
  --data-dir data/PhoNER_COVID19/data/word `
  --output-dir checkpoints/bilstm_crf/full_repro `
  --mode train

# 2. BiLSTM-CRF Word No Char Ablation (~9,45 phút / 12 epoch trên RTX 4060 Laptop)
python -m ner.models.bilstm_crf.trainer `
  --config configs/bilstm_crf/default.yaml `
  --data-dir data/PhoNER_COVID19/data/word `
  --set use_char_cnn=false `
  --output-dir checkpoints/bilstm_crf/no_char_repro `
  --mode train

# 3. BiLSTM-CNN-CRF Syllable Full kèm live TensorBoard (~13,33 phút / 12 epoch trên RTX 4060 Laptop)
python -m ner.models.bilstm_crf.trainer `
  --config configs/bilstm_crf/syllable_full.yaml `
  --data-dir data/PhoNER_COVID19/data/syllable `
  --output-dir checkpoints/bilstm_crf/syllable_full_repro `
  --tb-logdir runs/live/bilstm_crf_syllable_full_repro `
  --mode train
```

### 4.2. Huấn luyện PhoBERT-base v1 (`smoke` và `train`)

`ner.models.phobert.trainer` tự chặn ghi đè (`FileExistsError`) nếu `checkpoints/phobert/<run_id>` đã tồn tại mà không có `--resume`. Luôn đặt `--run-id` mới (ví dụ `base_v1_seed42_repro`) để không xung đột với run chính thức `base_v1_seed42_r01`.

**Phân biệt `--mode smoke` và `--mode train`:**
- `--mode smoke`: Chạy kiểm tra nhanh 1 epoch trên tập con nhỏ (mặc định 64 câu train, 32 câu dev), tự cô lập output vào `checkpoints/phobert/_smoke/<run_id>`, không yêu cầu provenance flags.
- `--mode train`: Huấn luyện đầy đủ theo `configs/phobert/default.yaml` (tối đa 10 epoch, `patience=3`, AMP FP16 trên CUDA hoặc FP32 trên CPU), ghi vào `checkpoints/phobert/<run_id>` và **bắt buộc** xác minh 5 tham số provenance trước epoch 1 (không có đường dẫn giữ chỗ):
  1. Thư mục package đang import thực tế phải khớp `src/ner/models/phobert` (cài editable `-e .`).
  2. `code_snapshot_id` của toàn bộ tệp `*.py` trong `src/ner/models/phobert` phải khớp SHA-256 đóng băng.
  3. Canonical LF SHA-256 của `configs/phobert/default.yaml` phải khớp.
  4. Raw byte SHA-256 của `train_word.json` (LF) phải khớp.
  5. Raw byte SHA-256 của `dev_word.json` (LF) phải khớp.

**1. PhoBERT smoke test:**

```powershell
python -m ner.models.phobert.trainer `
  --config configs/phobert/default.yaml `
  --data-dir data/PhoNER_COVID19/data/word_lf `
  --run-id base_v1_seed42_smoke `
  --mode smoke
```

**2. PhoBERT full training (đầy đủ 5 cờ `--expected-*` đã xác minh, không cần tệp JSON trung gian):**

```powershell
python -m ner.models.phobert.trainer `
  --config configs/phobert/default.yaml `
  --data-dir data/PhoNER_COVID19/data/word_lf `
  --run-id base_v1_seed42_repro `
  --mode train `
  --expected-source-root src/ner/models/phobert `
  --expected-code-snapshot-id 796221c67f4d5d94d2c92f29d051a07d001bb77f820ef7cf66584fe8a54ac80d `
  --expected-config-sha256 2a34471284e9f3681103e72dc4f544bafed4f1c71eead717f23a36874df473ea `
  --expected-train-sha256 0686f29542592435b536c350706e280b58440dd23634fc161bc1a0544702a44c `
  --expected-dev-sha256 64ce7daafe9576fb7a849126e1829c0fb714a29a2e4d6f2a572957996add8377
```

*(Tùy chọn: thêm `--local-files-only` nếu `vinai/phobert-base` revision `01daacda68afe13d83023d16ec647239e344a1e6` đã nằm sẵn trong cache HF cục bộ; thêm `--device cpu` nếu chạy không có GPU. Có thể truyền 5 giá trị trên qua tệp JSON với cờ `--verify-provenance-json` dùng khóa `expected_package_dir` thay cho `--expected-source-root`.)*

---

## 5. Đánh giá và tái lập kết quả

Mọi lệnh đánh giá dưới đây đều ghi vào thư mục/tệp `*_repro` để bảo vệ tuyệt đối các tệp JSON chính thức trong `results/` và `handover/`.

- **Nếu thực hiện Quy trình B (vừa huấn luyện mới ở Mục 4.1):** dùng trực tiếp đường dẫn `checkpoints/bilstm_crf/*_repro/best.pt` như bên dưới.
- **Nếu thực hiện Quy trình A (kiểm chứng checkpoint lịch sử cục bộ):** chỉ cần đổi `full_repro`, `no_char_repro`, `syllable_full_repro` ở tham số `--checkpoint` thành `full`, `no_char`, `syllable_full_seed42` (vẫn giữ nguyên `--output-dir` kết thúc bằng `_repro`).

### 5.1. Đánh giá Dev và Test cho cả 3 biến thể BiLSTM–CRF

```powershell
# BiLSTM-CNN-CRF Word Full (Dev & Test)
python -m ner.models.bilstm_crf.evaluate `
  --checkpoint checkpoints/bilstm_crf/full_repro/best.pt `
  --data-file data/PhoNER_COVID19/data/word/dev_word.json `
  --output-dir results/bilstm_crf/full/dev_repro

python -m ner.models.bilstm_crf.evaluate `
  --checkpoint checkpoints/bilstm_crf/full_repro/best.pt `
  --data-file data/PhoNER_COVID19/data/word/test_word.json `
  --output-dir results/bilstm_crf/full/test_repro

# BiLSTM-CRF Word No Char (Dev & Test)
python -m ner.models.bilstm_crf.evaluate `
  --checkpoint checkpoints/bilstm_crf/no_char_repro/best.pt `
  --data-file data/PhoNER_COVID19/data/word/dev_word.json `
  --output-dir results/bilstm_crf/no_char/dev_repro

python -m ner.models.bilstm_crf.evaluate `
  --checkpoint checkpoints/bilstm_crf/no_char_repro/best.pt `
  --data-file data/PhoNER_COVID19/data/word/test_word.json `
  --output-dir results/bilstm_crf/no_char/test_repro

# BiLSTM-CNN-CRF Syllable Full (Dev & Test)
python -m ner.models.bilstm_crf.evaluate `
  --checkpoint checkpoints/bilstm_crf/syllable_full_repro/best.pt `
  --data-file data/PhoNER_COVID19/data/syllable/dev_syllable.json `
  --output-dir results/bilstm_crf/syllable_full_seed42/dev_repro

python -m ner.models.bilstm_crf.evaluate `
  --checkpoint checkpoints/bilstm_crf/syllable_full_repro/best.pt `
  --data-file data/PhoNER_COVID19/data/syllable/test_syllable.json `
  --output-dir results/bilstm_crf/syllable_full_seed42/test_repro
```

### 5.2. Đánh giá Dev và Official Test cho PhoBERT-base v1 (Quy trình A — dùng Release checkpoint)

Chế độ đánh giá chính thức sử dụng CPU FP32 (`--device cpu`) và dữ liệu LF (`word_lf/`). Với `--eval-mode official_test`, `evaluate.py` yêu cầu `checkpoints/phobert/official_test_selection.json` (đi kèm Release `phobert-v1-seed42-r01`) và tự từ chối ghi đè (`FileExistsError`) nếu thư mục đầu ra đã tồn tại.

```powershell
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"

# 1. Tập Dev (2.000 câu)
python -m ner.models.phobert.evaluate `
  --checkpoint checkpoints/phobert/base_v1_seed42_r01/best.pt `
  --data-file data/PhoNER_COVID19/data/word_lf/dev_word.json `
  --split dev `
  --eval-mode dev `
  --device cpu `
  --output-dir results/phobert/base_v1_seed42_r01/dev_repro

# 2. Tập Official Test (3.000 câu)
python -m ner.models.phobert.evaluate `
  --checkpoint checkpoints/phobert/base_v1_seed42_r01/best.pt `
  --data-file data/PhoNER_COVID19/data/word_lf/test_word.json `
  --split "official test" `
  --eval-mode official_test `
  --device cpu `
  --output-dir results/phobert/base_v1_seed42_r01/test_repro
```

### 5.3. Character CNN Ablation và Dev OOV

Lệnh dưới đây khớp trực tiếp với hai checkpoint ở Mục 4.1 (đổi `*_repro` về `full`/`no_char` nếu kiểm chứng checkpoint lịch sử) và xuất ra tệp riêng:

```powershell
python -m ner.models.bilstm_crf.ablation_analysis `
  --full-checkpoint checkpoints/bilstm_crf/full_repro/best.pt `
  --no-char-checkpoint checkpoints/bilstm_crf/no_char_repro/best.pt `
  --data-file data/PhoNER_COVID19/data/word/dev_word.json `
  --output-file results/bilstm_crf/validation_comparison_repro.json
```

### 5.4. Đối chiếu Word vs Syllable (3 thiết lập đánh giá + Common Dev OOV)

> **Cảnh báo ghi đè:** **Không** chạy lệnh trần `python -m ner.models.bilstm_crf.syllable_eval` vì giá trị mặc định của `--out-comparison` và `--out-handover` trỏ thẳng vào hai tệp đang được Git theo dõi (`results/bilstm_crf/word_vs_syllable_comparison.json` và `handover/bilstm_crf/syllable_full_metrics.json`).

Truyền tường minh cả đầu vào `predictions.jsonl` (khớp đúng output của Mục 5.1) lẫn đường dẫn đầu ra mới:

```powershell
python -m ner.models.bilstm_crf.syllable_eval `
  --word-test data/PhoNER_COVID19/data/word/test_word.json `
  --syllable-test data/PhoNER_COVID19/data/syllable/test_syllable.json `
  --word-pred results/bilstm_crf/full/test_repro/predictions.jsonl `
  --syllable-pred results/bilstm_crf/syllable_full_seed42/test_repro/predictions.jsonl `
  --word-train data/PhoNER_COVID19/data/word/train_word.json `
  --syllable-train data/PhoNER_COVID19/data/syllable/train_syllable.json `
  --word-dev data/PhoNER_COVID19/data/word/dev_word.json `
  --syllable-dev data/PhoNER_COVID19/data/syllable/dev_syllable.json `
  --word-dev-pred results/bilstm_crf/full/dev_repro/predictions.jsonl `
  --syllable-dev-pred results/bilstm_crf/syllable_full_seed42/dev_repro/predictions.jsonl `
  --out-comparison results/bilstm_crf/word_vs_syllable_comparison_repro.json `
  --out-handover results/bilstm_crf/syllable_full_metrics_repro.json
```

### 5.5. Shared Evaluator, đối chiếu `seqeval`, OOV và phân tích lỗi

Shared Evaluator (`src/ner/evaluation/cli.py`) hỗ trợ 3 subcommands: `evaluate`, `compare`, và `subset`. Lưu ý:
- Shared Evaluator phân rã lỗi thành **5 nhóm loại trừ lẫn nhau** (`type_error`, `boundary_error`, `boundary_and_type_error`, `false_negative`, `false_positive`).
- Riêng `notebooks/phobert/05_error_and_oov_analysis.ipynb` đọc `error_summary.json` riêng của PhoBERT với **4 nhóm lỗi** (`boundary_error`, `type_error`, `missed`, `spurious`) tách theo FN/FP.

```powershell
# 1. Đánh giá độc lập 1 file predictions.jsonl kèm đối chiếu seqeval strict IOB2 và xuất 5 nhóm lỗi
python -B -m ner.evaluation.cli evaluate `
  --official-split data/PhoNER_COVID19/data/word/test_word.json `
  --predictions results/phobert/base_v1_seed42_r01/test_repro/predictions.jsonl `
  --model-id phobert_base_v1_linear_seed42 `
  --config-id default `
  --split-name "official test" `
  --output-metrics results/phobert/base_v1_seed42_r01/test_repro/shared_eval_metrics.json `
  --output-error-summary results/phobert/base_v1_seed42_r01/test_repro/shared_error_summary.json

# 2. So sánh đa mô hình từ các tệp metrics chuẩn hóa (ghi ra tệp riêng)
python -B -m ner.evaluation.cli compare `
  --model NoChar=handover/bilstm_crf/no_char_metrics.json `
  --model Full=handover/bilstm_crf/full_metrics.json `
  --model PhoBERT=handover/phobert/metrics.json `
  --output-json results/official_comparison_repro.json

# 3. Tính Test OOV Entity F1 (train vocab 5.241 từ, không có subcommand CLI riêng — gọi trực tiếp hàm chuẩn)
python -c "import json, pathlib; from ner.evaluation import compute_oov_metrics, load_official_split; vocab={t for r in load_official_split('data/PhoNER_COVID19/data/word/train_word.json') for t in r['tokens']}; rows=[json.loads(l) for l in pathlib.Path('results/phobert/base_v1_seed42_r01/test_repro/predictions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]; print(compute_oov_metrics(rows, vocab)['micro'])"
```

### 5.6. Nhánh LLM Few-Shot (`diagnostic_subset_100` và `fresh_subset_100`)

> **Phân tách tập đánh giá:** Hai tập con LLM 100 câu (`diagnostic_subset_100`, `seed=42`, 358 gold và `fresh_subset_100`, `seed=43`, 423 gold, tách biệt hoàn toàn) **không** so sánh gộp với kết quả tập test chính thức 3.000 câu. Cấu hình lỗi lịch sử `stop_strings=["\n"]` (`3,66%` F1) chỉ lưu để chẩn đoán trong [docs/ARTIFACTS.md](ARTIFACTS.md#llm-diagnostic), không sử dụng làm cấu hình đánh giá chính thức.

Các lệnh sau không truyền `--handover-dir` nên không ghi đè bất kỳ tệp nào trong `handover/llm/`:

```powershell
# --- Qwen2.5-1.5B FP16 (Hugging Face offline) ---
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"

python -B -m ner.models.llm.runner `
  --config configs/llm/qwen25_1p5b_fp16.yaml `
  --subset-file handover/llm/subset_100_spec.json `
  --output-dir results/llm/qwen25_1p5b_fp16_corrected/diagnostic_subset_100_repro

python -B -m ner.models.llm.runner `
  --config configs/llm/qwen25_1p5b_fp16.yaml `
  --subset-file handover/llm/fresh_subset_100_spec.json `
  --output-dir results/llm/qwen25_1p5b_fp16_corrected/fresh_subset_100_repro

# --- Qwen2.5-7B Ollama Q4_K_M (yêu cầu `ollama serve` đang chạy tại 127.0.0.1:11434) ---
python -B -m ner.models.llm.runner `
  --config configs/llm/qwen25_7b_ollama.yaml `
  --subset-file handover/llm/subset_100_spec.json `
  --output-dir results/llm/qwen25_7b_ollama/diagnostic_subset_100_repro

python -B -m ner.models.llm.runner `
  --config configs/llm/qwen25_7b_ollama.yaml `
  --subset-file handover/llm/fresh_subset_100_spec.json `
  --output-dir results/llm/qwen25_7b_ollama/fresh_subset_100_repro
```

### 5.7. Bảng ánh xạ tái lập thực nghiệm

| Nhóm kết quả | Module CLI | Config | Notebook | Artifact đầu vào chính | Artifact đầu ra lịch sử (tracked / gitignored) |
|---|---|---|---|---|---|
| BiLSTM–CRF Full & No Char (Train & Test) | `ner.models.bilstm_crf.{trainer,evaluate}` | `configs/bilstm_crf/default.yaml` | `notebooks/bilstm_crf/{03_training,04_evaluation}.ipynb` | `data/.../word/{train,dev,test}_word.json` | `handover/bilstm_crf/{full,no_char}_metrics.json`, `results/bilstm_crf/{full,no_char}/test/metrics.json` *(tracked)*; `best.pt`, `predictions.jsonl` *(gitignored)* |
| Character CNN Ablation & Dev OOV | `ner.models.bilstm_crf.ablation_analysis` | `configs/bilstm_crf/default.yaml` | `notebooks/bilstm_crf/{05_character_ablation,06_error_analysis}.ipynb` | `dev_word.json`, 2 checkpoints BiLSTM | `results/bilstm_crf/validation_comparison.json` *(tracked)* |
| Word vs Syllable (3 thiết lập & Dev OOV) | `ner.models.bilstm_crf.{trainer,evaluate,syllable_eval}` | `configs/bilstm_crf/syllable_full.yaml` | `notebooks/bilstm_crf/07_word_vs_syllable.ipynb` | `word/*.json`, `syllable/*.json`, `predictions.jsonl` (dev/test 2 bản) | `results/bilstm_crf/word_vs_syllable_comparison.json`, `handover/bilstm_crf/syllable_full_metrics.json` *(tracked)* |
| PhoBERT-base v1 (Train, Dev, Official Test, 4 nhóm lỗi, Dev OOV) | `ner.models.phobert.{trainer,evaluate}` | `configs/phobert/default.yaml` | `notebooks/phobert/01..05` | `word_lf/*.json`, Release `phobert-v1-seed42-r01` | `handover/phobert/metrics.json`, `results/phobert/base_v1_seed42_r01/{dev,test}/metrics.json`, `dev_oov_subword_summary.json` *(tracked)*; `predictions.jsonl`, `error_summary.json` *(gitignored)* |
| LLM Few-Shot (`diagnostic_100` & `fresh_100`) | `ner.models.llm.runner` | `configs/llm/{qwen25_1p5b_fp16,qwen25_7b_ollama}.yaml` | `notebooks/llm/01_few_shot_ner.ipynb` | `train_word.json`, `test_word.json`, `handover/llm/{subset_100_spec,fresh_subset_100_spec}.json` | `handover/llm/{diagnostic,fresh}_subset_100_comparison.json`, `runtime_and_reliability_summary.json`, `results/llm/*/{metrics,parse_summary}.json` *(tracked)* |
| Shared Evaluator & So sánh đa mô hình (5 nhóm lỗi) | `ner.evaluation.cli` (`evaluate`, `compare`, `subset`) | — | `notebooks/comparison/01_model_comparison.ipynb` | `test_word.json`, `predictions.jsonl` các mô hình, `handover/*/metrics.json` | Báo cáo JSON/Markdown đối chiếu |
| TensorBoard Logs | `ner.evaluation.export_tensorboard`, `tensorboard.main` | — | — | `training_summary.json` hoặc Release `v1.0-research` | `runs/{live,retrospective}/` *(gitignored)* |

---

## 6. Suy luận đơn lẻ qua CLI và Giao diện Demo Streamlit

### 6.1. Suy luận qua CLI (nhận văn bản đã tách từ bằng `_`)

Hai module CLI sau nhận trực tiếp chuỗi token đã tách từ đúng định dạng `PhoNER_COVID19`:

```powershell
# BiLSTM-CNN-CRF (Word Full)
python -B -m ner.models.bilstm_crf.predict `
  --checkpoint checkpoints/bilstm_crf/full/best.pt `
  --text "Bệnh_nhân ở Hà_Nội ." `
  --device cpu --json

# PhoBERT-base v1 (offline)
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
python -B -m ner.models.phobert.predict `
  --checkpoint checkpoints/phobert/base_v1_seed42_r01/best.pt `
  --text "Bệnh_nhân ở Hà_Nội ." `
  --device cpu --json
```

### 6.2. Giao diện Demo Streamlit (nhận văn bản tiếng Việt tự nhiên)

Ứng dụng [`app.py`](../app.py) nhận trực tiếp **văn bản tiếng Việt tự nhiên** (không cần tự nối `_`; backend tự tách từ bằng `pyvi==0.1.1` cho mô hình mức từ và tách âm tiết bằng regex cho mô hình Syllable), vận hành theo cơ chế **Run Once – Compare Many** trên 3 trang (*Nhận dạng thực thể*, *So sánh mô hình*, *Kết quả thực nghiệm và kiểm chứng*).

**Khởi chạy cục bộ** (mặc định chỉ lắng nghe `http://localhost:8501` theo [`.streamlit/config.toml`](../.streamlit/config.toml)):

```powershell
# (Tùy chọn — nếu muốn chạy cả Qwen2.5-7B, mở Ollama ở một terminal riêng trước):
ollama serve

# Khởi chạy Streamlit ở chế độ offline Hugging Face:
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
python -m streamlit run app.py
```

**Điều kiện để chạy đủ cả 6 mô hình trong Demo:**
1. Ba checkpoint BiLSTM–CRF cục bộ tại `checkpoints/bilstm_crf/{full,no_char,syllable_full_seed42}/best.pt` (tự huấn luyện lại trên fresh clone).
2. Checkpoint + tokenizer PhoBERT tại `checkpoints/phobert/base_v1_seed42_r01/{best.pt,tokenizer/}` (giải nén từ Release `phobert-v1-seed42-r01`).
3. Tệp `data/PhoNER_COVID19/data/word/train_word.json` cục bộ (bắt buộc cho cả 2 mô hình LLM để lấy đúng 5 ví dụ few-shot đóng băng).
4. Cache Hugging Face cục bộ cho `Qwen/Qwen2.5-1.5B-Instruct` (rev `fb163acb...`) và máy chủ Ollama cục bộ đang có `qwen2.5:7b`.

**Hành vi khi thiếu checkpoint hoặc Ollama chưa chạy:** Ứng dụng **không** bị sập; sidebar hiển thị trạng thái từng mô hình (`Thiếu checkpoint`, `Thiếu dữ liệu train`, `Thiếu cache cục bộ`, `Ollama chưa chạy` hoặc `Thiếu model Ollama`). Khi chạy batch, lỗi được cô lập ở từng mô hình không khả dụng, các mô hình sẵn sàng vẫn chạy bình thường và người dùng có thể bấm *Thử lại* riêng sau khi bật Ollama.

---

## 7. Kiểm thử tự động, Notebooks và TensorBoard

### 7.1. Kiểm thử tự động (`pytest`)

```powershell
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
# Chạy riêng bộ kiểm thử Demo (không cần Ollama):
python -m pytest tests/demo -v

# Chạy toàn bộ test suite (167 test cases được pytest collect trên 18 tệp test):
python -m pytest -q
```

**Ghi nhận thực tế kiểm thử gần nhất:**
- Toàn bộ repository collect được `167` test cases (`python -m pytest --collect-only -q`).
- Trong đợt xác minh gần nhất trước khi push demo (`commit 81ef5c0`), bộ kiểm thử `tests/demo` đạt **`22 passed, 1 skipped`** (`test_real_ollama_qwen25_7b_inference` bị bỏ qua vì Ollama không bật). Toàn bộ `167` test cases **chưa** được chạy lại trọn vẹn trong đợt cập nhật tài liệu này (không đánh đồng số test collected với số test passed).

### 7.2. Notebooks (14 notebooks, 25 biểu đồ)

Tất cả **14 notebook** trong `notebooks/` đều đã lưu sẵn outputs (bao gồm đúng **25 image outputs** đã đếm trực tiếp từ `.ipynb`) nên có thể mở xem ngay trên GitHub hoặc JupyterLab mà không cần chạy lại.

Trước khi chạy `Restart Kernel and Run All`:
- Chọn kernel Python đã cài `requirements.txt`.
- Chuẩn bị đủ `data/PhoNER_COVID19/data/{word,word_lf,syllable}/`, checkpoints tương ứng và các tệp `predictions.jsonl` (xem Mục 2 và Mục 3).
- Mặc định các cờ `RUN_TRAINING = False`, `RUN_ABLATION_TRAINING = False`, và `RUN_INFERENCE = False` được giữ nguyên để notebook chỉ đọc artifacts và vẽ biểu đồ mà không tự huấn luyện lại hay gọi LLM.

### 7.3. TensorBoard Logs (`live/` và `retrospective/`)

Khởi động TensorBoard tại `http://localhost:6006`:

```powershell
python -m tensorboard.main --logdir runs
```

Phân biệt hai loại nhật ký trong `runs/` (thư mục gitignored, khôi phục từ Release `v1.0-research`):
- `runs/live/bilstm_crf_syllable_full_seed42/`: nhật ký ghi trực tiếp trong quá trình huấn luyện Syllable Full.
- `runs/retrospective/{bilstm_crf_full,bilstm_crf_no_char,phobert_base_v1}/`: nhật ký xuất hồi cứu từ `training_summary.json` lịch sử (kèm `RETROSPECTIVE_NOTICE.txt`, không bịa timestamp hay epoch thiếu).

Nếu muốn chạy lại kịch bản xuất hồi cứu sang thư mục riêng mà không chạm `runs/retrospective/`:

```powershell
python -m ner.evaluation.export_tensorboard `
  --artifact-root . `
  --output-dir runs/retrospective_repro
```
