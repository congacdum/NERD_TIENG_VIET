# PhoBERT-base cho PhoNER_COVID19

Pipeline gán nhãn thực thể trên câu tiếng Việt đã tách từ. Mô hình dùng PhoBERT-base v1 và đầu phân loại tuyến tính. Run đã nghiệm thu là `base_v1_seed42_r01`, seed 42. Xem [giải thích kiến trúc](architecture.md) để theo dõi từ subword đến span thực thể.

## Dữ liệu, mô hình và giấy phép

- **Dữ liệu** dùng bản word-level của `VinAIResearch/PhoNER_COVID19` tại commit `9af190aa76adcfad0a2d14fab9bcab2b252c9c2e`. Train có 5.027 câu, dev có 2.000 câu và test có 3.000 câu. Cá nhân chuẩn bị ba split trực tiếp từ nguồn ghim. Điều khoản VinAI giới hạn mục đích nghiên cứu hoặc giáo dục, yêu cầu trích dẫn bài báo và cấm phân phối lại dữ liệu hoặc một phần dữ liệu dưới dạng gốc hay đã chỉnh sửa. Giữ cục bộ split, predictions, ví dụ lỗi, từ vựng dựng từ train và output chứa câu thật. Khi chia sẻ dùng số liệu tổng hợp đã rà soát. [Điều khoản tại commit VinAI](https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e/README.md)
- **Mô hình** dùng `vinai/phobert-base` tại `pretrained_revision=01daacda68afe13d83023d16ec647239e344a1e6` và `PhobertTokenizer` (slow BPE). Revision được ghim trong YAML trước khi tải. MIT áp dụng cho PhoBERT upstream; khi chuyển phần được cấp phép MIT, giữ thông báo bản quyền và giấy phép đi kèm. Điều khoản dữ liệu vẫn áp dụng cho nội dung từ tập VinAI. Manifest và metrics dạng tổng hợp là gói bàn giao của pipeline; giữ `best.pt` và tokenizer trong khu vực artifact cục bộ. [Revision mô hình](https://huggingface.co/vinai/phobert-base/tree/01daacda68afe13d83023d16ec647239e344a1e6) · [Giấy phép MIT của PhoBERT](https://github.com/VinAIResearch/PhoBERT/blob/master/LICENSE)
- **Trích dẫn** Thinh Hung Truong, Mai Hoang Dao và Dat Quoc Nguyen (2021), *COVID-19 Named Entity Recognition for Vietnamese*, NAACL-HLT, trang 2146–2153, DOI `10.18653/v1/2021.naacl-main.173`. Mô hình được mô tả bởi Dat Quoc Nguyen và Anh Tuan Nguyen (2020), *PhoBERT: Pre-trained language models for Vietnamese*, Findings of EMNLP. [Bài báo dữ liệu](https://aclanthology.org/2021.naacl-main.173/) · [Bài báo PhoBERT](https://aclanthology.org/2020.findings-emnlp.92/)

## Cài đặt

| Profile đã xác minh | Python và PyTorch | Thư viện dùng chung | Mục đích |
| --- | --- | --- | --- |
| Local CPU | Python 3.11.0, `torch==2.15.0+cpu` | `transformers==4.57.6`, `huggingface-hub==0.36.2`, `seqeval==1.2.2` | Test, notebook, suy luận và đánh giá fp32. Profile test dùng `pytest==9.2.0`. |
| Kaggle Private GPU | Python 3.13.16, `torch==2.11.0+cu130`, Tesla T4, CUDA 13.0, chạy trên một GPU `cuda:0` | Cùng ba phiên bản ghim | Cổng CUDA và full training AMP fp16. |

Từ gốc repo trên Windows, tạo môi trường bằng Python 3.11 và dùng chính Python của môi trường đó.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
python -m pip install -e ".[notebook,test]" -r configs/phobert/requirements.txt "pytest==9.2.0"
python -m pip check
```

Trên Linux, tạo venv bằng `python3.11 -m venv .venv` và kích hoạt bằng `source .venv/bin/activate`, sau đó dùng cùng các lệnh pip. Nâng `pip` trước lệnh cài PyTorch CPU (`pip 26.3` là phiên bản đã xác minh; trên venv mới dùng `pip 22.3` đi kèm Python 3.11.0, lệnh wheel CPU báo thiếu `flit_core<4,>=3.11` và thoát mã 1). JupyterLab cần chọn kernel của `.venv`. Lần chạy notebook đã xác minh dùng `nbformat 5.11.1`, `nbclient 0.11.0`, `ipykernel 7.4.0` và `matplotlib 3.11.2`.

Nhánh khởi tạo backbone nạp `pytorch_model.bin`. Yêu cầu `torch>=2.6.0` vì PyTorch 2.6.0 chứa bản sửa CVE-2025-32434, ảnh hưởng cả lần nạp với `weights_only=True` trên bản cũ. [Thông báo bảo mật của PyTorch](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6)

Trên Kaggle Private, giữ PyTorch CUDA của image đã xác minh. Cài ba bản ghim trước khi import Transformers, rồi khởi chạy bằng tiến trình Python mới với `PYTHONPATH` trỏ vào `src` của snapshot đã băm.

```bash
python -m pip install "transformers==4.57.6" "huggingface-hub==0.36.2" "seqeval==1.2.2"
python -m pip check
export PYTHONPATH="$PWD/src"
```

Local yêu cầu `pip check` sạch. Cổng Kaggle yêu cầu 0 xung đột ngăn xếp chính. Trên image đã xác minh, `pip check` trả 11 dòng từ 8 distribution ngoại vi (bigframes, google-colab, dopamine-rl, moviepy, ydf, gradio-client, gradio, diffusers), với 0/8 gói được nạp ở hai thời điểm kiểm tra namespace. Đọc tên gói chủ của từng dòng và đối chiếu runtime thực tế trước khi train. Cell tổng hợp kiểm AMP overflow và CUDA resume theo đúng `trainer.py`. Trên Kaggle chỉ dùng phiên Private, nạp train/dev khi chạy full training và dọn dữ liệu tạm sau phiên.

## Đường dẫn và chạy offline

| Biến | Chức năng |
| --- | --- |
| `NER_PROJECT_ROOT` | Gốc source repo nếu chạy từ thư mục khác. |
| `NER_DATA_DIR` | Thư mục chứa `train_word.json`, `dev_word.json`, `test_word.json`. Mặc định `data/PhoNER_COVID19/data/word/`. |
| `NER_ARTIFACT_ROOT` | Gốc của `checkpoints/`, `results/`, `handover/`. Khi đặt biến, đổi cả đối số file và thư mục CLI sang root này. |

Các ví dụ CLI bên dưới chạy từ project root và dùng layout mặc định. Với phiên offline, thiết lập các cờ sau. Trong Bash dùng `export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
```

`best.pt` đi cùng thư mục `tokenizer/` và dùng được cho inference offline. Để **khởi tạo lượt train mới** hoặc chạy smoke, chuẩn bị sẵn backbone và tokenizer tại revision ghim trong cache HF. Có thể chọn `HF_HOME` trỏ vào `checkpoints/phobert/_hf_cache` trước khi chuẩn bị cache. Bước chuẩn bị cache cần kết nối và dùng revision trong YAML. Trong một terminal có mạng và chưa bật cờ offline, có thể nạp sẵn đúng các file cần thiết bằng lệnh sau. Dataset tách biệt với cache model.

```text
python -c "import os; from pathlib import Path; from ner.models.phobert.paths import load_yaml_config, artifact_root; from huggingface_hub import snapshot_download; cfg, _ = load_yaml_config('configs/phobert/default.yaml'); cache = Path(os.environ['HF_HOME']) / 'hub' if os.environ.get('HF_HOME') else artifact_root() / 'checkpoints/phobert/_hf_cache/hub'; snapshot_download(repo_id=cfg['pretrained_model_name'], revision=cfg['pretrained_revision'], cache_dir=str(cache), allow_patterns=['config.json','pytorch_model.bin','vocab.txt','bpe.codes','tokenizer_config.json','special_tokens_map.json','added_tokens.json'])"
```

Bật lại hai cờ offline trước khi chạy smoke hoặc train từ cache. Nếu đã đặt HF_HOME, dùng thư mục hub bên dưới HF_HOME cho bước tải để CLI và lệnh chuẩn bị cache cùng đọc một nơi.

## Kiểm tra, notebook và CLI

```powershell
python -B -m pytest -p no:cacheprovider tests/phobert -q
python -B -m pytest -p no:cacheprovider tests/bilstm_crf tests/phobert -q
python -B -m ner.models.phobert.predict --checkpoint checkpoints/phobert/base_v1_seed42_r01/best.pt --device cpu --text "Bệnh_nhân ở Hà_Nội ." --json
```

Câu demo là tổng hợp, dấu gạch dưới nối âm tiết của một từ. Inference nạp checkpoint bằng `weights_only=True`, xác minh hash của tokenizer và chạy `model.eval()`.

| Notebook trong `notebooks/phobert/` | Nội dung chính |
| --- | --- |
| `01_data_and_subword_exploration.ipynb` | Schema split, checksum, nhãn, phân phối độ dài, subword và `<unk>`. |
| `02_alignment_and_architecture.ipynb` | Mapping word/subword, biên cửa sổ, vị trí owner và cấu trúc mô hình. |
| `03_training.ipynb` | Đọc lịch sử train đã lưu, provenance và cổng CUDA; `RUN_TRAINING=False` mặc định. |
| `04_evaluation.ipynb` | Đọc handover, đối chiếu predictions đã lưu với seqeval và demo trên hai câu tổng hợp. |
| `05_error_and_oov_analysis.ipynb` | Bốn nhóm lỗi, BIO lỗi, OOV strict và subword; `SHOW_LOCAL_ERROR_EXAMPLES=False`. |

Mở từng notebook bằng kernel của `.venv` và dùng **Restart Kernel and Run All Cells**. Để chạy đầy đủ cần split cục bộ và artifact đúng run. Lưu hoặc chia sẻ bản notebook đã xóa output. Bật huấn luyện trong notebook 03 chỉ khi chủ động tạo run mới.

### Smoke và huấn luyện mới

Smoke chạy trên tập con train/dev, lưu dưới `checkpoints/phobert/_smoke/<run_id>/`. Chọn `run_id` mới cho từng lượt.

```powershell
python -B -m ner.models.phobert.trainer --config configs/phobert/default.yaml --data-dir data/PhoNER_COVID19/data/word --run-id phobert_smoke_demo --mode smoke --device cpu --local-files-only
```

Mẫu full train dùng GPU đã qua cổng CUDA và mã nguồn ghim của run. Chạy từ gốc snapshot trên shell Bash của runtime, với `NER_DATA_DIR` đã đặt tới thư mục train/dev và cache backbone sẵn. Giữ seed 42 và cấu hình `default.yaml`.

```bash
PYTHONPATH="$PWD/src" python -B -m ner.models.phobert.trainer \
  --config configs/phobert/default.yaml --data-dir "$NER_DATA_DIR" \
  --run-id base_v1_seed42_r02_experiment --mode train --device cuda:0 --local-files-only \
  --expected-source-root "$PWD/src/ner/models/phobert" \
  --expected-code-snapshot-id 796221c67f4d5d94d2c92f29d051a07d001bb77f820ef7cf66584fe8a54ac80d \
  --expected-config-sha256 2a34471284e9f3681103e72dc4f544bafed4f1c71eead717f23a36874df473ea \
  --expected-train-sha256 0686f29542592435b536c350706e280b58440dd23634fc161bc1a0544702a44c \
  --expected-dev-sha256 64ce7daafe9576fb7a849126e1829c0fb714a29a2e4d6f2a572957996add8377
```

Phục hồi có chủ đích bằng `--resume` trên chính run và provenance tương ứng; `last_state.pt` lưu tại biên epoch. Seed cố định hỗ trợ tái lập, còn GPU/CUDA, thư viện và AMP fp16 có thể làm đổi số học hoặc cách thực thi. Chạy lại cổng môi trường khi profile đổi. `hardware_changed` ghi nhận khác GPU/CUDA hoặc số thiết bị RNG khi phục hồi. Full training đã nghiệm thu chạy một phiên liên tục, `resumed_from_epoch=null`.

### Đánh giá dev và đọc official test

Để chạy **một lượt dev chẩn đoán riêng**, dùng `dev_eval` dưới checkpoint, giữ bản dev đã công bố trong `results/`.

```powershell
python -B -m ner.models.phobert.evaluate --checkpoint checkpoints/phobert/base_v1_seed42_r01/best.pt --data-file data/PhoNER_COVID19/data/word/dev_word.json --output-dir checkpoints/phobert/base_v1_seed42_r01/dev_eval --split dev --eval-mode dev --device cpu --eval-batch-size 32
```

Official test của `base_v1_seed42_r01` đã thực thi **một lần** và đã nghiệm thu. Dùng notebook 04 hoặc metrics đã lưu để kiểm định. Lệnh dưới đây là bản ghi tái lập của lần đã duyệt, dành cho đối chiếu, không dùng như bước `Run All`. Entry point kiểm `official_lock.json` và bản chọn độc lập `checkpoints/phobert/official_test_selection.json` trước khi nạp model, và từ chối khi thư mục kết quả official đã có đầu ra.

```text
python -B -m ner.models.phobert.evaluate --checkpoint checkpoints/phobert/base_v1_seed42_r01/best.pt --data-file data/PhoNER_COVID19/data/word/test_word.json --output-dir results/phobert/base_v1_seed42_r01/test --split test --eval-mode official_test --expected-data-sha256 5a10741ca499c2232db702f326eae03224f62b72aeadc9437a9fa1683708a2df --expected-checkpoint-sha256 a1411c2aea87bcd62a111f480109cd3e29a963e1498d0645fd10395d9c165999 --official-lock-path checkpoints/phobert/base_v1_seed42_r01/official_lock.json --device cpu --eval-batch-size 32
```

## Artifact và kiểm checksum

- `checkpoints/phobert/base_v1_seed42_r01/` chứa `best.pt`, tokenizer, summary, validation metrics và lock. `results/phobert/base_v1_seed42_r01/{dev,test}/` chứa metrics tổng hợp; predictions và error summary có dữ liệu nguồn nên giữ local. `dev/dev_oov_subword_summary.json` lưu số liệu tổng hợp.
- `handover/phobert/manifest.json` ghim checkpoint, SHA và `publish_generation_id`; `handover/phobert/metrics.json` sao chép đúng byte của `test/metrics.json`. Dùng `load_verified_handover_pair` với `allow_source_fallback=False` khi đọc bản bàn giao. `verify_published_handover` kiểm rộng hơn khi còn đủ artifact cục bộ.

| Nhóm | Chuẩn SHA-256 |
| --- | --- |
| JSON/JSONL do PhoBERT tạo | Canonical UTF-8 LF. Khi checkout CRLF trên Windows, băm nội dung LF bằng hàm chuẩn hoặc băm Git blob sau khi file đã được commit. |
| Binary và split ngoài | Băm đúng raw bytes của `best.pt` và split. Ba split chính thức có LF nguyên bản, ghim tại `manifest.dataset.raw_sha256_lf`. `historical_baseline_crlf_sha256` chỉ để đối chiếu phiên bản CRLF lịch sử. |

Hai lệnh Python đầu dùng được trên Windows và Linux. Lệnh băm Git blob cũng dùng được trên cả hai hệ điều hành và chỉ áp dụng sau khi file có trong `HEAD`. Dùng `subprocess.check_output` để tránh đổi dòng qua pipeline văn bản PowerShell.

```text
python -c "from ner.models.phobert.io_utils import sha256_canonical_lf; print(sha256_canonical_lf('handover/phobert/metrics.json'))"
python -c "from ner.models.phobert.io_utils import sha256_file; print(sha256_file('checkpoints/phobert/base_v1_seed42_r01/best.pt'))"
python -c "import hashlib, subprocess; print(hashlib.sha256(subprocess.check_output(['git','cat-file','blob','HEAD:handover/phobert/metrics.json'])).hexdigest())"
```

## Kết quả đã nghiệm thu

| Phép đo | F1 strict micro | Correct / predicted / gold |
| --- | ---: | --- |
| Dev tại epoch 5 trên Kaggle fp16 | 0,958603 | 7.190 / 7.523 / 7.478 |
| Dev CPU fp32 | 0,958672 | 7.191 / 7.524 / 7.478 |
| Official test CPU fp32 | **0,950308** | **11.178 / 11.790 / 11.735** |
| Dev OOV strict | 0,916718 | 743 / 801 / 820 |
| Dev in-vocab strict | 0,963755 | 6.448 / 6.723 / 6.658 |

Checkpoint chọn ở epoch 5, dừng sớm ở epoch 8, có 2.518 bước optimizer và 2 bước AMP bị bỏ qua. Chênh lệch dev CPU so với dev Kaggle theo số đếm là `NAME` +1 correct, +1 predicted và 0 gold; nguyên nhân chưa được xác định.

Official test có P **0,948092**, R **0,952535** và 85 chuyển tiếp BIO lỗi trên 74/3.000 câu. FN 557 gồm 288 sai biên, 105 sai loại, 164 bỏ sót; FP 612 gồm 286 sai biên, 101 sai loại, 225 dư. F1 dùng exact span đúng cả biên và loại; BIO lỗi được đếm riêng.

Điểm Dev OOV **80,89%** của BiLSTM–CRF là số lịch sử dùng cách tách span lenient. So sánh định lượng trực tiếp cần xác minh hai cách chấm tương đương hoặc dùng cùng strict IOB2 scorer và cùng bộ lọc OOV cho cả hai. Dev của PhoBERT có 59.325 subword trên 56.283 từ, 179 mảnh `<unk>` trên 20 câu. F1 **0,756757** ở các span có `<unk>` dựa trên 39 gold spans.
