# Chạy và kiểm tra PhoBERT

## 1. Đời thường

Dự đoán một câu tự tạo cho thấy model nạp được. Test tự động kiểm các quy tắc của code. Notebook giúp xem thuật toán và kết quả đã lưu. Có thể chuẩn bị cả ba để demo offline. [Cài đặt từ đầu](SETUP_FROM_SCRATCH.md)

Mở PowerShell ở gốc repo và kích hoạt venv. Ví dụ dùng các đường dẫn mặc định. Giữ nguyên run `base_v1_seed42_r01`. Lượt `official_test` đã thực hiện một lần trên checkpoint được khóa. Khi cần kiểm tra hoặc trình diễn, đọc kết quả đã lưu.

## 2. Kỹ thuật cơ bản

### CLI, test và dự đoán một câu tự tạo

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -B -W error -m ner.models.phobert.trainer --help
python -B -W error -m ner.models.phobert.evaluate --help
python -B -W error -m ner.models.phobert.predict --help
python -B -m pytest -p no:cacheprovider tests/phobert -q
# Phạm vi đầy đủ nếu cần kiểm test tự động tích hợp của cả hai phần
python -B -m pytest -p no:cacheprovider tests/bilstm_crf tests/phobert -q
```

Truyền đường dẫn test vì `pyproject.toml` mặc định thu thập test BiLSTM–CRF. Hai lệnh pytest là hai phạm vi để chọn. Chuẩn bị các split cục bộ và cache đã ghim cho test tích hợp có đọc chúng. Xem cả số `passed`, `skipped` và mã thoát. Hồ sơ cài sạch đã ghi nhận 99 test tích hợp qua.

Lệnh sau dùng checkpoint đã xác minh và thư mục `tokenizer/` đi cùng. Câu tự tạo đã tách từ trước.

```powershell
python -B -m ner.models.phobert.predict --checkpoint checkpoints/phobert/base_v1_seed42_r01/best.pt --text "Bệnh_nhân ở Hà_Nội ." --device cpu --json
```

Kết quả tham chiếu có bốn nhãn `O O B-LOCATION O`. Span `LOCATION` ở `[2, 3)`, đếm từ 0. Đoạn sau kiểm hai encoding riêng trên tiến trình con và so JSON sau khi giải mã stdout.

```powershell
@'
import json
import os
import subprocess
import sys

command = [
    sys.executable, "-B", "-m", "ner.models.phobert.predict",
    "--checkpoint", "checkpoints/phobert/base_v1_seed42_r01/best.pt",
    "--text", "B\u1ec7nh_nh\u00e2n \u1edf H\u00e0_N\u1ed9i .",
    "--device", "cpu", "--json",
]
results = {}
for encoding in ("utf-8", "cp1252"):
    child_env = dict(os.environ, PYTHONIOENCODING=encoding)
    stdout = subprocess.check_output(command, env=child_env)
    results[encoding] = json.loads(stdout.decode(encoding))
assert results["utf-8"] == results["cp1252"]
print(results["utf-8"]["pred_labels"])
'@ | python -B -
```

### Năm notebook độc lập

Chạy `python -m jupyterlab` bằng venv. Mở từng notebook và chọn kernel của venv rồi **Restart Kernel and Run All Cells**. Mỗi notebook tự khởi tạo, nên có thể bắt đầu ở bài phù hợp.

| Notebook | Việc nên xem |
| --- | --- |
| [01_data_and_subword_exploration.ipynb](../../notebooks/phobert/01_data_and_subword_exploration.ipynb) | Thống kê split, minh họa từ → subword |
| [02_alignment_and_architecture.ipynb](../../notebooks/phobert/02_alignment_and_architecture.ipynb) | Cửa sổ, owner, mask và ca biên |
| [03_training.ipynb](../../notebooks/phobert/03_training.ipynb) | Biểu đồ và hồ sơ huấn luyện đã lưu |
| [04_evaluation.ipynb](../../notebooks/phobert/04_evaluation.ipynb) | Metrics dev/test đã lưu và kiểm cặp bàn giao |
| [05_error_and_oov_analysis.ipynb](../../notebooks/phobert/05_error_and_oov_analysis.ipynb) | Nhóm lỗi và OOV tổng hợp |

Khi đọc kết quả, giữ `RUN_TRAINING = False` và `SHOW_LOCAL_ERROR_EXAMPLES = False`. Khi thử huấn luyện mới có chủ đích trong notebook 03, chọn `NEW_RUN_ID` mới trước khi bật `RUN_TRAINING`. Chế độ full training là `TRAIN_MODE = "train"`. Giá trị `"full"` sẽ báo lỗi. Sau khi xem, có thể đóng mà không lưu. Nếu lưu bản chuẩn để chia sẻ, giữ cờ mặc định, dùng **Clear All Outputs** và kiểm các code cell có `outputs: []`, `execution_count: null`.

### Mẫu run riêng, ngoài buổi demo

**Smoke CPU.** Cần train/dev và cache backbone đã ghim. Dùng run ID mới để CLI ghi ở `checkpoints/phobert/_smoke/<run_id>/`.

```powershell
$runId = "phobert_smoke_" + (Get-Date -Format "yyyyMMdd_HHmmss")
python -B -m ner.models.phobert.trainer --config configs/phobert/default.yaml --data-dir data/PhoNER_COVID19/data/word --run-id $runId --mode smoke --device cpu --local-files-only
```

**Full train.** Mẫu Bash chỉ dùng trong phiên GPU riêng đã qua cổng môi trường và provenance. Đặt `NER_DATA_DIR` tới train/dev, chuẩn bị cache và chọn `run_id` mới. Profile đã ghi nhận dùng Tesla T4, CUDA 13.0 và AMP fp16.

```bash
run_id=base_v1_seed42_r02_experiment
PYTHONPATH="$PWD/src" python -B -m ner.models.phobert.trainer \
  --config configs/phobert/default.yaml --data-dir "$NER_DATA_DIR" \
  --run-id "$run_id" --mode train --device cuda:0 --local-files-only \
  --expected-source-root "$PWD/src/ner/models/phobert" \
  --expected-code-snapshot-id 796221c67f4d5d94d2c92f29d051a07d001bb77f820ef7cf66584fe8a54ac80d \
  --expected-config-sha256 2a34471284e9f3681103e72dc4f544bafed4f1c71eead717f23a36874df473ea \
  --expected-train-sha256 0686f29542592435b536c350706e280b58440dd23634fc161bc1a0544702a44c \
  --expected-dev-sha256 64ce7daafe9576fb7a849126e1829c0fb714a29a2e4d6f2a572957996add8377
```

**Dev chẩn đoán.** Ghi sang thư mục riêng và dừng nếu nó đã tồn tại. Giữ output theo câu cục bộ. Khi chỉ cần mốc báo cáo, đọc metrics dev đã lưu.

```powershell
$out = 'checkpoints/phobert/base_v1_seed42_r01/dev_eval'
if (Test-Path -LiteralPath $out) { throw 'Use a new dev diagnostic output directory.' }
python -B -m ner.models.phobert.evaluate --checkpoint checkpoints/phobert/base_v1_seed42_r01/best.pt --data-file data/PhoNER_COVID19/data/word/dev_word.json --output-dir $out --split dev --eval-mode dev --device cpu --eval-batch-size 32
```

### Đọc bàn giao đã khóa

`allow_source_fallback=False` yêu cầu đọc cặp đã phát hành. Hàm trả về `metrics, manifest`. Đoạn dưới chỉ in số liệu tổng hợp. Khi có đủ hiện vật nguồn trên máy, `verify_published_handover` kiểm thêm các tham chiếu và tính nhất quán.

```powershell
@'
from ner.models.phobert.evaluate import load_verified_handover_pair
from ner.models.phobert.io_utils import sha256_canonical_lf
from ner.models.phobert.paths import artifact_root

root = artifact_root()
metrics, manifest = load_verified_handover_pair(
    root / "handover" / "phobert", root, allow_source_fallback=False,
)
print("run:", metrics["run_id"])
print("generation:", metrics["publish_generation_id"])
print("strict micro F1:", metrics["micro"]["f1"])
for relative in (
    "handover/phobert/metrics.json",
    "results/phobert/base_v1_seed42_r01/test/metrics.json",
):
    print(relative, sha256_canonical_lf(root / relative))
'@ | python -B -
```

Cả hai tệp metrics có SHA-256 canonical UTF-8 LF `cc3f6df4d1b52540415d5616558ab937d1b230bbef067850580f7b17b6fd062f` ở bản đã xác minh (`sha256_canonical_lf` trả cùng kết quả trên cả bản LF và CRLF trong working tree trước khi commit; giữ `Get-FileHash`/`sha256_file` cho split ngoài và checkpoint nhị phân). Sau khi tệp đã có trong `HEAD`, có thể băm SHA-256 các byte trả về từ `git cat-file blob HEAD:<path>` theo mẫu Python trong [README.md](README.md). Nếu lệch, dừng và đối chiếu manifest, generation và vị trí hiện vật. Giữ nguyên bản đã khóa khi chẩn đoán. [Mô tả bàn giao](README.md)

## 3. Chuẩn bị phản biện

- **Test chính thức đo gì?** Strict micro F1 `0,9503` trên 3.000 câu của run seed 42, với `11178` span đúng, `11790` span dự đoán và `11735` span gold. Span đúng khớp cả loại và biên. Đây là một lượt test chính thức.
- **Số dev thay đổi ra sao?** So với validation Kaggle fp16, dev CPU fp32 quan sát được `NAME +1 correct, +1 predicted, 0 gold`. Hồ sơ chưa xác định nguyên nhân. OOV dev strict `91,67%` của PhoBERT và mốc BiLSTM–CRF `80,89%` lịch sử lenient dùng quy tắc chấm khác nhau. Đối chiếu định lượng cần cùng scorer và cùng bộ lọc OOV.
- **Một từ xuất hiện hai lần thì sao?** Mỗi từ có một cửa sổ chịu trách nhiệm cho nhãn của nó. `doc_stride=64` là giới hạn cấu hình của phần chồng lấn. Ca độ dài subword `[1,254,1]` có overlap thực tế bằng `0`. [Căn chỉnh và cửa sổ](architecture.md)
- **Bàn giao đã tích hợp chưa?** Cặp manifest/metrics là giao diện của Người 2. `PERSON_2_COMPLETE` cần nghiệm thu phạm vi Người 2. `PENDING_TEAM_PERSON_3` theo dõi việc chạy evaluator chung. Cần kết quả chạy và xác nhận của Người 3 để ghi tích hợp hoàn tất.
