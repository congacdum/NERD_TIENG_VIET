# Cài PhoBERT từ đầu

## 1. Đời thường

Một terminal là cửa sổ gõ lệnh. Mở PowerShell tại thư mục gốc của repo, nơi có `pyproject.toml`. Môi trường ảo `.venv` giữ các thư viện Python của dự án trong một chỗ riêng. `pip` là công cụ cài các thư viện đó.

Chọn việc cần làm trước khi chuẩn bị dữ liệu.

| Mục tiêu | Chuẩn bị |
| --- | --- |
| Đọc tài liệu | Mã nguồn và các notebook |
| Dự đoán một câu tự tạo | Môi trường CPU, `best.pt` đã được kiểm định và thư mục `tokenizer/` đi kèm |
| Chạy toàn bộ test và notebook theo hồ sơ nghiệm thu | Môi trường CPU, các split cục bộ đã kiểm SHA, cache backbone, checkpoint và hiện vật đã lưu cho từng notebook |
| Thử huấn luyện mới | Train/dev, cache backbone, thư mục đầu ra riêng và một tên run mới |

## 2. Kỹ thuật cơ bản

### Chuẩn bị máy và mở đúng thư mục

1. Trên Windows 64-bit, cài Python 3.11. Hồ sơ tái lập dùng `3.11.0`. Chọn installer Windows 64-bit và bật **Add python.exe to PATH** nếu muốn gõ `python` trực tiếp. Mở lại PowerShell rồi kiểm `python --version` và `Get-Command python`. Nếu cài nhiều bản, kiểm `py -3.11 --version` và dùng `py -3.11 -m venv .venv` ở bước tạo venv. [Python 3.11.0](https://www.python.org/downloads/release/python-3110/)
2. Nếu nhóm gửi ZIP snapshot, giải nén vào thư mục làm việc. Nếu nhóm phát hành qua Git, cài Git, mở lại PowerShell và kiểm `git --version`. Dùng URL nhóm cung cấp, với quyền truy cập được cấp qua nền tảng. Lệnh `git clone` tạo bản sao repo vào một thư mục mới. Chọn revision nhóm bàn giao. [Git cho Windows](https://git-scm.com/install/windows)
3. Trong trình quản lý tệp, mở thư mục có `pyproject.toml`. Có thể gõ `powershell` vào thanh địa chỉ rồi Enter. `Test-Path -LiteralPath 'pyproject.toml'` cần trả `True`. Kiểm snapshot có `src/ner/models/phobert/` và `configs/phobert/default.yaml` trước khi cài.

### Tạo môi trường sạch

Đứng ở gốc repo và chạy lần lượt trong PowerShell. Nếu một lệnh lỗi, dừng tại lệnh đó để xử lý.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip --version
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
python -m pip install -e ".[notebook,test]" -r configs/phobert/requirements.txt "pytest==9.2.0"
python -m pip check
```

Hồ sơ môi trường sạch dùng Python `3.11.0`. Sau khi kích hoạt, kiểm tra kết quả của `python -m pip --version`. `pip 26.3` là phiên bản đã xác minh, trong thư mục `.venv`. Nếu lệnh nâng pip trả phiên bản khác và bạn cần tái lập đúng hồ sơ, cài `python -m pip install "pip==26.3"` rồi kiểm tra lại trước lệnh cài PyTorch CPU. `pip check` thành công khi báo `No broken requirements found.` và trả mã 0. [Hướng dẫn nâng pip](https://pip.pypa.io/en/stable/installation/#upgrading-pip)

Trên Bash có Python 3.11, tạo môi trường với `python3.11 -m venv .venv` rồi kích hoạt bằng `source .venv/bin/activate`. Tiếp tục từ lệnh nâng pip ở trên. Đối chiếu hồ sơ theo hệ điều hành và kiến trúc của máy đang dùng. Kết quả cài sạch đã ghi nhận trên Windows.

Nếu PowerShell chặn kích hoạt, dùng `.\.venv\Scripts\python.exe` thay cho `python` trong từng lệnh tiếp theo. Cách này chọn đúng trình thông dịch cho phiên làm việc. Nếu cần làm sạch thí nghiệm cài đặt, tạo venv ở một thư mục tạm tự chọn và giữ nguyên checkpoint, dữ liệu cùng các tệp của repo.

### Chuẩn bị dữ liệu khi bước bạn chọn cần đến

Mỗi thành viên tự lấy từ nguồn VinAI tại commit `9af190aa76adcfad0a2d14fab9bcab2b252c9c2e`. Dữ liệu dùng cho nghiên cứu hoặc giáo dục, cần trích dẫn bài báo và không được phân phối lại dưới dạng gốc hoặc chỉnh sửa. Giữ cục bộ các split, dự đoán theo câu, ví dụ lỗi và từ vựng dựng từ train. [Điều khoản của VinAI tại commit ghim](https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e/README.md) · [Bài báo PhoNER_COVID19](https://aclanthology.org/2021.naacl-main.173/)

Tên tệp và SHA-256 raw là các giá trị kiểm tra khi lưu. Mở liên kết raw hoặc dùng **Save Link As**, lưu với đúng đuôi `.json` và nguyên byte vào `data/PhoNER_COVID19/data/word/` ở gốc repo hoặc thư mục bạn chọn qua `NER_DATA_DIR`. Kiểm tra tệp đích trước khi tải để tránh ghi đè. Smoke và full train dùng train/dev. Chỉ chuẩn bị test khi quy trình đã được duyệt cần đến nó.

| Tệp | Số câu | SHA-256 raw |
| --- | ---: | --- |
| [train_word.json](https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e/data/word/train_word.json) | 5.027 | `0686f29542592435b536c350706e280b58440dd23634fc161bc1a0544702a44c` |
| [dev_word.json](https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e/data/word/dev_word.json) | 2.000 | `64ce7daafe9576fb7a849126e1829c0fb714a29a2e4d6f2a572957996add8377` |
| [test_word.json](https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e/data/word/test_word.json) | 3.000 | `5a10741ca499c2232db702f326eae03224f62b72aeadc9437a9fa1683708a2df` |

Ví dụ kiểm cả train và dev ở vị trí mặc định, chỉ in thông tin checksum.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath @(
    'data/PhoNER_COVID19/data/word/train_word.json',
    'data/PhoNER_COVID19/data/word/dev_word.json'
)
```

Đối chiếu từng giá trị với bảng, chữ hoa và chữ thường trong chuỗi SHA tương đương. Trên Bash, dùng `sha256sum` với cùng các đường dẫn. Nếu có lệch, kiểm tra commit, nhánh tải và việc công cụ có đổi xuống dòng hay không. Giữ nguyên tệp đã xác minh. Lịch sử BiLSTM–CRF dùng manifest CRLF, còn pipeline PhoBERT ghim byte LF của VinAI. Phép đối chiếu LF→CRLF với manifest lịch sử chỉ thực hiện trong bộ nhớ. SHA của checkpoint nhị phân và split ngoài tính trên byte lưu thật (`Get-FileHash` / `sha256_file`). JSON/JSONL do PhoBERT tạo (như `metrics.json`) ghim theo chuẩn canonical UTF-8 LF (`sha256_canonical_lf`, dùng lệnh Python chạy trực tiếp trên working tree trong [README.md](README.md) và [RUN_GUIDE.md](RUN_GUIDE.md) để cho cùng kết quả trên cả LF và CRLF trước khi commit; cách đọc Git blob chỉ áp dụng khi tệp đã có trong `HEAD` và cần băm SHA-256 các byte trả về từ `git cat-file blob HEAD:<path>`).

### Chuẩn bị model và bật offline

Backbone dùng `vinai/phobert-base` revision `01daacda68afe13d83023d16ec647239e344a1e6`, với tokenizer chậm `PhobertTokenizer`. Model upstream theo MIT, áp dụng điều khoản và giữ thông báo giấy phép khi phân phối phần được cấp phép. Quyền dùng dữ liệu được quy định riêng. [Model card tại revision ghim](https://huggingface.co/vinai/phobert-base/tree/01daacda68afe13d83023d16ec647239e344a1e6)

- **Suy luận với model đã huấn luyện.** Đặt `best.pt` cạnh thư mục `tokenizer/` theo cấu trúc trong README. Dùng bản đã xác minh và đối chiếu SHA-256 raw `a1411c2aea87bcd62a111f480109cd3e29a963e1498d0645fd10395d9c165999` cho `base_v1_seed42_r01`. Cache backbone chỉ phục vụ khởi tạo lượt huấn luyện mới. [Vị trí hiện vật và cache](README.md)
- **Khởi tạo smoke/train mới.** Dùng khối lệnh chuẩn bị cache bên dưới trong terminal có mạng và chưa đặt cờ offline.
- **Tách các thư mục.** `NER_PROJECT_ROOT` trỏ tới gốc source nếu chạy ở nơi khác. `NER_DATA_DIR` trỏ thẳng tới thư mục chứa split. `NER_ARTIFACT_ROOT` là gốc chứa `checkpoints/`, `results/`, `handover/`. Nếu đổi gốc hiện vật, cập nhật cả đường dẫn truyền vào CLI. Các ví dụ ở đây dùng vị trí mặc định. [Quy ước đường dẫn](README.md)

Khối PowerShell này đọc pin trong YAML và lấy đúng các tệp cần cho backbone/tokenizer. Cache mặc định là `checkpoints/phobert/_hf_cache/hub` dưới gốc hiện vật. Khi đặt `HF_HOME`, dùng `hub` bên dưới thư mục đó ở cả bước chuẩn bị lẫn lúc chạy.

```powershell
@'
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from ner.models.phobert.paths import artifact_root, load_yaml_config

config, _ = load_yaml_config("configs/phobert/default.yaml")
hf_home = os.environ.get("HF_HOME")
cache = Path(hf_home) / "hub" if hf_home else artifact_root() / "checkpoints/phobert/_hf_cache/hub"
snapshot_download(
    repo_id=config["pretrained_model_name"],
    revision=config["pretrained_revision"],
    cache_dir=str(cache),
    allow_patterns=[
        "config.json", "pytorch_model.bin", "vocab.txt", "bpe.codes",
        "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    ],
)
'@ | python -B -
```

Sau khi chuẩn bị xong, bật offline trong terminal sẽ chạy dự đoán hoặc test.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -B -W error -m ner.models.phobert.predict --help
```

Nếu CLI không import được, kiểm tra terminal đang dùng Python trong venv và đã cài `-e .`. Nếu báo thiếu checkpoint hoặc tokenizer, kiểm tra cặp tệp đi cùng run trước khi tiếp tục. Xem các bước chạy và kết quả mẫu theo từng mục tiêu. [Hướng dẫn chạy](RUN_GUIDE.md)

### Nếu cần huấn luyện bằng GPU

Demo và test CPU dùng venv ở trên. Với lượt train GPU được duyệt, mở một notebook riêng tư trên Kaggle, dùng tài khoản của mình và chọn GPU cho phiên làm việc. Chỉ chuẩn bị snapshot ghim, cache backbone và train/dev theo điều khoản dữ liệu. Chạy cổng kiểm môi trường, provenance, AMP và resume trước full train. Hồ sơ đã xác minh profile Tesla T4, CUDA 13.0 và fp16. Lấy về hiện vật được phép, kiểm SHA raw rồi dọn dữ liệu khỏi phiên làm việc. [Tài liệu Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [Mẫu chạy GPU](RUN_GUIDE.md)

## 3. Chuẩn bị phản biện

- **Vì sao nâng pip trước?** Trong lần cài sạch trên Python 3.11.0, pip 22.3 báo thiếu `flit_core<4,>=3.11` và lệnh wheel CPU thoát mã 1. Quy trình sau khi nâng lên pip 26.3 cài được wheel CPU, `pip check` thành công và 99/99 test tích hợp qua. Ghi lại phiên bản và mã thoát của máy bạn khi kiểm chứng.
- **Đâu là bằng chứng tái lập?** Ghi revision mã, revision backbone/dữ liệu, SHA config và raw SHA của các split và hiện vật đã dùng. Tái lập môi trường CPU xác nhận quy trình cài và nạp. Với lượt train GPU, ghi cả CUDA, phần cứng và profile AMP để hiểu phạm vi đối chiếu. [Kiến trúc và provenance](architecture.md)
- **Tại sao để test chính thức đứng riêng?** Run đã khóa được chọn bằng dev. Đọc metrics đã lưu và manifest khi muốn kiểm tra kết quả. Đưa những hiện vật đó cho người cần tích hợp theo phạm vi giấy phép và dữ liệu của dự án. [Quy trình kiểm tra bàn giao](RUN_GUIDE.md)
