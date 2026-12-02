# Nhận diện thực thể tiếng Việt

Đồ án so sánh BiLSTM–CRF + Character CNN, PhoBERT fine-tuning và LLM few-shot trên bài toán Vietnamese NER. Benchmark dùng PhoNER_COVID19 word-level. Mục tiêu là so sánh chất lượng nhận diện theo đúng biên và loại thực thể, rồi phân tích những lỗi mỗi cách tiếp cận mắc phải. Evaluation chung là phần tích hợp bắt buộc. LLM few-shot là phần mở rộng nếu phạm vi và tài nguyên cho phép.

## Cấu trúc repository

```
NERD_TIENG_VIET/
├── notebooks/{bilstm_crf,phobert,llm}/
├── src/ner/
│   ├── models/{bilstm_crf,phobert,llm}/
│   └── evaluation/
├── configs/{bilstm_crf,phobert,llm}/
├── tests/{bilstm_crf,phobert,llm,evaluation}/
├── docs/{bilstm_crf,phobert,llm}/
├── handover/{bilstm_crf,phobert,llm}/
├── results/bilstm_crf/                     # Metrics tổng hợp đã rà soát
├── data/                                   # Chuẩn bị local
├── checkpoints/                            # Chuẩn bị local
├── README.md
├── pyproject.toml
└── .gitignore
```

| Thư mục | Nội dung |
|---|---|
| notebooks | Quy trình thực nghiệm, biểu đồ, phân tích và giải thích |
| src | Model, dataset adapters, training và evaluation dùng lại |
| configs | Tham số, seed và cấu hình từng experiment |
| tests | Kiểm thử model, alignment và evaluation |
| docs | Hướng dẫn cài đặt và tái lập theo mô hình |
| handover | Manifest và metrics tổng hợp để tích hợp |
| data, checkpoints | Dataset và weights local |
| results | Kết quả theo run. Git chỉ nhận metadata đã rà soát |

BiLSTM–CRF đã có implementation. Các thư mục PhoBERT, LLM và evaluation chung được đặt chỗ bằng `.gitkeep` để thành viên bổ sung.

## Tiến độ và phân công

| Thành viên | Phạm vi | Trạng thái |
|---|---|---|
| Người 1 | BiLSTM–CRF và Character CNN | Hoàn thành implementation và thực nghiệm. Thiết lập cấu trúc chung |
| Người 2 | PhoBERT fine-tuning | Phần cần bổ sung và xác minh |
| Người 3 | Evaluation chung và LLM few-shot nếu thực hiện | Phần cần bổ sung và xác minh |

### Người 1 · BiLSTM–CRF

Word Embedding và Character Embedding/CNN tạo vector đầu vào cho BiLSTM hai chiều. Linear projection sinh emission, CRF PyTorch tự triển khai tính loss và giải mã BIO. Phần bàn giao gồm training, evaluation, ablation, lỗi/OOV, sáu notebook, unit tests và metadata.

| Chỉ số | Full Model | No Character CNN |
|---|---:|---:|
| Validation entity micro F1 | 92,90% | 90,48% |
| Test entity micro F1 | 92,50% | 89,48% |
| OOV-specific F1 trên dev | 80,89% | 71,63% |
| Tham số trainable | 842.840 | 765.400 |

Ablation dùng một seed và hai kiến trúc có số tham số khác nhau. Full Model được huấn luyện trước bản sửa CRF từ `-1e4` sang `-inf`. Đối chiếu khi inference cho thấy predictions và metrics Full giữ nguyên. Xem [hướng dẫn BiLSTM–CRF](docs/bilstm_crf/README.md), [manifest](handover/bilstm_crf/manifest.json) và [đối chiếu validation/OOV](results/bilstm_crf/validation_comparison.json).

### Người 2 · PhoBERT

Làm việc trong `notebooks/phobert/`, `src/ner/models/phobert/`, `configs/phobert/`, `tests/phobert/`, `docs/phobert/` và `handover/phobert/`.

1. Đọc split chính thức, xử lý subword tokenization và kiểm thử căn chỉnh BIO từ word sang subword. Ghi rõ cách mask padding và special tokens.
2. Fine-tune PhoBERT cho NER, chọn checkpoint theo **validation entity micro F1**, rồi đánh giá checkpoint đã chốt trên test.
3. Quy đổi dự đoán về đúng thứ tự và số token word-level. Xuất predictions và metrics tổng thể, theo loại và gold support theo hợp đồng bên dưới. Viết tests cho alignment và evaluation.
4. Viết notebook độc lập về chuẩn bị dữ liệu, label alignment, fine-tuning và đánh giá. Thêm hướng dẫn cài dependency, model identifier, thiết lập, seed và tái lập trong tài liệu PhoBERT.

Hoàn thành khi model chạy được, giữ đủ token và câu, predictions khớp official split, checkpoint được chọn từ dev, metrics tương thích và notebook chạy độc lập. Đánh giá dựa trên tính đúng đắn và khả năng tái lập, không đặt ngưỡng F1 tùy ý.

### Người 3 · Evaluation chung và LLM few-shot

Đặt evaluator tại `src/ner/evaluation/` và tests tại `tests/evaluation/`. Phần LLM dùng `notebooks/llm/`, `src/ner/models/llm/`, `configs/llm/`, `tests/llm/`, `docs/llm/` và `handover/llm/`.

1. **Evaluation chung:** đọc predictions BiLSTM–CRF và PhoBERT, kiểm tra schema, ID, tokens, gold labels và BIO với split chính thức. Tính micro P/R/F1 và per-type P/R/F1/support, đối chiếu với seqeval, lập bảng so sánh, biểu đồ và phân tích lỗi.
2. **Nếu thực hiện LLM:** thiết kế prompt, chọn ví dụ few-shot từ train, quy định output có cấu trúc, parse sang BIO word-level và kiểm thử response lỗi, thiếu prediction hoặc sai alignment. Ghi model ID, prompt, sampling parameters và số lần gọi. Báo cáo lỗi và cách xử lý từng trường hợp để đủ số câu. Giữ prompt chia sẻ ở dạng không chứa ví dụ bị hạn chế phân phối.
3. Đánh giá theo cùng giao thức. Nếu LLM chỉ chạy trên tập con, công bố số mẫu, quy tắc chọn và chạy các mô hình còn lại trên đúng tập con đó khi so sánh trực tiếp. Dùng bảng riêng cho kết quả toàn bộ test.
4. Xác minh điều kiện sử dụng dữ liệu trước khi gửi dữ liệu tới dịch vụ LLM bên ngoài. API keys lấy từ môi trường và giữ local.

## Quy chuẩn notebook và Python

Notebook trình bày quy trình, điều phối các bước training/evaluation, phân tích riêng, biểu đồ và kết luận. Dùng Markdown tiếng Việt và tên biến, hàm, lớp tiếng Anh. Mỗi notebook chạy được với kernel mới, không cần chạy notebook khác trước. Các lệnh Run All mặc định đọc artifact hoặc chạy phân tích. Full training phải bật chủ động và dùng thư mục run mới. Biểu đồ và metrics đọc từ dữ liệu hoặc artifact. Xóa output có dữ liệu hạn chế phân phối trước khi chia sẻ.

Python modules giữ classes, thuật toán, dataset adapters, training, metrics và checkpoint utilities cần dùng lại. Notebook cần cho thấy các bước thực nghiệm. Giữ một bản implementation cho logic tái sử dụng, đặt đường dẫn qua project root, config hoặc biến môi trường.

## Hợp đồng dữ liệu

Dùng **PhoNER_COVID19 word-level** với official train/dev/test lần lượt gồm **5.027 / 2.000 / 3.000 câu**. Chuẩn bị `train_word.json`, `dev_word.json` và `test_word.json` tại `data/PhoNER_COVID19/data/word/`. Mỗi dòng của split có `words` và `tags`. [Nguồn PhoNER_COVID19](https://github.com/VinAIResearch/PhoNER_COVID19)

Chỉ fit vocabulary hoặc preprocessing có học tham số trên train. Dùng dev để chọn checkpoint và điều chỉnh, giữ test cho đánh giá sau khi chốt mô hình. Mỗi model có thể dùng tokenizer và DataLoader riêng. Đầu ra đánh giá phải khôi phục nguyên tokens và gold labels ở word-level chính thức.

## Hợp đồng predictions

Định dạng hiện có là JSONL, mỗi dòng một câu. Ví dụ sau là câu tổng hợp:

```json
{"sentence_id":0,"tokens":["Bệnh_nhân","ở","Hà_Nội","."],"gold_labels":["O","O","B-LOCATION","O"],"pred_labels":["O","O","B-LOCATION","O"]}
```

- `sentence_id` là chỉ số 0-based của câu trong official split. Full test có đúng 3.000 ID duy nhất từ 0 đến 2.999. Ưu tiên giữ thứ tự chính thức. Nếu thứ tự khác, evaluator căn chỉnh theo ID và xác minh tokens/gold trước khi tính điểm.
- `tokens`, `gold_labels`, `pred_labels` cùng độ dài. Hai trường đầu khớp chính xác từng câu trong split. `pred_labels` dùng cùng bộ nhãn BIO/O trong manifest. Đổi subword sang word-level trước khi xuất.
- Với câu lỗi hoặc thiếu prediction, ghi nhận câu và áp dụng chính sách đã công bố hoặc dừng đánh giá để sửa. Không âm thầm loại câu hay tự sửa BIO sai. Báo cáo số lỗi và cách xử lý trước khi so sánh.
- Predictions chứa tokens và nhãn benchmark giữ local hoặc bàn giao theo điều kiện sử dụng dữ liệu.

## Hợp đồng metrics

Tính entity-level **Precision, Recall, micro F1 theo IOB2 strict**, tương thích `seqeval`. Entity chỉ đúng khi khớp span và type. Báo cáo Precision, Recall, F1 và gold support theo từng loại. Token accuracy chỉ là chỉ số phụ nếu có. OOV-specific F1 là chỉ số tùy chỉnh trên dev và ghi riêng.

| Trường | Quy ước |
|---|---|
| `model_id`, `config_id`, `dataset`, `dataset_level`, `split` | Định danh model/cấu hình, PhoNER_COVID19, word và split thực tế |
| `sentences` | Số câu thực sự đánh giá |
| `seed` | Lưu trong metrics hoặc manifest nếu áp dụng. Bản BiLSTM–CRF lưu trong manifest |
| `evaluation_protocol` | Entity, IOB2, strict, exact span/type, micro |
| `micro` | `precision`, `recall`, `f1`, `correct`, `predicted`, `gold` |
| `per_type` | Map theo tên loại, mỗi mục dùng cùng các trường. `gold` là support |

P/R/F1 lưu trên thang 0–1. Kèm manifest với đường dẫn tương đối, checkpoint/model identifier và checksum khi có. Nếu evaluator chung cần schema khác, viết adapter đọc artifact hiện có. Giữ nguyên bản gốc để đối chiếu.

## Cài đặt và chạy BiLSTM–CRF

Từ project root, dùng Python 3.10 trở lên và PyTorch phù hợp CPU/CUDA. Notebook chọn CUDA khi khả dụng ở bước inference. Cài package và chọn kernel của cùng môi trường:

```bash
python -m pip install -e ".[notebook,test]"
python -m pytest tests/bilstm_crf -q
python -m jupyterlab notebooks/bilstm_crf
```

Nếu dữ liệu ở ngoài repo, đặt `NER_DATA_DIR` là thư mục chứa ba file split. Nếu artifact ở ngoài repo, đặt `NER_ARTIFACT_ROOT` là thư mục chứa cây `checkpoints/`, `results/`, `handover/` như manifest. Đặt `NER_PROJECT_ROOT` khi kernel chạy ở ngoài cây project. Notebook cần checkpoint/predictions local thì chuẩn bị qua gói bàn giao được phép hoặc tái tạo từ dữ liệu chính thức. Đối chiếu checksum khi dùng artifact bàn giao.

```bash
python -m ner.models.bilstm_crf.predict --checkpoint checkpoints/bilstm_crf/full/best.pt --text "Bệnh_nhân ở Hà_Nội ."
```

Notebook 03/05 mặc định đọc artifact đã lưu. Để kiểm tra nhanh, bật cờ training tương ứng và chọn `TRAIN_MODE = "smoke"`. Để tái lập run, chọn config và seed tương ứng trong manifest, chủ động bật chế độ `train` và lưu vào experiment mới. Chọn best epoch bằng dev trước khi chạy evaluation test. Hướng dẫn PhoBERT và LLM sẽ do thành viên phụ trách bổ sung khi có implementation.

## Quy trình Git trên main

1. Chạy `git status`. Nếu đang làm dở, giữ an toàn phần sửa trước khi đồng bộ. Khi working tree sạch, chạy `git switch main` và `git pull --ff-only origin main`.
2. Sửa file theo phạm vi phân công. Trao đổi trước khi sửa README, `pyproject.toml`, `.gitignore`, package-level `__init__.py`, hợp đồng evaluation hoặc shared utilities. Người 1 quản lý thiết lập cấu trúc ban đầu.
3. Chạy tests, kiểm tra diff và file bị cấm. Stage từng đường dẫn bằng `git add -- <path>`, kiểm tra `git diff --cached --name-status` và `git diff --cached --check`. Commit với thông điệp mô tả thay đổi.
4. Chạy `git fetch origin` trước khi push. Nếu main có commit mới và commit local chưa push, tích hợp trên lịch sử mới, xử lý conflict trong phần mình sở hữu và chạy lại tests. Thống nhất với chủ phần code khi conflict chạm file của thành viên khác.
5. Chạy `git push origin main`. Dùng push thường và giữ lịch sử nhóm nguyên vẹn.

Dataset, checkpoints, weights, vocabulary chứa dữ liệu gốc, predictions, ví dụ lỗi, credentials, `.env`, môi trường ảo, cache và bản sao lưu giữ local. Chỉ chia sẻ metadata đã rà soát.

## Checklist bàn giao

**Người 1**

- [x] BiLSTM–CRF/Character CNN, training, evaluation và ablation.
- [x] Sáu notebook độc lập, 16 unit tests, phân tích lỗi và OOV.
- [x] Hai checkpoint tương thích với pipeline mới, predictions test khớp kết quả gốc và metadata đã đối chiếu.

**Người 2**

- [ ] Dataset, subword alignment và tests.
- [ ] Fine-tuning, chọn checkpoint bằng dev, predictions test word-level và metrics.
- [ ] Notebook độc lập và hướng dẫn tái lập.

**Người 3**

- [ ] Evaluator chung, kiểm tra alignment/schema và đối chiếu seqeval.
- [ ] Bảng so sánh, biểu đồ và phân tích lỗi.
- [ ] Nếu trong phạm vi, thiết lập LLM few-shot, parser, tests và kết quả so sánh trên cùng split hoặc tập con.

**Tích hợp nhóm**

- [ ] Cả ba implementation theo cấu trúc chung, với LLM nếu được đưa vào phạm vi.
- [ ] Dependencies tương thích và Python package imports hoạt động.
- [ ] Notebook chạy riêng và tất cả unit tests PASS.
- [ ] Predictions cùng schema hoặc có adapter hợp lệ.
- [ ] Dataset alignment PASS và evaluation protocol thống nhất.
- [ ] Bảng benchmark chung, phân tích lỗi và nhận xét.
- [ ] Kiểm thử tích hợp, debug, báo cáo và thuyết trình.
