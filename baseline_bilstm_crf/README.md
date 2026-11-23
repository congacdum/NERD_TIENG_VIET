# Vietnamese NER: BiLSTM–CRF with Character CNN

Nhánh độc lập cho PhoNER_COVID19 **word-level**. Dữ liệu là JSONL, mỗi dòng gồm `words` và `tags` cùng độ dài. Mô hình dự đoán nhãn BIO cho từng từ đã được tách từ (từ ghép dùng dấu `_`). Mã nguồn này không phụ thuộc PhoBERT hay LLM.

## Dữ liệu và cài đặt

Từ thư mục project:

```powershell
git clone --depth 1 https://github.com/VinAIResearch/PhoNER_COVID19.git data/PhoNER_COVID19
cd baseline_bilstm_crf
python -m pip install -r requirements.txt
python -m pytest tests -q
```

Dữ liệu được lưu dưới `data/`, đã có trong `.gitignore`. Điều kiện của [VinAI](https://github.com/VinAIResearch/PhoNER_COVID19): chỉ dùng cho nghiên cứu/giáo dục, không phân phối lại dữ liệu gốc hoặc biến thể. Vì `predictions.jsonl` chứa nguyên token của dataset và checkpoint chứa vocabulary, không đưa hai loại artifact này lên repository công khai. Trích dẫn bài báo PhoNER_COVID19 khi công bố kết quả.

## Dòng xử lý

`train_word.json` → đọc từng dòng, giữ nguyên `words`/`tags` → xây word, character, label vocabulary **chỉ từ train** → Dataset → collate có padding → word embedding + character embedding/Conv1d/max pooling → BiLSTM hai chiều → linear emissions → CRF loss / Viterbi.

Với batch `B`, chiều dài câu lớn nhất `T`, độ dài từ lớn nhất `C`, số nhãn `L`:

| Tensor | Shape |
|---|---|
| `word_ids` | `[B,T]` |
| `char_ids` | `[B,T,C]` |
| `labels`, `mask` | `[B,T]` |
| character features | `[B,T,char_filters]` |
| BiLSTM output | `[B,T,2*hidden_dim]` |
| emissions | `[B,T,L]` |

Character embedding được học cùng toàn mô hình. Conv1d quét ký tự, sau đó max pooling chỉ chọn các vị trí ứng với ký tự thật. Token padding cho vector ký tự bằng 0. `pack_padded_sequence` ngăn LSTM xử lý token padding. CRF bỏ các token padding khỏi score, partition và decode.

CRF dùng `transitions[previous,next]`, điểm bắt đầu/kết thúc, log-sum-exp forward algorithm và Viterbi. Loss trung bình batch là `log Z(x) - score(x,y)`. Ràng buộc BIO ngăn `I-X` ở đầu câu hoặc sau `O`/loại khác. Dữ liệu gốc đã được kiểm tra và không có chuyển tiếp BIO sai.

## Chạy

Tất cả lệnh bên dưới chạy từ `baseline_bilstm_crf/`:

```powershell
python -m src.train --mode smoke --output-dir checkpoints/smoke
python -m src.train --mode overfit --output-dir checkpoints/overfit --set dropout=0 --set learning_rate=0.005
python -m src.train --mode train --output-dir checkpoints/default
python -m src.evaluate --checkpoint checkpoints/default/best.pt --data-file ../data/PhoNER_COVID19/data/word/test_word.json --output-dir results/test
python -m src.predict --checkpoint checkpoints/default/best.pt --text "Bệnh_nhân ở Hà_Nội ."
```

Để tái chạy ablation bỏ nhánh ký tự trên cùng cấu hình và seed:

```powershell
python -m src.train --mode train --set use_char_cnn=false --output-dir checkpoints/ablation_no_char/full
python -m src.evaluate --checkpoint checkpoints/ablation_no_char/full/best.pt --data-file ../data/PhoNER_COVID19/data/word/test_word.json --output-dir results/ablation_no_char/test
python -m src.ablation_analysis
```

`handover/manifest.json` và hai file `handover/*_metrics.json` cung cấp chỉ số tổng hợp, cấu hình, SHA256 và đường dẫn tương đối với project root cho thành viên phụ trách đánh giá. Checkpoint, dữ liệu gốc và predictions chứa token/nhãn không có trong GitHub; người được phép dùng dữ liệu cần lấy dataset từ nguồn chính thức và tái chạy theo lệnh trên, hoặc nhận artifacts qua kênh chia sẻ riêng phù hợp với điều kiện sử dụng dữ liệu. Các đường dẫn artifact trong manifest chỉ tồn tại sau khi tái chạy hoặc nhận bản bàn giao riêng.

Chỉ chạy đánh giá test sau khi đã chốt checkpoint bằng validation F1. `--mode smoke` dùng 64 train/32 dev câu trong một epoch; `--mode overfit` học 8 câu train để kiểm tra khả năng học. Đây không phải kết quả test chính thức.

Mọi hyperparameter có trong `configs/default.yaml`; ghi đè qua `--set key=value`, ví dụ `--set hidden_dim=64 --set batch_size=16`. Mỗi lần train ghi `best.pt`, `training_summary.json`, `validation_metrics.json` vào `--output-dir`. `best.pt` chứa weights, vocabulary, config, epoch tốt nhất và validation metrics. Evaluate ghi `metrics.json` (micro và từng loại thực thể), `predictions.jsonl` (mỗi câu: `sentence_id`, `tokens`, `gold_labels`, `pred_labels`) và `error_summary.json` (số false positive/false negative theo loại cùng 20 ví dụ đầu). Các tệp artifact được bỏ qua bởi Git.

## Metric và giới hạn

Entity-level micro precision/recall/F1 yêu cầu đúng **loại, vị trí bắt đầu và kết thúc** của span. Công thức đếm span trong `src/utils.py` đã được đối chiếu bằng test với `seqeval` chế độ IOB2 strict. Padding bị loại trước khi tạo predictions. File kết quả có đủ 10 loại thực thể, kể cả khi loại nào có F1 bằng 0. Token accuracy không dùng làm metric chọn checkpoint.

Inference nhận đầu vào đã được tách từ theo quy ước word-level của dataset; lệnh này không thực hiện word segmentation. Vocabulary từ train khiến từ/ký tự mới đi vào UNK. Mô hình không dùng pretrained embeddings. Chạy trên GPU khi CUDA khả dụng, CPU trong trường hợp khác. Đặt seed và chế độ cuDNN deterministic nhưng khả năng tái lập tuyệt đối có thể khác giữa phần cứng/PyTorch.

## Nguồn

Truong, Dao, Nguyen (2021), [COVID-19 Named Entity Recognition for Vietnamese](https://aclanthology.org/2021.naacl-main.173/), NAACL.
