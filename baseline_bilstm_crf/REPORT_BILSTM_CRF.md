# Báo cáo nhánh BiLSTM–CRF

## Phương pháp

PhoNER_COVID19 word-level (repository VinAI, commit `9af190aa76adcfad0a2d14fab9bcab2b252c9c2e`), 5.027 câu train (132.511 token), 2.000 câu dev (56.283 token), 3.000 câu test (85.678 token), 10 loại thực thể và 20 nhãn BIO/O. Parser đọc `words`/`tags` từ JSONL. Vocabulary chỉ xây từ train. Mô hình gồm trainable word embedding, character embedding và CNN, BiLSTM hai chiều, linear projection, CRF tự cài. CRF loss huấn luyện bằng AdamW, gradient clipping, early stopping theo validation entity-level F1.

## Cấu hình và kiểm thử

Máy chạy: PyTorch 2.14.1+cu130, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), RAM 15,8 GB, seed 42. Hai run dùng AdamW, learning rate 0,001, batch 32, dropout 0,3, gradient clip 5, patience 3. `default`: word embedding 100, character embedding 32, 64 CNN filters, BiLSTM hidden 128 mỗi hướng, 12 epoch. `smaller`: 64/16/32/64 và 8 epoch. Cấu hình đầy đủ lưu ở `training_summary.json` và checkpoint từng run.

`python -m pytest tests -q`: 16/16 PASS sau kiểm toán và ablation. Smoke test một epoch trên 64 train/32 dev câu chạy thành công. Overfit 8 câu train đạt F1 = 1,00 ở epoch 17 với learning rate 0,005 và dropout 0. Đây là kiểm thử khả năng học trên chính dữ liệu train, **không** phải kết quả dev/test.

## Kết quả thực nghiệm

| Run | Best epoch | Validation micro F1 | Test micro F1 |
|---|---:|---:|---:|
| Default | 12 | 0,9290 | 0,9250 |
| Smaller | 8 | 0,9062 | Không đánh giá |
| No Character CNN | 12 | 0,9048 | 0,8948 |

Chọn `default` chỉ bằng validation F1; sau đó mới đánh giá test. Test 3.000 câu, 11.735 entity gold: micro Precision **0,9392**, Recall **0,9111**, F1 **0,9250** (10.692 đúng / 11.384 dự đoán). Các số tổng thể khớp `seqeval` IOB2 strict trên toàn test. Số liệu gốc ở `results/model_selection.json`, `results/test/metrics.json`, `results/test/predictions.jsonl`. Các artifact này được bỏ qua bởi Git do điều kiện sử dụng dữ liệu.

Ablation bỏ Character CNN giữ cùng seed 42 và training protocol, giảm tham số trainable từ 842.840 xuống 765.400. Full Model cao hơn 2,43 điểm F1 validation. Trong 820 gold entities trên validation có ít nhất một token ngoài training word vocabulary, recall tương ứng là 77,68% so với 70,98%. Custom OOV-specific F1 (lọc cả gold và predicted spans chứa OOV, đếm khớp chính xác span và loại) là 80,89% so với 71,63%. Đây là kết quả một seed, chưa có kiểm định ý nghĩa thống kê.

| Entity type | Precision | Recall | F1 |
|---|---:|---:|---:|
| AGE | 0,972 | 0,938 | 0,955 |
| DATE | 0,973 | 0,987 | 0,980 |
| GENDER | 0,965 | 0,903 | 0,933 |
| JOB | 0,745 | 0,457 | 0,566 |
| LOCATION | 0,917 | 0,932 | 0,924 |
| NAME | 0,967 | 0,836 | 0,897 |
| ORGANIZATION | 0,900 | 0,798 | 0,846 |
| PATIENT_ID | 0,979 | 0,978 | 0,978 |
| SYMPTOM_AND_DISEASE | 0,906 | 0,757 | 0,825 |
| TRANSPORTATION | 0,978 | 0,922 | 0,949 |

## Phân tích lỗi

`JOB` có recall thấp nhất: 94/173 entity gold không khớp, trong đó 80 không chồng lên span dự đoán nào; số ví dụ train của loại này ít hơn các loại phổ biến. `SYMPTOM_AND_DISEASE` có 276 false negative: 208 không chồng span dự đoán và 61 sai ranh giới cùng loại. `ORGANIZATION` có 156 false negative, trong đó 105 chồng lên span dự đoán **khác loại**. `LOCATION` có 304 false negative, 198 là sai ranh giới cùng loại; loại này cũng có 375 false positive. Đây là các nhóm lỗi được đếm trực tiếp từ `predictions.jsonl` bằng cách so span gold/pred cùng câu, không phải suy đoán từ token accuracy.

## Hạn chế

Word embeddings khởi tạo ngẫu nhiên; từ ít gặp hoặc ngoài vocabulary khó học. Inference đòi tách từ trước. Không có pretrained language model. Ablation một seed đồng thời thay đổi số tham số nên không chứng minh chắc chắn quan hệ nhân quả. Dữ liệu, predictions và checkpoint chứa vocabulary từ dữ liệu không được phân phối lại.
