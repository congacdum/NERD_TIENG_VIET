# BiLSTM–CRF cho PhoNER_COVID19

Pipeline đọc câu đã tách từ, kết hợp Word Embedding và Character CNN, đưa qua BiLSTM hai chiều rồi giải mã BIO bằng CRF. Bản No Character CNN dùng cùng khung và bỏ nhánh ký tự. Xem [giải thích kiến trúc](architecture.md) và notebook 02 để đối chiếu tensor và công thức.

## Đường dẫn và artifact

Mặc định package tìm project root theo vị trí đang chạy. Có thể đặt NER_PROJECT_ROOT khi kernel chạy ở nơi khác, NER_DATA_DIR cho thư mục chứa ba file *_word.json, và NER_ARTIFACT_ROOT cho thư mục chứa checkpoints/, results/ và handover/ theo cùng cấu trúc. Python đọc tài nguyên đã chuẩn bị cục bộ.

- Full và No Character CNN lần lượt ở checkpoints/bilstm_crf/full/ và checkpoints/bilstm_crf/no_char/. Mỗi thư mục chứa best.pt, training_summary.json và validation_metrics.json của cùng run.
- Kết quả test ở results/bilstm_crf/{full,no_char}/test/. Kết quả so sánh dev và OOV ở results/bilstm_crf/validation_comparison.json.
- Manifest ở handover/bilstm_crf/manifest.json cùng metrics tổng hợp. Đường dẫn mặc định tính từ project root. Khi đặt NER_ARTIFACT_ROOT, tra các đường dẫn artifact trên root đó. Khi đặt NER_DATA_DIR, dùng tên file split trên thư mục đã chọn.

Nếu báo thiếu file, chuẩn bị split chính thức hoặc khôi phục artifact từ gói bàn giao được phép. Dùng hash trong manifest để kiểm tra checkpoint, predictions và bản metrics tương ứng.

## Kiểm tra và inference

Từ project root, sau khi cài package:

```powershell
python -m pytest tests/bilstm_crf -q
python -m ner.models.bilstm_crf.predict --checkpoint checkpoints/bilstm_crf/full/best.pt --text "Bệnh_nhân ở Hà_Nội ."
```

Inference nhận câu đã tách từ theo chuẩn word-level. Để kiểm tra training, bật RUN_TRAINING trong notebook 03 và chọn TRAIN_MODE = "smoke". Full training chỉ chạy khi chủ động bật cờ và chọn "train". Notebook tạo thư mục experiment riêng. Notebook 04 có cờ chạy lại inference test và xuất bản sao vào thư mục mới.

## Cách đọc benchmark

Best checkpoint được chọn bằng micro F1 trên dev. Test dùng IOB2 strict, yêu cầu đúng cả hai biên span và loại thực thể. Dev/test F1 lần lượt là 92,90%/92,50% cho Full và 90,48%/89,48% cho No Character CNN. Custom OOV F1 lọc cả gold và predicted spans theo điều kiện chứa token ngoài train vocabulary. Xem notebook 05 và 06 để đối chiếu từng loại và số lỗi.

Kết quả ablation dùng một seed. Hai kiến trúc có số tham số khác nhau. Full Model được huấn luyện trước khi thay CRF penalty từ -1e4 sang -inf. Áp dụng bản sửa khi inference không làm đổi predictions hay metrics Full đã lưu.
