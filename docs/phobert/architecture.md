# Kiến trúc PhoBERT cho NER tiếng Việt

[Hướng dẫn cài đặt, CLI và tái lập](README.md) mô tả runtime, giấy phép upstream và quy ước checksum. Tài liệu này dùng cấu hình `phobert_base_v1_linear_seed42` và số liệu của `base_v1_seed42_r01`.

## Từ câu word-level đến nhãn BIO

Đầu vào là danh sách từ đã phân đoạn, giữ dấu `_` nối âm tiết. Ví dụ tổng hợp `Bệnh_nhân ở Hà_Nội .` gồm bốn từ. `PhobertTokenizer` dùng slow BPE của `vinai/phobert-base` tại revision `01daacda68afe13d83023d16ec647239e344a1e6`. `alignment.py` lưu dải subword của từng từ trước khi dựng cửa sổ. Nếu BPE trả rỗng, dùng `<unk>` để vẫn giữ một vị trí cho từ đó. [PhoBERT tại revision đã ghim](https://huggingface.co/vinai/phobert-base/tree/01daacda68afe13d83023d16ec647239e344a1e6)

```text
Từ đã tách → BPE từng từ → cửa sổ theo biên từ → PhoBERT encoder
    → Dropout 0,1 → Linear 768 → 20 nhãn → ghép lại theo vị trí từ
    → trích thực thể strict IOB2 trên toàn câu
```

`model.py` lấy `last_hidden_state` của encoder, tensor `[B, T, 768]`, rồi qua `Dropout(0.1)` và `Linear(768, 20)` để tạo logits `[B, T, 20]`. Schema lấy từ train có 10 loại, 20 nhãn BIO kể cả `O`; `I-GENDER` không xuất hiện trong train. Run có **135.013.652** tham số có `requires_grad=True`. Tổng này gồm **590.592** tham số pooler (`768×768 + 768`). Loss NER dùng hidden state từng token, nên pooler không nằm trên đường gradient của loss đó.

## Cửa sổ theo biên từ và một vị trí chịu loss

Với `max_length=256` và hai special token `<s>`, `</s>`, ngân sách nội dung là `max_content=254` subword. `doc_stride=64` là giới hạn overlap theo số subword; overlap thực tế có thể ngắn hơn để giữ từ nguyên vẹn và chừa chỗ cho ít nhất một từ mới. Mỗi lần lấy tối đa các từ liên tiếp vừa ngân sách. Với độ dài từ `[1, 254, 1]`, thuật toán tạo ba cửa sổ nội dung `[1]`, `[254]`, `[1]`. Nếu riêng một từ vượt 254, mặc định fail-fast và báo vị trí cùng số mảnh. Cấu hình đã nghiệm thu giữ `allow_oversized_word_truncation=false`.

Một từ có thể xuất hiện trong nhiều cửa sổ. Trong cửa sổ `c` có độ dài nội dung `L_c`, dải nửa mở `[s_left, s_right)` của từ `w` được chấm theo `margin(w,c) = min(s_left, L_c - s_right)`. Chọn một owner có margin lớn nhất, hòa điểm thì chọn cửa sổ bắt đầu sớm hơn. Trong train, chỉ first subword của từ tại owner được gán nhãn BIO. Các mảnh phụ, từ lặp ở cửa sổ không sở hữu, special token và padding có nhãn `-100`, nên bị loại khỏi cross entropy. Cửa sổ không sở hữu từ nào không cần tham gia train.

| Thành phần | Điều khiển | Ảnh hưởng |
| --- | --- | --- |
| `attention_mask` | Encoder attention | 1 cho các vị trí thật trong cửa sổ, gồm special token; 0 cho padding. |
| `labels == -100` | Cross entropy | Bỏ qua vị trí khỏi loss. Một vị trí có thể được attend nhưng không góp vào loss. |
| `owner_word_indices` và `owner_subword_positions` | Ghép dự đoán | Lấy logits tại first subword của owner và trả nhãn về vị trí từ gốc. |

Inference dùng cùng mapping, bỏ padding, ghép theo `sentence_id` và chỉ số từ. Validator báo nếu thiếu, trùng vị trí hoặc lệch số token. Trích span sau khi ghép cả câu để một thực thể dài qua biên cửa sổ vẫn được chấm ở mức thực thể. Các split của run thật nằm trong ngân sách một cửa sổ mỗi câu. Ca tổng hợp và test biên mới là bằng chứng cho hành vi cửa sổ trượt khi câu dài hơn.

## Linear head, loss và cách chấm

Linear head tạo logits tại từng vị trí, argmax cho một nhãn tại mỗi từ được sở hữu. Encoder vẫn cung cấp ngữ cảnh hai chiều trong cửa sổ. CRF như trong BiLSTM–CRF bổ sung điểm chuyển nhãn và giải mã chuỗi bằng Viterbi; đầu Linear không có cơ chế ràng buộc chuỗi đó, nên có thể tạo `I-X` ở vị trí không hợp lệ. Khi đánh giá, giữ chuyển tiếp gốc và đếm BIO lỗi riêng. Strict IOB2 kiểm đúng cả loại và hai biên của span. Ví dụ tổng hợp gold `B-LOCATION I-LOCATION` và pred `B-LOCATION O` tạo một FN sai biên và một FP sai biên, dù token đầu trùng.

Micro precision chia exact matches cho tổng predicted spans; micro recall chia cho gold spans; F1 là trung bình điều hòa. `seqeval==1.2.2` dùng `mode="strict"`, `scheme=IOB2`; mẫu số bằng 0 trả 0. Phân loại lỗi trên từng câu với ưu tiên chồng lấn cùng loại (sai biên), chồng lấn khác loại (sai loại), rồi bỏ sót ở phía gold hoặc dư ở phía pred. Hai phía có thể cho số khác nhau, chẳng hạn khi một span gold bị tách thành hai span predicted.

OOV strict trên dev dựng vocab từ train trong bộ nhớ, lọc gold và pred spans riêng theo điều kiện có ít nhất một từ ngoài vocab rồi mới exact match. OOV theo vocab train và `<unk>` theo bộ từ vựng của tokenizer là hai phép đo khác nhau. Một từ chưa thấy trong train vẫn có thể tách thành subword đã biết. Báo cáo nhóm `<unk>` riêng vì có thể giao cắt với các nhóm span một mảnh hoặc nhiều mảnh.

## Training, AMP và phục hồi

- **Cấu hình.** Seed 42, batch train 16, batch eval 32, AdamW với LR `3e-5`, weight decay `0.01` (bias và LayerNorm không decay), warmup ratio `0.1`, gradient clip `1.0`, tối đa 10 epoch, patience 3. Train chỉ đọc train/dev. Job xác minh gốc import, snapshot, YAML và raw hashes của train/dev; parse chính buffer dữ liệu đã băm.
- **AMP.** GPU chạy autocast fp16 và GradScaler. Khi loss không hữu hạn, trainer dừng. Gradient overflow làm scaler bỏ bước optimizer, giảm scale và tăng bộ đếm skip. Scheduler, LR và số bước optimizer chỉ tiến khi update thành công. Bước hữu hạn kế tiếp reset bộ đếm skip liên tiếp; đạt 5 lần skip liên tiếp thì dừng. CPU fp32 dừng khi gradient không hữu hạn.
- **Checkpoint.** Chọn `best.pt` theo dev strict micro F1. Run có best epoch **5**, dev F1 **0,958603**, dừng sớm ở epoch **8**. Tám epoch với 315 batch và 2 AMP skip cho **2.518** update. `best.pt` dùng inference; `last_state.pt` dùng resume, giữ trạng thái optimizer, scheduler, scaler và RNG ở biên epoch.
- **Thiết bị khi resume.** Nạp trạng thái trên CPU bằng `weights_only=True`, kiểm provenance và phục hồi vào model/optimizer đúng device. Giao cho API `optimizer.load_state_dict` giữ tensor `step` của AdamW không fused/capturable trên CPU và moments `exp_avg`/`exp_avg_sq` theo tham số mô hình trên `cuda:0` trong profile đã kiểm. RNG lưu dưới dạng CPU byte tensors, gồm generator DataLoader và trạng thái CUDA khi có. Cổng CUDA tổng hợp bổ sung trên Tesla T4 xác nhận vị trí của 39 trạng thái và parity epoch 2. Kết quả tổng hợp này kiểm phép phục hồi trên profile đã ghi nhận; seed và profile khác phần cứng không bảo đảm đồng nhất từng byte.

## Đánh giá và bàn giao

Dev dùng chọn checkpoint hoặc phân tích kỹ thuật. Official test chỉ đánh giá checkpoint đã chọn, sau khi kiểm lock độc lập, hash checkpoint và hash raw test. Hai file tổng hợp `handover/phobert/{manifest.json,metrics.json}` nối với kết quả đã khóa bằng SHA-256 và `publish_generation_id`. Schema manifest tách môi trường huấn luyện Tesla T4 fp16 và đánh giá CPU fp32. Hai môi trường cho kết quả dev chênh +1 correct, +1 predicted, 0 gold ở NAME; hồ sơ chỉ xác nhận chênh lệch quan sát.

Publisher xác minh checksums, staging và generation trước khi cập nhật. Manifest là điểm chốt thế hệ; metrics mirror giữ nguyên byte từ `results/phobert/<run_id>/test/metrics.json`. Reader kiểm cả SHA-256, run ID và generation để loại cặp lệch thế hệ khi publish bị ngắt. Predictions/error examples và vocab dựng từ train giữ local; handover chỉ chứa metadata và số liệu tổng hợp.

## Câu hỏi bảo vệ

1. **Vì sao dùng first subword?** Dữ liệu và scorer ở mức từ. Một vị trí đại diện cho mỗi từ giữ số nhãn và loss theo đúng đơn vị, tránh cho từ nhiều mảnh trọng số lớn hơn chỉ vì BPE tách dài.
2. **Vì sao cần hai mask?** Attention quyết định token nào encoder có thể nhìn. `-100` quyết định vị trí nào tham gia loss. Mảnh phụ vẫn mang ngữ cảnh nhưng không có thêm nhãn giám sát.
3. **Vì sao ghép xong mới chấm?** Biên cửa sổ và biên thực thể độc lập. Chấm từng cửa sổ sẽ cắt hoặc đếm lại span ở vùng chồng.
4. **Linear khác CRF thế nào?** Linear gán nhãn từ logits từng vị trí sau khi encoder đã đọc ngữ cảnh. CRF tối ưu điểm cả chuỗi và có thể áp dụng ràng buộc chuyển nhãn; vì thế phải báo số BIO lỗi riêng với đầu Linear.
5. **Vì sao AMP skip không tiến scheduler?** Không có update trọng số ở bước bị bỏ. Tiến scheduler sẽ làm lệch lịch LR so với số update thực tế. Khi resume, giữ đúng chính sách thiết bị của AdamW và trạng thái RNG để tiếp tục từ cùng biên epoch.
6. **Vì sao không lấy F1 test để chọn checkpoint?** Lựa chọn trên dev giữ test làm phép đo sau khi chốt mô hình. Hash, lock và generation cho phép kiểm lại hiện vật đã xuất mà không thực thi thêm lần official test.
7. **Vì sao không so trực tiếp OOV strict với 80,89% của baseline?** Điểm lịch sử dùng cách tách span lenient. So sánh cần xác minh tương đương hoặc dùng cùng strict scorer và cùng bộ lọc OOV. Bộ lọc span OOV lại khác phép đếm `<unk>` theo tokenizer.
