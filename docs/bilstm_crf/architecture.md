# Giải thích BiLSTM–CRF có đặc trưng ký tự

## Vì sao kết hợp từ và ký tự?

Mỗi từ có một vector tra trong `nn.Embedding`, được học từ tập train. Từ mới chỉ có vector UNK nên thông tin mất đi. Nhánh ký tự tách từ thành các ký tự Unicode, tra vector ký tự rồi dùng Conv1d để nhận ra mẫu ký tự gần nhau. Max pooling lấy đặc trưng mạnh nhất trên **vị trí ký tự thật**. Nhờ vậy ngay cả từ chưa có trong word vocabulary vẫn có thể có dấu hiệu hình thái, ví dụ chữ số trong mã bệnh nhân hoặc hình thức viết tên địa điểm.

Hai vector được nối lại ở mỗi token. Test kiểm tra gradient của cả `word_embedding`, `char_embedding`, `char_cnn`, nên nhánh ký tự thật sự tham gia vào loss. PAD character không được chọn làm vị trí max pool; `padding_idx=0` giữ vector PAD bằng 0.

## BiLSTM làm gì?

LSTM xuôi đọc ngữ cảnh trái, LSTM ngược đọc ngữ cảnh phải. Hai hidden state được ghép thành vector `2*hidden_dim`, rồi linear projection cho một điểm số (emission) trên mỗi nhãn BIO. Packed sequences giúp LSTM chỉ xử lý token thật của câu có độ dài khác nhau.

## CRF hoạt động ra sao?

Emissions chỉ cho biết mức phù hợp của nhãn với từng token. CRF thêm điểm chuyển từ nhãn trước sang nhãn sau và điểm bắt đầu/kết thúc câu. Với chuỗi nhãn `y`, điểm chuỗi là tổng start + emissions + transitions + end. Mô hình cần tối đa hóa xác suất `p(y|x) = exp(score(x,y))/Z(x)`, trong đó `Z(x)` là tổng điểm mũ của **mọi** chuỗi nhãn.

Không liệt kê mọi chuỗi khi train vì số trường hợp tăng theo hàm mũ. Forward algorithm lưu log-tổng của các đường đi kết thúc ở từng nhãn, dùng `logsumexp` để ổn định số học. Loss `log Z - score(gold)` giảm khi điểm của chuỗi gold tăng tương đối với các chuỗi khác. Viterbi thay log-tổng bằng max, lưu nhãn trước tốt nhất để truy vết đường đi khi dự đoán.

Mask bảo đảm câu ngắn không nhận thêm emission/transition ở phần padding. Ràng buộc BIO gán điểm âm vô cực cho `I-X` đầu câu và chuyển sang `I-X` nếu trước đó không phải `B-X` hoặc `I-X`.

## Đánh giá đúng NER

Một entity chỉ đúng nếu cả **loại, điểm bắt đầu, điểm kết thúc** đúng. Ví dụ gold `B-LOCATION I-LOCATION` mà dự đoán chỉ `B-LOCATION` là sai ở mức thực thể dù token đầu đúng. Micro precision = số entity đúng / số entity dự đoán; recall = số entity đúng / số entity gold; F1 là trung bình điều hòa. Validation F1 dùng chọn checkpoint; test chỉ đo sau khi lựa chọn xong.

## Những điểm cần giải thích khi bảo vệ

1. Word vocabulary, character vocabulary và nhãn đều lấy từ train; dev/test không rò rỉ vào biểu diễn.
2. Nhánh ký tự có gradient. Ablation một seed quan sát được lợi ích trên nhóm OOV.
3. CRF không dự đoán từng token độc lập: nó xét cả chuỗi và quan hệ BIO.
4. Unit test so sánh log-partition và Viterbi với brute force trên bài toán nhỏ, kiểm tra padding và gradient.
5. Inference yêu cầu câu đã được tách từ như dữ liệu word-level; dấu `_` nối các âm tiết trong một từ.
