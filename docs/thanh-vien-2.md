# Thành viên 2 · Seq2seq LSTM với Luong attention và bộ giải mã chung

## Phương pháp

**Seq2seq LSTM với Luong attention.** Mỗi câu tiếng Anh được thêm BOS và EOS, đi qua lớp embedding 256 chiều (dropout 0,2) và encoder LSTM hai tầng (chiều ẩn 256) sử dụng `pack_padded_sequence` theo độ dài thực của câu nguồn để không cập nhật trạng thái qua các vị trí PAD. Decoder là LSTM hai tầng cùng kích thước, khởi tạo trạng thái ẩn và ô nhớ từ trạng thái cuối của encoder. Tại mỗi bước giải mã, trạng thái ẩn tầng trên của decoder làm query tính điểm tích vô hướng (Luong dot attention) với toàn bộ đầu ra encoder, che `-inf` trên các vị trí PAD trước softmax để đảm bảo tổng trọng số bằng 1 và trọng số tại PAD bằng 0. Vector ngữ cảnh được ghép với trạng thái decoder qua lớp tuyến tính và hàm `tanh` rồi chiếu lên từ điển đích. [Luong và cộng sự, 2015](https://arxiv.org/abs/1508.04025)

Khi huấn luyện, decoder dùng teacher forcing trên tiền tố tham chiếu và tính cross-entropy bỏ qua PAD (`ignore_index=0`). Optimizer AdamW dùng learning rate 0,001 mặc định và gradient clipping ở chuẩn 1,0. Cả ba cấu hình tokenizer (`word`, `bpe`, `unigram`) sử dụng chung dữ liệu lọc trùng (`clean_train_records()` trong `scripts/corpus.py`) và bộ tách token (`scripts/tv3_data.py`) với thành viên 3: 131.984 cặp train sạch (bỏ cặp trùng lặp nội bộ và câu có vế tiếng Anh trùng `tst2012`/`tst2013`), seed 42, batch 32, vocab tối đa 8.000 mục mỗi phía và giới hạn 128 token (gồm BOS và EOS).

**Giao diện giải mã chung (`scripts/decoding.py`).** Hàm `decode_batch` chuẩn hóa quy trình giải mã theo batch qua hai callback `step_fn` và `reorder_fn`, dùng chung quy ước đặc biệt (`PAD=0, UNK=1, BOS=2, EOS=3`), chặn PAD và BOS sau bước đầu và áp dụng cùng tiêu chí cho cả greedy và beam search:
- **Greedy (`width=1`):** chọn token có log-probability cao nhất mỗi bước cho tới EOS hoặc chạm giới hạn 128 bước.
- **Beam (`width=4`):** giữ tối đa 4 tiền tố đang mở, lưu riêng giả thuyết đã hoàn chỉnh tốt nhất theo tổng log-probability chia cho `step**alpha` (`alpha=1,0`, tính cả EOS), dừng sớm khi giả thuyết hoàn chỉnh thắng cận trên của các nhánh đang mở, và lấy nhánh đang mở tốt nhất nếu chạm giới hạn 128 bước.

## Kiểm thử và đọc kết quả

Bộ kiểm thử trong `scripts/check_lstm.py` xác nhận attention bỏ PAD có tổng bằng 1, overfit được một batch nhỏ, lưu/nạp lại checkpoint cho cùng kết quả khi tắt dropout, `decode_step` khớp với `forward`, beam rộng 1 (`alpha=0`) cho cùng kết quả greedy, và `decode_batch` khớp hoàn toàn với bộ giải mã Transformer của thành viên 3.

Mỗi lượt xuất tệp dự đoán `lstm-<kind>-<decoder>-seed42.jsonl` theo đúng thứ tự ID của split để notebook 05 chấm corpus SacreBLEU (`tokenize="13a"`, phân biệt hoa thường). Các bản đồ attention xuất theo ba câu validation dùng chung với thành viên 3 (`tst2012-1`, `tst2012-2`, `tst2012-7`), trục ngang là token nguồn tiếng Anh và trục dọc là các bước sinh token tiếng Việt.
