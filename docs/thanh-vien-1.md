# Thành viên 1 · Dữ liệu, tokenizer và đánh giá

## Phương pháp

**Chuẩn bị corpus và lọc trùng.** Dữ liệu IWSLT 2015 Anh–Việt được tải và kiểm tra SHA-256 qua `scripts/download_data.py`, sau đó chuẩn hóa thống nhất trong `scripts/corpus.py` (giải mã HTML entity, Unicode NFC, chuẩn hóa khoảng trắng; giữ hoa thường, dấu câu và dấu tiếng Việt) kèm ID ổn định theo số dòng gốc. Trên tập `train` (`133.317` cặp gốc), loại bỏ `151` cặp có ít nhất một vế rỗng còn `133.166` cặp. Kiểm tra trùng lặp ghi nhận `1.006` cặp trùng nội bộ `train`, cùng `22` câu nguồn `tst2012` và `29` câu nguồn `tst2013` xuất hiện trong `train`. Sau khi giữ lần xuất hiện đầu tiên của mỗi cặp và loại các câu có vế tiếng Anh trùng `tst2012`/`tst2013`, tập huấn luyện sạch còn `131.984` cặp (`artifacts/train_ids.txt`), giữ nguyên `1.553` cặp `tst2012` và `1.268` cặp `tst2013`. Với độ dài tách khoảng trắng trên `train` sạch, `en` có `p50=17,0`, `p95=48,0`, `p99=71,0` (`0,06%` vượt 128 từ) và `vi` có `p50=20,0`, `p95=59,0`, `p99=90,0` (`0,16%` vượt 128 từ); trên `tst2012` không có câu nào vượt 128 từ.

**Ba bộ token hóa (`vocab=8.000`).** Cả ba bộ token hóa học riêng trên `131.984` cặp `train` sạch với quy ước `PAD=0, UNK=1, BOS=2, EOS=3` và lưu trong `artifacts/tokenizers/`:
- **BPE & Unigram:** Huấn luyện bằng `sentencepiece` (`normalization_rule_name="identity"`, `character_coverage=1.0`).
- **Mức từ (`word`):** Tiếng Anh tách theo khoảng trắng (`54.169` từ phân biệt), tiếng Việt tách từ ghép bằng `underthesea`, lấy top `8.000` mục gồm 4 ký hiệu đặc biệt và lưu dạng `list` (`en-word.json`, `vi-word.json`) tương thích với `scripts/tv3_data.py`. Khi `decode`, loại bỏ token đặc biệt (dừng ở `EOS`) và chuyển dấu nối `_` nội bộ về khoảng trắng.

## Kiểm thử và đọc kết quả

Kiểm tra vòng lặp `encode` → `decode` trên câu chứa tên riêng, từ ghép tiếng Việt và con số xác nhận BPE/Unigram khôi phục nguyên văn (`0,00%` UNK trên `tst2012`, trung bình `22,57`/`24,57` token/câu với BPE và `25,51`/`26,03` với Unigram), trong khi mức từ có tỷ lệ UNK `4,27%` (`en`, `20,02` token/câu) và `3,18%` (`vi`, `19,94` token/câu). Số liệu đối chiếu và ví dụ mẫu được lưu tại `artifacts/tokenizers/handover_examples.json`.

Ở bước đánh giá (`notebooks/05_danh_gia.ipynb`), hàm `score_file()` đọc các tệp `.jsonl` trong `artifacts/predictions/test/`, kiểm tra khớp chính xác thứ tự `1.268` ID của `tst2013` trước khi tính corpus SacreBLEU (`tokenize="13a"`, `lowercase=False`, lưu kèm signature), còn `plot_attention()` vẽ ma trận trọng số có nhãn token Anh–Việt sau khi cắt `PAD`.
