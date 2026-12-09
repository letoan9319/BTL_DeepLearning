# Đối chiếu yêu cầu đề tài 8

Bản đối chiếu dùng tài liệu “Đề tài bài tập lớn môn Học sâu (2).docx”, mục Đề tài 8 và các mục 187–278 theo thứ tự đoạn trong bản đọc. Bản mã kiểm tra là commit `ef5272a` của nhánh `main`. Nguồn báo cáo và minh chứng đã cập nhật trong bản làm việc.

| Yêu cầu | Trạng thái | Minh chứng |
|---|---|---|
| IWSLT’15 Anh–Việt, mô tả cách chia và tiền xử lý | Có | Sáu tệp khớp SHA-256. 131.984 cặp train sạch, 1.553 cặp validation, 1.268 cặp test. Notebook 01 có đầu ra đã chạy. |
| Seq2seq LSTM với attention | Có kết quả chính thức | Notebook 02 có ba lượt 30 epoch, theo BPE, Unigram và mức từ. Notebook 05 chấm đủ sáu cấu hình LSTM trên test. BPE đạt 24,52 với greedy và 26,52 với beam 4. |
| Transformer nhỏ tự cài | Có | `scripts/transformer.py`, `scripts/check_transformer.py`, notebook 03. Ba tokenizer đều có checkpoint, log, dự đoán và hình. |
| Đánh giá hai hệ và trực quan hóa attention | Có | Notebook 05 có 14 lượt giải mã test, mỗi lượt đủ 1.268 câu, và 21 hình attention. Báo cáo dùng hình LSTM–BPE epoch 29 và Transformer–BPE epoch 24 từ đầu ra đã lưu. |
| Đối chứng hai kiến trúc cùng số epoch và batch trên train sạch | **Chờ** | Phép đối chứng riêng một epoch chưa có kết quả. Bảng chính dùng ba lượt chính thức của mỗi kiến trúc với cùng train sạch, batch 64 và giới hạn 30 epoch. |
| BPE, SentencePiece Unigram và mức từ | Có trên cả LSTM và Transformer | So sánh cả ba tokenizer trong từng kiến trúc LSTM và Transformer, giữ cùng seed, kích thước từ vựng, quy trình chọn checkpoint và hai decoder. |
| Greedy và beam search | Có | Hai decoder được so trong từng hàng của bảng kết quả. |
| Fine-tune mBART hoặc EnViT5 | Có | mBART-50 MMT + LoRA r=32 trên L4. Năm epoch; checkpoint chọn theo BLEU validation ở epoch 3. Đã phân biệt tập test của nhóm với validation upstream. |
| Báo cáo ACL | Có nguồn và bản xem trước đã cập nhật | A4 hai cột; có phương pháp, sơ đồ, thí nghiệm, phân tích lỗi, hình attention, kết luận, hạn chế, đóng góp, tài liệu tham khảo và khai báo AI. |
| Thông tin nhóm | **Chờ** | Tên, MSSV và số nhóm giữ khung mẫu theo yêu cầu. Phần đóng góp ghi công việc. Đề gốc còn yêu cầu tỉ lệ ước tính, bản hiện tại lược mục này theo chỉ dẫn của người dùng. |
| Kho GitHub, hướng dẫn, môi trường và tái tạo bảng | Có trong bản làm việc | Repo có README và requirements. Gói minh chứng đi kèm cho phép kiểm tra lại số liệu mà không tải trọng số. Chưa xác nhận việc mời giảng viên. |
| Chia sẻ log, quản lý tiến độ và thuyết trình | **Chờ xác nhận** | Có log huấn luyện cục bộ. Chưa xác nhận quyền truy cập của giảng viên hoặc đủ lịch sử sáu tuần. Chưa thấy proposal, milestone và slide 10–12 phút trong repo đã kiểm tra. Notebook 03 có ô demo dịch. |

## Bản chính thức TV3 bàn giao TV1

Gửi `artifacts-TV3.zip`. Gói lấy Transformer từ lượt hoàn tất mới nhất `transformer-e30-p5-dedup` (BPE, Unigram và mức từ) và mBART từ lượt LoRA r=32 trên Colab. Có tám tệp dự đoán test, cấu hình, log, BLEU và các ma trận attention của Transformer dùng trong báo cáo. Phần LSTM thuộc TV2. Lượt Transformer đối chứng một epoch chưa hoàn tất.

Kết quả mBART bàn giao gồm hai tệp dự đoán test, `bleu_test.json`, `training_log.json`, `config.json` và thông tin checkpoint đã chọn. Gói gốc Colab có adapter và có thể lưu riêng để nạp lại mô hình.

## Chấm lại bảng

Từ thư mục gốc repo, dùng môi trường có các thư viện của dự án. Phép chấm độc lập trong báo cáo dùng SacreBLEU 2.5.1.

~~~powershell
python docs/bao-cao/cham_lai.py
~~~

`bang-chung.zip` chứa tám tệp dự đoán test (6 Transformer, 2 mBART–LoRA), kết quả trước tinh chỉnh từ Colab và bản trích điểm LSTM từ đầu ra notebook 05. Chương trình kiểm tra dữ liệu Stanford, đối chiếu ID, tính lại BLEU cho tám tệp dự đoán và hai khoảng bootstrap. Điểm LSTM chính thức được đọc từ bản trích vì các JSONL của lượt 30 epoch chưa có trong workspace này. ZIP không chứa trọng số.

Nguồn đối chiếu theo lượt chạy:

- LSTM: notebook 02 và bảng 14 lượt của notebook 05 tại `ef5272a`. Thư mục xuất theo notebook là `artifacts/lstm-e30-p5-dedup/`. Kết quả chính thức gồm BPE, Unigram và mức từ. Các tệp của lượt baseline một epoch trên máy được lưu riêng.
- Transformer: `artifacts/transformer-e30-p5-dedup/`, tách riêng theo `word`, `bpe`, `unigram`. Đối chiếu với đầu ra của notebook 03.
- mBART: ZIP Colab `mbart50-mmt-lora-r32-dedup-2dc9969fdc01-results.zip` và đầu ra notebook 04. Script chấm lại dùng bản dự đoán và báo cáo BLEU đã đóng gói tại đây.
- Đã chạy hai kiểm thử nhỏ `python -m scripts.check_lstm` và `python -m scripts.check_transformer`. Loss kiểm tra một batch giảm lần lượt từ 6,2625 xuống 0,1304 và từ 6,4160 xuống 0,0035 qua 100 bước. Đây là kiểm thử triển khai, tách biệt với bảng điểm corpus.

## Sửa và biên dịch

Nguồn chính là `Nhom09_DeTai08.tex`, kèm `references.bib`, `attention.png`, `acl.sty` và `acl_natbib.bst`. Mẫu lấy từ [kho ACL chính thức](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409). Đã điền ba ô họ tên và MSSV trong lệnh `\author` và đổi tên tệp theo nhóm 09 (`Nhom09_DeTai08.*`). Có thể biên dịch trên Overleaf bằng XeLaTeX/BibTeX hoặc chạy trong thư mục này:

~~~powershell
tectonic Nhom09_DeTai08.tex
~~~

Nguồn LaTeX dùng chế độ `final` của ACL và gói tiếng Việt. Bản xem trước của trình chỉnh sửa phản ánh nội dung hiện tại. Hình attention ghép hai hình đã lưu trong notebook 05 cho cùng câu validation. Tệp PDF xuất trước đó vẫn là bản cũ.
