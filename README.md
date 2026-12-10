# Dịch máy Anh–Việt trên IWSLT 2015

Bài tập lớn môn Học sâu, chủ đề 8. Nhóm so sánh hai mô hình tự cài đặt (LSTM với attention và Transformer nhỏ), dùng mBART-50 fine-tune làm mốc tham chiếu. Xem [kế hoạch và phân công](docs/ke-hoach.md).

## Chạy trên máy

Từ thư mục gốc của repo, dùng Python 3.10 trở lên. Ví dụ với PowerShell trên Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\jupyter-lab.exe notebooks
```

Riêng lệnh `python scripts/download_data.py` chỉ cần thư viện chuẩn. Script tải sáu tệp UTF-8 vào `data/raw/iwslt15/` và kiểm tra SHA-256 mỗi lần chạy. Bộ dữ liệu do Stanford NLP công bố; script dùng bản sao cố định có cùng checksum. Dữ liệu thô và thư mục kết quả `artifacts/` được giữ trên máy. [Nguồn Stanford](https://nlp.stanford.edu/projects/nmt/) · [Bản sao](https://github.com/stefan-it/nmt-en-vi/tree/93193ddf269449c98495e3455b2bb261b4851234/data)

| Tập | Tệp Anh/Việt | Cặp gốc | Cặp dùng sau lọc dòng trống | Cặp dùng sau lọc trùng |
|---|---|---:|---:|---:|
| Train | train.en / train.vi | 133.317 | 133.166 | 131.984 |
| Validation | tst2012.en / tst2012.vi | 1.553 | 1.553 | 1.553 |
| Test | tst2013.en / tst2013.vi | 1.268 | 1.268 | 1.268 |

## Notebook

| Notebook | Điểm bắt đầu |
|---|---|
| [01 · Dữ liệu và tokenizer](notebooks/01_du_lieu_tokenizer.ipynb) | Đếm các split, hàm học BPE/Unigram và tách từ tiếng Việt |
| [02 · LSTM attention](notebooks/02_lstm_attention.ipynb) | Kiểm tra mô hình, train trên máy, xuất dự đoán và vẽ Luong attention |
| [03 · Transformer](notebooks/03_transformer.ipynb) | Kiểm tra mô hình, train trên máy, xuất dự đoán và thử dịch từ checkpoint |
| [04 · mBART-50 LoRA r=32](notebooks/04_mbart50_lora_r32.ipynb) | Chạy trên Colab GPU, so sánh BLEU test trước/sau fine-tune và tải ZIP kết quả cùng adapter |
| [05 · Đánh giá](notebooks/05_danh_gia.ipynb) | Tính corpus BLEU từ JSONL đã dịch và vẽ attention |
| [06 · Demo dịch và attention](notebooks/06_demo.ipynb) | Nhập câu tiếng Anh, dịch bằng greedy/beam 4 và vẽ bản đồ attention |

## Tái tạo phần thành viên 1

Quy trình kiểm tra dữ liệu, chuẩn hóa, lọc trùng, xây dựng ba bộ tokenizer và chấm điểm SacreBLEU nằm trong [phần báo cáo của thành viên 1](docs/thanh-vien-1.md).

1. Mở [01 · Dữ liệu và tokenizer](notebooks/01_du_lieu_tokenizer.ipynb) bằng kernel `.venv` và chạy toàn bộ các ô để tạo `artifacts/train_ids.txt` (`131.984` ID train sạch) cùng các tệp tokenizer (`word`, `bpe`, `unigram`) và `handover_examples.json` trong `artifacts/tokenizers/`.
2. Sau khi các mô hình xuất đủ tệp dự đoán `.jsonl` vào `artifacts/predictions/test/`, mở [05 · Đánh giá](notebooks/05_danh_gia.ipynb) để kiểm tra đủ `1.268` ID của `tst2013`, tính corpus SacreBLEU (`tokenize="13a"`, phân biệt hoa thường) và vẽ bản đồ attention.

## Tái tạo phần thành viên 2

Phương pháp LSTM + Luong attention, bộ giải mã chung (`scripts/decoding.py`) và cách đọc bản đồ attention nằm trong [phần báo cáo của thành viên 2](docs/thanh-vien-2.md).

```powershell
python -m scripts.check_lstm
foreach ($kind in 'bpe','unigram','word') {
    python -m scripts.train_lstm --kind $kind --epochs 30 --patience 5 --batch 64 --output artifacts/lstm-e30-p5-dedup
    if ($LASTEXITCODE -ne 0) { break }
}
```

Mỗi lượt dùng chung bộ tách token (`scripts/tv3_data.py`) và cùng 131.984 cặp train sau lọc trùng (`clean_train_records()`) với thành viên 3, dùng AdamW (`lr=1e-3`), warmup tuyến tính 5% + giảm cosine, label smoothing 0,1 trên train và dừng sớm (`patience=5`, `min_delta=1e-4`), lưu cấu hình, log TensorBoard, checkpoint tốt nhất và bản đồ attention của ba câu validation (`tst2012-1`, `tst2012-2`, `tst2012-7`) trong `artifacts/lstm-e30-p5-dedup/lstm/<kind>/`, đồng thời xuất các tệp JSONL `lstm-<kind>-<decoder>-seed42.jsonl` vào `artifacts/lstm-e30-p5-dedup/predictions/`. Notebook 02 chấm trực tiếp các bản dịch này.

## Tái tạo phần thành viên 3

Phương pháp, quy tắc giải mã và cách đọc hình attention nằm trong [phần báo cáo của thành viên 3](docs/thanh-vien-3.md).

**Transformer trên Windows.** Trong môi trường đã cài requirements, kiểm tra PyTorch nhận GPU bằng lệnh dưới đây. Trên máy RTX 3060 của nhóm dùng Python 3.12 và bản PyTorch CUDA 12.8.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
.\.venv\Scripts\python.exe -m scripts.check_transformer
foreach ($kind in 'bpe','unigram','word') {
    .\.venv\Scripts\python.exe -m scripts.train_transformer --kind $kind --epochs 30 --patience 5 --batch 64 --output artifacts/transformer-e30-p5-dedup
    if ($LASTEXITCODE -ne 0) { break }
}
```

Mỗi lượt dùng chung 131.984 cặp train sau lọc trùng (`clean_train_records()`), học vocab riêng cho hai ngôn ngữ trên train đã lọc, dùng AdamW (`lr=5e-4`), warmup tuyến tính 5% + giảm cosine, label smoothing 0,1 trên train và dừng sớm (`patience=5`, `min_delta=1e-4`), lưu tokenizer, cấu hình, log TensorBoard, loss và checkpoint có validation loss thấp nhất trong `artifacts/transformer-e30-p5-dedup/transformer/<kind>/`. Dùng `--train-only` để chỉ train hoặc `--export-only` để nạp lại checkpoint và xuất bản dịch. Tham số `--output` chọn thư mục riêng cho thí nghiệm mới. Hình và ma trận attention dùng ba câu validation `tst2012-1` (câu dài, số), `tst2012-2` (phủ định) và `tst2012-7` (địa danh), tầng decoder cuối và head 1. Mỗi hàng biểu diễn token đích được dự đoán tại bước tương ứng.

Notebook 03 chấm trực tiếp các bản dịch mới trong `artifacts/transformer-e30-p5-dedup/predictions/test/`. Để chấm riêng thí nghiệm này bằng notebook 05, trỏ ô đọc JSONL tới thư mục đó.

**mBART-50 trên Colab.** Dùng [04 · mBART-50 LoRA r=32](notebooks/04_mbart50_lora_r32.ipynb) cho mốc tham chiếu mở rộng của đề 8. Chọn GPU L4 và chạy tất cả các ô. Notebook dùng checkpoint gốc `facebook/mbart-large-50-many-to-many-mmt`, hướng `en_XX → vi_VN`, 5 epoch, LoRA hạng `r=32` (`alpha=64`, gắn vào `q_proj` và `v_proj`) trên cùng 131.984 cặp train sau lọc trùng (`clean_train_records()`). Notebook tự tải IWSLT’15, so sánh BLEU trước và sau fine-tuning trên toàn bộ 1.268 câu `tst2013` bằng greedy và beam 4, đồng thời xuất các tệp `predictions/test/*.jsonl` tương thích với notebook 05. Ô cuối tải một ZIP chứa notebook, `training_log.json`, `bleu_test.json`, `config.json`, các tệp `.jsonl` và thư mục adapter `best/`. Tải ZIP trước khi kết thúc runtime. Mỗi 500 bước cập nhật trọng số, notebook ghi train loss và validation loss trên toàn bộ `tst2012`. Mỗi epoch đo BLEU beam 4 trên `tst2012` để chọn checkpoint (tốt nhất ở epoch 3) và ghi thời gian train riêng vào log.

## Giao diện demo dịch Anh–Việt

Từ thư mục gốc, chạy `python -m scripts.demo` trong môi trường đã cài `requirements.txt`, sau đó mở [giao diện demo](http://127.0.0.1:8765). Demo dùng `best.pt` và thư mục `tokenizers` của lượt huấn luyện `artifacts/transformer-e30-p5-dedup/transformer/bpe`. Có thể dùng `--checkpoint <thư-mục-run>` để chọn một checkpoint Transformer BPE khác.

Nhập câu tiếng Anh rồi chọn **Dịch văn bản** hoặc nhấn Ctrl+Enter. Bản đồ hiển thị cross-attention của tầng decoder cuối trên chuỗi token sinh bằng Beam 4. Chọn Head 1 hoặc một head khác để xem trọng số tương ứng. Di chuột lên một ô để xem trọng số.
