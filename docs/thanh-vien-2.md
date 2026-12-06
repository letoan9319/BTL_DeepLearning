# Thành viên 2 · Seq2seq LSTM với Luong attention và bộ giải mã chung

## 1. Phương pháp

**Kiến trúc Seq2seq LSTM với Luong attention.** Mỗi câu tiếng Anh được thêm ký hiệu `BOS` (`2`) và `EOS` (`3`), đi qua lớp embedding 256 chiều (dropout 0,2) và encoder LSTM 2 tầng (chiều ẩn 256, `8.388.672` tham số cho mỗi cấu hình). Encoder sử dụng `pack_padded_sequence` theo độ dài thực của câu nguồn để không cập nhật trạng thái ẩn qua các vị trí `PAD` (`0`). Decoder là LSTM 2 tầng cùng kích thước, khởi tạo trạng thái ẩn và ô nhớ từ trạng thái cuối của encoder. Tại mỗi bước giải mã, trạng thái ẩn tầng trên của decoder làm query tính điểm tích vô hướng (Luong dot attention) với toàn bộ đầu ra encoder, che `-inf` trên các vị trí `PAD` và tính softmax ở `float32` trước khi nhân với trạng thái encoder, bảo đảm tổng trọng số bằng 1 và trọng số tại `PAD` bằng 0. Vector ngữ cảnh được ghép với trạng thái ẩn của decoder qua lớp tuyến tính $512 \rightarrow 256$ kèm hàm kích hoạt `tanh` rồi chiếu lên từ điển đích `8.000` mục ([scripts/lstm_attention.py](../scripts/lstm_attention.py), [Luong và cộng sự, 2015](https://arxiv.org/abs/1508.04025)).

**Cấu hình huấn luyện đồng bộ.** Khi huấn luyện, decoder dùng teacher forcing trên tiền tố tham chiếu và tính cross-entropy bỏ qua `PAD` (`ignore_index=0`) với label smoothing `0,1` trên tập train (validation loss giữ nguyên không làm mịn). Ba cấu hình tokenizer (`bpe`, `unigram`, `word`) chạy trên cùng dữ liệu, từ điển (`scripts/tv3_data.py`) và quy ước cắt câu tối đa `128` token (gồm `BOS` và `EOS`) với Thành viên 1 và Thành viên 3:
- **Dữ liệu (`scripts/corpus.py`):** `131.984` cặp train sau lọc trùng (`clean_train_records()` — bỏ cặp trùng nội bộ và câu có vế tiếng Anh trùng `tst2012`/`tst2013`), `1.553` cặp validation (`tst2012`) và `1.268` cặp test (`tst2013`).
- **Tối ưu và lịch học (`scripts/train_lstm.py`):** `seed=42`, `batch=64`, tối đa `30` epoch, early stopping `patience=5` (`min_delta=1e-4`), optimizer `AdamW(lr=1e-3, weight_decay=0,01)`, gradient clipping ở chuẩn `1,0`, warmup tuyến tính 5% tổng số bước rồi giảm cosine về 2% mức đỉnh.
- **Phần cứng và thư viện:** `NVIDIA GeForce RTX 4050 Laptop GPU`, `PyTorch 2.6.0+cu124` với `bfloat16` autocast (`bf16=True`), `sentencepiece 0.2.3`, `sacrebleu 2.6.0`, `underthesea`.

**Giao diện giải mã chung (`scripts/decoding.py`).** Hàm `decode_batch(step_fn, reorder_fn, ...)` chuẩn hóa quy trình sinh chuỗi theo batch cho cả LSTM và Transformer, chặn `PAD` và `BOS` sau bước khởi đầu và dùng chung hai chế độ suy luận (tắt sampling):
- **Greedy (`width=1`):** chọn token có log-probability cao nhất mỗi bước cho tới `EOS` hoặc chạm giới hạn `128` token.
- **Beam search (`width=4`):** giữ tối đa 4 tiền tố đang mở, lưu riêng giả thuyết đã hoàn chỉnh tốt nhất theo điểm chuẩn hóa độ dài $\text{score} / \text{step}^{\alpha}$ ($\alpha = 1,0$, tính cả `EOS`), dừng sớm khi giả thuyết hoàn chỉnh thắng cận trên `scores[:, 0] / limit**alpha` của mọi nhánh còn mở, và lấy nhánh đang mở tốt nhất nếu chạm giới hạn 128 bước.

---

## 2. Kiểm thử và nghiệm thu

Bộ kiểm thử tự động trong [scripts/check_lstm.py](../scripts/check_lstm.py) và kiểm tra bổ sung xác nhận các điều kiện trước khi huấn luyện chính thức:
1. **Attention bỏ `PAD`:** Trọng số tại vị trí `PAD` bằng `0` tuyệt đối và tổng mỗi hàng bằng `1,0` trên cả hàm `luong_attention` lẫn `Seq2SeqLSTM.forward`.
2. **Overfit một batch nhỏ:** Trên 4 cặp train thật, loss giảm từ `6,2625` xuống `0,1338` sau 100 bước Adam (`< 20%` loss ban đầu).
3. **Nạp lại checkpoint và giải mã từng bước:** `torch.load(..., weights_only=True)` tái tạo chính xác logits và attention weights; `decode_step` khớp với `forward` ở cả logits lẫn attention weights (`rtol=1e-4, atol=1e-5`).
4. **Kiểm tra bộ giải mã dùng chung:** `translate_batch` khớp với giải mã từng câu; beam rộng 1 (`alpha=0,0`, `force_beam=True`) trả về đúng kết quả greedy; và `decode_batch` chạy trên `Transformer` của TV3 cho kết quả trùng khớp hoàn toàn với `scripts/transformer.py:translate_batch` ở cả `width=1` và `width=4` (`decoder_parity_with_transformer=True`).
5. **Tương đương tách từ `word` 1 lượt:** Hàm `_prepare_word_data` tách từ tiếng Việt bằng `underthesea` một lượt duy nhất cho ra danh sách vocab `en-word.json`, `vi-word.json` và tensor mã hóa trùng khớp hoàn toàn với `scripts/tv3_data.py`.

---

## 3. Kết quả thực nghiệm định lượng

### 3.1. Quá trình huấn luyện trên 131.984 cặp sạch

| Tokenizer | Tham số | Vocab (EN / VI) | Câu bị cắt train (EN / VI) | Câu bị cắt val (EN / VI) | Best epoch | Best val loss (`tst2012`) | Thời gian 30 epoch |
|---|---:|---|---:|---:|---:|---:|---:|
| `bpe` | 8.388.672 | 8.000 / 8.000 | 163 / 275 | 0 / 1 | 29 / 30 | 2,5664 | 66,0 phút |
| `unigram` | 8.388.672 | 8.000 / 8.000 | 326 / 376 | 0 / 1 | 29 / 30 | **2,4760** | 94,3 phút |
| `word` | 8.388.672 | 8.000 / 8.000 | 81 / 81 | 0 / 0 | 28 / 30 | 2,7641 | 42,7 phút |

*(Lưu ý: ở lượt chạy `unigram`, epoch 09 ghi nhận thời gian 1.897,6 giây do máy tạm nghỉ giữa chừng; tốc độ GPU thuần của mỗi epoch `unigram` từ epoch 10–30 ổn định ở mức ~96 giây/epoch).*

### 3.2. Bảng điểm Corpus SacreBLEU và tốc độ suy luận

Tất cả 12 tệp dự đoán trong `artifacts/lstm-e30-p5-dedup/predictions/` được chấm bằng `BLEU(tokenize="13a", lowercase=False)` (chữ ký `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`), `inference_batch=32` trên GPU RTX 4050:

| Tập | Tokenizer | Decoder | Số câu | BLEU | Δ BLEU (vs greedy) | Tốc độ (câu/giây) | Chạm giới hạn |
|---|---|---|---:|---:|---:|---:|---:|
| `tst2012` (val) | `bpe` | `greedy` | 1.553 | 22,04 | 0,00 | 110,35 | 0,13% (2) |
| `tst2012` (val) | `bpe` | `beam4` | 1.553 | **23,73** | +1,69 | 56,40 | 0,06% (1) |
| `tst2012` (val) | `unigram` | `greedy` | 1.553 | 21,92 | 0,00 | 184,39 | 0,19% (3) |
| `tst2012` (val) | `unigram` | `beam4` | 1.553 | 23,39 | +1,47 | 68,41 | 0,06% (1) |
| `tst2012` (val) | `word` | `greedy` | 1.553 | 20,74 | 0,00 | 244,28 | 0,26% (4) |
| `tst2012` (val) | `word` | `beam4` | 1.553 | 21,78 | +1,04 | 70,98 | 0,06% (1) |
| `tst2013` (test) | `bpe` | `greedy` | 1.268 | 24,52 | 0,00 | 76,36 | 0,24% (3) |
| `tst2013` (test) | `bpe` | `beam4` | 1.268 | **26,52** | **+2,00** | 36,05 | 0,24% (3) |
| `tst2013` (test) | `unigram` | `greedy` | 1.268 | 24,61 | 0,00 | 166,36 | 0,24% (3) |
| `tst2013` (test) | `unigram` | `beam4` | 1.268 | 26,22 | +1,61 | 64,52 | 0,16% (2) |
| `tst2013` (test) | `word` | `greedy` | 1.268 | 23,29 | 0,00 | 196,26 | 0,24% (3) |
| `tst2013` (test) | `word` | `beam4` | 1.268 | 24,59 | +1,30 | 69,62 | 0,00% (0) |

### 3.3. Đối chiếu với Transformer nhỏ và mBART-50 LoRA r=32 (TV3) trên `tst2013`

| Kiến trúc | Tokenizer | Greedy BLEU | Beam4 BLEU | Δ BLEU |
|---|---|---:|---:|---:|
| **LSTM + Luong** (TV2) | `bpe` | 24,52 | **26,52** | +2,00 |
| **LSTM + Luong** (TV2) | `unigram` | 24,61 | 26,22 | +1,61 |
| **LSTM + Luong** (TV2) | `word` | 23,29 | 24,59 | +1,30 |
| **Transformer nhỏ** (TV3) | `bpe` | 27,82 | 28,98 | +1,16 |
| **Transformer nhỏ** (TV3) | `unigram` | 28,20 | **29,21** | +1,01 |
| **Transformer nhỏ** (TV3) | `word` | 25,40 | 26,20 | +0,80 |
| **mBART-50 LoRA r=32** (TV3) | Gốc | 34,19 | **35,28** | +1,09 |

**Nhận xét định lượng:**
1. **Kiến trúc:** Trên cùng `131.984` cặp train, Transformer nhỏ vượt LSTM + Luong khoảng `+2,5` đến `+3,6` BLEU tùy cặp tokenizer/decoder (cao nhất `29,21` vs `26,52`), nhờ self-attention đa tầng giữ ngữ cảnh xa tốt hơn trạng thái ẩn tuần tự của LSTM.
2. **Đơn vị token:** Hai bộ tách subword (`bpe`, `unigram`) vượt `word` khoảng `+1,63` đến `+1,93` BLEU trên `beam4` của LSTM (do `word` bị giới hạn 8.000 từ và phát sinh `<unk>` trên từ hiếm/tên riêng). Với LSTM, `bpe` (`26,52`) nhỉnh hơn `unigram` (`26,22`) ở `beam4`, ngược lại nhẹ so với Transformer (`unigram` `29,21` vs `bpe` `28,98`).
3. **Giải mã:** `beam4` cải thiện BLEU nhất quán ở cả ba tokenizer của LSTM (`+1,30` đến `+2,00` BLEU trên test — mức tăng lớn hơn Transformer), đổi lại tốc độ suy luận giảm khoảng 2,1–2,8 lần. Tỷ lệ câu chạm giới hạn 128 token đều rất thấp (`0,00%–0,24%`).

---

## 4. Phân tích bản đồ Luong attention và lỗi định tính

### 4.1. Đọc bản đồ attention trên 3 ví dụ validation cố định

- **`tst2012-2` (câu ngắn phủ định):**
  - *Nguồn:* `This is not a finished story .` — *Tham chiếu:* `Câu chuyện này chưa kết thúc .`
  - *BPE (greedy & beam4):* `Đây không phải là một câu chuyện hoàn chỉnh .`
  - *Attention (`bpe/beam4`):* Căn chỉnh rõ nét theo cụm ngữ nghĩa và xử lý được phép đảo trật tự danh từ–tính từ sang tiếng Việt: `▁không -> ▁not (0,89)`, `▁câu/▁chuyện -> ▁story (0,96 / 0,98)` xuất hiện **trước** `▁hoàn/▁chỉnh -> ▁finished (0,84 / 0,88)`, và `</s> -> </s> (0,99)`.
- **`tst2012-1` (câu dài ~86 từ, có số):**
  - *Nguồn:* đoạn kể chuyện dài có `10 minutes`, `four-year-old girl`, `30 years ago`, `San Francisco`.
  - *Attention (`bpe/beam4`):* Phần đầu câu căn chỉnh rất sát (`▁thế -> ▁How (0,89)`, `▁tôi -> ▁I (0,77)`, `▁10 -> ▁10 (0,71)`, `▁phút -> ▁minutes (0,94)`, `▁phụ/▁nữ -> ▁women (0,83 / 0,97)`).
  - *Lỗi quan sát:* Ở nửa sau câu rất dài, LSTM suy giảm trí nhớ ngữ cảnh nên `bpe/greedy` lặp cụm (`của những sự kết nối của những sự kết nối`, `bà bà`), còn `word/greedy` rơi vào vòng lặp dài ở cuối câu (`-- đó là cô gái nhỏ này đang sống trong San Francisco và không bao giờ...`). `bpe/beam4` bỏ được phần lặp cụm nhưng bị thiếu vế địa danh `San Francisco` ở cuối, trong khi `unigram/beam4` giữ được cụm này.
- **`tst2012-7` (tên riêng `Saigon`, từ hiếm `communists`):**
  - *Nguồn:* `Imagine him as the communists enter Saigon , confronting the fact that his life had been a complete waste .`
  - *Quan sát:* `word/beam4` không nhận ra từ ngoài vocab nên sinh tới 3 `<unk>` (`người <unk> bước vào <unk> , <unk> sự thật...`). `bpe/beam4` căn chỉnh đúng vị trí (`▁Hãy/▁tưởng/▁tượng -> ▁Imagine (0,86/0,96/0,60)`, `▁anh -> ▁him (0,90)`, `▁cộng -> ▁commun (0,74)`, `▁Saudi -> ▁Sa (0,90)`, `ton -> on (0,61)`), nhưng do `Saigon` và `communists` hiếm nên vẫn bị biến dạng thành `nhà cộng tác viên` và `Sauditon` (`unigram/beam4` thành `Saonon`).

### 4.2. Tổng hợp phân loại lỗi và so sánh `beam4` vs `greedy` (`tst2012`, `bpe`)

1. **OOV & thực thể hiếm:** Trên toàn `tst2012` (1.553 câu), `751` câu bản dịch `word/beam4` (`48,4%`) chứa token `<unk>` (ví dụ `tst2012-3`: `jigsaw` $\rightarrow$ `<unk>`), là nguyên nhân chính khiến `word` kém subword gần 2 BLEU.
2. **Dịch sai & lặp từ được cải thiện nhờ Beam search:**
   - `tst2012-902` (*Cats were watching other cats watch this video .*): `greedy` dịch sai ngữ nghĩa (*"Những con mèo đang xem phim khác nhau video này ."*, sentence BLEU `40,3`), còn `beam4` giữ đúng cấu trúc lồng (*"Những con mèo đang xem những con mèo khác xem video này ."*, khớp 100% tham chiếu, sentence BLEU `100,0`).
   - `tst2012-1288` (*Because that 's where the real work of government happens .*): `beam4` khôi phục đúng định ngữ *"thực sự"* mà `greedy` bỏ sót (sentence BLEU `19,9 -> 54,1`).
3. **Thiếu ý ở Beam4:** Ở `tst2012-481` (*So you don 't lose abundant animals .*), `greedy` dịch được *"những động vật vô cùng lớn"* (`60,0`), còn `beam4` lược bỏ hoàn toàn định ngữ `abundant` chỉ còn *"động vật"* (`20,4`).
4. **Giới hạn của BLEU một tham chiếu:** Ở `tst2012-762` (*And it was what I was feeling .* — tham chiếu: *Và đó là điều tôi cảm thấy .*), `greedy` trùng khớp nguyên văn tham chiếu (`100,0`), còn `beam4` dịch *"Và đó là những gì tôi cảm thấy ."* hoàn toàn đúng nghĩa nhưng chỉ đạt `43,2` BLEU do không trùng 1-gram *"điều"*.

---

## 5. Hạn chế và sản phẩm bàn giao TV2

- **Hạn chế:** (1) LSTM xử lý tuần tự nên dễ thiếu ý hoặc lặp cụm ở câu rất dài (`> 60` từ) hơn Transformer; (2) với vocab `8.000`, `word` có tỷ lệ `<unk>` cao còn `bpe`/`unigram` vẫn có thể ghép sai tên riêng hiếm (`Saigon`); (3) các lượt train chạy 1 seed (`42`) và tốc độ suy luận đo trên `RTX 4050` nên khi lập bảng chung cần ghi chú khác phần cứng với `RTX 3060` (Transformer) và `L4` (mBART-50).
- **Sản phẩm bàn giao:** [scripts/lstm_attention.py](../scripts/lstm_attention.py), [scripts/decoding.py](../scripts/decoding.py), [scripts/check_lstm.py](../scripts/check_lstm.py), [scripts/train_lstm.py](../scripts/train_lstm.py), [notebooks/02_lstm_attention.ipynb](../notebooks/02_lstm_attention.ipynb) (đã chạy lưu đủ bảng, đồ thị loss và bản đồ attention), cùng bộ kết quả `artifacts/lstm-e30-p5-dedup/` (3 checkpoint, 12 tệp JSONL validation/test và 18 cặp JSON/PNG attention).
