# Kịch bản thuyết trình tiếng Việt — Bản slide rút gọn (17 slides)

**Ánh xạ chính xác theo:** `docs/slides/simplified/main.tex` / `docs/slides/simplified/main.pdf` (**17 slides**: Slides `1–15` nói chính, Slide `16` Tài liệu tham khảo dự phòng, Slide `17` Cảm ơn).  
**Thời lượng mục tiêu:** **~18:00** nói (trên khung **20 phút** trình bày + **15 phút** Q&A, dư ~2 phút để chuyển slide/chuyển người và thở).

> **Lưu ý quan trọng:** Bản `docs/slides/presentation_script_full_vi.md` cũ viết cho deck **21 slides** (`docs/slides/final_presentation.pdf`). File này đã **cập nhật lại hoàn toàn** theo thứ tự **17 slides rút gọn** và bổ sung sẵn các ngữ cảnh thực tế còn thiếu trên slide để cả nhóm nói chuẩn 100%, không bị hở hay nói quá kết quả.

---

## 1. Phân chia thời lượng cho 4 thành viên

| Thành viên | Slide | Nội dung chính | Thời lượng | Mốc kết thúc |
|---|---|---|---:|---:|
| **Nguyễn Phan Minh Nhật** | **1–5** | Title, vấn đề (`eduroam`), câu hỏi nghiên cứu & phạm vi, related work, tổng quan phương pháp | **4:30** | **4:30** |
| **Hoàng Nguyên Anh** | **6–9** | Lý do giới hạn `t <= 499`, loss mask-only & two-pass backward, dữ liệu & đánh giá, cấu hình train & chọn checkpoint | **4:30** | **9:00** |
| **Hồ Quang Minh** | **10–12** | Ablation trên val nội bộ, đường cong chọn checkpoint, kết quả held-out `RealCE/val` | **4:30** | **13:30** |
| **Huỳnh Trần Gia Hân** | **13–15, 17** | Kết quả cross-dataset `RealSRVal` & đánh đổi ổn định, ví dụ định tính (`sugar` & `22%`), kết luận & hạn chế, cảm ơn *(Slide 16 backup)* | **4:30** | **18:00** |

**Thứ tự cắt nhanh nếu lố giờ:**
1. Rút ngắn **Slide 9** (đọc nhanh 2 câu thay vì đọc từng bullet).
2. Rút gọn **Slide 4** (chỉ chốt 1 câu khác biệt giữa nhóm với CCSR/PNFS/TADiSR).
3. Rút gọn **Slide 14** (mỗi dải ảnh `sugar` và `22%` nói đúng 1 câu ngắn).

**Mẹo đọc bảng & ký hiệu (giải thích đúng 1 lần ở Slide 8 hoặc 10):**
- `↓` = **càng thấp càng tốt** (BoxErr, CER, Disagreement, LPIPS).
- `pp` = **điểm phần trăm** (ví dụ từ `68.60%` xuống `66.94%` là giảm `1.67 pp` theo số chưa làm tròn).
- **CI 95% theo scene không chứa 0** = khác biệt có ý nghĩa thống kê.
- Khi đọc bảng: nói bảng trả lời câu hỏi gì trước → đọc 2–3 con số tiêu biểu → chốt 1 câu takeaway rồi mới qua slide.

---

## 2. Kịch bản nói chi tiết từng slide

### PHẦN 1 — NGUYỄN PHAN MINH NHẬT (Slides 1–5 | 4:30)

#### Slide 1 — *Text-Region Cross-Noise Consistency for Seed-Robust Real-World Super-Resolution* (`0:30` | `0:00 → 0:30`)
- **Chỉ tay / nhấn mạnh:** Tiêu đề, tên nhóm `LEMMEPASS` và tên thầy hướng dẫn.
- **Lời nói:**
  > Em chào cô, chào thầy và các bạn. Tụi em là nhóm 1 — LEMMEPASS, lớp 25A02, gồm Nguyên Anh, Gia Hân, Quang Minh và em là Minh Nhật, được thầy Nguyễn Trọng Thuận hướng dẫn. Hôm nay nhóm xin trình bày đề tài: làm sao để khi phóng to ảnh mờ bằng mô hình diffusion, phần chữ không bị đổi sang từ khác mỗi lần đổi random seed.
- **Lưu ý thực tế:** Không cần đọc danh sách MSSV.

---

#### Slide 2 — *The same blurry sign can produce different words* (`1:00` | `0:30 → 1:30`)
- **Chỉ tay / nhấn mạnh:** Ảnh trái (input mờ) → ảnh giữa (seed 46) → ảnh phải (seed 48).
- **Lời nói:**
  > Bắt đầu bằng một ví dụ thật từ bộ `RealSRVal_crop128` (`Canon_001_LR4`). Từ ảnh gốc độ phân giải thấp `128×128`, bên trái là bản phóng to bicubic `4×` lên `512×512` của chữ thật là **“eduroam”**. Khi tụi em chạy mô hình diffusion DoSSR 5 bước gốc trên **đúng cùng một ảnh đầu vào**, chỉ đổi random seed: seed 46 cho ra nét rất sắc nhưng nhìn giống *“adaroma”* (RapidOCR đọc là *“adaromd”*, lỗi ký tự CER `0.57`), còn seed 48 cũng sắc không kém nhưng đọc ra *“odoroem”* (CER `0.43`).
  >
  > Nghĩa là mô hình diffusion rất giỏi làm nét ảnh, nhưng ở vùng chữ nó có thể bịa ra chữ khác nhau tùy nhiễu khởi tạo. Ngoài ra, chữ chỉ chiếm khoảng `18.6%` diện tích latent trong tập train Real-CE nên các chỉ số toàn ảnh rất khó phản ánh lỗi từng nét chữ, và khi triển khai thực tế thì người dùng không có sẵn hộp chữ (text mask).
- **Lưu ý thực tế (bổ sung chỗ slide còn thiếu):** Trên slide hiện **không có ảnh ground truth HR `eduroam`**, và nhãn ảnh trái ghi `Blurry input (128×128)` (thực tế đã phóng bicubic `4×` lên `512×512`), nên bắt buộc phải nói rõ **từ đúng là “eduroam”** và phân biệt nét nhìn trên ảnh seed 46 (*“adaroma”*) với chuỗi RapidOCR đọc ra (*“adaromd”*).

---

#### Slide 3 — *Research question and scope* (`1:00` | `1:30 → 2:30`)
- **Chỉ tay / nhấn mạnh:** Khung xanh `Research question` → cột trái `What we change` → cột phải `What stays fixed`.
- **Lời nói:**
  > Từ vấn đề đó, câu hỏi nghiên cứu của nhóm rất gọn: *Liệu thêm ràng buộc nhất quán giữa hai nhiễu ngẫu nhiên chỉ bên trong vùng chữ trong lúc fine-tune LoRA có giúp giảm lỗi OCR và giảm bất đồng giữa các seed, mà không làm xấu chất lượng ảnh hay không?*
  >
  > Để kết luận rõ ràng, nhóm kiểm soát chặt phạm vi. Bên trái là những gì tụi em thay đổi: gắn LoRA rank 8 lên DoSSR gốc đóng băng, rồi so sánh có kiểm soát giữa không dùng consistency, consistency có trọng số toàn ảnh kiểu cũ, và consistency chỉ trên vùng chữ. Bên phải là những gì giữ nguyên: vẫn dùng đúng sampler 5 bước, prompt rỗng, lúc test chỉ đưa duy nhất ảnh mờ `LR` vào — tuyệt đối không dùng text box hay mask. Toàn bộ bước chọn checkpoint và hệ số scale đều khóa trên tập nội bộ trước khi đánh giá trên tập held-out.
- **Lưu ý thực tế (tránh nói quá):** Không nói câu “tập held-out chỉ chạy đúng 1 lần duy nhất cho mọi thử nghiệm”, vì thực tế nhóm đã chạy kiểm tra ở `scale = 1.00` trước rồi mới chạy đánh giá matched-scale `scale = 0.75` (tuy nhiên `0.75` vẫn được chọn hoàn toàn trên split nội bộ `Bal-60`, không tune trên test).

---

#### Slide 4 — *Where this fits among related methods* (`0:45` | `2:30 → 3:15`)
- **Chỉ tay / nhấn mạnh:** Dòng cuối `This work` và khung cam `Narrow contribution`.
- **Lời nói:**
  > So với các hướng liên quan gần đây như CCSR, PNFS hay TADiSR: CCSR đổi lịch timestep và fine-tune lại VAE decoder bằng GAN; PNFS thêm bước trộn nhiễu dự đoán lúc inference; còn TADiSR đổi hẳn kiến trúc decoder để xuất thêm nhánh segmentation chữ. Điểm khác của nghiên cứu này là rất hẹp và rõ: tụi em chỉ cô lập đúng hàm loss lúc train, còn đường suy luận 5 bước của DoSSR lúc test giữ nguyên hoàn toàn.
- **Lưu ý thực tế:** Không cần đọc hết từng ô trong bảng.

---

#### Slide 5 — *One training change, the same mask-free inference* (`1:15` | `3:15 → 4:30`)
- **Chỉ tay / nhấn mạnh:** Chỉ rõ **hàng trên** (Train: xanh dương + cam) tách rời hoàn toàn khỏi **hàng dưới** (Test: xanh lá).
- **Lời nói:**
  > Sơ đồ này tóm tắt kiến trúc của nhóm. Ở **hàng trên** là lúc huấn luyện: từ cặp ảnh `LR` và `HR`, tụi em lấy cùng một timestep `t` nằm trong `[0, 499]` và hai nhiễu ngẫu nhiên khác nhau, cho đi qua backbone DoSSR đóng băng cộng adapter LoRA rank 8 — chỉ thêm khoảng **1.66 triệu tham số**, tức **0.12%** mô hình `1.33` tỷ tham số. Hai dự đoán được giám sát bằng loss tái tạo toàn ảnh so với `HR`, cộng thêm loss nhất quán chỉ tính trong các ô chữ `HR text boxes`.
  >
  > Còn ở **hàng dưới** màu xanh lá là lúc triển khai test: mũi tên ô chữ dừng lại ở hàm loss bên trên, **không hề đi xuống hàng dưới**. Đầu vào lúc test chỉ có ảnh `LR`, vẫn chạy đúng 5 bước DoSSR gốc và xuất ảnh `512×512` không cần mask.
  >
  > Tiếp theo em mời **Nguyên Anh** trình bày chi tiết hai phát hiện kỹ thuật chính, bộ dữ liệu và thiết lập thí nghiệm ạ.
- **Lưu ý thực tế:** Vì 2 hàng vẽ khá sát nhau trên slide, nên nhấn mạnh bằng tay/lời là `HR text boxes` **chỉ phục vụ hàng trên (train)**.

---

### PHẦN 2 — HOÀNG NGUYÊN ANH (Slides 6–9 | 4:30)

#### Slide 6 — *Why train on $t \leq 499$?* (`1:05` | `4:30 → 5:35`)
- **Chỉ tay / nhấn mạnh:** Dòng `t = 499` và `t = 500` trong bảng bên phải, rồi công thức `x_rect(t)`.
- **Lời nói:**
  > Em cảm ơn Nhật. Phát hiện kỹ thuật đầu tiên đến từ việc tụi em kiểm tra lại lịch nhiễu `trunc_12` trong mã nguồn DoSSR (`T = 1000`, mốc cắt `t1 = 500`). Như bảng bên phải cho thấy, từ `t = 500` đến `999`, hệ số `1 - η_t` bằng đúng `0`, tức là trạng thái `x_rect(t)` chỉ còn lại ảnh `LR` mà **hoàn toàn không chứa tín hiệu `HR`**.
  >
  > Quan trọng hơn, sampler 5 bước lúc inference cũng chỉ đi qua 5 mốc `499, 399, 299, 200, 100` — không bao giờ chạm tới `t >= 500`. Nếu train ngẫu nhiên trên cả `[0, 999]` thì một nửa số bước cập nhật bị lãng phí vào vùng không có tín hiệu `HR`. Khi tụi em giới hạn training về `t <= 499`, lỗi chữ `Solv-63 BoxErr` của LoRA 2 trên tập val nội bộ đã giảm ngay **6.98 điểm phần trăm** (`77.46%` xuống `70.48%`).
- **Lưu ý thực tế (bổ sung số bị thiếu trên slide):** Con số **`-6.98 pp` (`77.46% → 70.48%`)** không có trên slide mới — nên nói rõ bằng lời để thầy cô thấy ngay tác dụng thực nghiệm của `t <= 499`.

---

#### Slide 7 — *Text-only consistency, computed in two passes* (`1:25` | `5:35 → 7:00`)
- **Chỉ tay / nhấn mạnh:** Công thức `L_cons^mask` bên trái → 3 bước bên phải → khung xanh `Numerical check`.
- **Lời nói:**
  > Với hàm loss, phần tái tạo `L_rec` vẫn giữ trên toàn ảnh nhưng nhân trọng số `5×` bên trong mặt nạ chữ `M` (được downscale bằng max-pooling từ box `HR` để không mất nét mảnh). Còn điểm mới chính là `L_cons^mask`: chỉ đo độ lệch giữa hai dự đoán từ hai nhiễu khác nhau **đúng tại các pixel chữ** (`M = 1`) và chuẩn hóa theo số pixel chữ đang bật; nếu ảnh không có chữ thì loss này tự bằng `0`. Nhờ bỏ phần ràng buộc nền, mô hình tránh kéo mượt các chi tiết phi chữ. Hệ số `λ_cons = 0.2` được khóa trên bước sweep nội bộ (vì `0.5` làm mềm ảnh và tăng LPIPS).
  >
  > Về bộ nhớ GPU, nếu giữ đồng thời cả 2 computation graph trong bộ nhớ thì VRAM kích hoạt sẽ tăng gấp đôi. Nên tụi em dùng kỹ thuật chain-rule **2 lượt tuần tự**: tính trước dự đoán nhánh `b` không lưu graph, backward nhánh `a`, rồi mới tính lại và backward nhánh `b`. Kiểm tra trong FP32 trên đủ `1.66` triệu tham số LoRA cho độ lệch gradient tối đa chỉ `1.93 × 10^-7`. Và trên GPU NVIDIA L4 (`22.5 GiB`), bản có consistency (`LoRA 3`) giữ nguyên đúng **`8.04 GiB`** peak allocated VRAM giống hệt bản `K=2` không consistency (`LoRA 1/2`), tức **`+0.00 GiB` VRAM phát sinh**. Đổi lại thời gian train chỉ thêm khoảng `0.70–0.73 giây/step` (`~3.0 giờ` so với `2.6 giờ` cho `2,000` bước), còn lúc test không tốn thêm gì.
- **Lưu ý thực tế (chỉnh lại cách diễn đạt dễ gây hiểu nhầm trên slide):** Khung trên slide ghi `single- and two-pass runs` — thực tế phép đối chiếu VRAM `+0.00 GiB` là giữa `LoRA 3` (2 lượt có consistency) với `LoRA 1/2` (cũng chạy `K=2` lượt tuần tự không consistency), và đều tránh việc giữ 2 graph song song cùng lúc.

---

#### Slide 8 — *Leak-free data and evaluation* (`1:00` | `7:00 → 8:00`)
- **Chỉ tay / nhấn mạnh:** Cột `Role` trong bảng → 2 bullet bên dưới.
- **Lời nói:**
  > Về dữ liệu, tụi em tách `Real-CE` theo **scene ID** để tránh lộ cảnh giữa train và val: `516` cặp dùng để train LoRA; `30` ảnh nội bộ (`154` ô chữ, trong đó `63` ô **HR-solvable** — tức là RapidOCR đọc đúng 100% ngay trên ảnh `HR` sạch) dùng để chọn checkpoint và làm ablation. Ngoài ra từ `129` scene val nội bộ, tụi em tạo thêm tập **`Bal-60`** (`30` Latin + `30` CJK, không chồng lấp với held-out) để chọn hệ số scale LoRA ở bước sau.
  >
  > Hai tập đánh giá cuối được khóa riêng là **`Real-CE` held-out (`300` cặp, `258` ô solvable)** và **`RealSRVal_crop128` (`100` cặp DSLR, `143` ô solvable)** để kiểm tra khả năng chuyển sang bộ dữ liệu khác. Khi đánh giá, **mô hình sinh ảnh SR chạy với 10 random seed cố định (`42–51`)**, rồi RapidOCR (`--rec-only`) chấm từng ảnh đó. Chỉ số chính là **Box Error Rate** (tỷ lệ ô chữ đọc sai ít nhất 1 ký tự), kèm **CER** (lỗi ký tự), **Disagreement** (tỷ lệ cặp seed trong 45 cặp cho ra chữ khác nhau), và chất lượng ảnh **LPIPS / PSNR_Y / SSIM_Y**. Mọi khoảng tin cậy 95% đều dùng **bootstrap ghép cặp theo scene (`2,000` lượt)** vì nhiều ô chữ trong cùng một ảnh không độc lập.
- **Lưu ý thực tế (sửa lỗi chữ trên slide):** Slide 8 viết `RapidOCR uses ten fixed seeds (42--51)` — hãy nói đúng bản chất là **bước inference diffusion chạy 10 random seed `42–51`**, còn RapidOCR là bộ đọc xác định chấm điểm các ảnh đầu ra. Đồng thời giới thiệu ngắn gọn `Bal-60` ngay ở đây để Slide 9 không bị hụt ngữ cảnh.

---

#### Slide 9 — *Controlled training and checkpoint selection* (`1:00` | `8:00 → 9:00`)
- **Chỉ tay / nhấn mạnh:** Cột trái `Training` → cột phải `Selection and comparison`.
- **Lời nói:**
  > Ở Slide 9 là thiết lập để 3 bản LoRA so sánh công bằng: cùng kiến trúc rank 8 (`α = 16`, `1,659,904` tham số), cùng `AdamW`, learning rate hằng `10^-4`, FP16, batch size 1 tích lũy 4 (`1,600–2,000` bước trên 1 GPU L4), cùng thứ tự dữ liệu và cùng `K=2` nhiễu mỗi bước — chỉ khác nhau ở hàm loss. `LoRA 2` và `LoRA 3` đều chạy lặp lại trên **2 seed huấn luyện độc lập** (`231` và `777`), còn `LoRA 1` chạy trên seed chính `231`.
  >
  > Checkpoint được chọn hoàn toàn trên val nội bộ: bước `1600` cho seed `231` và bước `1200` cho seed `777`. Để giảm hiện tượng drift khi train trên tập nhỏ, tụi em nhân hệ số cường độ LoRA lúc test là **`γ = 0.75`** (`0` = DoSSR gốc, `1` = full LoRA) — mức này chọn trên tập nội bộ `Bal-60` (`68.28%` vs Base `70.69%`, LPIPS `0.4199` vs `0.4226`) mà không phải train lại, rồi tụi em áp dụng **cùng mức `0.75`** cho cả LoRA 1, 2 và 3 để so sánh công bằng bên cạnh DoSSR gốc, bicubic và baseline ngoài CCSR-v2.
  >
  > Sau đây em xin nhường phần kết quả ablation, chọn checkpoint và tập held-out `Real-CE` cho **Quang Minh**.

---

### PHẦN 3 — HỒ QUANG MINH (Slides 10–12 | 4:30)

#### Slide 10 — *Ablation: mask-only consistency slightly improves text accuracy* (`1:20` | `9:00 → 10:20`)
- **Chỉ tay / nhấn mạnh:** Đọc từ trên xuống dưới 4 dòng bảng; nhấn dòng cuối `LoRA 3: proposed mask-only consistency`.
- **Lời nói:**
  > Cảm ơn Nguyên Anh. Trước khi qua kết quả held-out, bảng này kiểm tra từng thành phần của nhóm trên `30` ảnh val nội bộ (`seed 231`, bước `1600`, `scale = 1.00`, `10` seed inference). Quy ước chung cho các bảng sau: dấu `↓` là càng thấp càng tốt.
  >
  > Để dễ đối chiếu, `Base DoSSR` trên cùng tập này đạt `69.21%` Solv BoxErr (`0.4887` CER, `0.3928` LPIPS), còn bản Phase-2 chưa giới hạn `t <= 499` của LoRA 2 lên tới `77.46%`. Khi đã giới hạn `t <= 499`, `LoRA 1` đạt `70.95%`; thêm trọng số vùng chữ ở `LoRA 2` giảm nhẹ còn `70.48%`; thêm consistency toàn ảnh kiểu cũ (`1/5`) ở dòng thứ 3 hạ tiếp còn **`68.57%`** nhưng đẩy LPIPS lên `0.4188` do làm mờ nền. Cuối cùng, **consistency chỉ tính trên pixel chữ (`mask-only`)** đạt lỗi thấp nhất **`68.25%`** (`0.4873` CER), đồng thời **kéo LPIPS về `0.4072` (giảm `0.0116` so với bản weighted)**. Tuy mức hơn bản weighted trên val nội bộ còn khá nhẹ, đây là căn cứ để tụi em khóa cấu hình và kiểm tra xem nó có giữ được trên held-out hay không.
- **Lưu ý thực tế (bổ sung thông tin thiếu trên slide):** Slide 10 bỏ mất 2 cột quan trọng là **Base DoSSR / Phase-2** và **cột LPIPS** (`0.4188 → 0.4072`), cũng như chưa ghi rõ đây là `seed 231, step 1600, scale 1.00`. Nói miệng rõ 3 ý này sẽ giúp cô thấy đúng lý do nhóm chọn `mask-only`.

---

#### Slide 11 — *Checkpoint selection used internal validation only* (`1:00` | `10:20 → 11:20`)
- **Chỉ tay / nhấn mạnh:** Khung xanh `Step 1.6k: 68.25%` trên biểu đồ trái → đường nét đứt tím `s777 overshoot` ở `1.6k` → khung `LPIPS 0.4072 (-0.0116 vs wt.)` bên phải.
- **Lời nói:**
  > Bốn biểu đồ này cho thấy quá trình chọn checkpoint từ `0` đến `2,000` bước hoàn toàn trên val nội bộ. Với seed chính `231` (đường xanh lá), cả BoxErr lẫn CER đều chạm đáy ở **bước `1600`** (`68.25%`, CER `0.4873`, LPIPS `0.4072`) rồi tăng vọt lại ở bước `2000` do learning rate hằng gây overshoot. Với seed thứ hai `777` (đường nét đứt tím), overshoot xảy ra sớm hơn ở bước `1600`, nên theo đúng quy tắc val nội bộ nhóm chọn **bước `1200`** (nơi `LoRA 3` đạt `73.17%` so với `LoRA 2` là `75.40%`). Không có bất kỳ số liệu held-out nào được dùng để chọn bước dừng.

---

#### Slide 12 — *Held-out Real-CE: consistent gains over controlled LoRA baselines* (`2:10` | `11:20 → 13:30`)
- **Chỉ tay / nhấn mạnh:** Nhóm 3 dòng `seed 231, scale 0.75` → nhóm 2 dòng `seed 777, scale 0.75` → dòng `Base DoSSR` và `CCSR-v2`.
- **Lời nói:**
  > Đây là bảng kết quả chính trên tập held-out **`Real-CE`** (`300` cặp, `258` ô HR-solvable, `10` seed). Tất cả bản LoRA đều đặt ở cùng mức **`scale = 0.75`** để so sánh công bằng cường độ adapter.
  >
  > Thứ nhất, **trong phạm vi các LoRA có kiểm soát**: ở seed `231`, `LoRA 3` đạt **`66.94%`** BoxErr và **`43.88%`** Disagreement, thấp hơn rõ rệt `LoRA 1` (`-1.43 pp` BoxErr, `-2.68 pp` Disag) và `LoRA 2` (`-1.67 pp` BoxErr, `-3.26 pp` Disag) — tất cả các khoảng tin cậy 95% theo scene đều **không chứa 0**, đồng thời CER cũng tốt hơn và LPIPS ngang nhau (`0.3425` vs `0.3420–0.3433`). Điều đáng mừng là **seed thứ hai `777` lặp lại đúng xu hướng này**: `LoRA 3` vẫn thắng `LoRA 2` `-1.63 pp` BoxErr và `-1.23 pp` Disag (cũng không chứa 0), và nâng tỷ lệ ô đúng cả 10 seed (`All10 OK`) thêm `+2.71 pp*`.
  >
  > Thứ hai, **so với `Base DoSSR`**: dù điểm số `66.94%` thấp hơn `67.60%` về mặt trị số, khoảng tin cậy 95% vẫn **chứa 0** — nên nhóm kết luận trung thực là **tương đương về BoxErr** (LPIPS cũng ngang: `0.3425` vs `0.3408`, còn CER nhích nhẹ `+0.0121*`).
  >
  > Thứ ba, nhóm có chạy thêm baseline ngoài **`CCSR-v2`** (`6` bước, kiến trúc ControlNet khác với VAE decoder fine-tune bằng GAN, VRAM chỉ `3.87 GiB`, nhanh `0.62 s/ảnh`). Trên `Real-CE`, `CCSR-v2` đạt lỗi chữ (`61.67%`) và LPIPS (`0.3189`) tốt nhất; tụi em để nó như mốc tham chiếu khác backbone vì không dùng chung đường suy luận DoSSR.
  >
  > Tóm lại trên `Real-CE`, consistency chỉ trên vùng chữ thắng ổn định các LoRA đối chứng ở cả 2 seed, và ngang DoSSR gốc khi scale về `0.75`. Em mời **Gia Hân** trình bày phần chuyển sang `RealSRVal`, ảnh minh họa và kết luận ạ.

---

### PHẦN 4 — HUỲNH TRẦN GIA HÂN (Slides 13–15, 17 | 4:30)

#### Slide 13 — *RealSRVal: lower disagreement, with accuracy and quality trade-offs* (`1:55` | `13:30 → 15:25`)
- **Chỉ tay / nhấn mạnh:** Cột `Disagreement` (`33.01%`, `34.14%` vs `23.65%`) → khung xanh bên trái (phân rã đúng/sai/rỗng) → khung phải (trade-off accuracy/LPIPS).
- **Lời nói:**
  > Cảm ơn Quang Minh. Khi đưa nguyên mô hình đã khóa sang bộ dữ liệu khác là **`RealSRVal_crop128`** (`100` ảnh DSLR, `143` ô HR-solvable trên `20` scene), kết quả bộc lộ rõ đánh đổi hai mặt.
  >
  > Về **độ ổn định giữa các seed**, `LoRA 3` (`seed 231, scale 0.75`) giảm Disagreement xuống **`23.65%`** — giảm **`9.36 pp`** so với `Base DoSSR` (`33.01%`, CI `[-17.03, -2.18]`), giảm **`5.45 pp*`** so với `LoRA 2` cùng scale (`29.11%`) và giảm **`2.56 pp*`** so với `LoRA 1` (`26.22%`). Xu hướng này cũng lặp lại trên `seed 777` (`25.10%` vs `29.60%` của LoRA 2, đồng thời thắng luôn `-0.84 pp*` BoxErr). Đáng chú ý, dù `CCSR-v2` giữ biến thiên pixel toàn ảnh rất thấp, độ bất đồng trên vùng chữ của nó vẫn tới **`34.14%`** — tức là ổn định toàn ảnh không tự động làm chữ ổn định. Ở full `scale = 1.00`, `LoRA 3` còn hạ xuống `17.22%` (`-16.92 pp*` so với `CCSR-v2`).
  >
  > Nhưng **nói một cách minh bạch**, khung xanh bên trái chỉ ra rằng Disagreement giảm không chỉ nhờ model đọc đúng hơn: tỷ lệ ô **đúng cả 10 seed (`All10 OK`) giữ nguyên `27.27%`** ngang `Base DoSSR`, còn một phần độ giảm đến từ việc các ô khó bị sụp về **sai giống hệt nhau (`+16.08 pp*`, `32.17%` vs `16.08%`)** hoặc **OCR trả rỗng (`+6.64 pp*`, `52.87%` vs `46.22%`)**. Đồng thời ở khung phải, BoxErr ngang Base (`+0.49 pp`, CI chứa 0), còn CER (`+0.0136*`) và LPIPS (`+0.0756*`) xấu hơn `Base DoSSR`.
- **Lưu ý thực tế (bổ sung thông tin thiếu trên slide):** Slide 13 chỉ show `seed 231` và chưa ghi `All10 OK = 27.27%` bằng DoSSR gốc — nói miệng rõ con số này giúp phần giải thích failure mode công bằng và không bị hiểu là sụp toàn bộ.

---

#### Slide 14 — *Examples: gains are real, but not universal* (`1:15` | `15:25 → 16:40`)
- **Chỉ tay / nhấn mạnh:** Đọc thứ tự cột trái sang phải trên từng dải (`HR → Bicubic → Base → LoRA 1 → LoRA 2 → LoRA 3`), chỉ vào `"sugar"` bên trái và `"22%"` bên phải.
- **Lời nói:**
  > Để dễ hình dung, Slide 14 đặt hai ví dụ thật trên held-out `Real-CE` ở **cùng `seed 42` và `scale = 1.00`** (thứ tự 6 ô từ trái sang phải trên mỗi dải là: **`HR` gốc → `Bicubic 4×` → `Base DoSSR` → `LoRA 1` → `LoRA 2` → `LoRA 3`**).
  >
  > Bên trái là ví dụ thắng: chữ **“sugar”**. `LoRA 3` ngoài cùng bên phải khôi phục chuẩn chữ *“sugar”* (`CER = 0.00`), trong khi RapidOCR đọc `LoRA 1` và `LoRA 2` bị lệch thành *“sugen”* và *“sugan”*.
  >
  > Bên phải là ví dụ thất bại trung thực: chữ **“22%”**. `Base DoSSR` giữ rất chuẩn ký hiệu `%`, còn cả ba bản LoRA ở full scale đều uốn nét chéo mảnh của `%` thành giống chữ số. Cũng chính các ca trôi prior trên tập train nhỏ `516` ảnh như thế này đã giải thích vì sao việc hạ `scale` xuống `0.75` giúp giảm drift rõ rệt.
- **Lưu ý thực tế (bổ sung thông tin thiếu trên slide):** Trên slide mới hai dải ảnh nằm sát nhau, **thiếu nhãn 6 cột** và **chưa ghi `scale = 1.00`** — bắt buộc đọc rõ thứ tự 6 ô và mức scale để người nghe không hiểu nhầm.

---

#### Slide 15 — *Conclusions and limitations* (`1:05` | `16:40 → 17:45`)
- **Chỉ tay / nhấn mạnh:** Cột trái `What the results support` → cột phải `Limits and transfer` → khung xanh `Takeaway`.
- **Lời nói:**
  > Tóm lại ở Slide 15, kết quả thực nghiệm ủng hộ 3 điểm chắc chắn:
  > 1. Trên **`Real-CE`** cùng mức `scale = 0.75`, `LoRA 3` mask-only giảm đáng kể cả BoxErr lẫn Disagreement so với `LoRA 1/2` ở seed `231` (`-1.43/-1.67 pp` BoxErr; `-2.68/-3.26 pp` Disag) và thắng tiếp `LoRA 2` ở seed độc lập `777` (`-1.63 pp` / `-1.23 pp`), các CI 95% đều loại trừ `0`.
  > 2. Toàn bộ cơ chế mặt nạ chỉ chạy lúc huấn luyện — lúc suy luận vẫn chỉ nhận ảnh `LR` và giữ đúng 5 bước.
  > 3. Ngược lại, **tụi em cũng ghi rõ 3 giới hạn**: sang `RealSRVal` (chỉ có `20` scene solvable), Disagreement giảm nhưng CER và LPIPS kém hơn `Base DoSSR`, và một phần độ giảm đến từ lỗi nhất quán/rỗng; tập val nội bộ nhiều tiếng Trung (`35/63` CJK) còn held-out gần như toàn Latin (`0` CJK solvable); và RapidOCR vẫn là thước đo chưa hoàn hảo khi ngay trên ảnh `HR` sạch của `Real-CE` vẫn còn `65.78%` BoxErr trên toàn bộ ô.
  >
  > Nếu làm tiếp, nhóm sẽ thử lịch **Cosine LR xuất phát từ `10^-4`** (vì thử nghiệm `5 × 10^-5` đã kéo khoảng cách giữa 2 seed từ `4.85 pp` xuống chỉ còn `0.11 pp` nhưng giảm quá sớm), mở rộng dữ liệu song ngữ cân bằng hơn, và đánh giá song song với hướng dual-decoder như TADiSR.

---

#### Slide 16 — *References* *(Slide dự phòng — KHÔNG đọc)*
> *(Chuyển lướt nhanh hoặc bỏ qua nếu không ai hỏi tài liệu tham khảo.)*

---

#### Slide 17 — *Thank you* (`0:15` | `17:45 → 18:00`)
- **Lời nói:**
  > Phần trình bày của nhóm LEMMEPASS xin kết thúc tại đây. Em cảm ơn cô, thầy và các bạn đã lắng nghe, nhóm rất mong nhận được câu hỏi và góp ý ạ!

---

## 3. Bộ câu hỏi Q&A dự kiến (đã cập nhật số slide 1–17)

1. **Sao chạy `scale = 1.00` xong lại đánh giá thêm `scale = 0.75`? Có bị tính là tune trên test không?**  
   → Trả lời thẳng: nhóm thừa nhận đã nhìn held-out hai lần (`1.00` rồi `0.75`). Tuy nhiên hệ số **`0.75` được chọn hoàn toàn trên tập nội bộ `Bal-60`** (`60` scene từ `129` scene val nội bộ, `0` trùng lặp với held-out), nơi `γ = 0.75` đạt BoxErr tốt nhất (`68.28%` vs Base `70.69%`, LPIPS `0.4199` vs `0.4226`). Nhóm vẫn báo cáo đủ cả `1.00` lẫn `0.75` trong report, chỉ claim **ngang** DoSSR gốc, và kết luận chính (`LoRA 3 > LoRA 1/2`) đúng ở cả hai mức.

2. **Chi phí VRAM và thời gian train/test thực tế là bao nhiêu?** *(không có bảng riêng trong deck 17 slides)*  
   → Trên 1× NVIDIA L4 (`22.5 GiB`): tất cả các run LoRA `K=2` đều giữ peak allocated VRAM **`8.04 GiB`** (`8.52–8.54 GiB` reserved), `LoRA 3` thêm `0.70–0.73 s/step` (`3.00 hr` vs `2.60 hr` cho `2,000` step). Lúc test: DoSSR/LoRA 5 bước tốn `7.32 / 8.28 GiB` VRAM, `1.92 s/ảnh` (tắt SDPA); `CCSR-v2` 6 bước tốn `3.87 / 4.25 GiB`, `0.62–0.71 s/ảnh` (`xformers`).

3. **Tại sao bảng `Bicubic ×4` không xuất hiện trên slide? Nó có BoxErr thấp hơn không?**  
   → Có: trên `Real-CE`, Bicubic đạt `62.02%` Solv BoxErr (vs DoSSR `67.60%`), trên `RealSRVal` đạt `68.53%` (vs `69.02%`), và Disagreement luôn bằng `0%` vì không có nhiễu ngẫu nhiên. Nhưng ảnh Bicubic rất mờ — **LPIPS cực tệ** (`0.5381` trên Real-CE vs `0.3425`, `0.4563` trên RealSRVal vs `0.3341`). Bài toán của nhóm là cải thiện tính ổn định cho **diffusion SR sắc nét**, không phải thay bằng nội suy mờ.

4. **Sao không dùng luôn `CCSR-v2` khi nó vừa nhanh hơn, ít VRAM hơn, vừa ít lỗi hơn?**  
   → Khác backbone & VAE decoder (đã fine-tune GAN và dùng `xformers` 6 bước). Điểm thú vị là dù `CCSR-v2` giữ biến thiên pixel toàn ảnh rất thấp (`pair_px 5.30–5.96`), **chữ của nó vẫn lệch nhiều giữa các seed** (`40.92%` trên Real-CE, `34.14%` trên RealSRVal — cao hơn hẳn `23.65%` và `17.22%` của LoRA 3). Điều đó chứng minh ổn định toàn ảnh chưa đủ để giải quyết ổn định vùng chữ; về lý thuyết loss mask-only có thể ghép thêm lên CCSR.

5. **Giảm Disagreement trên `RealSRVal` có phải chỉ do model “sụp” về cùng một lỗi (Slide 13)?**  
   → Đúng là có một phần như vậy, và nhóm báo cáo thẳng ở Slide 13: trên `RealSRVal`, tỷ lệ **đúng cả 10 seed (`All10 OK`) vẫn giữ nguyên `27.27%`** ngang `Base DoSSR`, trong khi `All10 SameW` tăng `+16.08 pp*` (`32.17%` vs `16.08%`) và `Empty OCR` tăng `+6.64 pp*`. Ngược lại ở `scale = 1.00`, `SameW` là `45.45%` — tức là `scale = 0.75` đã giảm mạnh hiện tượng sụp lỗi này (`45.45% → 32.17%`).

6. **Khác biệt `1.4–1.7 pp` trên `Real-CE` (Slide 12) có ý nghĩa thực tế không?**  
   → Khoảng tin cậy 95% theo scene đều loại trừ `0`, lặp lại trên cả **2 seed huấn luyện độc lập** (`231` và `777`), và đi cùng hướng trên CER, Disagreement (`-3.26 pp*`), PSNR, SSIM và `pair_px` mà không mất LPIPS.

7. **Tại sao không thử Cosine LR để tránh overshoot ở Slide 11?**  
   → Nhóm **đã thử** Cosine LR (`5 × 10^-5 → 10^-6`, warmup `100`, WD `0.01`, `2,000` step) trên `Bal-60`: nó triệt tiêu hẳn overshoot và kéo chênh lệch giữa 2 seed từ **`4.85 pp` xuống `0.11 pp`** (`76.67%` vs `76.78%` ở `st1200`), vẫn giữ `LoRA 3` hơn `LoRA 2` `~3.0 pp`, nhưng vì LR khởi điểm thấp (`5 × 10^-5`) giảm quá sớm nên độ chính xác đỉnh chưa vượt được constant `10^-4`.

8. **Tại sao kết quả val nội bộ (Slide 10) lại khác held-out?**  
   → Do **lệch ngôn ngữ (script shift)**: `30` ảnh val nội bộ có `35/63` ô solvable là chữ Trung (`cjk_signage`), trong khi held-out `Real-CE` có **`0` ô solvable CJK** (`215/258 = 83.3%` Latin) và `RealSRVal` cũng **`0` CJK** (`121/143` Latin).

9. **OCR bỏ sót tới `65.78%` ô ngay trên ảnh `HR` sạch (Slide 15), vậy số liệu có tin được không?**  
   → Vì vậy nhóm luôn lấy tập **HR-solvable** (các ô mà RapidOCR đọc đúng `0` lỗi trên `HR` sạch) làm thước đo chính, và báo cáo kèm `All boxes` + phân tích failure mode trong report để minh bạch.

10. **Tại sao lại bootstrap theo `scene` mà không theo từng ô chữ?**  
    → Các ô chữ trong cùng một ảnh chia sẻ điều kiện mờ, ánh sáng và seed nền nên không độc lập. Resample theo từng ô sẽ làm khoảng tin cậy hẹp giả tạo; bootstrap theo scene (`2,000` lần) bảo thủ và đúng thống kê hơn.

11. **Nếu một ảnh trong tập train không có chữ thì sao (Slide 7)?**  
    → `L_cons^mask` tự trả về `0` và chỉ còn lại hàm loss tái tạo `L_rec` bình thường.

12. **Tại sao `LoRA 1` không chạy `seed 777` (Slide 12)?**  
    → Do ngân sách GPU L4 có hạn, nhóm ưu tiên chạy `seed 777` cho cặp đối chứng trực tiếp là `LoRA 2` (`α_text = 5, λ = 0`) vs `LoRA 3` (`α_text = 5, λ = 0.2`) để cô lập riêng tác dụng của consistency chỉ trên vùng chữ.

13. **Sao không làm user study như anh Nghĩa gợi ý?**  
    → Theo trao đổi cuối với thầy Thuận, user study chỉ thực sự có ý nghĩa thống kê nếu tuyển được khoảng **30–50 người đọc** phù hợp ngôn ngữ; với quy mô thời gian còn lại, nhóm ưu tiên hoàn thiện đủ thực nghiệm kỹ thuật (`scale 0.75` matched, `seed 777`, `CCSR-v2`, stability-mode breakdown) và đưa user study vào hướng phát triển tiếp.
