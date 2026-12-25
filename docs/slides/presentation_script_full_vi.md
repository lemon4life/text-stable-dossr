# Kịch bản thuyết trình (SC203, LEMMEPASS)

Theo slide `docs/slides/final_presentation.pdf` (21 trang) và report mới nhất trên Overleaf.
Cô cho 20' trình bày + 15' Q&A riêng. Mục tiêu nói: ~17:30.

## Thời lượng

| Người nói | Trang | Nội dung | Thời lượng | Hết lúc |
|---|---|---|---:|---:|
| Nhật | 1–5 | Mở đầu, related work, tổng quan phương pháp | 4:15 | 4:15 |
| Nguyên Anh | 6–10 | `t ≤ 499`, loss + two-pass, dataset, settings, ablation | 4:40 | 8:55 |
| Quang Minh | 11–14 | Curves, RealCE/val, RealSRVal, stability | 4:05 | 13:00 |
| Hân | 15–21 | Category, ảnh crop, compute, γ, kết luận | 4:30 | 17:30 |

Lố giờ thì bỏ theo thứ tự: trang 9 → 18 → 15.

## Cách nói bảng

- Nói bảng trả lời câu hỏi gì trước, rồi chỉ đọc 1–2 ô, số làm tròn ("67 vs 69%").
- Giải thích ký hiệu 1 lần ở trang 10: ↓ thấp là tốt, đậm = nhất, gạch chân = nhì, `*` = CI 95% không chứa 0, pp = điểm phần trăm.
- Kết mỗi bảng bằng 1 câu chốt (câu sau dấu → cuối mỗi trang), rồi mới chuyển slide.

## Nói gì từng trang

1. [Nhật] Title (0:15): Giới thiệu nhóm, 1 câu vấn đề: đổi seed là chữ trong ảnh SR bị đổi.
2. [Nhật] Problem (1:10): Cùng 1 ảnh LR, 2 seed ra "eduream" / "edunram", nét đều sắc nhưng sai. 3 khó khăn: seed làm đổi chữ; chữ chỉ ~18.6% ảnh; lúc dùng thật không có mask chữ.
3. [Nhật] Research question (0:50): Đọc câu hỏi 1 lần. Nêu 3 đóng góp, chưa nói số.
4. [Nhật] Literature (0:40): Không đọc bảng. CCSR, PNFS, TADiSR đều đổi thứ gì đó lúc test; mình không đổi gì lúc test (dòng "Ours", cột Inference Change = None).
5. [Nhật] Approach (1:20): Đi theo mũi tên. Train: 2 noise → 2 dự đoán, loss rec so với HR, loss cons so 2 dự đoán chỉ trong mask chữ. Test: chỉ có LR, không mask, vẫn 5 bước. LoRA chỉ 1.66M tham số (0.12%).
6. [Nguyên Anh] Schedule audit (0:50): Chỉ 2 dòng `t=499` và `t=500`. Từ 500 trở lên không có thông tin HR và sampler không bao giờ đi qua → chỉ train `t ≤ 499`. → Một nửa số bước train cũ không dạy model được gì, nên mình bỏ.
7. [Nguyên Anh] Loss (1:20): Chỉ công thức mask-only: chỉ tính trên pixel chữ, ảnh không có chữ thì bằng 0. Two-pass: backward từng nhánh, gradient khớp bản gộp (lệch 2e-7), +0 GiB VRAM. λ = 0.2 chọn trên val.
8. [Nguyên Anh] Datasets (1:00): Chỉ cột Role: train 516 scene, tune trên val nội bộ, RealCE/val 300 + RealSRVal 100 khóa lại, chạy 1 lần. Định nghĩa BoxErr, HR-solvable (ô OCR đọc đúng trên HR), Disagreement (% cặp seed ra chữ khác nhau). CI bootstrap theo scene.
9. [Nguyên Anh] Settings (0:20): "3 LoRA giống hệt nhau, chỉ khác loss."
10. [Nguyên Anh] Ablation (1:10): 3 con số trong khung xanh: `t ≤ 499` −7 pp, thêm consistency −2 pp, mask-only tốt nhất 68.25% (Base 69.21%). → Bước nào cũng giúp, nhiều nhất là giới hạn t ≤ 499.
11. [Quang Minh] Curves (0:35): BoxErr thấp nhất ở step 1600 rồi tăng lại → chọn 1600 trên val. Seed 777 đạt đỉnh sớm hơn → chọn 1200.
12. [Quang Minh] RealCE/val (1:45):
    - Định nghĩa γ: hệ số nhân LoRA lúc test (0 = DoSSR gốc, 1 = full). 0.75 chọn trên split 60 scene cân bằng, không phải trên test.
    - So 3 dòng LoRA γ=0.75: LoRA 3 ~67% vs ~68.5% BoxErr, 44% vs 47% Disag, có `*`. Seed 777 cũng thắng LoRA 2.
    - So với Base: 66.9 vs 67.6 không có `*` → nói là ngang, không nói thắng.
    - Chủ động nói CCSR tốt hơn về BoxErr; chỉ để tham khảo, khác backbone. → Loss consistency chỉ trên chữ thắng các LoRA khác, và ngang DoSSR gốc.
13. [Quang Minh] RealSRVal (0:55): Chỉ cột Solv Disag: DoSSR 33%, LoRA 3 24% (γ=0.75), 17% (γ=1), CCSR 34%. LPIPS kém hơn Base. → Sang dataset mới, độ chính xác gần như bằng, nhưng các seed khớp nhau hơn nhiều.
14. [Quang Minh] Stability modes (0:50): Disag thấp có 2 kiểu: cùng đúng hoặc cùng sai. In-domain: "đúng cả 10 seed" cao hơn LoRA 2. Out-of-domain: một phần là cùng sai (+16 pp). Nói thẳng. → Một phần là do model sai giống nhau, và mình nói rõ điều đó.
15. [Hân] Category (0:35): Bảng này là γ=1. LoRA 3 tốt nhất trong các LoRA ở số và chữ Latin. Val nội bộ nhiều tiếng Trung, test gần như toàn Latin. → Val nhiều tiếng Trung, test gần như toàn Latin, nên kết quả chênh nhau.
16. [Hân] Wins (0:45): Nói kỹ "sugar" (LoRA 1/2 đọc "sugen"/"sugan"). Ví dụ ngày tháng nói là "gần đúng hơn", không nói "đúng".
17. [Hân] Failures (0:40): Ký hiệu mảnh như "%" thì mọi LoRA đều hỏng, DoSSR gốc đúng. Data nhỏ làm model trôi khỏi prior → lý do thử γ.
18. [Hân] Compute (0:25): +0.7 s/step lúc train, +0 VRAM, test không tốn thêm gì. → Train tốn thêm chút thời gian, không tốn thêm bộ nhớ, lúc test không tốn gì.
19. [Hân] γ & cosine (0:50): γ=0.75 cho BoxErr tốt nhất trên split 60 scene, không train lại. Cosine LR làm 2 seed gần như bằng nhau (0.11 vs 4.85 pp) nhưng LR thấp quá → hướng tiếp theo. → Scale LoRA về 0.75 là sửa được drift, không cần train lại.
20. [Hân] Conclusion (1:05): (1) Thắng LoRA 1/2 trên test, seed thứ 2 cũng thắng LoRA 2. (2) Ngang DoSSR về accuracy, ổn định hơn rõ ở dataset khác, một phần do cùng sai. (3) Hạn chế: data nhỏ, lệch ngôn ngữ, OCR bỏ sót 66% ô ngay trên HR (RealCE/val).
21. [Hân] Thanks (0:10).

## Câu hỏi có thể bị hỏi

1. Chạy test ở γ=1 thua DoSSR rồi mới chạy lại γ=0.75: có phải tune trên test không? (template của cô cấm dùng test để tune)
   → Thừa nhận đã nhìn test 2 lần. γ chọn chỉ trên split 60 scene nội bộ. Vẫn báo cáo kết quả γ=1, chỉ claim ngang DoSSR. Kết luận chính (LoRA 3 > LoRA 1/2) đúng ở cả γ=1 lẫn 0.75.
2. Bicubic còn có BoxErr thấp hơn, dùng diffusion làm gì?
   → Bicubic mờ nên ít bịa chữ, nhưng LPIPS rất tệ (0.54 vs 0.34). Disag = 0 vì không có random. Câu hỏi của mình là làm diffusion ổn định hơn.
3. CCSR tốt hơn và nhanh hơn, sao không dùng CCSR?
   → Khác backbone/decoder. CCSR ổn định toàn ảnh nhưng chữ vẫn lệch (34% Disag trên RealSRVal vs 17–24%). Loss của mình về lý thuyết ghép vào CCSR được.
4. Cải thiện 1–2 pp có đáng kể không?
   → CI không chứa 0, lặp lại ở 2 seed, cùng chiều trên nhiều metric. Disag giảm nhiều hơn (−3.3 pp, −5.5 pp).
5. OCR bỏ sót 66% ô trên HR, metric có tin được không?
   → Vì vậy metric chính tính trên ô HR-solvable.
6. Sao bootstrap theo scene?
   → Các ô cùng ảnh không độc lập; resample theo ô sẽ làm CI hẹp giả.
7. Sao 2 seed chọn checkpoint khác nhau?
   → Đều chọn trên val trước khi chạy test; seed 777 overshoot sớm hơn.
8. Disag giảm có phải do model collapse?
   → Một phần đúng (trang 14). γ=0.75 giảm hiện tượng này (45% → 32%).
9. Sao `t ≤ 499`? → `1−η_t = 0` từ 500, không có tín hiệu HR. Ablation −7 pp.
10. Ảnh không có chữ thì sao? → `L_cons = 0`, chỉ còn loss rec. Mask chỉ dùng lúc train.
11. Sao λ = 0.2, rank 8? → λ thử 0.1/0.2/0.5, 0.5 làm LPIPS kém. Rank 8 theo GPU và data; chưa sweep rank.
12. Sao fine-tune lại tệ hơn DoSSR gốc ở γ=1? → Data nhỏ, LR hằng; LoRA 1 (loss gốc) cũng tệ hơn → do fine-tune, không do loss của mình.
13. Có thêm 1 tháng thì làm gì? → Cosine LR từ 1e-4, split song ngữ lớn hơn, thử trên CCSR/TADiSR, user study.
