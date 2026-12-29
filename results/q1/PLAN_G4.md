# Kế hoạch gói 4: bốn mạng protein có trọng số

Viết ngày 2026-12-25, trước khi chạy. Mã: `experiments/q1_ppi.py`, `experiments/q1_ext.py`.

## Câu hỏi
NR có giúp gì trên mạng thật có trọng số không, và có giữ được FAR ở đó không.

## Thiết kế
- Gavin 2006, Krogan 2006 core, Krogan 2006 extended, Collins 2007 (BM3 của repo). Nhãn chính CYC2008; phụ MIPS, SGD. Chấm trên các protein có nhãn.
- 6 thuật toán. Mỗi đồ thị: 1 phủ gốc, 5 phần rút lại (NR, seed 51000, α = 0,02, sàn 0,5), 5 null toàn phần (FN).
- Quy tắc: gốc, NR, FT-1.3, FT-0.5, FN của bài (B = 2, α = 0,025, tính lượt rỗng), FN bỏ lượt rỗng, FN với α = 0,02 và B = 5 theo cả hai cách, RAWP, NR-BH, NR-COMP,
  NR-Joint, FRAC, FIT, CAS, CAS+, OSLOM-R, OSLOM-R+NR.
- FAR: mỗi mạng 5 null toàn phần và 10 null 20%.
- DOT-CCM: bốn cấu hình như gói 1, cấu hình v3 không đổi, KHÔNG dùng cấu hình đã chốt cho protein ở E16 (chọn trên BioGRID). Mỗi mạng 1 null toàn phần và 2 null 20%.
- Độ đo: ONMI, Omega, ONF1, Avg F1, MMR, Acc, Frac, FDP phần thêm, FAR.

## Kết luận được phép
- n = 4 nên Wilcoxon không thể có ý nghĩa (p nhỏ nhất 0,125), và bốn mạng chung nhiều protein. Báo từng mạng, khoảng 95% bằng bootstrap 2.000 lần theo phức hợp. Khoảng này chỉ
  phản ánh việc chọn phức hợp, không phản ánh việc chọn mạng.
- Bootstrap giữ nguyên phép ghép một-một của MMR trên toàn bộ phức hợp.
- CYC2008 không đầy đủ: mức thêm bị tính sai có thể là protein chưa được ghi nhận. FDP ở đây là cận trên thô.
- BM3 đã dùng ở bài DOT-CCM trước và để đánh giá lại ở E16, E23; đây không phải dữ liệu mới. Không tham số nào được chọn ở gói này.

## Kiểm tra trước khi chạy
Mã mới so với `q2_supplement.run_ppi` trên Gavin, ClusterONE: 11/11 quy tắc cùng ngưỡng và cùng danh sách thêm. ONMI, MMR, Frac của bộ bootstrap ở trọng số đều phải bằng `bench/metrics` (kiểm ngay trong
lúc chấm, sai thì dừng).
