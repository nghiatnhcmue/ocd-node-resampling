# Kế hoạch gói 7: cổng thích nghi

Viết ngày 2026-12-25, trước khi chạy. Mã: `experiments/q1_gate.py`.

## Vì sao
Ở ô (µt; µw) = (0,2; 0,4) của fresh3, phần lớn mức thêm của NR là sai dù FAR vẫn đạt (E34_EXTRA). Trọng số ra ngoài nhiều hơn số cạnh ra ngoài, nên kiểm định chỉ theo trọng số bị lừa. NR-Joint (gói Q2,
phần E: p = max của p theo trọng số và p theo số cạnh) sửa được ô này nhưng làm kém Infomap và có thể kém ở ô khác.

## Tín hiệu
δ̂ = µ̂w − µ̂t tính từ chính phủ gốc, không cần nhãn: với mỗi đỉnh được gán, phần strength và phần số cạnh đi tới các đỉnh không chung cộng đồng nào; lấy trung bình theo đỉnh.

## Dữ liệu đã xem trước
fresh3 (phủ đã lưu của E34): ở ô (0,2; 0,4) δ̂ từ +0,10 đến +0,20 với OSLOM, SLPA, BigCLAM; ở mọi ô khác không quá +0,025. ClusterONE và Infomap cho δ̂ âm ngay tại ô lỗi, DANMF từ −0,08 đến +0,03. Dự đoán:
cổng giúp OSLOM, SLPA, BigCLAM và **không** giúp ClusterONE, Infomap. fresh3 không được dùng để chọn hay để kiểm chứng cổng.

## Ứng viên
Điểm = (1 − λ)·C + λ·JOINT, với C là điểm của NR và JOINT là điểm của NR-Joint. λ tính một lần từ phủ gốc, rồi giữ nguyên khi hiệu chỉnh trên 5 phần rút lại của NR (cùng α = 0,02, sàn 0,5).
- Cổng cứng: λ = 1 khi δ̂ > τ, τ ∈ {0,02; 0,04; 0,06; 0,08; 0,10}.
- Cổng mềm: λ tăng tuyến tính từ 0 tới 1 trên đoạn [a; b] ∈ {[0; 0,1], [0; 0,15], [0,02; 0,1], [0,02; 0,15]}.
- Mốc: NR (λ = 0), NR-Joint (λ = 1).

## Chọn (chỉ trên tune2 và grid4)
1. Loại ứng viên có ONMI trung bình ở các ô µw ≤ µt kém NR quá 0,002 ở bất kỳ thuật toán nào.
2. Loại ứng viên có FAR trung bình trên null 20% (25 đồ thị từ grid4) vượt 0,05 ở bất kỳ thuật toán nào.
3. Trong số còn lại, chọn ONMI trung bình cao nhất ở các ô µw > µt (trung bình 6 thuật toán). Chênh trong 0,0005 thì ưu tiên cổng cứng, rồi τ lớn hơn.
4. Ghi `gate_lock.json`, commit. Nếu không ứng viên nào đạt thì dừng và báo như vậy.

## Kiểm chứng trên dữ liệu giữ riêng
`fresh4_kt2`: 100 mạng LFR seed mới (9994xxxxx), chỉ được sinh sau commit ở bước 4. Ô: (0,2; 0,2), (0,4; 0,4), (0,4; 0,2), (0,2; 0,4), (0,3; 0,5); 5 kiểu chồng lấn; 4 bản lặp. Kèm 12 null toàn phần, 25 null 20%, 25 null 50%.
Mã từ chối chạy khi khóa chưa commit.
- **H1:** ở 40 mạng µw > µt, FDP phần thêm (theo mạng, 0 khi không thêm gì) của cổng thấp hơn NR. Wilcoxon hai phía, BH trên 6 thuật toán.
- **H2:** ở 60 mạng µw ≤ µt, cận dưới CI 95% của hiệu ONMI (cổng − NR) lớn hơn −0,005, cho từng thuật toán.
- **H3:** FAR trung bình của cổng ≤ 0,05 trên cả ba loại null, cho từng thuật toán.
Báo từng giả thuyết cho từng thuật toán, kể cả khi không đạt.

## Lặp lại các so sánh của bài
fresh4 cũng là lô độc lập để xem lại NR − gốc, NR − FT-1.3 và NR − FN trên dữ liệu chưa từng dùng.

## Lý thuyết (`results/q1/THEORY.md`)
Phát biểu và chứng minh cận FAR khi điểm của đỉnh null hoán đổi được; cận khi chỉ gần hoán đổi; vai trò của việc cố định cổng trước khi hiệu chỉnh. Kiểm bằng mô phỏng và bằng chính số FAR đo được.

## Chốt cổng (2026-12-25, trước khi sinh fresh4)
Đủ 750/750 việc trên tune2 và grid4. Cả 9 ứng viên đạt điều kiện; NR-Joint bị loại (Infomap kém 0,019 ở các ô µw ≤ µt). Mục tiêu cao nhất là cổng cứng τ = 0,02 (0,4240); τ = 0,04 được 0,4237, nằm trong mức hòa 0,0005
nên được chọn theo luật ưu tiên τ lớn hơn. **Cổng khóa: cứng, τ = 0,04** (`gate_lock.json`).

Ở 30 mạng µw > µt của grid4, FDP phần thêm trung bình (NR → cổng): OSLOM 0,84 → 0,37; SLPA 0,67 → 0,17; BigCLAM 0,60 → 0,10; ClusterONE 0,47 → 0,46; Infomap 0,27 → 0,24; DANMF 0,42 → 0,42 (cổng không mở lần nào).
Dự đoán cho fresh4: H1 đạt ở OSLOM, SLPA, BigCLAM; không đạt ở ClusterONE, Infomap, DANMF. H2 và H3 đạt ở cả sáu.
