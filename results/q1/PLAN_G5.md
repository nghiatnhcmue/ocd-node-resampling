# Kế hoạch gói 5: độ nhạy của NR

Viết ngày 2026-12-25, trước khi chạy. Mã: `experiments/q1_sens.py`; lưới (µt; µw) chạy bằng `experiments/q1_gate.py dev`.

## Nguyên tắc
NR của bài giữ nguyên (20%, 5 lượt, t₀ = 0,5, EM 60 bước). Gói này chỉ mô tả độ nhạy trên fresh3 và lưới mới; không con số nào được dùng để đổi NR.

## A. Tỉ lệ đỉnh rút lại: 10, 20, 33, 50%
- 25 mạng fresh3 (bản lặp 1) và 25 đồ thị null 20% của chúng, 6 thuật toán, 3 lần chia.
- `phủ hết`: K = 10, 5, 3, 2 phần rời nhau, mỗi đỉnh được rút lại đúng một lần; số lượt chạy lại đổi theo K.
- `5 lượt`: đúng 5 lượt ở mọi tỉ lệ (lấy thêm phần từ lần chia khác khi K < 5, bớt phần khi K = 10), để tách tỉ lệ khỏi số lượt.
- K = 5 dùng lại: lần chia 0 của E34, lần 1 và 2 của gói 2. Seed các K khác: [51000, K, lần chia, lượt chia thêm].
- Ảnh hưởng của số lượt (5, 10, 20) đã có ở gói 2, không chạy lại.
- Đo: ONMI, FDP, FAR, số mức thêm, độ lệch giữa ba lần chia, tỉ lệ lượt rỗng. Wilcoxon theo mạng trên trung bình ba lần chia, BH trên 18 phép ở mỗi cách.

## B. Sàn t₀: 0,3; 0,5; 0,7; 1,0; 1,3
Tính lại từ điểm đã lưu của E34 (100 mạng, 62 đồ thị null). Báo cả tỉ lệ mạng có ngưỡng bằng đúng sàn. BH trên 24 phép.

## C. EM
- 100 mạng fresh3 và 25 đồ thị null 20%. Số bước 5, 20, 60, 200; khởi tạo đều hoặc theo strength; bỏ thành phần nền; bỏ hẳn tỉ phần (NR-BH).
- Mỗi biến thể có ngưỡng riêng từ cùng 5 lượt chạy lại của NR. Biến thể gốc phải tái tạo ngưỡng `D` của E34. BH trên 36 phép.

## D. Bản đồ (µt; µw)
- `grid4_kt2`: 5 × 5 ô từ 0,1 đến 0,5; mỗi ô 3 mạng (chồng lấn 200×2, 400×2, 400×3); N = 1000; các tham số LFR khác như fresh3; seed 9993xxxxx.
- 6 thuật toán; gốc, NR, FT-1.3, FN. Ba mạng mỗi ô nên chỉ mô tả.
- Đây cũng là dữ liệu phát triển của gói 7, vì vậy không dùng để kiểm chứng gì.

## Bộ sinh LFR
LFRbenchmarks tải lại từ GitHub, SHA-256 của gói nguồn trùng `tools/SOURCES.tsv`. Binary dựng lại có SHA-256 khác bản cũ (7737a2ae… so với c5318df8…; g++ 11.4.0 bản vá 04.5 so với 04.3) nhưng sinh lại
đúng 29/29 mạng cũ đã thử (20 fresh3, 5 fresh2, 3 fresh_n5000, 1 fresh_n10000), trùng từng cạnh và từng nhãn.
