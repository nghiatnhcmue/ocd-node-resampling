# Kế hoạch gói 2: FN và NR với cùng α, B, sàn

Viết trước khi chạy. Mã: `experiments/q1_fn_nr.py`, `experiments/q1_common.py`.

## Câu hỏi
E34 so NR (α = 0,02; B = 5; bỏ lượt rỗng) với FN (α = 0,025; B = 2; lượt rỗng tính là không vượt). Ba thứ khác nhau cùng lúc nên hiệu số không quy được
cho cách dựng null. Ở đây chỉ còn cách dựng null là khác.

## Thiết kế
- 6 thuật toán, 162 đồ thị như gói 1. Phủ gốc và điểm C(u, C) lấy từ E34, dùng chung cho hai cách.
- α ∈ {0,01; 0,02; 0,03; 0,05}, B ∈ {5; 10; 20}, sàn 0,5. Một B là một lần chạy lại thuật toán ở cả hai cách.
- FN: B đồ thị null CCM toàn phần, seed 31001 đến 31020, chấm mọi đỉnh. NR: B phần, lần chia thứ p có seed 51000 + p (p = 0 đến 3), chấm các đỉnh rút lại;
  lần chia đầu là của E34.
- B bằng nhau nghĩa là chi phí chạy lại bằng nhau, không phải số điểm null bằng nhau: FN có n điểm mỗi lượt, NR có n/5. Đây là đặc tính của hai cách, không sửa.
- Lượt rỗng xử lý giống nhau cho cả hai, chạy cả hai chính sách: `drop` (bỏ; mọi lượt rỗng thì không thêm gì) và `count` (tính là không vượt). Chỉ kết luận
  "hơn" hay "kém" khi hai chính sách đồng ý.

## Kiểm tra trước
Từ dữ liệu mới, FN với B = 2, α = 0,025, `count` phải cho lại ngưỡng `C` của E34; NR với B = 5, α = 0,02, `drop` phải cho lại ngưỡng `D`. Sai khác cho phép 1e-6.

## So sánh
- Chính: α = 0,02, B = 5; ONMI, ONF1, Omega; BH trên 6 thuật toán trong từng độ đo.
- Toàn lưới: ONMI, BH trên 72 ô.
- Cùng α danh nghĩa không có nghĩa cùng FAR, nên báo thêm ONMI ở cùng FAR thực đo (nội suy theo α).
- Biên Pareto theo từng thuật toán: ONMI ↑, FAR lớn nhất trong ba loại null ↓, FDP phần thêm ↓, giây hiệu chỉnh ↓; các điểm là mọi ô (α, B) của FN, NR và FT-1.3
  (B = 0). Kèm tần suất nằm trên biên qua 2.000 lần bootstrap theo mạng.
- Giây hiệu chỉnh đo trong lô 5 tiến trình, chỉ để so hai cách với nhau, không so với `timing_idle.json`.
- FAR của ô chính được đo trên chính các đồ thị null của E34, không dùng để chọn α hay B.
