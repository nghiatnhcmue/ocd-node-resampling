# Kế hoạch gói 3: che mức thuộc

Viết trước khi chạy. Mã: `experiments/q1_inject.py`, `experiments/q1_common.py`.

## Câu hỏi
Khi một phần mức thuộc của đỉnh chồng lấn bị che, mỗi cách thêm khôi phục được bao nhiêu, kéo theo bao nhiêu mức sai, và khác nhau thế nào giữa đỉnh mất hết cộng đồng
(`unassigned`) và đỉnh còn ít nhất một (`overlap`)?

## Dữ liệu và cách che
80 mạng fresh3 có chồng lấn. Chỉ che mức thuộc của đỉnh có từ hai cộng đồng thật. Tỉ lệ 10, 20, 30, 50%.

| cơ chế | tỉ lệ tính trên | seed | tầng tạo ra |
|---|---|---|---|
| uniform | số mức thuộc của đỉnh chồng lấn | 5 | cả hai, `unassigned` rất ít ở mức 10% |
| one | số đỉnh chồng lấn, mỗi đỉnh mất đúng một mức | 3 | chỉ `overlap` |
| all | số đỉnh chồng lấn, mỗi đỉnh mất hết | 3 | chỉ `unassigned` |

## Phủ nền
- **Nhãn thật (chính).** Mọi mức thêm đều chấm được chính xác. Không có thuật toán để chạy lại nên hiệu chỉnh với phủ cố định: phủ của phần f là phủ nền bỏ các đỉnh của
  phần f. NR rút lại phần f, FN rút lại cả đồ thị; hai bên dùng cùng phủ, cùng tập đỉnh được chấm, B = 5, α = 0,02. Đây là phiên bản FN khác với gói 2 (chỉ chấm n/5 đỉnh mỗi lượt).
- **Phủ của 6 thuật toán (phụ).** Chỉ che mức mà thuật toán đã tìm đúng; cơ chế uniform, 3 seed. Ngưỡng NR, RAWP, FRAC lấy từ E34, FN lấy từ gói 2 (B = 5, α = 0,02, `drop`).
  Mức thêm đúng nhưng không nằm trong tập bị che không tính vào precision, đếm riêng.

## Các cách so sánh
NR, FN, FT-1.3 (ngưỡng cố định), RAWP (p thô, hiệu chỉnh như NR), FRAC (tỉ lệ strength, hiệu chỉnh như NR), LFM (tăng fitness), CAS+ (CAS chỉ thêm, τ của E32),
TOP1 (đỉnh không còn cộng đồng nào vào cộng đồng nhận tỉ lệ strength lớn nhất; không làm gì với tầng `overlap`).

## Đo
Precision, recall, F1 trên các mức bị che: chung (tính cả mức sai ở đỉnh không bị che) và theo tầng (chỉ xét đỉnh bị che). Cách không thêm gì thì precision tính bằng 0. Thêm recall@k: khi biết trước số mức bị che của
từng đỉnh, lấy đúng k ô điểm cao nhất, để tách khả năng xếp hạng khỏi ngưỡng.

## Kiểm định
Trung bình theo seed rồi Wilcoxon theo mạng, NR so với 7 cách × 4 tỉ lệ, BH trên 28 phép trong từng tầng; phủ của thuật toán: BH trên 168 phép. Báo đủ, kể cả khi NR kém.
