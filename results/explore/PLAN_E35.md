# E35. Độ nhạy theo số lần chạy lại B

Viết và commit trước khi chạy. Góp ý từ nhóm hướng dẫn (2026-12-14): B = 2 ít, nên khảo sát B = 5, 10, 20, 50. Chỉ mô tả: không dùng để đổi quy tắc
D đã khóa ở `PLAN_E34.md` (B = 5) hay α.

## Câu hỏi

1. C (hiệu chỉnh bằng B null toàn phần, E22, B = 2): ngưỡng, ONMI và mức thêm sai đổi thế nào khi B = 2, 5, 10, 20, 50? Tăng B có sửa được lỗi ở E31
   (thêm sai quá 5% khi trong mạng có cộng đồng thật) không?
2. D (chia 5 phần, mỗi phần một lần chạy lại, nên B = 5 là ít nhất): lặp phép chia 2, 4, 10 lần, tức B = 10, 20, 50, thì đổi gì?

Dự đoán cho câu 1: không sửa được. Ngưỡng của C thấp vì null toàn phần không có cộng đồng nào để thuật toán trả về, đó là sai lệch chứ không phải nhiễu
do ít lần chạy.

## Thiết lập (mã `experiments/explore_b.py`)

- Dữ liệu: 10 mạng fresh2 (đã dùng ở E22, E24): bản lặp 1, o_n = 0 và (o_n, o_m) = (300, 2), năm ô (µt, µw). 6 thuật toán.
- Hai loại đồ thị: mạng gốc (ONMI, số mức thuộc thêm, phần sai) và null một phần F = 20% như E31 (tỉ lệ đỉnh của F bị thêm).
- C: 50 null, seed 31001–31050; mức B dùng B null đầu, nên B = 2 trùng E22. α = 0,025, sàn 0,5.
- D: 10 lần chia phần, seed 51000–51009; mức B dùng B/5 lần chia đầu, nên B = 5 trùng E34. α = 0,02, sàn 0,5, gộp các lần chạy có cộng đồng được xét.
- Độ dao động của ngưỡng: với mỗi B < 50, chọn ngẫu nhiên lại B lần chạy trong 50 (D: B/5 lần chia trong 10) 200 lần, báo độ lệch chuẩn của ngưỡng. Các lần
  chọn lại dùng chung 50 lần chạy nên số này hơi thấp khi B gần 50.

## Cách đọc

"Không nhạy theo B" khi ONMI trung bình ở B nhỏ nhất và B = 50 lệch dưới 0,005 ở mọi thuật toán và không thuật toán nào đổi giữa đạt và không đạt mức 5% trên
null một phần. Ngược lại là "nhạy". 10 mạng là ít, nên không kiểm định.

## Đã xem trước khi viết

Kết quả E20–E33. Chạy thử mã trên 1 mạng (DANMF, Infomap; 2 null và 1 lần chia): ngưỡng C trùng E24, đã thấy ngưỡng D của mạng này (1,18 và 0,94). Kết quả
E34 chưa xem.
