# Ghi chú cho E7

`E7.md` do mã sinh. Các điểm dưới đây kiểm thêm sau khi chạy, không đổi tiêu chí.

- **OSLOM:** 59/60 lượt ghi "lỗi" vì bộ đọc không thấy cộng đồng cỡ từ 2. Chạy lại 3 đồ thị và xem tệp gốc: 2 đồ thị lỗi cho
  "0 groups found", cả 1000 đỉnh để lẻ, mã thoát 0; đồ thị còn lại (lượt ok) là một nhóm gồm cả 1000 đỉnh, bị bỏ vì > n/2.
  57 lượt lỗi kia có cùng thông báo, chưa xem tệp gốc. Cột "cố định" của OSLOM vì thế chỉ có một lượt.
- **Infomap:** cả 60 đồ thị có một nhóm > n/2 bị bỏ; chỉ còn 1 cộng đồng.
- **SLPA:** 62 cộng đồng chỉ đến từ 5 đồ thị trên 4 mạng nguồn. SLPA qua mức 30 cộng đồng của kế hoạch, nhưng khoảng tin cậy tỉ
  số ngoài là [0,00; 0,93]. Kết luận "trong bị thổi phồng: 4/6" dựa vào SLPA; không có SLPA thì chỉ 3/6.
- **Trung bình "từ dữ liệu"** lấy trên các đồ thị còn cộng đồng: ClusterONE, BigCLAM, DANMF đủ 60 đồ thị, 12 mạng.
- **Ngoài:** 3/6, không phổ quát. DANMF 0,93 [0,89; 0,96] không đạt ngưỡng 0,9, và tỉ lệ đỉnh thêm sai từ dữ liệu cao hơn phía
  cố định (0,0485 so với 0,0215), ngược chiều với các thuật toán khác.
- Các tỉ lệ trong và ngoài được tính lại bằng mã riêng và trùng `E7.md`.
