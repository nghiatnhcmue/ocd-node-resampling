# E36. Null một phần 50% trên mạng Twitter

Viết và commit trước khi chạy. Báo nguyên trạng, kể cả khi vượt ngưỡng.

## Vì sao có E36

E34 chỉ đăng ký null một phần 50% cho fresh3, nên bảng tỉ lệ thêm sai của bài để trống các ô 50% của ego_tw. E36 chạy bù các ô đó. Đây là phần bổ
sung sau khi đã xem E34, chỉ mô tả, không đổi kết luận H1–H5 của E34.

## Thiết kế

- Dùng nguyên `explore_final.run_one` với loại `pn0.5`: cùng quy tắc, tham số, seed và cách sinh null như E34 trên fresh3.
- 25 mạng ego_tw, chọn bằng đúng công thức của E34 cho `null` và `pn0.2`: `random.Random("e34-pn0.5").sample(<100 mạng>, 25)`.
- 6 thuật toán, 150 việc. Kết quả ghi vào `results/explore/final/raw/pn0.5/ego_tw/`.

## Đọc kết quả

Tỉ lệ đỉnh null bị thêm, trung bình theo đồ thị, cho mọi quy tắc của E34. Mốc so sánh là 0,05 như H2, xét cho D và R_D. Thuật toán nào vượt thì bài nêu
tên. Không chạy lại với seed hay mạng khác.
