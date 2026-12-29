# Kế hoạch gói 6: thời gian, bộ nhớ và FAR ở N = 5.000 và 10.000

Viết ngày 2026-12-25, trước khi chạy. Mã: `experiments/q1_scale.py`.

## Câu hỏi
1. Bài ước tính thời gian 5 nhân bằng phần chậm nhất trong 5 phần đo tuần tự. Đo song song thật có bằng ước tính đó không?
2. NR tốn bao nhiêu thời gian và bộ nhớ ở 1.000, 5.000, 10.000 đỉnh, với 1 và 5 nhân?
3. NR có giữ FAR ≤ 0,05 khi N lớn hơn 1.000 không?

## A. Đo song song thật, đúng mã của bài
- 26 mạng của lượt đo trong bài (10 fresh3, 10 Twitter, 6 mạng N = 5.000), 6 thuật toán, mã chấm của bài (`explore_post.all_scores`).
- Phủ gốc và chấm gốc chạy tuần tự; 5 đồ thị phần rút tuần tự bằng đúng dòng số ngẫu nhiên của NR; rồi 5 phần chạy trong 5 tiến trình, mỗi tiến trình gắn một nhân vật lý (CPU 0, 2, 4, 6, 8). Nhờ vậy kết
  quả NR phải trùng lượt tuần tự.
- So với `timing_idle.json` (bài): cùng mạng, cùng mã. Vì đo khác ngày, đo lại lượt tuần tự trên các mạng fresh3 không chồng lấn (5 mạng × 6 thuật toán) để biết máy có nhanh như hôm đó không.

## B. Theo cỡ mạng, bộ chấm nhanh (`q1_common.fast_scores`)
- LFR µt = µw = 0,3; 10% đỉnh chồng lấn, om = 2; 3 mạng mỗi cỡ: fresh1 (1.000), fresh5 (5.000), fresh10 và hai mạng mới `scale_n10000` (10.000, cùng thiết kế, bản lặp 2 và 3).
- 6 thuật toán, 1 nhân và 5 nhân. DOT-CCM Pha I + NR: 1.000 (3 mạng, cả hai cách), 5.000 (3 mạng 5 nhân, 1 mạng 1 nhân), 10.000 (1 mạng, 5 nhân).
- PSS đỉnh của cả cây tiến trình (gồm OSLOM và Java), lấy mẫu mỗi 0,5 giây trong 2 phút đầu rồi mỗi 2 giây; tiến trình canh chạy ở nhân thứ sáu.
- Còn dưới 1,2 GB trống thì dừng việc đó và báo "hết bộ nhớ", không ngoại suy, không giảm số tiến trình để cho xong.
- Từ cùng các lượt này báo ONMI và FDP ở ba cỡ.

## C. FAR
- N = 5.000: 6 mạng fresh5, null toàn phần, 20%, 50%. N = 10.000: 3 mạng, null toàn phần và 20%.
- NR, FT-1.3, FT-0.5; FN của bài (B = 2, α = 0,025, tính lượt rỗng) chỉ ở 5.000.
- Tối đa 2 việc cùng lúc.

## Điều kiện đo
A và B chạy sau cùng, khi không còn việc nào khác trên máy, từng lượt một. Đồng hồ CLOCK_MONOTONIC_RAW. Ghi tải máy trước mỗi lượt. Thời gian chỉ để mô tả, không kiểm định.
