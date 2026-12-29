# Kế hoạch gói 1: DOT-CCM trên fresh3

Viết trước khi chạy. Mã: `experiments/q1_dotccm.py`, `experiments/q1_common.py`.

## Câu hỏi
E34 so NR trên 6 thuật toán ngoài nhưng chưa có DOT-CCM trên cùng 100 mạng. Pha II của DOT-CCM và NR làm cùng một việc (thêm mức thuộc), vậy cách nào
tốt hơn trên phủ Pha I, và áp cả hai thì được gì?

## Cấu hình
| tên | phủ |
|---|---|
| P1 | Pha I |
| FULL | Pha I + Pha II (bản v3 của bài, `dotccm/config.json`) |
| P1_NR | Pha I rồi NR |
| FULL_NR | bản đầy đủ rồi NR |

- NR đúng như quy tắc D của E34: 5 phần, seed 51000, α = 0,02, sàn 0,5, bỏ phần rỗng. Mỗi phần chạy lại trọn cấu hình nền tương ứng.
- Cây dựng bằng `ot_engine = "fast"`. Trước khi chạy, so với cây POT trên 5 mạng fresh3 (mỗi chế độ (µt; µw) một mạng); có mạng nào khác thì dừng.
- Không chọn tham số nào trên fresh3.

## Đồ thị
100 mạng fresh3 và 62 đồ thị null của E34 (12 null toàn phần, 25 pn0.2, 25 pn0.5), cùng seed.

## Đo
- ONMI, Omega, ONF1 (80 mạng có chồng lấn), Average F1.
- FDP: phần sai trong các mức được thêm. Bước cuối so với phủ nền của bước đó; tổng so với phủ Pha I.
- FAR trên đỉnh null, ba cách đếm: `thêm` (nhiều mức thuộc hơn phủ Pha I), `bước NR` (được chính NR thêm), `≥ 2` (thuộc từ hai cộng đồng, áp dụng được cả cho P1).
- Thời gian: một luồng, chạy tuần tự khi máy rảnh, 10 mạng của `idle_timing.py`. Chấm bằng `explore_post.all_scores` như ở đó, để so được với 6 thuật toán.

## Kiểm định
Wilcoxon hai phía ghép theo mạng, CI bootstrap 10.000 lần, BH mức 0,05 trong từng họ và từng độ đo.
- Họ A (4 phép): FULL − P1, P1_NR − P1, FULL_NR − FULL, P1_NR − FULL.
- Họ B (12 phép): FULL so với phủ gốc của 6 thuật toán; P1_NR so với 6 thuật toán + NR (số của E34).

Báo đủ mọi phép, kể cả khi NR hoặc DOT-CCM kém.
